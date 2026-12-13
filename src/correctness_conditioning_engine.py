
"""
Phase 11.5: Lightweight Asana-Conditioned Correctness Engine.

Target encoding:
    Wrong = 0
    Right = 1
    Abstained = -1

Conditioning:
    Append eight fixed one-hot asana indicators
    after fold-specific preprocessing.
"""

import os

for variable in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import time
import json
import hashlib

import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    precision_score,
    roc_auc_score
)

from threadpoolctl import threadpool_limits

from train_correctness_classifiers import (
    build_classifier
)

from model_ready_dataset import (
    ModelReadyDatasetLoader
)


RANDOM_STATE = 42
N_JOBS = 2

SUPPORTED_ASANAS = (
    "Anantasana",
    "Ardhakati Chakrasana",
    "Bhujangasana",
    "Kati Chakrasana",
    "Marjariasana",
    "Parvatasana",
    "Tadasana",
    "Vajrasana"
)

REFERENCE_ONLY_ASANAS = (
    "Sarvangasana",
    "Viparita Karani"
)

ASANA_TO_INDEX = {
    name: index
    for index, name in enumerate(SUPPORTED_ASANAS)
}

CONDITIONING_FEATURE_NAMES = [
    f"condition_asana_{name.replace(' ', '_')}"
    for name in SUPPORTED_ASANAS
]


def require(condition, message):

    if not bool(condition):
        raise RuntimeError(message)


def sha256_file(path):

    with path.open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def fingerprint(payload):

    encoded = json.dumps(
        payload,
        sort_keys=True,
        allow_nan=False
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


# ============================================================
# FIXED ASANA ENCODING
# ============================================================

def encode_asanas(asana_names):

    names = np.asarray(
        asana_names, dtype=object
    )

    require(
        names.ndim == 1,
        "Asana names must be one-dimensional."
    )

    unknown = set(names.tolist()) - set(
        SUPPORTED_ASANAS
    )

    require(
        not unknown,
        f"Unsupported correctness asanas: {unknown}"
    )

    indices = np.array([
        ASANA_TO_INDEX[name]
        for name in names
    ], dtype=np.int64)

    encoded = np.eye(
        len(SUPPORTED_ASANAS),
        dtype=np.float32
    )[indices]

    require(
        np.all(encoded.sum(axis=1) == 1),
        "Invalid one-hot encoding."
    )

    return encoded


def append_asana_conditioning(X, asana_names):

    X = np.asarray(X)

    require(
        X.ndim == 2,
        "Feature matrix must be two-dimensional."
    )

    encoded = encode_asanas(asana_names)

    require(
        len(X) == len(encoded),
        "Feature and asana record counts differ."
    )

    combined = np.concatenate(
        [X, encoded],
        axis=1
    )

    require(
        combined.shape[1] == X.shape[1] + 8,
        "Unexpected conditioned feature width."
    )

    return combined


# ============================================================
# BINARY METRICS
# ============================================================

def binary_metrics(y_true, y_pred, right_scores=None):

    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)

    require(
        y.ndim == p.ndim == 1
        and len(y) == len(p)
        and len(y) > 0,
        "Invalid evaluation dimensions."
    )

    require(
        np.isin(y, [0, 1]).all(),
        "Invalid actual target."
    )

    require(
        np.isin(p, [-1, 0, 1]).all(),
        "Invalid predicted target."
    )

    wrong = y == 0
    right = y == 1
    covered = p != -1

    n_wrong = int(wrong.sum())
    n_right = int(right.sum())

    wrong_recall = (
        float(np.sum(wrong & (p == 0)) / n_wrong)
        if n_wrong else None
    )

    right_recall = (
        float(np.sum(right & (p == 1)) / n_right)
        if n_right else None
    )

    false_acceptance = (
        float(np.sum(wrong & (p == 1)) / n_wrong)
        if n_wrong else None
    )

    recalls = [
        value
        for value in [wrong_recall, right_recall]
        if value is not None
    ]

    metrics = {
        "records": len(y),
        "wrong_records": n_wrong,
        "right_records": n_right,
        "covered_records": int(covered.sum()),
        "abstained_records": int((~covered).sum()),
        "prediction_coverage": float(covered.mean()),
        "accuracy": float(np.mean(y == p)),
        "macro_f1": float(f1_score(
            y, p,
            labels=[0, 1],
            average="macro",
            zero_division=0
        )),
        "balanced_accuracy": float(np.mean(recalls)),
        "wrong_recall": wrong_recall,
        "right_recall": right_recall,
        "wrong_precision": float(precision_score(
            y, p,
            labels=[0, 1],
            average=None,
            zero_division=0
        )[0]),
        "false_acceptance_rate": false_acceptance,
        "covered_macro_f1": None,
        "covered_accuracy": None,
        "covered_balanced_accuracy": None,
        "covered_wrong_recall": None,
        "covered_wrong_precision": None,
        "covered_right_recall": None,
        "covered_false_acceptance_rate": None,
        "covered_roc_auc": None
    }

    if covered.any():

        yc = y[covered]
        pc = p[covered]

        metrics["covered_macro_f1"] = float(
            f1_score(
                yc, pc,
                labels=[0, 1],
                average="macro",
                zero_division=0
            )
        )

        metrics["covered_accuracy"] = float(
            np.mean(yc == pc)
        )

        covered_recalls = []

        for label, name in [
            (0, "wrong"),
            (1, "right")
        ]:

            mask = yc == label

            if mask.any():

                recall = float(
                    np.mean(pc[mask] == label)
                )

                metrics[
                    f"covered_{name}_recall"
                ] = recall

                covered_recalls.append(recall)

        metrics["covered_balanced_accuracy"] = float(
            np.mean(covered_recalls)
        )

        metrics["covered_wrong_precision"] = float(
            precision_score(
                yc, pc,
                labels=[0, 1],
                average=None,
                zero_division=0
            )[0]
        )

        if np.any(yc == 0):

            metrics[
                "covered_false_acceptance_rate"
            ] = float(
                np.mean(pc[yc == 0] == 1)
            )

    if right_scores is not None:

        scores = np.asarray(
            right_scores, dtype=float
        )

        require(
            scores.shape == y.shape,
            "Score dimensions differ."
        )

        valid = covered & np.isfinite(scores)

        if len(np.unique(y[valid])) == 2:

            metrics["covered_roc_auc"] = float(
                roc_auc_score(
                    y[valid],
                    scores[valid]
                )
            )

    return metrics


# ============================================================
# SYNTHETIC TESTS
# ============================================================

def run_synthetic_tests():

    encoded = encode_asanas(
        list(SUPPORTED_ASANAS)
    )

    require(
        np.array_equal(encoded, np.eye(8)),
        "Fixed encoding order failed."
    )

    X = np.zeros((8, 125))

    conditioned = append_asana_conditioning(
        X, SUPPORTED_ASANAS
    )

    require(
        conditioned.shape == (8, 133),
        "Geometry conditioning failed."
    )

    require(
        np.array_equal(conditioned[:, :125], X),
        "Original features were modified."
    )

    X = np.zeros((8, 250))

    require(
        append_asana_conditioning(
            X, SUPPORTED_ASANAS
        ).shape == (8, 258),
        "Combined conditioning failed."
    )

    X[0, 0] = np.nan

    require(
        np.isnan(
            append_asana_conditioning(
                X, SUPPORTED_ASANAS
            )[0, 0]
        ),
        "Native missing values were modified."
    )

    try:
        encode_asanas(["Sarvangasana"])
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            "Unsupported asana was accepted."
        )

    metrics = binary_metrics(
        [0, 0, 1, 1],
        [0, 1, 1, -1]
    )

    require(
        np.isclose(
            metrics["false_acceptance_rate"], 0.5
        ),
        "False acceptance calculation failed."
    )

    require(
        np.isclose(
            metrics["prediction_coverage"], 0.75
        ),
        "Abstention accounting failed."
    )

    require(
        np.isclose(
            metrics["accuracy"], 0.5
        ),
        "Full-cohort accuracy failed."
    )

    print("[PASS] Nine synthetic conditioning tests")

    return 9


# ============================================================
# CONDITIONED CV ENGINE
# ============================================================

class CorrectnessConditioningEngine:

    def __init__(
        self,
        checkpoint_dir,
        execution_fingerprint
    ):

        self.checkpoint_dir = checkpoint_dir

        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.execution_fingerprint = (
            execution_fingerprint
        )

        self.loader = ModelReadyDatasetLoader()

        self.dataset = self.loader.load(
            "supervised_correctness",
            split="train"
        )

        self.X = np.asarray(self.dataset["X"])
        self.y = np.asarray(self.dataset["y"])

        self.groups = np.asarray(
            self.dataset["groups"]
        )

        self.folds = np.asarray(
            self.dataset["folds"]
        )

        self.available = np.asarray(
            self.dataset["available_features"]
        )

        self.metadata = self.dataset[
            "metadata"
        ].reset_index(drop=True)

        self.asanas = self.metadata[
            "asana_name"
        ].to_numpy()

        require(
            self.X.shape == (4416, 250),
            "Unexpected frozen training dimensions."
        )

        require(
            np.bincount(self.y).tolist()
            == [2178, 2238],
            "Unexpected target distribution."
        )

        require(
            len(np.unique(self.groups)) == 3438,
            "Unexpected similarity group count."
        )

        require(
            set(self.folds.tolist()) == {1, 2, 3},
            "Unexpected frozen fold identifiers."
        )

        require(
            self.metadata["split"].eq("train").all(),
            "Non-training records detected."
        )

        require(
            self.metadata["sha256"].is_unique,
            "Duplicate image identifiers detected."
        )

        require(
            set(self.asanas) == set(SUPPORTED_ASANAS),
            "Unexpected supervised asana classes."
        )

        require(
            int(np.sum(self.available == 0)) == 3,
            "Unexpected zero-feature record count."
        )

        group_frame = pd.DataFrame({
            "group": self.groups,
            "fold": self.folds
        })

        require(
            group_frame.groupby("group")[
                "fold"
            ].nunique().max() == 1,
            "Frozen group leakage detected."
        )

        self.cache = {}

        self.classifier_fits = 0
        self.preprocessing_fits = 0
        self.preprocessing_cache_hits = 0
        self.checkpoints_reused = 0

    def prepare_fold(self, fold, pipeline_id):

        key = (fold, pipeline_id)

        if key in self.cache:

            self.preprocessing_cache_hits += 1

            return self.cache[key]

        with threadpool_limits(limits=N_JOBS):

            prepared = self.loader.prepare_fold(
                self.dataset,
                fold=fold,
                pipeline_id=pipeline_id,
                imbalance_strategy="none",
                random_state=RANDOM_STATE
            )

        fit_indices = np.asarray(
            prepared["original_fit_indices"],
            dtype=np.int64
        )

        prepared_indices = np.asarray(
            prepared["prepared_fit_indices"],
            dtype=np.int64
        )

        eval_indices = np.asarray(
            prepared["eval_indices"],
            dtype=np.int64
        )

        require(
            np.array_equal(
                np.sort(fit_indices),
                np.flatnonzero(self.folds != fold)
            ),
            "Frozen fitting indices changed."
        )

        require(
            np.array_equal(
                np.sort(eval_indices),
                np.flatnonzero(self.folds == fold)
            ),
            "Frozen evaluation indices changed."
        )

        require(
            len(prepared["X_fit"]) == len(fit_indices),
            "Unexpected training resampling."
        )

        # Support either global or fold-local prepared
        # indices, while requiring exact alignment.

        if np.array_equal(
            prepared_indices, fit_indices
        ):

            actual_fit_indices = prepared_indices

        elif np.array_equal(
            prepared_indices,
            np.arange(len(fit_indices))
        ):

            actual_fit_indices = fit_indices

        else:

            raise RuntimeError(
                "Unexpected prepared training index mapping."
            )

        require(
            np.array_equal(
                prepared["y_fit"],
                self.y[actual_fit_indices]
            ),
            "Training target alignment failed."
        )

        require(
            np.array_equal(
                prepared["y_eval"],
                self.y[eval_indices]
            ),
            "Evaluation target alignment failed."
        )

        require(
            not (
                set(self.groups[actual_fit_indices])
                & set(self.groups[eval_indices])
            ),
            "Fit/evaluation group leakage."
        )

        result = {
            "X_fit": append_asana_conditioning(
                prepared["X_fit"],
                self.asanas[actual_fit_indices]
            ),
            "X_eval": append_asana_conditioning(
                prepared["X_eval"],
                self.asanas[eval_indices]
            ),
            "y_fit": np.asarray(
                prepared["y_fit"]
            ),
            "eval_indices": eval_indices,
            "feature_names": (
                list(prepared["feature_names"])
                + CONDITIONING_FEATURE_NAMES
            )
        }

        self.cache[key] = result

        self.preprocessing_fits += 1

        return result

    def checkpoint_path(self, experiment_id, fold):

        return self.checkpoint_dir / (
            f"{experiment_id}_fold_{fold}.npz"
        )

    def run_fold(self, specification, fold):

        experiment_id = specification[
            "experiment_id"
        ]

        path = self.checkpoint_path(
            experiment_id, fold
        )

        signature = fingerprint({
            "execution": self.execution_fingerprint,
            "specification": specification,
            "fold": fold
        })

        expected_indices = np.flatnonzero(
            self.folds == fold
        )

        if path.exists():

            with np.load(
                path, allow_pickle=False
            ) as checkpoint:

                require(
                    str(checkpoint["signature"].item())
                    == signature,
                    f"Incompatible checkpoint: {path}"
                )

                result = {
                    key: checkpoint[key].copy()
                    for key in checkpoint.files
                }

            self.checkpoints_reused += 1

            print(
                f"[RESUMED] {experiment_id} fold {fold}"
            )

        else:

            prepared = self.prepare_fold(
                fold,
                specification["pipeline_id"]
            )

            indices = prepared["eval_indices"]

            available = self.available[indices]

            eligible = available >= 1

            predictions = np.full(
                len(indices), -1, dtype=np.int64
            )

            scores = np.full(
                len(indices), np.nan
            )

            classifier = build_classifier(
                specification
            )

            with threadpool_limits(limits=N_JOBS):

                start = time.perf_counter()

                classifier.fit(
                    prepared["X_fit"],
                    prepared["y_fit"]
                )

                fit_seconds = (
                    time.perf_counter() - start
                )

                self.classifier_fits += 1

                require(
                    np.array_equal(
                        classifier.classes_,
                        [0, 1]
                    ),
                    "Unexpected fitted classifier classes."
                )

                start = time.perf_counter()

                if eligible.any():

                    X_eval = prepared[
                        "X_eval"
                    ][eligible]

                    predictions[eligible] = (
                        classifier.predict(X_eval)
                    )

                    if hasattr(
                        classifier, "predict_proba"
                    ):

                        scores[eligible] = (
                            classifier.predict_proba(
                                X_eval
                            )[:, 1]
                        )

                prediction_seconds = (
                    time.perf_counter() - start
                )

            result = {
                "signature": np.array(signature),
                "indices": indices,
                "predictions": predictions,
                "scores": scores,
                "fit_seconds": np.array(fit_seconds),
                "prediction_seconds": np.array(
                    prediction_seconds
                ),
                "predictor_count": np.array(
                    prepared["X_fit"].shape[1]
                )
            }

            temporary = path.with_suffix(
                ".tmp.npz"
            )

            np.savez_compressed(
                temporary, **result
            )

            temporary.replace(path)

            print(
                f"[TRAINED] {experiment_id} "
                f"fold {fold}: {fit_seconds:.3f}s"
            )

        indices = result["indices"]

        require(
            np.array_equal(
                np.sort(indices),
                expected_indices
            ),
            "Checkpoint fold indices are invalid."
        )

        require(
            len(result["predictions"]) == len(indices)
            and len(result["scores"]) == len(indices),
            "Checkpoint prediction dimensions differ."
        )

        require(
            np.isin(
                result["predictions"], [-1, 0, 1]
            ).all(),
            "Invalid checkpoint predictions."
        )

        require(
            np.array_equal(
                result["predictions"] == -1,
                self.available[indices] == 0
            ),
            "Zero-feature abstention policy violated."
        )

        return result

    def run_experiment(self, specification):

        experiment_id = specification[
            "experiment_id"
        ]

        predictions = np.full(
            len(self.y), -2, dtype=np.int64
        )

        scores = np.full(
            len(self.y), np.nan
        )

        assignments = np.zeros(
            len(self.y), dtype=np.int64
        )

        fold_rows = []

        feature_widths = set()

        for fold in [1, 2, 3]:

            result = self.run_fold(
                specification, fold
            )

            indices = result["indices"]

            require(
                not assignments[indices].any(),
                "Repeated OOF assignment."
            )

            predictions[indices] = result[
                "predictions"
            ]

            scores[indices] = result["scores"]

            assignments[indices] += 1

            feature_widths.add(
                int(result["predictor_count"])
            )

            metrics = binary_metrics(
                self.y[indices],
                predictions[indices],
                scores[indices]
            )

            fold_rows.append({
                "experiment_id": experiment_id,
                "parent_experiment_id":
                    specification["parent_experiment_id"],
                "fold": fold,
                "fit_time_seconds":
                    float(result["fit_seconds"]),
                "prediction_time_seconds":
                    float(result["prediction_seconds"]),
                **{
                    f"full_{key}": value
                    for key, value in metrics.items()
                }
            })

        require(
            np.all(assignments == 1),
            "Incomplete OOF assignments."
        )

        require(
            len(feature_widths) == 1,
            "Inconsistent conditioned feature widths."
        )

        require(
            np.array_equal(
                predictions == -1,
                self.available == 0
            ),
            "Final OOF gating failed."
        )

        pooled = binary_metrics(
            self.y,
            predictions,
            scores
        )

        fold_frame = pd.DataFrame(fold_rows)

        comparison = {
            "experiment_id": experiment_id,
            "parent_experiment_id":
                specification["parent_experiment_id"],
            "classifier_family":
                specification["classifier_family"],
            "classifier_name":
                specification["classifier_name"],
            "pipeline_id":
                specification["pipeline_id"],
            "imbalance_strategy": "none",
            "conditioning_mode": "one_hot_asana",
            "conditioning_source": "ground_truth",
            "conditioning_features": 8,
            "predictor_count": feature_widths.pop(),
            "eligible_for_selection": True,
            "cv_macro_f1_mean": float(
                fold_frame["full_macro_f1"].mean()
            ),
            "cv_macro_f1_std": float(
                fold_frame["full_macro_f1"].std(ddof=1)
            ),
            "cv_balanced_accuracy_mean": float(
                fold_frame[
                    "full_balanced_accuracy"
                ].mean()
            ),
            "total_fit_time_seconds": float(
                fold_frame["fit_time_seconds"].sum()
            ),
            **{
                f"oof_{key}": value
                for key, value in pooled.items()
            }
        }

        oof = pd.DataFrame({
            "experiment_id": experiment_id,
            "parent_experiment_id":
                specification["parent_experiment_id"],
            "row_index": np.arange(len(self.y)),
            "sha256": self.metadata["sha256"],
            "similarity_group_id": self.groups,
            "asana_name": self.asanas,
            "fold": self.folds,
            "actual_id": self.y,
            "predicted_id": predictions,
            "actual_correctness": np.where(
                self.y == 1, "Right", "Wrong"
            ),
            "predicted_correctness": np.select(
                [predictions == 0, predictions == 1],
                ["Wrong", "Right"],
                default="Abstained"
            ),
            "right_score": scores,
            "available_features": self.available,
            "abstained": predictions == -1,
            "correct": predictions == self.y,
            "assignment_count": assignments
        })

        per_asana = []

        for asana in SUPPORTED_ASANAS:

            mask = self.asanas == asana

            metrics = binary_metrics(
                self.y[mask],
                predictions[mask],
                scores[mask]
            )

            per_asana.append({
                "experiment_id": experiment_id,
                "asana_name": asana,
                **{
                    f"full_{key}": value
                    for key, value in metrics.items()
                }
            })

        return {
            "comparison": comparison,
            "fold_metrics": fold_frame,
            "oof_predictions": oof,
            "per_asana": pd.DataFrame(per_asana)
        }

    def computational_summary(self):

        return {
            "classifier_fits_this_run":
                self.classifier_fits,
            "preprocessing_fits_this_run":
                self.preprocessing_fits,
            "preprocessing_cache_hits":
                self.preprocessing_cache_hits,
            "checkpoints_reused":
                self.checkpoints_reused,
            "maximum_parallel_workers": N_JOBS
        }

    def clear_cache(self):

        self.cache.clear()
