
"""
Phase 11.3: Reusable correctness cross-validation engine.

Features:
- Frozen group-aware cross-validation
- Fold-specific preprocessing
- Shared preprocessing cache
- Atomic fold checkpoints
- Binary correctness evaluation
- OOF prediction reconstruction
- Computational accounting
"""

import json
import hashlib
import time

from pathlib import Path

import numpy as np
import pandas as pd

from threadpoolctl import threadpool_limits

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

from model_ready_dataset import ModelReadyDatasetLoader

from correctness_evaluation_engine import (
    CorrectnessEvaluationEngine,
    CorrectnessOOFCollector
)


RANDOM_STATE = 42
N_JOBS = 2
N_FOLDS = 3

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def relative_path(path):
    return Path(path).resolve().relative_to(
        PROJECT_ROOT
    ).as_posix()


def json_safe(value):

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, float):
        return value if np.isfinite(value) else None

    if isinstance(value, Path):
        return value.as_posix()

    return value


def write_json(path, payload):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            json_safe(payload),
            file,
            indent=4,
            allow_nan=False
        )

    temporary.replace(path)


def read_json(path):

    with Path(path).open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


def save_csv(path, frame):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(
        temporary,
        index=False
    )

    temporary.replace(path)


def verify_hash_registry(registry):

    for filename, expected in registry.items():

        path = PROJECT_ROOT / filename

        require(
            path.is_file(),
            f"Protected artifact missing: {filename}"
        )

        require(
            sha256_file(path) == expected,
            f"Protected artifact changed: {filename}"
        )

    return len(registry)


def merge_registry(destination, source):

    for filename, digest in source.items():

        filename = filename.replace("\\", "/")

        if filename in destination:

            require(
                destination[filename] == digest,
                f"Conflicting artifact hash: {filename}"
            )

        destination[filename] = digest


def configuration_digest(configuration):

    serialized = json.dumps(
        json_safe(configuration),
        sort_keys=True,
        separators=(",", ":")
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


# ============================================================
# CLASSIFIER FACTORY
# ============================================================

def build_baseline_classifier(specification):

    family = specification["classifier_family"]

    parameters = dict(
        specification["parameters"]
    )

    if family == "DUMMY":

        return DummyClassifier(
            **parameters
        )

    if family == "LR":

        return LogisticRegression(
            **parameters
        )

    raise ValueError(
        f"Unsupported baseline family: {family}"
    )


# ============================================================
# CROSS-VALIDATION ENGINE
# ============================================================

class CorrectnessCVEngine:

    def __init__(
        self,
        checkpoint_dir,
        protected_registry,
        classifier_factory=build_baseline_classifier
    ):

        self.checkpoint_dir = Path(
            checkpoint_dir
        )

        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.protected_registry = dict(
            protected_registry
        )

        self.classifier_factory = classifier_factory

        self.loader = ModelReadyDatasetLoader(
            verify_integrity=True,
            require_registry=True
        )

        self.evaluator = (
            CorrectnessEvaluationEngine()
        )

        self.preprocessing_cache = {}

        self.classifier_fits_this_run = 0

        self.preprocessing_fits_this_run = 0

        self.checkpoints_reused = 0

        self.preprocessing_cache_hits = 0

        self.preprocessing_seconds_this_run = 0.0

        self.dataset = self.loader.load(
            task="supervised_correctness",
            split="train"
        )

        self.validate_dataset()

        self.dataset_fingerprint = (
            self.calculate_dataset_fingerprint()
        )

        self.protected_fingerprint = (
            configuration_digest(
                self.protected_registry
            )
        )

    # ========================================================
    # DATASET VALIDATION
    # ========================================================

    def validate_dataset(self):

        dataset = self.dataset

        X = np.asarray(dataset["X"])

        y = np.asarray(dataset["y"])

        groups = np.asarray(
            dataset["groups"]
        ).reshape(-1)

        folds = np.asarray(
            dataset["folds"]
        ).reshape(-1)

        available = np.asarray(
            dataset["available_features"]
        ).reshape(-1)

        metadata = dataset["metadata"]

        require(
            X.shape == (4416, 250),
            f"Unexpected training shape: {X.shape}"
        )

        require(
            len(y) == 4416,
            "Unexpected target length."
        )

        require(
            np.isin(y, [0, 1]).all(),
            "Invalid correctness target encoding."
        )

        require(
            int(np.sum(y == 0)) == 2178,
            "Unexpected Wrong record count."
        )

        require(
            int(np.sum(y == 1)) == 2238,
            "Unexpected Right record count."
        )

        require(
            len(groups) == len(y),
            "Group length mismatch."
        )

        require(
            len(np.unique(groups)) == 3438,
            "Unexpected similarity group count."
        )

        require(
            len(folds) == len(y),
            "Frozen fold length mismatch."
        )

        require(
            set(np.unique(folds)) == {1, 2, 3},
            "Expected three frozen folds."
        )

        require(
            len(metadata) == len(y),
            "Metadata length mismatch."
        )

        require(
            metadata["split"].eq("train").all(),
            "Non-training records detected."
        )

        require(
            metadata["sha256"].is_unique,
            "Duplicate image hashes detected."
        )

        require(
            len(available) == len(y),
            "Availability length mismatch."
        )

        self.evaluator.validate_available_features(
            available,
            len(y)
        )

        require(
            int(np.sum(available == 0)) == 3,
            "Unexpected zero-feature record count."
        )

        require(
            np.array_equal(
                available,
                X[:, 125:].sum(axis=1)
            ),
            "Feature availability differs from masks."
        )

        require(
            set(metadata["asana_name"])
            == set(self.evaluator.supported_asanas),
            "Unexpected supervised asana classes."
        )

        fold_frame = pd.DataFrame({
            "group": groups,
            "fold": folds
        })

        require(
            fold_frame.groupby("group")[
                "fold"
            ].nunique().max() == 1,
            "Similarity group leakage across folds."
        )

        for fold in [1, 2, 3]:

            fit = folds != fold

            heldout = folds == fold

            require(
                fit.any() and heldout.any(),
                f"Empty fold: {fold}"
            )

            require(
                set(y[fit]) == {0, 1},
                f"Missing training class: fold {fold}"
            )

            require(
                set(y[heldout]) == {0, 1},
                f"Missing held-out class: fold {fold}"
            )

            require(
                not (
                    set(groups[fit])
                    & set(groups[heldout])
                ),
                f"Group leakage: fold {fold}"
            )

        self.X = X

        self.y = y.astype(np.int64)

        self.groups = groups

        self.folds = folds.astype(np.int64)

        self.available = available.astype(
            np.int64
        )

        self.metadata = metadata.reset_index(
            drop=True
        )

        self.asana_names = self.metadata[
            "asana_name"
        ].to_numpy()

        print(
            "[PASS] Frozen correctness training "
            "dataset verified."
        )

    def calculate_dataset_fingerprint(self):

        digest = hashlib.sha256()

        digest.update(
            np.ascontiguousarray(
                self.X
            ).tobytes()
        )

        digest.update(
            self.y.tobytes()
        )

        digest.update(
            self.folds.tobytes()
        )

        for column in [
            "sha256",
            "similarity_group_id",
            "asana_name"
        ]:

            values = self.metadata[
                column
            ].astype(str).tolist()

            digest.update(
                json.dumps(values).encode("utf-8")
            )

        return digest.hexdigest()

    # ========================================================
    # PREPROCESSING CACHE
    # ========================================================

    def prepare_fold(self, fold, pipeline_id):

        key = (int(fold), pipeline_id)

        if key in self.preprocessing_cache:

            self.preprocessing_cache_hits += 1

            return (
                self.preprocessing_cache[key],
                True,
                0.0
            )

        start = time.perf_counter()

        with threadpool_limits(limits=N_JOBS):

            prepared = self.loader.prepare_fold(

                self.dataset,

                fold=int(fold),

                pipeline_id=pipeline_id,

                imbalance_strategy="none",

                random_state=RANDOM_STATE

            )

        elapsed = time.perf_counter() - start

        expected_indices = np.flatnonzero(
            self.folds == fold
        )

        eval_indices = np.asarray(
            prepared["eval_indices"],
            dtype=int
        )

        require(
            np.array_equal(
                np.sort(eval_indices),
                expected_indices
            ),
            "Prepared fold differs from frozen fold."
        )

        require(
            np.array_equal(
                prepared["y_eval"],
                self.y[eval_indices]
            ),
            "Prepared evaluation targets differ."
        )

        require(
            len(prepared["X_fit"])
            == int(np.sum(self.folds != fold)),
            "Unexpected preprocessing resampling."
        )

        require(
            not (
                set(prepared["fit_groups"])
                & set(prepared["eval_groups"])
            ),
            "Prepared fold contains group leakage."
        )

        require(
            prepared["X_fit"].shape[1]
            == prepared["X_eval"].shape[1],
            "Transformed feature width mismatch."
        )

        self.preprocessing_cache[key] = prepared

        self.preprocessing_fits_this_run += 1

        self.preprocessing_seconds_this_run += (
            elapsed
        )

        return prepared, False, elapsed

    # ========================================================
    # CHECKPOINT MANAGEMENT
    # ========================================================

    def checkpoint_path(
        self,
        experiment_id,
        fold
    ):

        return self.checkpoint_dir / (
            f"{experiment_id}_fold_{fold}.json"
        )

    def checkpoint_signature(
        self,
        specification,
        fold
    ):

        return configuration_digest({

            "specification": specification,

            "fold": int(fold),

            "dataset_fingerprint":
                self.dataset_fingerprint,

            "protected_fingerprint":
                self.protected_fingerprint,

            "engine_sha256":
                sha256_file(__file__)

        })

    def load_checkpoint(
        self,
        specification,
        fold
    ):

        path = self.checkpoint_path(
            specification["experiment_id"],
            fold
        )

        if not path.exists():
            return None

        payload = read_json(path)

        expected_signature = (
            self.checkpoint_signature(
                specification,
                fold
            )
        )

        require(
            payload["signature"]
            == expected_signature,
            f"Incompatible checkpoint: {path}"
        )

        require(
            payload["completed"] is True,
            f"Incomplete checkpoint: {path}"
        )

        stored_digest = payload["payload_sha256"]

        content = {
            k: v
            for k, v in payload.items()
            if k != "payload_sha256"
        }

        require(
            configuration_digest(content)
            == stored_digest,
            f"Checkpoint checksum failure: {path}"
        )

        indices = np.asarray(
            payload["eval_indices"],
            dtype=int
        )

        require(
            np.array_equal(
                np.sort(indices),
                np.flatnonzero(self.folds == fold)
            ),
            "Checkpoint fold assignment mismatch."
        )

        self.checkpoints_reused += 1

        print(
            f"[RESUME] "
            f"{specification['experiment_id']} "
            f"fold {fold}",
            flush=True
        )

        return payload

    # ========================================================
    # TRAIN SINGLE FOLD
    # ========================================================

    def run_fold(self, specification, fold):

        checkpoint = self.load_checkpoint(
            specification,
            fold
        )

        if checkpoint is not None:
            return checkpoint

        pipeline_id = specification[
            "pipeline_id"
        ]

        prepared, cache_hit, prep_seconds = (
            self.prepare_fold(
                fold,
                pipeline_id
            )
        )

        X_fit = prepared["X_fit"]

        y_fit = np.asarray(
            prepared["y_fit"]
        )

        X_eval = prepared["X_eval"]

        eval_indices = np.asarray(
            prepared["eval_indices"],
            dtype=int
        )

        available = self.available[
            eval_indices
        ]

        strategy = specification.get(
            "imbalance_strategy",
            "none"
        )

        fit_kwargs = {}

        if strategy == "balanced_weights":

            fit_kwargs["sample_weight"] = (
                compute_sample_weight(
                    class_weight="balanced",
                    y=y_fit
                )
            )

        elif strategy != "none":

            raise ValueError(
                f"Unsupported strategy: {strategy}"
            )

        classifier = self.classifier_factory(
            specification
        )

        start = time.perf_counter()

        with threadpool_limits(limits=N_JOBS):

            classifier.fit(
                X_fit,
                y_fit,
                **fit_kwargs
            )

        fit_seconds = (
            time.perf_counter() - start
        )

        self.classifier_fits_this_run += 1

        inference = (
            self.evaluator.predict_with_abstention(

                classifier,

                X_eval,

                available_features=available,

                include_scores=False

            )
        )

        predictions = inference[
            "predictions"
        ]

        result = self.evaluator.evaluate(

            y_true=self.y[eval_indices],

            y_pred=predictions,

            available_features=available,

            asana_names=self.asana_names[
                eval_indices
            ],

            fit_time_seconds=fit_seconds,

            prediction_time_seconds=inference[
                "prediction_time_seconds"
            ]

        )

        payload = {

            "signature":
                self.checkpoint_signature(
                    specification,
                    fold
                ),

            "experiment_id":
                specification["experiment_id"],

            "fold": int(fold),

            "pipeline_id": pipeline_id,

            "eval_indices": eval_indices.tolist(),

            "predictions":
                result["gated_predictions"].tolist(),

            "fit_records": len(X_fit),

            "evaluation_records": len(X_eval),

            "predictor_count": X_fit.shape[1],

            "feature_names": list(
                prepared["feature_names"]
            ),

            "preprocessing_cache_hit": cache_hit,

            "preprocessing_time_seconds":
                prep_seconds,

            "fit_time_seconds": fit_seconds,

            "prediction_time_seconds":
                inference["prediction_time_seconds"],

            "classifier_prediction_calls":
                inference["classifier_prediction_calls"],

            "metrics":
                self.evaluator.flatten_result(
                    result
                ),

            "completed": True

        }

        payload["payload_sha256"] = (
            configuration_digest(payload)
        )

        write_json(

            self.checkpoint_path(
                specification["experiment_id"],
                fold
            ),

            payload

        )

        print(

            f"[COMPLETED] "
            f"{specification['experiment_id']} "
            f"fold {fold} | "
            f"Macro F1="
            f"{result['full_cohort_metrics']['macro_f1']:.4f} "
            f"| Fit={fit_seconds:.3f}s",

            flush=True

        )

        return payload

    # ========================================================
    # COMPLETE EXPERIMENT
    # ========================================================

    def run_experiment(self, specification):

        experiment_id = specification[
            "experiment_id"
        ]

        collector = CorrectnessOOFCollector(

            n_records=len(self.y),

            expected_folds=self.folds

        )

        fold_rows = []

        fold_per_asana = []

        fold_per_class = []

        fold_payloads = []

        for fold in [1, 2, 3]:

            payload = self.run_fold(
                specification,
                fold
            )

            fold_payloads.append(payload)

            indices = np.asarray(
                payload["eval_indices"],
                dtype=int
            )

            predictions = np.asarray(
                payload["predictions"],
                dtype=int
            )

            collector.add_fold(

                fold,

                indices,

                predictions

            )

            result = self.evaluator.evaluate(

                self.y[indices],

                predictions,

                self.available[indices],

                asana_names=self.asana_names[
                    indices
                ],

                fit_time_seconds=payload[
                    "fit_time_seconds"
                ],

                prediction_time_seconds=payload[
                    "prediction_time_seconds"
                ]

            )

            fold_rows.append({

                "experiment_id": experiment_id,

                "fold": fold,

                "pipeline_id":
                    specification["pipeline_id"],

                "predictor_count":
                    payload["predictor_count"],

                "fit_records":
                    payload["fit_records"],

                "preprocessing_time_seconds":
                    payload[
                        "preprocessing_time_seconds"
                    ],

                "preprocessing_cache_hit":
                    payload["preprocessing_cache_hit"],

                **self.evaluator.flatten_result(
                    result
                )

            })

            local = result[
                "per_asana_metrics"
            ].copy()

            local.insert(
                0, "fold", fold
            )

            local.insert(
                0, "experiment_id", experiment_id
            )

            fold_per_asana.append(local)

            classes = result[
                "per_class_metrics"
            ].copy()

            classes.insert(
                0, "fold", fold
            )

            classes.insert(
                0, "experiment_id", experiment_id
            )

            fold_per_class.append(classes)

        oof = collector.finalize()

        predictions = oof["predictions"]

        pooled = self.evaluator.evaluate(

            self.y,

            predictions,

            self.available,

            asana_names=self.asana_names

        )

        aggregate = (
            self.evaluator.aggregate_cv_results(
                fold_rows
            )
        )

        aggregate.insert(
            0, "experiment_id", experiment_id
        )

        comparison = {

            "experiment_id": experiment_id,

            "classifier_family":
                specification["classifier_family"],

            "classifier_name":
                specification["classifier_name"],

            "pipeline_id":
                specification["pipeline_id"],

            "imbalance_strategy":
                specification["imbalance_strategy"],

            "diagnostic_only":
                specification["diagnostic_only"],

            "eligible_for_selection":
                not specification["diagnostic_only"],

            "predictor_count":
                fold_payloads[0]["predictor_count"],

            "cv_folds": 3,

            "classifier_fits": 3,

            "training_records": len(self.y),

            "total_fit_time_seconds":
                sum(
                    p["fit_time_seconds"]
                    for p in fold_payloads
                ),

            "total_prediction_time_seconds":
                sum(
                    p["prediction_time_seconds"]
                    for p in fold_payloads
                ),

            "attributed_preprocessing_seconds":
                sum(
                    p["preprocessing_time_seconds"]
                    for p in fold_payloads
                )

        }

        for row in aggregate.to_dict("records"):

            metric = row["metric"]

            if metric.startswith("full_"):

                metric = metric.removeprefix(
                    "full_"
                )

            comparison[
                f"cv_{metric}_mean"
            ] = row["mean"]

            comparison[
                f"cv_{metric}_std"
            ] = row["std"]

        for key, value in pooled[
            "full_cohort_metrics"
        ].items():

            comparison[
                f"oof_{key}"
            ] = value

        prediction_frame = pd.DataFrame({

            "experiment_id": experiment_id,

            "row_index":
                self.metadata["row_index"],

            "sha256":
                self.metadata["sha256"],

            "similarity_group_id":
                self.groups,

            "asana_name":
                self.asana_names,

            "fold":
                oof["fold_ids"],

            "actual_id":
                self.y,

            "actual_correctness":
                np.where(
                    self.y == 1,
                    "Right",
                    "Wrong"
                ),

            "predicted_id":
                predictions,

            "predicted_correctness":
                np.select(

                    [
                        predictions == 0,
                        predictions == 1
                    ],

                    ["Wrong", "Right"],

                    default="Abstained"

                ),

            "available_features":
                self.available,

            "abstained":
                predictions == -1,

            "correct":
                predictions == self.y,

            "assignment_count":
                oof["assignment_counts"]

        })

        pooled_per_asana = pooled[
            "per_asana_metrics"
        ].copy()

        pooled_per_asana.insert(
            0,
            "experiment_id",
            experiment_id
        )

        pooled_per_class = pooled[
            "per_class_metrics"
        ].copy()

        pooled_per_class.insert(
            0,
            "experiment_id",
            experiment_id
        )

        matrix_rows = []

        for actual in range(2):

            for column in range(3):

                matrix_rows.append({

                    "experiment_id":
                        experiment_id,

                    "actual":
                        ["Wrong", "Right"][actual],

                    "predicted":
                        [
                            "Wrong",
                            "Right",
                            "Abstained"
                        ][column],

                    "count":
                        int(
                            pooled[
                                "confusion_matrix"
                            ][actual, column]
                        ),

                    "normalized_count":
                        float(
                            pooled[
                                "normalized_confusion_matrix"
                            ][actual, column]
                        )

                })

        return {

            "comparison": comparison,

            "fold_metrics":
                pd.DataFrame(fold_rows),

            "cv_aggregation": aggregate,

            "oof_predictions": prediction_frame,

            "fold_per_asana":
                pd.concat(
                    fold_per_asana,
                    ignore_index=True
                ),

            "fold_per_class":
                pd.concat(
                    fold_per_class,
                    ignore_index=True
                ),

            "pooled_per_asana":
                pooled_per_asana,

            "pooled_per_class":
                pooled_per_class,

            "confusion_matrices":
                pd.DataFrame(matrix_rows)

        }

    def clear_preprocessing_cache(self):

        self.preprocessing_cache.clear()

    def computational_summary(self):

        return {

            "classifier_fits_this_run":
                self.classifier_fits_this_run,

            "preprocessing_fits_this_run":
                self.preprocessing_fits_this_run,

            "checkpoints_reused":
                self.checkpoints_reused,

            "preprocessing_cache_hits":
                self.preprocessing_cache_hits,

            "preprocessing_seconds_this_run":
                self.preprocessing_seconds_this_run,

            "maximum_threads": N_JOBS

        }
