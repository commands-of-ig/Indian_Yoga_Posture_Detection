"""
Phase 10.5: Computationally optimized Random Forest engine.

Training-only group-aware cross-validation.
Fold-level checkpointing.
Maximum two CPU workers.
"""

import os
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

from classification_evaluation_engine import (
    ClassificationEvaluationEngine,
    OutOfFoldPredictionCollector
)

RANDOM_STATE = 42
N_JOBS = 2

# ============================================================
# 1. OPTIMIZED EXPERIMENT REGISTRY
# ============================================================

def experiment(
    experiment_id,
    n_estimators=100,
    max_depth=None,
    min_samples_leaf=1,
    imbalance_strategy="none"
):
    return {
        "experiment_id": experiment_id,
        "model_name": "Random Forest",
        "pipeline_id": "P04",
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "imbalance_strategy": imbalance_strategy,
        "max_features": "sqrt",
        "criterion": "gini",
        "bootstrap": True
    }

RANDOM_FOREST_EXPERIMENTS = {

    "RF001": experiment("RF001"),

    "RF002": experiment(
        "RF002",
        n_estimators=200
    ),

    "RF003": experiment(
        "RF003",
        max_depth=15
    ),

    "RF004": experiment(
        "RF004",
        min_samples_leaf=3
    ),

    "RF005": experiment(
        "RF005",
        imbalance_strategy="balanced_weights"
    ),

    "RF006": experiment(
        "RF006",
        max_depth=15,
        imbalance_strategy="balanced_weights"
    )
}

def require(condition, message):

    if not condition:
        raise RuntimeError(message)

# ============================================================
# 2. BUILD CLASSIFIER
# ============================================================

def build_random_forest(specification):

    return RandomForestClassifier(

        n_estimators=specification["n_estimators"],

        max_depth=specification["max_depth"],

        min_samples_leaf=specification[
            "min_samples_leaf"
        ],

        min_samples_split=2,

        max_features="sqrt",

        criterion="gini",

        bootstrap=True,

        oob_score=False,

        class_weight=None,

        random_state=RANDOM_STATE,

        n_jobs=N_JOBS
    )

# ============================================================
# 3. ATOMIC CHECKPOINT WRITING
# ============================================================

def save_checkpoint(path, payload):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open("wb") as file:

        pickle.dump(
            payload,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

        file.flush()

        os.fsync(file.fileno())

    os.replace(
        temporary_path,
        path
    )

# ============================================================
# 4. RANDOM FOREST TRAINING ENGINE
# ============================================================

class AsanaRandomForestEngine:

    def __init__(
        self,
        loader,
        class_names,
        checkpoint_dir,
        checkpoint_signature
    ):

        self.loader = loader

        self.class_names = list(class_names)

        self.checkpoint_dir = Path(
            checkpoint_dir
        )

        self.checkpoint_signature = (
            checkpoint_signature
        )

        self.evaluator = (
            ClassificationEvaluationEngine(
                class_names=self.class_names,
                minimum_available_features=1,
                maximum_available_features=125
            )
        )

    # --------------------------------------------------------
    # Dataset validation
    # --------------------------------------------------------

    def validate_dataset(self, dataset):

        require(
            dataset["task"] == "asana",
            "Incorrect task."
        )

        require(
            dataset["split"] == "train",
            "Only training data is permitted."
        )

        require(
            dataset["X"].shape == (4515, 250),
            "Unexpected predictor matrix."
        )

        require(
            len(dataset["y"]) == 4515,
            "Unexpected target count."
        )

        require(
            len(np.unique(dataset["y"])) == 10,
            "Unexpected class count."
        )

        require(
            len(np.unique(dataset["folds"])) == 5,
            "Frozen CV fold count changed."
        )

        require(
            int(
                np.sum(
                    dataset["available_features"] == 0
                )
            ) == 3,
            "Zero-feature record count changed."
        )

    # --------------------------------------------------------
    # Train a single fold
    # --------------------------------------------------------

    def train_fold(
        self,
        dataset,
        specification,
        fold_info
    ):

        fold = int(fold_info["fold"])

        start = time.perf_counter()

        prepared = self.loader.prepare_fold(

            dataset=dataset,

            fold=fold,

            pipeline_id=specification[
                "pipeline_id"
            ],

            imbalance_strategy=specification[
                "imbalance_strategy"
            ],

            random_state=RANDOM_STATE
        )

        preprocessing_time = (
            time.perf_counter() - start
        )

        X_fit = prepared["X_fit"]
        y_fit = prepared["y_fit"]

        X_eval = prepared["X_eval"]
        y_eval = prepared["y_eval"]

        eval_indices = np.asarray(
            prepared["eval_indices"],
            dtype=int
        )

        available_features = np.asarray(
            prepared["evaluation_available_features"]
        )

        require(
            np.array_equal(
                np.sort(eval_indices),
                np.sort(fold_info["eval_indices"])
            ),
            "Evaluation fold changed."
        )

        require(
            np.array_equal(
                y_eval,
                dataset["y"][eval_indices]
            ),
            "Evaluation targets changed."
        )

        require(
            np.array_equal(
                available_features,
                dataset["available_features"][
                    eval_indices
                ]
            ),
            "Availability counts changed."
        )

        require(
            not np.intersect1d(
                prepared["fit_groups"],
                prepared["eval_groups"]
            ).size,
            "Group leakage detected."
        )

        require(
            np.isfinite(X_fit).all(),
            "Nonfinite fitting predictors."
        )

        require(
            np.isfinite(X_eval).all(),
            "Nonfinite evaluation predictors."
        )

        require(
            X_fit.shape[1] == 250,
            "Unexpected predictor count."
        )

        require(
            len(y_fit) == len(
                fold_info["fit_indices"]
            ),
            "Unexpected fitting record count."
        )

        require(
            len(np.unique(y_fit)) == 10,
            "Fitting fold lost a class."
        )

        sample_weight = prepared["sample_weight"]

        if specification["imbalance_strategy"] == (
            "balanced_weights"
        ):

            require(
                sample_weight is not None,
                "Missing balanced sample weights."
            )

            require(
                np.isfinite(sample_weight).all()
                and np.all(sample_weight > 0),
                "Invalid sample weights."
            )

            class_weight_totals = np.bincount(
                y_fit,
                weights=sample_weight,
                minlength=10
            )

            require(
                np.allclose(
                    class_weight_totals,
                    class_weight_totals[0]
                ),
                "Class weights are not balanced."
            )

        else:

            require(
                sample_weight is None,
                "Unexpected sample weights."
            )

        estimator = build_random_forest(
            specification
        )

        start = time.perf_counter()

        with threadpool_limits(limits=2):

            estimator.fit(
                X_fit,
                y_fit,
                sample_weight=sample_weight
            )

        fit_time = time.perf_counter() - start

        prediction_result = (
            self.evaluator.predict_with_abstention(
                estimator,
                X_eval,
                available_features
            )
        )

        predictions = prediction_result[
            "predictions"
        ]

        evaluation = self.evaluator.evaluate(

            y_eval,

            predictions,

            available_features,

            fit_time_seconds=fit_time,

            prediction_time_seconds=(
                prediction_result[
                    "prediction_time_seconds"
                ]
            )
        )

        metadata = {

            "experiment_id":
                specification["experiment_id"],

            "fold":
                fold,

            "pipeline_id":
                specification["pipeline_id"],

            "fit_records":
                len(y_fit),

            "predictor_count":
                X_fit.shape[1],

            "preprocessing_time_seconds":
                preprocessing_time
        }

        fold_metrics = (
            self.evaluator.flatten_result(
                evaluation,
                metadata=metadata
            )
        )

        per_class = evaluation[
            "per_class_metrics"
        ].copy()

        per_class.insert(0, "fold", fold)

        per_class.insert(
            0,
            "experiment_id",
            specification["experiment_id"]
        )

        # Feature importance

        importance = estimator.feature_importances_

        require(
            np.isfinite(importance).all(),
            "Invalid feature importance."
        )

        require(
            len(importance) == 250,
            "Incomplete feature importance."
        )

        importance_frame = pd.DataFrame({

            "experiment_id":
                specification["experiment_id"],

            "fold":
                fold,

            "feature_name":
                prepared["feature_names"],

            "importance":
                importance
        })

        # Tree complexity statistics

        tree_statistics = pd.DataFrame([

            {
                "experiment_id":
                    specification["experiment_id"],

                "fold":
                    fold,

                "tree_id":
                    index + 1,

                "actual_depth":
                    tree.tree_.max_depth,

                "node_count":
                    tree.tree_.node_count,

                "leaf_count":
                    tree.tree_.n_leaves
            }

            for index, tree in enumerate(
                estimator.estimators_
            )
        ])

        require(
            len(tree_statistics)
            == specification["n_estimators"],
            "Tree count mismatch."
        )

        print(

            f"Fold {fold} | "
            f"Fit: {len(y_fit)} | "
            f"Macro F1: "
            f"{fold_metrics['full_macro_f1']:.4f} | "
            f"Balanced accuracy: "
            f"{fold_metrics['full_balanced_accuracy']:.4f} | "
            f"Fit time: {fit_time:.2f}s",

            flush=True
        )

        # The fitted classifier is not checkpointed.
        # Only evaluation results are retained.

        return {

            "fold":
                fold,

            "eval_indices":
                eval_indices,

            "predictions":
                evaluation["gated_predictions"],

            "fold_metrics":
                fold_metrics,

            "fold_per_class":
                per_class,

            "feature_importance":
                importance_frame,

            "tree_statistics":
                tree_statistics
        }

    # --------------------------------------------------------
    # Execute or resume one experiment
    # --------------------------------------------------------

    def run_experiment(
        self,
        experiment_id,
        dataset
    ):

        specification = (
            RANDOM_FOREST_EXPERIMENTS[
                experiment_id
            ]
        )

        print("\n" + "=" * 70)

        print(
            json.dumps(
                specification,
                indent=4
            )
        )

        print("=" * 70)

        fold_results = []

        collector = OutOfFoldPredictionCollector(
            n_records=len(dataset["y"]),
            n_classes=10
        )

        for fold_info in self.loader.iter_cv_folds(
            dataset
        ):

            fold = int(fold_info["fold"])

            checkpoint_path = (

                self.checkpoint_dir

                / f"{experiment_id}_fold_{fold}.pkl"
            )

            if checkpoint_path.exists():

                # Only load locally generated,
                # trusted checkpoints.

                with checkpoint_path.open("rb") as file:

                    checkpoint = pickle.load(file)

                require(
                    checkpoint["signature"]
                    == self.checkpoint_signature,
                    "Checkpoint signature mismatch."
                )

                require(
                    checkpoint["experiment_id"]
                    == experiment_id,
                    "Checkpoint experiment mismatch."
                )

                result = checkpoint["result"]

                require(
                    result["fold"] == fold,
                    "Checkpoint fold mismatch."
                )

                print(
                    f"[RESUME] {experiment_id} "
                    f"Fold {fold}",
                    flush=True
                )

            else:

                result = self.train_fold(
                    dataset,
                    specification,
                    fold_info
                )

                save_checkpoint(

                    checkpoint_path,

                    {
                        "signature":
                            self.checkpoint_signature,

                        "experiment_id":
                            experiment_id,

                        "result":
                            result
                    }
                )

                print(
                    f"[CHECKPOINT SAVED] "
                    f"{experiment_id} Fold {fold}",
                    flush=True
                )

            require(
                np.array_equal(
                    np.sort(result["eval_indices"]),
                    np.sort(fold_info["eval_indices"])
                ),
                "Checkpoint evaluation indices changed."
            )

            collector.add_fold(

                fold,

                result["eval_indices"],

                result["predictions"]
            )

            fold_results.append(result)

        collected = collector.finalize()

        predictions = collected["predictions"]

        pooled = self.evaluator.evaluate(

            dataset["y"],

            predictions,

            dataset["available_features"]
        )

        fold_metrics = pd.DataFrame([

            result["fold_metrics"]

            for result in fold_results
        ])

        pooled_per_class = pooled[
            "per_class_metrics"
        ].copy()

        pooled_per_class.insert(
            0,
            "experiment_id",
            experiment_id
        )

        def combine(key):

            return pd.concat(

                [result[key] for result in fold_results],

                ignore_index=True
            )

        feature_importance = combine(
            "feature_importance"
        )

        tree_statistics = combine(
            "tree_statistics"
        )

        oof = pd.DataFrame({

            "experiment_id":
                experiment_id,

            "row_index":
                np.arange(len(dataset["y"])),

            "sha256":
                dataset["metadata"]["sha256"].to_numpy(),

            "similarity_group_id":
                dataset["groups"],

            "fold":
                collected["fold_ids"],

            "actual_id":
                dataset["y"],

            "actual_asana":
                dataset["labels"],

            "predicted_id":
                predictions,

            "predicted_asana": [

                self.class_names[int(value)]

                if value >= 0

                else "Abstained"

                for value in predictions
            ],

            "available_features":
                dataset["available_features"],

            "abstained":
                predictions == -1,

            "correct":
                predictions == dataset["y"],

            "assignment_count":
                collected["assignment_counts"]
        })

        summary = self.evaluator.flatten_result(
            pooled,
            metadata=specification.copy()
        )

        summary.update({

            "cv_folds":
                len(fold_results),

            "classifier_fits":
                len(fold_results),

            "predictor_count":
                250,

            "cv_macro_f1_mean":
                float(
                    fold_metrics["full_macro_f1"].mean()
                ),

            "cv_macro_f1_std":
                float(
                    fold_metrics["full_macro_f1"].std(
                        ddof=1
                    )
                ),

            "cv_balanced_accuracy_mean":
                float(
                    fold_metrics[
                        "full_balanced_accuracy"
                    ].mean()
                ),

            "cv_accuracy_mean":
                float(
                    fold_metrics["full_accuracy"].mean()
                ),

            "fit_time_seconds":
                float(
                    fold_metrics[
                        "fit_time_seconds"
                    ].sum()
                ),

            "preprocessing_time_seconds":
                float(
                    fold_metrics[
                        "preprocessing_time_seconds"
                    ].sum()
                ),

            "prediction_time_seconds":
                float(
                    fold_metrics[
                        "prediction_time_seconds"
                    ].sum()
                ),

            "trees_trained":
                len(tree_statistics),

            "mean_tree_depth":
                float(
                    tree_statistics[
                        "actual_depth"
                    ].mean()
                ),

            "group_leakage":
                0,

            "diagnostic_only":
                False
        })

        print(
            "Mean CV Macro F1:",
            round(summary["cv_macro_f1_mean"], 6)
        )

        return {

            "summary":
                summary,

            "fold_metrics":
                fold_metrics,

            "fold_per_class":
                combine("fold_per_class"),

            "pooled_per_class":
                pooled_per_class,

            "oof_predictions":
                oof,

            "feature_importance":
                feature_importance,

            "tree_statistics":
                tree_statistics,

            "confusion_matrix":
                pooled["confusion_matrix"],

            "normalized_confusion_matrix":
                pooled["normalized_confusion_matrix"]
        }