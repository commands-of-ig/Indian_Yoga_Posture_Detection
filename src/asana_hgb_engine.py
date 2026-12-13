"""
Phase 10.8: Computationally optimized Histogram Gradient Boosting.

- Four controlled experiments
- Native NaN handling
- Frozen group-aware cross-validation
- Fold-level checkpointing
- Reusable preprocessing
- Maximum two numerical threads
"""

import time
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from classification_evaluation_engine import (
    ClassificationEvaluationEngine,
    OutOfFoldPredictionCollector
)


RANDOM_STATE = 42
N_JOBS = 2


# ============================================================
# 1. GENERAL UTILITIES
# ============================================================

def require(condition, message):

    if not bool(condition):

        raise RuntimeError(message)


def save_checkpoint(path, payload):

    path = Path(path)

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open("wb") as file:

        pickle.dump(
            payload,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    temporary_path.replace(path)


# ============================================================
# 2. OPTIMIZED EXPERIMENT REGISTRY
# ============================================================

def experiment(
    experiment_id,
    max_iter,
    max_leaf_nodes,
    imbalance_strategy="none"
):

    return {

        "experiment_id": experiment_id,

        "model_name": "Histogram Gradient Boosting",

        "pipeline_id": "P01",

        "max_iter": max_iter,

        "max_leaf_nodes": max_leaf_nodes,

        "learning_rate": 0.1,

        "min_samples_leaf": 20,

        "l2_regularization": 1.0,

        "max_bins": 64,

        "max_depth": None,

        "early_stopping": False,

        "imbalance_strategy": imbalance_strategy,

        "random_state": RANDOM_STATE
    }


HGB_EXPERIMENTS = {

    "HGB001": experiment(
        "HGB001",
        max_iter=100,
        max_leaf_nodes=15
    ),

    "HGB002": experiment(
        "HGB002",
        max_iter=150,
        max_leaf_nodes=31
    ),

    "HGB003": experiment(
        "HGB003",
        max_iter=100,
        max_leaf_nodes=31
    ),

    "HGB004": experiment(
        "HGB004",
        max_iter=100,
        max_leaf_nodes=15,
        imbalance_strategy="balanced_weights"
    )
}


# ============================================================
# 3. CLASSIFIER CONSTRUCTION
# ============================================================

def build_hgb(specification):

    return HistGradientBoostingClassifier(

        loss="log_loss",

        learning_rate=specification["learning_rate"],

        max_iter=specification["max_iter"],

        max_leaf_nodes=specification["max_leaf_nodes"],

        max_depth=specification["max_depth"],

        min_samples_leaf=specification["min_samples_leaf"],

        l2_regularization=specification[
            "l2_regularization"
        ],

        max_bins=specification["max_bins"],

        categorical_features=None,

        early_stopping=False,

        class_weight=None,

        random_state=RANDOM_STATE
    )


# ============================================================
# 4. NATIVE MISSING-VALUE SUPPORT
# ============================================================

def verify_native_nan_support():

    X = np.array([

        [0.0, 1.0],

        [0.1, np.nan],

        [0.2, 1.0],

        [0.3, np.nan],

        [1.0, 0.0],

        [1.1, np.nan],

        [1.2, 0.0],

        [1.3, np.nan]

    ], dtype=float)

    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    estimator = HistGradientBoostingClassifier(

        max_iter=3,

        max_leaf_nodes=3,

        min_samples_leaf=1,

        max_bins=16,

        early_stopping=False,

        categorical_features=None,

        random_state=RANDOM_STATE
    )

    with threadpool_limits(limits=N_JOBS):

        estimator.fit(X, y)

        predictions = estimator.predict(X)

    require(
        len(predictions) == len(y),
        "Native NaN prediction failed."
    )

    require(
        np.isin(predictions, [0, 1]).all(),
        "Invalid native NaN predictions."
    )

    return True


# ============================================================
# 5. HGB TRAINING ENGINE
# ============================================================

class AsanaHGBEngine:

    def __init__(
        self,
        loader,
        class_names,
        checkpoint_dir,
        checkpoint_signature
    ):

        self.loader = loader

        self.class_names = list(class_names)

        self.checkpoint_dir = Path(checkpoint_dir)

        self.checkpoint_signature = checkpoint_signature

        self.preprocessing_cache = {}

        self.evaluator = ClassificationEvaluationEngine(

            class_names=self.class_names,

            minimum_available_features=1,

            maximum_available_features=125
        )

    # --------------------------------------------------------
    # Dataset validation
    # --------------------------------------------------------

    def validate_dataset(self, dataset):

        require(
            dataset["task"] == "asana",
            "Incorrect classification task."
        )

        require(
            dataset["split"] == "train",
            "Only training data is permitted."
        )

        require(
            dataset["X"].shape == (4515, 250),
            "Unexpected predictor dimensions."
        )

        require(
            len(dataset["y"]) == 4515,
            "Unexpected target count."
        )

        require(
            np.array_equal(
                np.unique(dataset["y"]),
                np.arange(10)
            ),
            "Unexpected target encoding."
        )

        require(
            len(np.unique(dataset["folds"])) == 5,
            "Unexpected frozen CV fold count."
        )

        require(
            int(
                np.sum(
                    dataset["available_features"] == 0
                )
            ) == 3,
            "Zero-feature record count changed."
        )

        require(
            np.isnan(dataset["X"]).any(),
            "Expected native missing values are absent."
        )

        require(
            not np.isinf(dataset["X"]).any(),
            "Infinite raw predictors detected."
        )

    # --------------------------------------------------------
    # Prepare and cache frozen CV folds
    # --------------------------------------------------------

    def prepare_fold(
        self,
        dataset,
        specification,
        fold_info
    ):

        fold = int(fold_info["fold"])

        cache_key = (
            fold,
            specification["pipeline_id"]
        )

        start = time.perf_counter()

        cache_hit = (
            cache_key in self.preprocessing_cache
        )

        if not cache_hit:

            with threadpool_limits(limits=N_JOBS):

                prepared = self.loader.prepare_fold(

                    dataset=dataset,

                    fold=fold,

                    pipeline_id=specification["pipeline_id"],

                    imbalance_strategy="none",

                    random_state=RANDOM_STATE
                )

            self.preprocessing_cache[cache_key] = prepared

        prepared = self.preprocessing_cache[cache_key]

        y_fit = prepared["y_fit"]

        sample_weight = None

        strategy = specification["imbalance_strategy"]

        if strategy == "balanced_weights":

            sample_weight = compute_sample_weight(

                class_weight="balanced",

                y=y_fit
            )

            weighted_totals = np.bincount(

                y_fit,

                weights=sample_weight,

                minlength=10
            )

            require(
                np.allclose(
                    weighted_totals,
                    weighted_totals[0]
                ),
                "Invalid balanced sample weights."
            )

        else:

            require(
                strategy == "none",
                "Unsupported imbalance strategy."
            )

        elapsed = time.perf_counter() - start

        return (

            prepared,

            sample_weight,

            elapsed,

            cache_hit
        )

    # --------------------------------------------------------
    # Validate prepared fold
    # --------------------------------------------------------

    def validate_fold(
        self,
        dataset,
        prepared,
        fold_info
    ):

        X_fit = prepared["X_fit"]

        X_eval = prepared["X_eval"]

        y_fit = prepared["y_fit"]

        y_eval = prepared["y_eval"]

        fit_indices = np.asarray(

            prepared["original_fit_indices"],

            dtype=int
        )

        eval_indices = np.asarray(

            prepared["eval_indices"],

            dtype=int
        )

        require(
            X_fit.shape[1] == 250,
            "Incorrect fitting predictor count."
        )

        require(
            X_eval.shape[1] == 250,
            "Incorrect evaluation predictor count."
        )

        require(
            not np.isinf(X_fit).any(),
            "Infinite fitting predictors."
        )

        require(
            not np.isinf(X_eval).any(),
            "Infinite evaluation predictors."
        )

        require(
            np.array_equal(

                np.sort(fit_indices),

                np.sort(fold_info["fit_indices"])
            ),
            "Frozen fitting indices changed."
        )

        require(
            np.array_equal(

                np.sort(eval_indices),

                np.sort(fold_info["eval_indices"])
            ),
            "Frozen evaluation indices changed."
        )

        require(
            np.array_equal(

                y_fit,

                dataset["y"][fit_indices]
            ),
            "Fitting targets changed."
        )

        require(
            np.array_equal(

                y_eval,

                dataset["y"][eval_indices]
            ),
            "Evaluation targets changed."
        )

        require(
            len(np.unique(y_fit)) == 10,
            "Fitting fold lost a class."
        )

        require(
            not np.intersect1d(

                dataset["groups"][fit_indices],

                dataset["groups"][eval_indices]

            ).size,
            "Similarity group leakage detected."
        )

        require(
            np.array_equal(

                prepared["evaluation_available_features"],

                dataset["available_features"][eval_indices]
            ),
            "Feature availability changed."
        )

        # P01 must preserve all predictor values,
        # including missing values and binary masks.

        require(
            np.array_equal(

                X_fit,

                dataset["X"][fit_indices],

                equal_nan=True
            ),
            "P01 fitting predictors were modified."
        )

        require(
            np.array_equal(

                X_eval,

                dataset["X"][eval_indices],

                equal_nan=True
            ),
            "P01 evaluation predictors were modified."
        )

    # --------------------------------------------------------
    # Train one classifier on one frozen fold
    # --------------------------------------------------------

    def train_fold(
        self,
        dataset,
        specification,
        fold_info
    ):

        fold = int(fold_info["fold"])

        (

            prepared,

            sample_weight,

            preprocessing_time,

            cache_hit

        ) = self.prepare_fold(

            dataset,

            specification,

            fold_info
        )

        self.validate_fold(

            dataset,

            prepared,

            fold_info
        )

        X_fit = prepared["X_fit"]

        y_fit = prepared["y_fit"]

        X_eval = prepared["X_eval"]

        y_eval = prepared["y_eval"]

        available_features = prepared[
            "evaluation_available_features"
        ]

        estimator = build_hgb(specification)

        # ----------------------------------------------------
        # Classifier fitting
        # ----------------------------------------------------

        start = time.perf_counter()

        with threadpool_limits(limits=N_JOBS):

            estimator.fit(

                X_fit,

                y_fit,

                sample_weight=sample_weight
            )

        fit_time = time.perf_counter() - start

        require(
            estimator.n_iter_ == specification["max_iter"],
            "Unexpected boosting iteration count."
        )

        require(
            estimator.n_trees_per_iteration_ == 10,
            "Unexpected multiclass tree count."
        )

        tree_count = int(

            estimator.n_iter_

            * estimator.n_trees_per_iteration_
        )

        # ----------------------------------------------------
        # Held-out prediction and evaluation
        # ----------------------------------------------------

        with threadpool_limits(limits=N_JOBS):

            prediction_result = (
                self.evaluator.predict_with_abstention(

                    estimator,

                    X_eval,

                    available_features
                )
            )

        evaluation = self.evaluator.evaluate(

            y_eval,

            prediction_result["predictions"],

            available_features,

            fit_time_seconds=fit_time,

            prediction_time_seconds=prediction_result[
                "prediction_time_seconds"
            ]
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
                preprocessing_time,

            "preprocessing_cache_hit":
                cache_hit,

            "boosting_iterations":
                int(estimator.n_iter_),

            "trees_per_iteration":
                int(estimator.n_trees_per_iteration_),

            "trees_trained":
                tree_count,

            "fit_missing_values":
                int(np.isnan(X_fit).sum()),

            "evaluation_missing_values":
                int(np.isnan(X_eval).sum()),

            "early_stopping":
                False
        }

        fold_metrics = self.evaluator.flatten_result(

            evaluation,

            metadata=metadata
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

        print(

            f"Fold {fold} | "

            f"Macro F1: "
            f"{fold_metrics['full_macro_f1']:.4f} | "

            f"Iterations: {estimator.n_iter_} | "

            f"Trees: {tree_count} | "

            f"Fit: {fit_time:.2f}s | "

            f"Cache hit: {cache_hit}",

            flush=True
        )

        # No estimator is retained in the checkpoint.

        return {

            "fold":
                fold,

            "eval_indices":
                np.asarray(
                    prepared["eval_indices"],
                    dtype=int
                ),

            "predictions":
                evaluation["gated_predictions"],

            "fold_metrics":
                fold_metrics,

            "fold_per_class":
                per_class
        }

    # --------------------------------------------------------
    # Execute or resume one complete experiment
    # --------------------------------------------------------

    def run_experiment(
        self,
        experiment_id,
        dataset
    ):

        specification = HGB_EXPERIMENTS[experiment_id]

        print("\n" + "=" * 70)

        print("Experiment:", experiment_id)

        print("Iterations:", specification["max_iter"])

        print("Max leaves:", specification["max_leaf_nodes"])

        print("Imbalance:", specification["imbalance_strategy"])

        print("=" * 70)

        collector = OutOfFoldPredictionCollector(

            n_records=len(dataset["y"]),

            n_classes=10
        )

        fold_results = []

        for fold_info in self.loader.iter_cv_folds(dataset):

            fold = int(fold_info["fold"])

            checkpoint_path = (

                self.checkpoint_dir

                / f"{experiment_id}_fold_{fold}.pkl"
            )

            if checkpoint_path.exists():

                # Only load checkpoints generated locally
                # by this trusted project.

                with checkpoint_path.open("rb") as file:

                    checkpoint = pickle.load(file)

                require(
                    checkpoint["signature"]
                    == self.checkpoint_signature,
                    "Checkpoint signature mismatch."
                )

                require(
                    checkpoint["experiment_id"] == experiment_id,
                    "Checkpoint experiment mismatch."
                )

                result = checkpoint["result"]

                require(
                    result["fold"] == fold,
                    "Checkpoint fold mismatch."
                )

                print(

                    f"[RESUME] {experiment_id} Fold {fold}",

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

        fold_per_class = pd.concat(

            [

                result["fold_per_class"]

                for result in fold_results
            ],

            ignore_index=True
        )

        pooled_per_class = pooled[
            "per_class_metrics"
        ].copy()

        pooled_per_class.insert(

            0,

            "experiment_id",

            experiment_id
        )

        # ----------------------------------------------------
        # Complete OOF prediction table
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Experiment summary
        # ----------------------------------------------------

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
                    fold_metrics["full_macro_f1"].std(ddof=1)
                ),

            "cv_balanced_accuracy_mean":
                float(
                    fold_metrics["full_balanced_accuracy"].mean()
                ),

            "cv_accuracy_mean":
                float(
                    fold_metrics["full_accuracy"].mean()
                ),

            "fit_time_seconds":
                float(
                    fold_metrics["fit_time_seconds"].sum()
                ),

            "prediction_time_seconds":
                float(
                    fold_metrics["prediction_time_seconds"].sum()
                ),

            "preprocessing_time_seconds":
                float(
                    fold_metrics["preprocessing_time_seconds"].sum()
                ),

            "preprocessing_cache_hits":
                int(
                    fold_metrics["preprocessing_cache_hit"].sum()
                ),

            "total_boosting_iterations":
                int(
                    fold_metrics["boosting_iterations"].sum()
                ),

            "trees_trained":
                int(
                    fold_metrics["trees_trained"].sum()
                ),

            "group_leakage":
                0,

            "diagnostic_only":
                False
        })

        return {

            "summary":
                summary,

            "fold_metrics":
                fold_metrics,

            "fold_per_class":
                fold_per_class,

            "pooled_per_class":
                pooled_per_class,

            "oof_predictions":
                oof,

            "confusion_matrix":
                pooled["confusion_matrix"],

            "normalized_confusion_matrix":
                pooled["normalized_confusion_matrix"]
        }