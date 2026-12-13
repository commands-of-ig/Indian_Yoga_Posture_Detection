"""
Phase 10.9: Computationally optimized XGBoost classification.

Five controlled experiments.
Frozen group-aware cross-validation.
Native missing-value handling.
Fold-level checkpointing.
Maximum two computational threads.
"""

import time
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits

from asana_hgb_engine import (
    AsanaHGBEngine,
    require,
    save_checkpoint
)

from classification_evaluation_engine import (
    OutOfFoldPredictionCollector
)


RANDOM_STATE = 42
N_JOBS = 2


# ============================================================
# 1. EXPERIMENT REGISTRY
# ============================================================

def experiment(
    experiment_id,
    n_estimators,
    max_depth,
    imbalance_strategy="none"
):

    return {
        "experiment_id": experiment_id,
        "model_name": "XGBoost",
        "pipeline_id": "P01",
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": 0.1,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 1,
        "gamma": 0.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "max_bin": 64,
        "tree_method": "hist",
        "device": "cpu",
        "objective": "multi:softprob",
        "eval_metric": "mlogloss",
        "importance_type": "gain",
        "num_class": 10,
        "imbalance_strategy": imbalance_strategy,
        "random_state": RANDOM_STATE,
        "n_jobs": N_JOBS
    }


XGB_EXPERIMENTS = {

    "XGB001": experiment(
        "XGB001", 100, 4
    ),

    "XGB002": experiment(
        "XGB002", 150, 4
    ),

    "XGB003": experiment(
        "XGB003", 100, 6
    ),

    "XGB004": experiment(
        "XGB004", 100, 3
    ),

    "XGB005": experiment(
        "XGB005", 100, 4,
        imbalance_strategy="balanced_weights"
    )
}


# ============================================================
# 2. CLASSIFIER CONSTRUCTION
# ============================================================

def build_xgboost(specification):

    excluded_keys = {
        "experiment_id",
        "model_name",
        "pipeline_id",
        "imbalance_strategy"
    }

    parameters = {
        key: value
        for key, value in specification.items()
        if key not in excluded_keys
    }

    return XGBClassifier(
        **parameters,
        missing=np.nan,
        verbosity=0
    )


# ============================================================
# 3. NATIVE NAN COMPATIBILITY TEST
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

    y = np.array([
        0, 0, 0, 0,
        1, 1, 1, 1
    ])

    estimator = XGBClassifier(
        objective="binary:logistic",
        n_estimators=3,
        max_depth=2,
        tree_method="hist",
        device="cpu",
        max_bin=16,
        n_jobs=N_JOBS,
        random_state=RANDOM_STATE,
        missing=np.nan,
        verbosity=0
    )

    with threadpool_limits(limits=N_JOBS):

        estimator.fit(X, y)

        predictions = estimator.predict(X)

        probabilities = estimator.predict_proba(X)

    require(
        len(predictions) == len(y),
        "Native NaN prediction failed."
    )

    require(
        np.isin(predictions, [0, 1]).all(),
        "Invalid native NaN predictions."
    )

    require(
        np.isfinite(probabilities).all(),
        "Non-finite prediction probabilities."
    )

    require(
        np.allclose(
            probabilities.sum(axis=1),
            1.0
        ),
        "Invalid probability normalization."
    )

    return True


# ============================================================
# 4. XGBOOST ENGINE
# ============================================================

class AsanaXGBoostEngine(AsanaHGBEngine):

    """
    Reuses the existing HGB engine's:

    - Constructor
    - Dataset validation
    - Fold-specific preprocessing cache
    - Balanced sample-weight calculation
    - Frozen fold integrity validation

    XGBoost training and reporting are implemented below.
    """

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

        availability = prepared[
            "evaluation_available_features"
        ]

        estimator = build_xgboost(
            specification
        )

        # ----------------------------------------------------
        # Classifier fitting
        # ----------------------------------------------------

        start = time.perf_counter()

        with threadpool_limits(limits=N_JOBS):

            estimator.fit(
                X_fit,
                y_fit,
                sample_weight=sample_weight,
                verbose=False
            )

        fit_time = time.perf_counter() - start

        require(
            np.array_equal(
                estimator.classes_,
                np.arange(10)
            ),
            "Unexpected classifier target encoding."
        )

        # ----------------------------------------------------
        # Verify boosting complexity
        # ----------------------------------------------------

        booster = estimator.get_booster()

        boosting_rounds = int(
            booster.num_boosted_rounds()
        )

        require(
            boosting_rounds
            == specification["n_estimators"],
            "Unexpected boosting round count."
        )

        # Default multiclass strategy uses
        # one tree per class per boosting round.

        trees_trained = boosting_rounds * 10

        # ----------------------------------------------------
        # Held-out predictions
        # ----------------------------------------------------

        with threadpool_limits(limits=N_JOBS):

            prediction_result = (
                self.evaluator.predict_with_abstention(
                    estimator,
                    X_eval,
                    availability
                )
            )

        evaluation = self.evaluator.evaluate(
            y_eval,
            prediction_result["predictions"],
            availability,
            fit_time_seconds=fit_time,
            prediction_time_seconds=prediction_result[
                "prediction_time_seconds"
            ]
        )

        # ----------------------------------------------------
        # Feature importance
        # ----------------------------------------------------

        feature_names = list(
            prepared["feature_names"]
        )

        importance = np.asarray(
            estimator.feature_importances_,
            dtype=float
        )

        require(
            len(feature_names) == 250,
            "Unexpected feature name count."
        )

        require(
            len(importance) == 250,
            "Unexpected importance dimensions."
        )

        require(
            np.isfinite(importance).all(),
            "Non-finite feature importance."
        )

        require(
            np.all(importance >= 0),
            "Negative feature importance."
        )

        require(
            np.isclose(importance.sum(), 1.0)
            or np.isclose(importance.sum(), 0.0),
            "Unexpected feature importance normalization."
        )

        feature_importance = pd.DataFrame({
            "experiment_id":
                specification["experiment_id"],

            "fold":
                fold,

            "feature_name":
                feature_names,

            "importance":
                importance
        })

        # ----------------------------------------------------
        # Fold evaluation report
        # ----------------------------------------------------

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

            "boosting_rounds":
                boosting_rounds,

            "trees_trained":
                trees_trained,

            "fit_missing_values":
                int(np.isnan(X_fit).sum()),

            "evaluation_missing_values":
                int(np.isnan(X_eval).sum())
        }

        fold_metrics = self.evaluator.flatten_result(
            evaluation,
            metadata=metadata
        )

        per_class = evaluation[
            "per_class_metrics"
        ].copy()

        per_class.insert(
            0, "fold", fold
        )

        per_class.insert(
            0,
            "experiment_id",
            specification["experiment_id"]
        )

        print(
            f"Fold {fold} | "
            f"Macro F1: "
            f"{fold_metrics['full_macro_f1']:.4f} | "
            f"Rounds: {boosting_rounds} | "
            f"Fit: {fit_time:.2f}s | "
            f"Cache hit: {cache_hit}",
            flush=True
        )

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
                per_class,

            "feature_importance":
                feature_importance
        }

    # --------------------------------------------------------
    # Execute or resume one experiment
    # --------------------------------------------------------

    def run_experiment(
        self,
        experiment_id,
        dataset
    ):

        specification = XGB_EXPERIMENTS[
            experiment_id
        ]

        print("\n" + "=" * 70)
        print("Experiment:", experiment_id)
        print("Estimators:", specification["n_estimators"])
        print("Maximum depth:", specification["max_depth"])
        print("Imbalance:", specification["imbalance_strategy"])
        print("=" * 70)

        collector = OutOfFoldPredictionCollector(
            n_records=len(dataset["y"]),
            n_classes=10
        )

        fold_results = []

        for fold_info in self.loader.iter_cv_folds(
            dataset
        ):

            fold = int(fold_info["fold"])

            checkpoint_path = (
                self.checkpoint_dir
                / f"{experiment_id}_fold_{fold}.pkl"
            )

            if checkpoint_path.exists():

                # Load only trusted local checkpoints.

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
                "Frozen evaluation indices changed."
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

        feature_importance = pd.concat(
            [
                result["feature_importance"]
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
        # Out-of-fold prediction table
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

            "total_boosting_rounds":
                int(
                    fold_metrics["boosting_rounds"].sum()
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

            "feature_importance":
                feature_importance,

            "confusion_matrix":
                pooled["confusion_matrix"],

            "normalized_confusion_matrix":
                pooled["normalized_confusion_matrix"]
        }