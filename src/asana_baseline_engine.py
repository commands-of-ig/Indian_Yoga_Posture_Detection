
"""
Phase 10.3 - Asana Baseline Classification Engine.

E001: Most-frequent Dummy Classifier.
E002: Missingness-only Logistic Regression.
E003: Geometry-only Logistic Regression.

All preprocessing and model fitting occur inside
the frozen training cross-validation folds.
"""

import warnings

import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from classification_evaluation_engine import (
    ClassificationEvaluationEngine,
    OutOfFoldPredictionCollector,
    fit_classifier_timed
)


RANDOM_STATE = 42


# ============================================================
# 1. EXPERIMENT REGISTRY
# ============================================================

BASELINE_EXPERIMENTS = {

    "E001": {
        "model_name": "Dummy Classifier",
        "representation": "masks",
        "pipeline_id": "P03",
        "imbalance_strategy": "none",
        "diagnostic_only": True
    },

    "E002": {
        "model_name": "Logistic Regression",
        "representation": "masks",
        "pipeline_id": "P03",
        "imbalance_strategy": "none",
        "diagnostic_only": True
    },

    "E003": {
        "model_name": "Logistic Regression",
        "representation": "geometry",
        "pipeline_id": "P09",
        "imbalance_strategy": "none",
        "diagnostic_only": False
    }
}


def require(condition, message):

    if not bool(condition):

        raise RuntimeError(message)


# ============================================================
# 2. CLASSIFIER FACTORY
# ============================================================

def build_baseline_classifier(experiment_id):

    require(
        experiment_id in BASELINE_EXPERIMENTS,
        f"Unknown experiment: {experiment_id}"
    )

    if experiment_id == "E001":

        return DummyClassifier(
            strategy="most_frequent"
        )

    return LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=3000,
        tol=1e-4,
        random_state=RANDOM_STATE
    )


# ============================================================
# 3. BASELINE TRAINING ENGINE
# ============================================================

class AsanaBaselineEngine:

    def __init__(
        self,
        loader,
        class_names
    ):

        self.loader = loader

        self.class_names = list(class_names)

        self.n_classes = len(
            self.class_names
        )

        self.evaluator = (
            ClassificationEvaluationEngine(
                class_names=self.class_names,
                minimum_available_features=1,
                maximum_available_features=125
            )
        )

    # ========================================================
    # 4. VALIDATE TRAINING DATASET
    # ========================================================

    def validate_dataset(self, dataset):

        require(
            dataset["task"] == "asana",
            "Only asana recognition is supported."
        )

        require(
            dataset["split"] == "train",
            "Only training data may be used."
        )

        X = np.asarray(dataset["X"])

        y = np.asarray(dataset["y"])

        groups = np.asarray(
            dataset["groups"]
        )

        counts = np.asarray(
            dataset["available_features"]
        )

        require(
            X.ndim == 2,
            "Predictor matrix must be 2D."
        )

        require(
            X.shape[1] == 250,
            "Expected 250 raw predictors."
        )

        require(
            len(X) == len(y)
            == len(groups) == len(counts),
            "Dataset alignment mismatch."
        )

        require(
            len(dataset["metadata"]) == len(X),
            "Metadata alignment mismatch."
        )

        require(
            not np.isinf(X).any(),
            "Infinite predictors detected."
        )

        require(
            np.array_equal(
                np.unique(y),
                np.arange(self.n_classes)
            ),
            "Missing target classes."
        )

        require(
            dataset["folds"] is not None,
            "Frozen CV assignments unavailable."
        )

        self.evaluator.validate_available_features(
            counts,
            len(X)
        )

        require(
            dataset["metadata"]["sha256"].is_unique,
            "Duplicate training image hashes."
        )

        return True

    # ========================================================
    # 5. VALIDATE PREPARED FOLD
    # ========================================================

    def validate_prepared_fold(
        self,
        dataset,
        prepared,
        fit_indices,
        eval_indices
    ):

        X_fit = np.asarray(
            prepared["X_fit"]
        )

        X_eval = np.asarray(
            prepared["X_eval"]
        )

        y_fit = np.asarray(
            prepared["y_fit"]
        )

        y_eval = np.asarray(
            prepared["y_eval"]
        )

        groups = np.asarray(
            dataset["groups"]
        )

        require(
            len(X_fit) == len(fit_indices),
            "Unexpected fitting record count."
        )

        require(
            len(X_eval) == len(eval_indices),
            "Unexpected evaluation record count."
        )

        require(
            X_fit.shape[1] == 125
            and X_eval.shape[1] == 125,
            "Unexpected baseline predictor count."
        )

        require(
            np.isfinite(X_fit).all(),
            "Non-finite fitting predictors."
        )

        require(
            np.isfinite(X_eval).all(),
            "Non-finite evaluation predictors."
        )

        require(
            np.array_equal(
                y_fit,
                dataset["y"][fit_indices]
            ),
            "Fitting targets are misaligned."
        )

        require(
            np.array_equal(
                y_eval,
                dataset["y"][eval_indices]
            ),
            "Evaluation targets are misaligned."
        )

        require(
            np.array_equal(
                prepared["eval_indices"],
                eval_indices
            ),
            "Evaluation index mismatch."
        )

        require(
            np.array_equal(
                prepared["original_fit_indices"],
                fit_indices
            ),
            "Fitting index mismatch."
        )

        require(
            not set(groups[fit_indices])
            .intersection(groups[eval_indices]),
            "Cross-validation group leakage."
        )

        require(
            len(np.intersect1d(
                fit_indices,
                eval_indices
            )) == 0,
            "Cross-validation record leakage."
        )

        require(
            len(np.unique(y_fit))
            == self.n_classes,
            "Missing fitting classes."
        )

        require(
            len(np.unique(y_eval))
            == self.n_classes,
            "Missing evaluation classes."
        )

        require(
            prepared["sample_weight"] is None,
            "Unexpected sample weighting."
        )

        return True

    # ========================================================
    # 6. RUN SINGLE EXPERIMENT
    # ========================================================

    def run_experiment(
        self,
        experiment_id,
        dataset
    ):

        self.validate_dataset(dataset)

        specification = (
            BASELINE_EXPERIMENTS[experiment_id]
        )

        collector = OutOfFoldPredictionCollector(
            n_records=len(dataset["y"]),
            n_classes=self.n_classes
        )

        fold_results = []

        fold_rows = []

        per_class_frames = []

        total_fit_time = 0.0

        total_prediction_time = 0.0

        convergence_warning_count = 0

        print("\n" + "=" * 65)

        print(
            experiment_id,
            specification["model_name"],
            specification["representation"]
        )

        print("=" * 65)

        # ====================================================
        # 7. FROZEN GROUP-AWARE CROSS-VALIDATION
        # ====================================================

        for fold_info in self.loader.iter_cv_folds(
            dataset
        ):

            fold = int(fold_info["fold"])

            fit_indices = np.asarray(
                fold_info["fit_indices"],
                dtype=np.int64
            )

            eval_indices = np.asarray(
                fold_info["eval_indices"],
                dtype=np.int64
            )

            prepared = self.loader.prepare_fold(
                dataset=dataset,
                fold=fold,
                pipeline_id=specification[
                    "pipeline_id"
                ],
                imbalance_strategy="none",
                random_state=RANDOM_STATE
            )

            self.validate_prepared_fold(
                dataset,
                prepared,
                fit_indices,
                eval_indices
            )

            X_fit = prepared["X_fit"]

            y_fit = prepared["y_fit"]

            X_eval = prepared["X_eval"]

            y_eval = prepared["y_eval"]

            available = np.asarray(
                dataset["available_features"]
            )[eval_indices]

            # Verify the representation explicitly.

            if specification["representation"] == "masks":

                require(
                    np.isin(
                        X_fit,
                        [0, 1]
                    ).all(),
                    "Mask-only predictors are not binary."
                )

                require(
                    np.isin(
                        X_eval,
                        [0, 1]
                    ).all(),
                    "Evaluation masks are not binary."
                )

            # =================================================
            # 8. CLASSIFIER FITTING
            # =================================================

            estimator = build_baseline_classifier(
                experiment_id
            )

            with warnings.catch_warnings(
                record=True
            ) as captured:

                warnings.simplefilter(
                    "always",
                    ConvergenceWarning
                )

                estimator, fit_time = (
                    fit_classifier_timed(
                        estimator,
                        X_fit,
                        y_fit
                    )
                )

            convergence_warnings = sum(
                issubclass(
                    item.category,
                    ConvergenceWarning
                )
                for item in captured
            )

            convergence_warning_count += (
                convergence_warnings
            )

            require(
                np.array_equal(
                    estimator.classes_,
                    np.arange(self.n_classes)
                ),
                "Classifier class order mismatch."
            )

            # =================================================
            # 9. ABSTENTION-AWARE PREDICTION
            # =================================================

            prediction = (
                self.evaluator.predict_with_abstention(
                    estimator,
                    X_eval,
                    available
                )
            )

            prediction_time = prediction[
                "prediction_time_seconds"
            ]

            result = self.evaluator.evaluate(
                y_true=y_eval,
                y_pred=prediction["predictions"],
                available_features=available,
                fit_time_seconds=fit_time,
                prediction_time_seconds=prediction_time
            )

            collector.add_fold(
                fold,
                eval_indices,
                result["gated_predictions"]
            )

            fold_results.append(result)

            total_fit_time += fit_time

            total_prediction_time += (
                prediction_time
            )

            metadata = {

                "experiment_id":
                    experiment_id,

                "model_name":
                    specification["model_name"],

                "representation":
                    specification["representation"],

                "pipeline_id":
                    specification["pipeline_id"],

                "fold":
                    fold,

                "fitting_records":
                    len(X_fit),

                "evaluation_records":
                    len(X_eval),

                "predictor_count":
                    X_fit.shape[1],

                "group_leakage":
                    0,

                "convergence_warnings":
                    convergence_warnings
            }

            fold_rows.append(
                self.evaluator.flatten_result(
                    result,
                    metadata
                )
            )

            class_frame = result[
                "per_class_metrics"
            ].copy()

            class_frame.insert(
                0,
                "fold",
                fold
            )

            class_frame.insert(
                0,
                "experiment_id",
                experiment_id
            )

            per_class_frames.append(
                class_frame
            )

            print(

                f"Fold {fold} | "

                f"Fit: {len(X_fit)} | "

                f"Evaluation: {len(X_eval)} | "

                f"Accuracy: "
                f"{result['full_cohort_metrics']['accuracy']:.4f} | "

                f"Macro F1: "
                f"{result['full_cohort_metrics']['macro_f1']:.4f} | "

                f"Coverage: "
                f"{result['prediction_coverage']:.4f}"
            )

        # ====================================================
        # 10. POOLED OUT-OF-FOLD EVALUATION
        # ====================================================

        oof = collector.finalize()

        pooled = self.evaluator.evaluate(

            y_true=dataset["y"],

            y_pred=oof["predictions"],

            available_features=dataset[
                "available_features"
            ],

            fit_time_seconds=total_fit_time,

            prediction_time_seconds=(
                total_prediction_time
            )
        )

        require(
            np.array_equal(
                oof["fold_ids"],
                np.asarray(dataset["folds"])
            ),
            "OOF fold assignments changed."
        )

        # ====================================================
        # 11. CV AGGREGATION
        # ====================================================

        cv_aggregation = (
            self.evaluator.aggregate_cv_results(
                fold_results
            )
        )

        cv_aggregation.insert(
            0,
            "experiment_id",
            experiment_id
        )

        macro_f1 = cv_aggregation.loc[
            cv_aggregation["metric"]
            == "full_macro_f1"
        ].iloc[0]

        balanced_accuracy = cv_aggregation.loc[
            cv_aggregation["metric"]
            == "full_balanced_accuracy"
        ].iloc[0]

        accuracy = cv_aggregation.loc[
            cv_aggregation["metric"]
            == "full_accuracy"
        ].iloc[0]

        summary = self.evaluator.flatten_result(

            pooled,

            metadata={

                "experiment_id":
                    experiment_id,

                "model_name":
                    specification["model_name"],

                "representation":
                    specification["representation"],

                "pipeline_id":
                    specification["pipeline_id"],

                "diagnostic_only":
                    specification["diagnostic_only"],

                "cv_folds":
                    len(fold_results),

                "classifier_fits":
                    len(fold_results),

                "cv_macro_f1_mean":
                    float(macro_f1["mean"]),

                "cv_macro_f1_std":
                    float(macro_f1["std"]),

                "cv_balanced_accuracy_mean":
                    float(
                        balanced_accuracy["mean"]
                    ),

                "cv_accuracy_mean":
                    float(accuracy["mean"]),

                "convergence_warnings":
                    convergence_warning_count,

                "group_leakage":
                    0
            }
        )

        # ====================================================
        # 12. OOF PREDICTION REPORT
        # ====================================================

        metadata = dataset["metadata"]

        predictions = oof["predictions"]

        prediction_names = [

            self.class_names[int(value)]

            if value >= 0

            else "Abstained"

            for value in predictions
        ]

        oof_frame = pd.DataFrame({

            "experiment_id":
                experiment_id,

            "row_index":
                metadata["row_index"].to_numpy(),

            "sha256":
                metadata["sha256"].to_numpy(),

            "similarity_group_id":
                dataset["groups"],

            "fold":
                oof["fold_ids"],

            "actual_id":
                dataset["y"],

            "actual_asana":
                dataset["labels"],

            "predicted_id":
                predictions,

            "predicted_asana":
                prediction_names,

            "available_features":
                dataset["available_features"],

            "abstained":
                predictions == -1,

            "correct":
                predictions == dataset["y"],

            "assignment_count":
                oof["assignment_counts"]
        })

        pooled_per_class = pooled[
            "per_class_metrics"
        ].copy()

        pooled_per_class.insert(
            0,
            "experiment_id",
            experiment_id
        )

        confusion = pooled[
            "confusion_matrix"
        ].copy()

        normalized_confusion = pooled[
            "normalized_confusion_matrix"
        ].copy()

        print(

            f"\nPooled OOF Macro F1: "
            f"{summary['full_macro_f1']:.6f}"
        )

        print(

            f"Mean CV Macro F1: "
            f"{summary['cv_macro_f1_mean']:.6f}"
        )

        return {

            "summary":
                summary,

            "fold_metrics":
                pd.DataFrame(fold_rows),

            "fold_per_class":
                pd.concat(
                    per_class_frames,
                    ignore_index=True
                ),

            "pooled_per_class":
                pooled_per_class,

            "cv_aggregation":
                cv_aggregation,

            "oof_predictions":
                oof_frame,

            "confusion_matrix":
                confusion,

            "normalized_confusion_matrix":
                normalized_confusion
        }
