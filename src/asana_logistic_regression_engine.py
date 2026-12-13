
"""
Phase 10.4 - Multiclass Logistic Regression Engine.

Training-only group-aware cross-validation.
Fold-specific preprocessing and imbalance handling.
Abstention-aware classification evaluation.
"""

import time
import warnings

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from classification_evaluation_engine import (
    ClassificationEvaluationEngine,
    OutOfFoldPredictionCollector
)


RANDOM_STATE = 42


# ============================================================
# 1. EXPERIMENT REGISTRY
# ============================================================

EXPERIMENT_CONFIGURATIONS = [

    ("LR001", "P05", 0.01, "none"),
    ("LR002", "P05", 0.1, "none"),
    ("LR003", "P05", 1.0, "none"),
    ("LR004", "P05", 10.0, "none"),
    ("LR005", "P05", 100.0, "none"),

    ("LR006", "P05", 0.1, "balanced_weights"),
    ("LR007", "P05", 1.0, "balanced_weights"),
    ("LR008", "P05", 10.0, "balanced_weights"),

    ("LR009", "P05", 1.0, "random_oversampling"),

    ("LR010", "P06", 1.0, "none"),
    ("LR011", "P07", 1.0, "none"),
    ("LR012", "P08", 1.0, "none"),

    ("LR013", "P09", 1.0, "balanced_weights"),

    ("LR014", "P11", 1.0, "none"),
    ("LR015", "P12", 1.0, "none")
]


LOGISTIC_REGRESSION_EXPERIMENTS = {

    experiment_id: {

        "experiment_id": experiment_id,

        "model_name": "Logistic Regression",

        "pipeline_id": pipeline_id,

        "C": regularization,

        "imbalance_strategy": imbalance

    }

    for (
        experiment_id,
        pipeline_id,
        regularization,
        imbalance
    ) in EXPERIMENT_CONFIGURATIONS
}


EXPECTED_PREDICTORS = {

    "P05": 250,
    "P06": 250,
    "P07": 250,
    "P08": 250,
    "P09": 125,
    "P11": 100,
    "P12": 50
}


def require(condition, message):

    if not bool(condition):

        raise RuntimeError(message)


# ============================================================
# 2. CLASSIFIER FACTORY
# ============================================================

def build_logistic_regression(C=1.0):

    require(
        C > 0,
        "Regularization parameter C must be positive."
    )

    return LogisticRegression(

        C=float(C),

        solver="lbfgs",

        max_iter=500,

        tol=1e-3,

        random_state=RANDOM_STATE,

        fit_intercept=True,

        class_weight=None
    )


# ============================================================
# 3. TRAINING ENGINE
# ============================================================



# PHASE 10.4 COMPUTATIONAL OPTIMIZATION

_SELECTED_LR_EXPERIMENTS = (
    "LR002",
    "LR003",
    "LR006"
)

LOGISTIC_REGRESSION_EXPERIMENTS = {
    experiment_id:
        LOGISTIC_REGRESSION_EXPERIMENTS[experiment_id]
    for experiment_id in _SELECTED_LR_EXPERIMENTS
}

class AsanaLogisticRegressionEngine:

    def __init__(self, loader, class_names):

        self.loader = loader

        self.class_names = list(class_names)

        self.n_classes = len(self.class_names)

        require(
            self.n_classes == 10,
            "Expected ten asana classes."
        )

        self.evaluator = ClassificationEvaluationEngine(

            class_names=self.class_names,

            minimum_available_features=1,

            maximum_available_features=125
        )

    # ========================================================
    # 4. DATASET VALIDATION
    # ========================================================

    def validate_dataset(self, dataset):

        X = np.asarray(dataset["X"])

        y = np.asarray(dataset["y"])

        groups = np.asarray(dataset["groups"])

        counts = np.asarray(
            dataset["available_features"]
        )

        require(
            dataset["task"] == "asana",
            "Incorrect classification task."
        )

        require(
            dataset["split"] == "train",
            "Only training data is permitted."
        )

        require(
            X.shape == (4515, 250),
            f"Unexpected training shape: {X.shape}"
        )

        require(
            len(X) == len(y)
            == len(groups) == len(counts),
            "Training dataset alignment failed."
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

        require(
            dataset["metadata"]["sha256"].is_unique,
            "Duplicate image hashes detected."
        )

        require(
            not np.isinf(X).any(),
            "Infinite predictors detected."
        )

        require(
            int((counts == 0).sum()) == 3,
            "Unexpected zero-feature record count."
        )

        self.evaluator.validate_available_features(
            counts,
            len(X)
        )

        return True

    # ========================================================
    # 5. PREPARED FOLD VALIDATION
    # ========================================================

    def validate_fold(
        self,
        dataset,
        prepared,
        fit_indices,
        eval_indices,
        specification
    ):

        X_fit = np.asarray(prepared["X_fit"])

        X_eval = np.asarray(prepared["X_eval"])

        y_fit = np.asarray(prepared["y_fit"])

        y_eval = np.asarray(prepared["y_eval"])

        groups = np.asarray(dataset["groups"])

        weights = prepared["sample_weight"]

        strategy = specification[
            "imbalance_strategy"
        ]

        expected_width = EXPECTED_PREDICTORS[
            specification["pipeline_id"]
        ]

        require(
            X_fit.shape[1] == expected_width
            and X_eval.shape[1] == expected_width,
            "Unexpected predictor count."
        )

        require(
            np.isfinite(X_fit).all()
            and np.isfinite(X_eval).all(),
            "Logistic Regression requires finite predictors."
        )

        require(
            len(X_fit) == len(y_fit),
            "Fitting data alignment failed."
        )

        require(
            len(X_eval) == len(eval_indices),
            "Evaluation distribution changed."
        )

        require(
            np.array_equal(
                y_eval,
                dataset["y"][eval_indices]
            ),
            "Evaluation target alignment failed."
        )

        require(
            np.array_equal(
                prepared["eval_indices"],
                eval_indices
            ),
            "Evaluation indices changed."
        )

        require(
            np.array_equal(
                prepared["original_fit_indices"],
                fit_indices
            ),
            "Original fitting indices changed."
        )

        require(
            not set(groups[fit_indices])
            .intersection(groups[eval_indices]),
            "Cross-validation group leakage."
        )

        require(
            np.intersect1d(
                fit_indices,
                eval_indices
            ).size == 0,
            "Cross-validation record leakage."
        )

        require(
            np.array_equal(
                np.unique(y_fit),
                np.arange(self.n_classes)
            ),
            "Fitting classes are incomplete."
        )

        require(
            np.array_equal(
                np.unique(y_eval),
                np.arange(self.n_classes)
            ),
            "Evaluation classes are incomplete."
        )

        # ----------------------------------------------------
        # Validate imbalance strategy
        # ----------------------------------------------------

        if strategy == "balanced_weights":

            require(
                weights is not None,
                "Balanced sample weights missing."
            )

            weights = np.asarray(weights)

            require(
                len(weights) == len(y_fit),
                "Sample weight alignment failed."
            )

            require(
                np.isfinite(weights).all()
                and (weights > 0).all(),
                "Invalid sample weights."
            )

            require(
                len(y_fit) == len(fit_indices),
                "Unexpected resampling with weighting."
            )

            weighted_totals = np.bincount(
                y_fit,
                weights=weights,
                minlength=self.n_classes
            )

            require(
                np.allclose(
                    weighted_totals,
                    weighted_totals[0]
                ),
                "Class weights are not balanced."
            )

        elif strategy == "random_oversampling":

            require(
                weights is None,
                "Unexpected simultaneous sample weighting."
            )

            original_counts = np.bincount(

                dataset["y"][fit_indices],

                minlength=self.n_classes
            )

            prepared_counts = np.bincount(

                y_fit,

                minlength=self.n_classes
            )

            require(
                np.all(
                    prepared_counts
                    == original_counts.max()
                ),
                "Oversampling class balance failed."
            )

            prepared_indices = np.asarray(
                prepared["prepared_fit_indices"]
            )

            require(
                len(prepared_indices) == len(y_fit),
                "Resampled index alignment failed."
            )

            require(
                np.isin(
                    prepared_indices,
                    fit_indices
                ).all(),
                "Oversampling used non-fitting records."
            )

            require(
                np.array_equal(
                    dataset["y"][prepared_indices],
                    y_fit
                ),
                "Resampled targets are misaligned."
            )

        else:

            require(
                strategy == "none",
                "Unknown imbalance strategy."
            )

            require(
                weights is None,
                "Unexpected sample weights."
            )

            require(
                len(y_fit) == len(fit_indices),
                "Unexpected resampling."
            )

        if strategy != "random_oversampling":

            require(
                np.array_equal(
                    y_fit,
                    dataset["y"][fit_indices]
                ),
                "Fitting targets are misaligned."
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

        require(
            experiment_id
            in LOGISTIC_REGRESSION_EXPERIMENTS,
            "Unknown experiment."
        )

        specification = (
            LOGISTIC_REGRESSION_EXPERIMENTS[
                experiment_id
            ]
        )

        collector = OutOfFoldPredictionCollector(

            n_records=len(dataset["y"]),

            n_classes=self.n_classes
        )

        fold_results = []

        fold_rows = []

        per_class_frames = []

        feature_rows = []

        coefficient_rows = []

        total_fit_time = 0.0

        total_prediction_time = 0.0

        total_preprocessing_time = 0.0

        total_warnings = 0

        print("\n" + "=" * 70)

        print(
            experiment_id,
            "| Pipeline:",
            specification["pipeline_id"],
            "| C:",
            specification["C"],
            "| Imbalance:",
            specification["imbalance_strategy"]
        )

        print("=" * 70)

        # ====================================================
        # 7. FROZEN CROSS-VALIDATION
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

            preprocessing_start = time.perf_counter()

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

                time.perf_counter()

                - preprocessing_start
            )

            self.validate_fold(

                dataset,

                prepared,

                fit_indices,

                eval_indices,

                specification
            )

            X_fit = prepared["X_fit"]

            y_fit = prepared["y_fit"]

            X_eval = prepared["X_eval"]

            y_eval = prepared["y_eval"]

            weights = prepared["sample_weight"]

            available = np.asarray(

                dataset["available_features"]

            )[eval_indices]

            # =================================================
            # 8. FIT LOGISTIC REGRESSION
            # =================================================

            estimator = build_logistic_regression(

                specification["C"]
            )

            start = time.perf_counter()

            with warnings.catch_warnings(
                record=True
            ) as captured:

                warnings.simplefilter(
                    "always",
                    ConvergenceWarning
                )

                estimator.fit(

                    X_fit,

                    y_fit,

                    sample_weight=weights
                )

            fit_time = time.perf_counter() - start

            convergence_warnings = sum(

                issubclass(
                    warning.category,
                    ConvergenceWarning
                )

                for warning in captured
            )

            total_warnings += convergence_warnings

            require(
                np.array_equal(
                    estimator.classes_,
                    np.arange(self.n_classes)
                ),
                "Classifier class order mismatch."
            )

            require(
                np.isfinite(estimator.coef_).all(),
                "Invalid fitted coefficients."
            )

            require(
                np.isfinite(estimator.intercept_).all(),
                "Invalid fitted intercept."
            )

            # =================================================
            # 9. ABSTENTION-AWARE PREDICTIONS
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

            total_prediction_time += prediction_time

            total_preprocessing_time += (
                preprocessing_time
            )

            # =================================================
            # 10. FOLD-LEVEL REPORTING
            # =================================================

            metadata = {

                **specification,

                "fold": fold,

                "original_fitting_records":
                    len(fit_indices),

                "prepared_fitting_records":
                    len(y_fit),

                "evaluation_records":
                    len(y_eval),

                "predictor_count":
                    X_fit.shape[1],

                "preprocessing_time_seconds":
                    preprocessing_time,

                "maximum_iterations_used":
                    int(np.max(estimator.n_iter_)),

                "convergence_warnings":
                    convergence_warnings,

                "group_leakage": 0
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

            class_frame.insert(0, "fold", fold)

            class_frame.insert(

                0,

                "experiment_id",

                experiment_id
            )

            per_class_frames.append(class_frame)

            # =================================================
            # 11. FEATURE AND COEFFICIENT REPORTING
            # =================================================

            feature_names = list(
                prepared["feature_names"]
            )

            require(
                len(feature_names) == X_fit.shape[1],
                "Feature name alignment failed."
            )

            require(
                len(set(feature_names))
                == len(feature_names),
                "Duplicate feature names."
            )

            coefficients = estimator.coef_

            require(
                coefficients.shape
                == (
                    self.n_classes,
                    len(feature_names)
                ),
                "Coefficient matrix shape mismatch."
            )

            importance = np.mean(

                np.abs(coefficients),

                axis=0
            )

            for index, name in enumerate(
                feature_names
            ):

                feature_rows.append({

                    "experiment_id":
                        experiment_id,

                    "fold":
                        fold,

                    "feature_name":
                        str(name),

                    "mean_absolute_coefficient":
                        float(importance[index])
                })

                for class_id in range(
                    self.n_classes
                ):

                    coefficient_rows.append({

                        "experiment_id":
                            experiment_id,

                        "fold":
                            fold,

                        "class_id":
                            class_id,

                        "class_name":
                            self.class_names[class_id],

                        "feature_name":
                            str(name),

                        "coefficient":
                            float(
                                coefficients[
                                    class_id,
                                    index
                                ]
                            )
                    })

            print(

                f"Fold {fold} | "

                f"Fit: {len(y_fit)} | "

                f"Predictors: {X_fit.shape[1]} | "

                f"Macro F1: "
                f"{result['full_cohort_metrics']['macro_f1']:.4f} | "

                f"Balanced accuracy: "
                f"{result['full_cohort_metrics']['balanced_accuracy']:.4f} | "

                f"Fit time: {fit_time:.2f}s"
            )

        # ====================================================
        # 12. POOLED OOF EVALUATION
        # ====================================================

        oof = collector.finalize()

        require(
            np.array_equal(

                oof["fold_ids"],

                np.asarray(dataset["folds"])
            ),
            "Frozen fold assignments changed."
        )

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

        aggregation = (
            self.evaluator.aggregate_cv_results(
                fold_results
            )
        )

        aggregation.insert(

            0,

            "experiment_id",

            experiment_id
        )

        def metric_value(metric, statistic):

            row = aggregation.loc[

                aggregation["metric"] == metric
            ]

            require(
                len(row) == 1,
                f"Missing CV metric: {metric}"
            )

            return float(
                row.iloc[0][statistic]
            )

        summary = self.evaluator.flatten_result(

            pooled,

            metadata={

                **specification,

                "cv_folds":
                    len(fold_results),

                "classifier_fits":
                    len(fold_results),

                "predictor_count":
                    EXPECTED_PREDICTORS[
                        specification["pipeline_id"]
                    ],

                "cv_macro_f1_mean":
                    metric_value(
                        "full_macro_f1",
                        "mean"
                    ),

                "cv_macro_f1_std":
                    metric_value(
                        "full_macro_f1",
                        "std"
                    ),

                "cv_balanced_accuracy_mean":
                    metric_value(
                        "full_balanced_accuracy",
                        "mean"
                    ),

                "cv_accuracy_mean":
                    metric_value(
                        "full_accuracy",
                        "mean"
                    ),

                "preprocessing_time_seconds":
                    total_preprocessing_time,

                "convergence_warnings":
                    total_warnings,

                "group_leakage": 0,

                "diagnostic_only": False
            }
        )

        # ====================================================
        # 13. OOF PREDICTION REPORT
        # ====================================================

        predictions = np.asarray(
            oof["predictions"]
        )

        metadata = dataset["metadata"]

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

        print(

            f"\nMean CV Macro F1: "
            f"{summary['cv_macro_f1_mean']:.6f}"
        )

        print(

            f"Pooled Macro F1: "
            f"{summary['full_macro_f1']:.6f}"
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
                aggregation,

            "oof_predictions":
                oof_frame,

            "feature_coefficients":
                pd.DataFrame(feature_rows),

            "class_coefficients":
                pd.DataFrame(coefficient_rows),

            "confusion_matrix":
                pooled["confusion_matrix"].copy(),

            "normalized_confusion_matrix":
                pooled[
                    "normalized_confusion_matrix"
                ].copy()
        }
