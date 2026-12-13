
"""
Phase 10.12: Shortlisted asana model validation.

Fit preprocessing on training data only.
Fit each shortlisted classifier once.
Evaluate on the frozen validation partition.
Do not access the test partition.
"""

import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix
)

from threadpoolctl import threadpool_limits

from model_preprocessing_pipeline import (
    build_preprocessing_pipeline,
    prepare_training_data
)

from classification_evaluation_engine import (
    ClassificationEvaluationEngine
)

from asana_strategy_comparison_engine import (
    build_classifier
)


RANDOM_STATE = 42
MAXIMUM_THREADS = 2


# ============================================================
# 1. VALIDATION UTILITIES
# ============================================================

def require(condition, message):

    if not bool(condition):
        raise RuntimeError(message)


def independent_metrics(y_true, y_pred, class_count):

    return {

        "full_accuracy":

            float(
                accuracy_score(y_true, y_pred)
            ),

        "full_macro_f1":

            float(
                f1_score(
                    y_true,
                    y_pred,
                    labels=np.arange(class_count),
                    average="macro",
                    zero_division=0
                )
            ),

        "full_balanced_accuracy":

            float(
                recall_score(
                    y_true,
                    y_pred,
                    labels=np.unique(y_true),
                    average="macro",
                    zero_division=0
                )
            ),

        "prediction_coverage":

            float(
                np.mean(y_pred != -1)
            )
    }


# ============================================================
# 2. VALIDATION ENGINE
# ============================================================

class AsanaValidationEngine:

    def __init__(
        self,
        loader,
        class_names
    ):

        self.loader = loader

        self.class_names = list(class_names)

        self.class_count = len(class_names)

        self.evaluator = ClassificationEvaluationEngine(

            class_names=self.class_names,

            minimum_available_features=1,

            maximum_available_features=125
        )

        self.preprocessing_cache = {}

        self.preprocessing_fits = 0

        self.classifier_fits = 0


    # --------------------------------------------------------
    # Validate training and validation partitions
    # --------------------------------------------------------

    def validate_datasets(
        self,
        training,
        validation
    ):

        require(
            training["split"] == "train",
            "Invalid training partition."
        )

        require(
            validation["split"] == "validation",
            "Invalid validation partition."
        )

        require(
            training["X"].shape == (4515, 250),
            "Unexpected training matrix shape."
        )

        require(
            validation["X"].shape == (975, 250),
            "Unexpected validation matrix shape."
        )

        require(
            self.class_count == 10,
            "Unexpected asana class count."
        )

        require(
            set(training["groups"]).isdisjoint(
                set(validation["groups"])
            ),
            "Training-validation group leakage."
        )

        require(
            set(training["metadata"]["sha256"])
            .isdisjoint(
                set(validation["metadata"]["sha256"])
            ),
            "Training-validation image leakage."
        )

        for dataset in [training, validation]:

            X = dataset["X"]

            y = dataset["y"]

            masks = X[:, 125:250]

            require(
                np.isin(masks, [0, 1]).all(),
                "Invalid availability masks."
            )

            require(
                not np.isinf(X).any(),
                "Infinite raw predictors."
            )

            require(
                np.array_equal(
                    masks.sum(axis=1),
                    dataset["available_features"]
                ),
                "Availability count mismatch."
            )

            require(
                np.array_equal(
                    np.unique(y),
                    np.arange(self.class_count)
                ),
                "Incomplete class coverage."
            )

        require(
            np.sum(
                training["available_features"] == 0
            ) == 3,
            "Unexpected training abstention count."
        )

        print("[PASS] Training and validation datasets")

        print("[PASS] Zero cross-partition group leakage")

        print(
            "Validation zero-feature records:",
            int(
                np.sum(
                    validation["available_features"] == 0
                )
            )
        )


    # --------------------------------------------------------
    # Fit preprocessing using training data only
    # --------------------------------------------------------

    def prepare_datasets(
        self,
        training,
        validation,
        pipeline_id
    ):

        if pipeline_id in self.preprocessing_cache:

            return (
                self.preprocessing_cache[pipeline_id],
                True
            )

        start = time.perf_counter()

        pipeline = build_preprocessing_pipeline(
            pipeline_id
        )

        X_train = pipeline.fit_transform(

            training["X"],

            training["y"]
        )

        self.preprocessing_fits += 1

        X_validation = pipeline.transform(
            validation["X"]
        )

        feature_names = list(
            pipeline.get_feature_names_out()
        )

        require(
            len(X_train) == 4515,
            "Preprocessing removed training records."
        )

        require(
            len(X_validation) == 975,
            "Preprocessing removed validation records."
        )

        require(
            X_train.shape[1]
            == X_validation.shape[1]
            == len(feature_names),
            "Transformed feature mismatch."
        )

        require(
            not np.isinf(X_train).any()
            and not np.isinf(X_validation).any(),
            "Infinite transformed predictors."
        )

        if pipeline_id == "P04":

            require(
                np.isfinite(X_train).all()
                and np.isfinite(X_validation).all(),
                "Median imputation left invalid values."
            )

        expected_predictors = {

            "P01": 250,

            "P02": 125,

            "P04": 250
        }

        if pipeline_id in expected_predictors:

            require(
                len(feature_names)
                == expected_predictors[pipeline_id],
                "Unexpected predictor count."
            )

        prepared = {

            "pipeline":
                pipeline,

            "X_train":
                X_train,

            "X_validation":
                X_validation,

            "feature_names":
                feature_names,

            "preprocessing_time_seconds":

                time.perf_counter() - start
        }

        self.preprocessing_cache[
            pipeline_id
        ] = prepared

        return prepared, False


    # --------------------------------------------------------
    # Validate one shortlisted configuration
    # --------------------------------------------------------

    def run_experiment(
        self,
        training,
        validation,
        specification,
        cv_record
    ):

        experiment_id = specification[
            "experiment_id"
        ]

        family = specification["family"]

        pipeline_id = specification["pipeline_id"]

        imbalance_strategy = specification[
            "imbalance_strategy"
        ]

        print("\n" + "-" * 65)

        print("Validating:", experiment_id)

        print("Classifier family:", family)

        print("Pipeline:", pipeline_id)

        print("Imbalance:", imbalance_strategy)

        require(
            imbalance_strategy in [
                "none",
                "balanced_weights"
            ],
            "Unsupported shortlist imbalance strategy."
        )

        prepared, cache_hit = self.prepare_datasets(

            training,

            validation,

            pipeline_id
        )

        # Imbalance handling is applied only to training.

        balanced = prepare_training_data(

            prepared["X_train"],

            training["y"],

            strategy=imbalance_strategy,

            random_state=RANDOM_STATE
        )

        require(
            len(balanced["y"]) == 4515,
            "Unexpected training resampling."
        )

        require(
            np.array_equal(
                balanced["y"],
                training["y"]
            ),
            "Training targets changed."
        )

        if imbalance_strategy == "balanced_weights":

            weights = balanced["sample_weight"]

            require(
                weights is not None,
                "Missing balanced sample weights."
            )

            require(
                np.isfinite(weights).all()
                and np.all(weights > 0),
                "Invalid sample weights."
            )

            require(
                len(weights) == 4515,
                "Sample weight count mismatch."
            )

        # Reuse the existing classifier builder.

        classifier = build_classifier(

            family,

            specification
        )

        # Check resolved historical parameters when available.

        expected_parameters = specification.get(
            "resolved_classifier_parameters",
            {}
        )

        actual_parameters = classifier.get_params(
            deep=False
        )

        for name, expected in expected_parameters.items():

            require(
                name in actual_parameters,
                f"Missing classifier parameter: {name}"
            )

            actual = actual_parameters[name]

            if expected == "nan":

                require(
                    isinstance(actual, (float, np.floating))
                    and np.isnan(actual),
                    f"Parameter mismatch: {name}"
                )

            else:

                require(
                    actual == expected,
                    f"Parameter mismatch: {name}"
                )

        # Limit native numerical-library threads.

        with threadpool_limits(
            limits=MAXIMUM_THREADS
        ):

            start = time.perf_counter()

            if balanced["sample_weight"] is None:

                classifier.fit(

                    balanced["X"],

                    balanced["y"]
                )

            else:

                classifier.fit(

                    balanced["X"],

                    balanced["y"],

                    sample_weight=balanced["sample_weight"]
                )

            fit_time = time.perf_counter() - start

            self.classifier_fits += 1

            # Predict only on eligible validation records.

            prediction_result = (
                self.evaluator.predict_with_abstention(

                    classifier,

                    prepared["X_validation"],

                    validation["available_features"]
                )
            )

        predictions = np.asarray(

            prediction_result["predictions"],

            dtype=np.int64
        )

        prediction_time = float(

            prediction_result[
                "prediction_time_seconds"
            ]
        )

        evaluation = self.evaluator.evaluate(

            validation["y"],

            predictions,

            validation["available_features"],

            fit_time_seconds=fit_time,

            prediction_time_seconds=prediction_time
        )

        metrics = self.evaluator.flatten_result(
            evaluation
        )

        predictions = np.asarray(

            evaluation["gated_predictions"],

            dtype=np.int64
        )

        # ----------------------------------------------------
        # Independent metric verification
        # ----------------------------------------------------

        independent = independent_metrics(

            validation["y"],

            predictions,

            self.class_count
        )

        for name, value in independent.items():

            require(
                np.isclose(

                    float(metrics[name]),

                    value,

                    rtol=1e-7,

                    atol=1e-9
                ),

                f"{experiment_id}: metric mismatch: {name}"
            )

        require(
            np.array_equal(

                predictions == -1,

                validation["available_features"] == 0
            ),

            "Validation abstention policy mismatch."
        )

        independent_matrix = confusion_matrix(

            validation["y"],

            predictions,

            labels=list(
                range(self.class_count)
            ) + [-1]

        )[:self.class_count, :]

        require(
            np.array_equal(

                independent_matrix,

                np.asarray(
                    evaluation["confusion_matrix"]
                )
            ),

            "Independent confusion matrix mismatch."
        )

        # ----------------------------------------------------
        # Validation predictions
        # ----------------------------------------------------

        prediction_names = np.asarray([

            self.class_names[value]

            if value >= 0

            else "Abstained"

            for value in predictions
        ])

        prediction_frame = pd.DataFrame({

            "experiment_id":
                experiment_id,

            "row_index":
                validation["metadata"][
                    "row_index"
                ].to_numpy(),

            "sha256":
                validation["metadata"][
                    "sha256"
                ].to_numpy(),

            "similarity_group_id":
                validation["groups"],

            "split":
                "validation",

            "actual_id":
                validation["y"],

            "actual_asana":
                validation["labels"],

            "predicted_id":
                predictions,

            "predicted_asana":
                prediction_names,

            "available_features":
                validation["available_features"],

            "abstained":
                predictions == -1,

            "correct":
                predictions == validation["y"]
        })

        # ----------------------------------------------------
        # Per-class evaluation
        # ----------------------------------------------------

        per_class = evaluation[
            "per_class_metrics"
        ].copy()

        per_class.insert(

            0,

            "experiment_id",

            experiment_id
        )

        # ----------------------------------------------------
        # Selected feature report
        # ----------------------------------------------------

        selected_features = pd.DataFrame({

            "experiment_id":
                experiment_id,

            "pipeline_id":
                pipeline_id,

            "feature_index":
                np.arange(
                    len(prepared["feature_names"])
                ),

            "feature_name":
                prepared["feature_names"]
        })

        # ----------------------------------------------------
        # Summary
        # ----------------------------------------------------

        summary = {

            "experiment_id":
                experiment_id,

            "family":
                family,

            "model_name":
                specification["model_name"],

            "pipeline_id":
                pipeline_id,

            "imbalance_strategy":
                imbalance_strategy,

            "predictor_count":
                len(prepared["feature_names"]),

            "shortlist_rank":
                int(cv_record["shortlist_rank"]),

            "cv_macro_f1_mean":
                float(cv_record["cv_macro_f1_mean"]),

            "cv_macro_f1_std":
                float(cv_record["cv_macro_f1_std"]),

            "cv_balanced_accuracy_mean":

                float(
                    cv_record[
                        "cv_balanced_accuracy_mean"
                    ]
                ),

            "training_records":
                len(training["y"]),

            "validation_records":
                len(validation["y"]),

            "classifier_fits":
                1,

            "preprocessing_cache_hit":
                cache_hit,

            "preprocessing_time_seconds":

                0.0 if cache_hit

                else prepared[
                    "preprocessing_time_seconds"
                ],

            "fit_time_seconds":
                fit_time,

            "prediction_time_seconds":
                prediction_time,

            "group_leakage":
                0,

            **metrics
        }

        summary["validation_cv_macro_f1_difference"] = (

            summary["full_macro_f1"]

            - summary["cv_macro_f1_mean"]
        )

        summary["validation_cv_balanced_accuracy_difference"] = (

            summary["full_balanced_accuracy"]

            - summary["cv_balanced_accuracy_mean"]
        )

        summary["minimum_class_f1"] = float(
            per_class["f1"].min()
        )

        summary["minimum_class_recall"] = float(
            per_class["recall"].min()
        )

        print(

            f"[PASS] {experiment_id} | "

            f"Validation Macro F1: "
            f"{summary['full_macro_f1']:.6f} | "

            f"Accuracy: "
            f"{summary['full_accuracy']:.6f}"
        )

        # No permanent model is saved in Phase 10.12.

        return {

            "summary":
                summary,

            "predictions":
                prediction_frame,

            "per_class":
                per_class,

            "selected_features":
                selected_features,

            "confusion_matrix":
                np.asarray(
                    evaluation["confusion_matrix"]
                ),

            "normalized_confusion_matrix":
                np.asarray(
                    evaluation[
                        "normalized_confusion_matrix"
                    ]
                ),

            "resolved_classifier_parameters":
                actual_parameters
        }


# ============================================================
# 3. VALIDATION RANKING
# ============================================================

def rank_validation_candidates(frame):

    ranked = frame.sort_values(

        [

            "full_macro_f1",

            "full_balanced_accuracy",

            "predictor_count",

            "shortlist_rank",

            "experiment_id"
        ],

        ascending=[

            False,

            False,

            True,

            True,

            True
        ]

    ).reset_index(drop=True)

    ranked.insert(

        0,

        "validation_rank",

        np.arange(
            1,
            len(ranked) + 1
        )
    )

    return ranked
