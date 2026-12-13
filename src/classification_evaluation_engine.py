
"""
Phase 10.2 - Reusable Classification Evaluation Engine.

Supports multiclass asana recognition and future binary
posture correctness classification.

No classifier training is performed by this module.
"""

from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    matthews_corrcoef,
    confusion_matrix
)


ABSTENTION_LABEL = -1


# ============================================================
# 1. GENERAL VALIDATION
# ============================================================

def require(condition, message):

    if not bool(condition):
        raise ValueError(message)


def validate_integer_vector(values, name):

    values = np.asarray(values)

    require(
        values.ndim == 1,
        f"{name} must be one-dimensional."
    )

    require(
        np.issubdtype(values.dtype, np.integer),
        f"{name} must contain integer values."
    )

    return values.astype(
        np.int64,
        copy=False
    )


# ============================================================
# 2. CLASSIFICATION EVALUATION ENGINE
# ============================================================

class ClassificationEvaluationEngine:

    def __init__(
        self,
        class_names,
        minimum_available_features=1,
        maximum_available_features=125
    ):

        self.class_names = list(class_names)

        require(
            len(self.class_names) >= 2,
            "At least two classes are required."
        )

        require(
            len(set(self.class_names))
            == len(self.class_names),
            "Class names must be unique."
        )

        require(
            isinstance(
                minimum_available_features,
                (int, np.integer)
            ),
            "Minimum feature threshold must be integer."
        )

        require(
            1 <= minimum_available_features
            <= maximum_available_features,
            "Invalid feature availability threshold."
        )

        self.n_classes = len(
            self.class_names
        )

        self.labels = np.arange(
            self.n_classes,
            dtype=np.int64
        )

        self.minimum_available_features = (
            minimum_available_features
        )

        self.maximum_available_features = (
            maximum_available_features
        )

    # ========================================================
    # 3. VALIDATE TARGETS AND PREDICTIONS
    # ========================================================

    def validate_inputs(
        self,
        y_true,
        y_pred,
        allow_abstention=False
    ):

        y_true = validate_integer_vector(
            y_true,
            "y_true"
        )

        y_pred = validate_integer_vector(
            y_pred,
            "y_pred"
        )

        require(
            len(y_true) > 0,
            "Evaluation dataset cannot be empty."
        )

        require(
            len(y_true) == len(y_pred),
            "Target and prediction lengths differ."
        )

        require(
            np.isin(
                y_true,
                self.labels
            ).all(),
            "Unknown target class."
        )

        allowed = self.labels

        if allow_abstention:

            allowed = np.append(
                allowed,
                ABSTENTION_LABEL
            )

        require(
            np.isin(
                y_pred,
                allowed
            ).all(),
            "Unknown predicted class."
        )

        return y_true, y_pred

    # ========================================================
    # 4. FEATURE AVAILABILITY VALIDATION
    # ========================================================

    def validate_available_features(
        self,
        available_features,
        expected_records
    ):

        counts = validate_integer_vector(
            available_features,
            "available_features"
        )

        require(
            len(counts) == expected_records,
            "Feature availability length mismatch."
        )

        require(
            np.all(counts >= 0),
            "Negative feature count detected."
        )

        require(
            np.all(
                counts
                <= self.maximum_available_features
            ),
            "Feature count exceeds schema limit."
        )

        return counts

    # ========================================================
    # 5. ABSTENTION GATE
    # ========================================================

    def eligibility_mask(
        self,
        available_features
    ):

        counts = self.validate_available_features(
            available_features,
            len(available_features)
        )

        return (
            counts
            >= self.minimum_available_features
        )

    def apply_abstention(
        self,
        y_pred,
        available_features
    ):

        predictions = validate_integer_vector(
            y_pred,
            "y_pred"
        ).copy()

        require(
            np.isin(
                predictions,
                np.append(
                    self.labels,
                    ABSTENTION_LABEL
                )
            ).all(),
            "Invalid predicted class."
        )

        counts = self.validate_available_features(
            available_features,
            len(predictions)
        )

        eligible = self.eligibility_mask(
            counts
        )

        predictions[
            ~eligible
        ] = ABSTENTION_LABEL

        return predictions

    # ========================================================
    # 6. CORE CLASSIFICATION METRICS
    # ========================================================

    def calculate_metrics(
        self,
        y_true,
        y_pred
    ):

        y_true, y_pred = self.validate_inputs(
            y_true,
            y_pred,
            allow_abstention=True
        )

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=self.labels,
                average=None,
                zero_division=0
            )
        )

        present_classes = support > 0

        # Balanced accuracy averages recall over classes
        # represented in the evaluated cohort.

        balanced_accuracy = float(
            recall[present_classes].mean()
        )

        weighted_f1 = float(
            np.average(
                f1,
                weights=support
            )
        )

        return {

            "records": int(len(y_true)),

            "accuracy": float(
                accuracy_score(
                    y_true,
                    y_pred
                )
            ),

            "balanced_accuracy":
                balanced_accuracy,

            "macro_precision": float(
                precision.mean()
            ),

            "macro_recall": float(
                recall.mean()
            ),

            "macro_f1": float(
                f1.mean()
            ),

            "weighted_f1":
                weighted_f1,

            "matthews_correlation_coefficient":
                float(
                    matthews_corrcoef(
                        y_true,
                        y_pred
                    )
                ),

            "classes_present": int(
                present_classes.sum()
            ),

            "configured_classes":
                self.n_classes
        }

    # ========================================================
    # 7. PER-CLASS METRICS
    # ========================================================

    def calculate_per_class_metrics(
        self,
        y_true,
        y_pred
    ):

        y_true, y_pred = self.validate_inputs(
            y_true,
            y_pred,
            allow_abstention=True
        )

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=self.labels,
                average=None,
                zero_division=0
            )
        )

        rows = []

        for class_id, class_name in enumerate(
            self.class_names
        ):

            class_mask = (
                y_true == class_id
            )

            class_predictions = (
                y_pred[class_mask]
            )

            records = int(
                support[class_id]
            )

            covered = int(
                (
                    class_predictions
                    != ABSTENTION_LABEL
                ).sum()
            )

            abstained = records - covered

            coverage = (
                covered / records
                if records > 0
                else None
            )

            rows.append({

                "class_id": class_id,

                "class_name": class_name,

                "precision": float(
                    precision[class_id]
                ),

                "recall": float(
                    recall[class_id]
                ),

                "f1": float(
                    f1[class_id]
                ),

                "support": records,

                "covered_records": covered,

                "abstained_records": abstained,

                "coverage": coverage
            })

        return pd.DataFrame(rows)

    # ========================================================
    # 8. CONFUSION MATRIX
    # ========================================================

    def calculate_confusion_matrix(
        self,
        y_true,
        y_pred
    ):

        y_true, y_pred = self.validate_inputs(
            y_true,
            y_pred,
            allow_abstention=True
        )

        matrix_labels = np.append(
            self.labels,
            ABSTENTION_LABEL
        )

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=matrix_labels
        )

        # Remove the final actual-label row because
        # abstention is never a ground-truth class.

        matrix = matrix[
            :self.n_classes,
            :
        ]

        return pd.DataFrame(

            matrix,

            index=self.class_names,

            columns=(
                self.class_names
                + ["Abstained"]
            )
        )

    def normalize_confusion_matrix(
        self,
        matrix
    ):

        values = matrix.to_numpy(
            dtype=float
        )

        totals = values.sum(
            axis=1,
            keepdims=True
        )

        normalized = np.divide(

            values,

            totals,

            out=np.zeros_like(values),

            where=totals != 0
        )

        return pd.DataFrame(

            normalized,

            index=matrix.index,

            columns=matrix.columns
        )

    # ========================================================
    # 9. COMPLETE EVALUATION
    # ========================================================

    def evaluate(
        self,
        y_true,
        y_pred,
        available_features,
        fit_time_seconds=None,
        prediction_time_seconds=None
    ):

        y_true, y_pred = self.validate_inputs(
            y_true,
            y_pred,
            allow_abstention=True
        )

        counts = self.validate_available_features(
            available_features,
            len(y_true)
        )

        gated_predictions = self.apply_abstention(
            y_pred,
            counts
        )

        covered_mask = (
            gated_predictions
            != ABSTENTION_LABEL
        )

        total_records = len(y_true)

        covered_records = int(
            covered_mask.sum()
        )

        abstained_records = (
            total_records
            - covered_records
        )

        full_metrics = self.calculate_metrics(
            y_true,
            gated_predictions
        )

        if covered_records > 0:

            covered_metrics = (
                self.calculate_metrics(
                    y_true[covered_mask],
                    gated_predictions[
                        covered_mask
                    ]
                )
            )

        else:

            covered_metrics = None

        per_class = (
            self.calculate_per_class_metrics(
                y_true,
                gated_predictions
            )
        )

        matrix = (
            self.calculate_confusion_matrix(
                y_true,
                gated_predictions
            )
        )

        normalized_matrix = (
            self.normalize_confusion_matrix(
                matrix
            )
        )

        coverage = (
            covered_records / total_records
        )

        for name, value in [

            (
                "fit_time_seconds",
                fit_time_seconds
            ),

            (
                "prediction_time_seconds",
                prediction_time_seconds
            )
        ]:

            if value is not None:

                require(
                    np.isfinite(value)
                    and value >= 0,
                    f"Invalid timing value: {name}"
                )

        milliseconds_per_record = None

        if (
            prediction_time_seconds is not None
            and covered_records > 0
        ):

            milliseconds_per_record = (
                prediction_time_seconds
                * 1000
                / covered_records
            )

        return {

            "full_cohort_metrics":
                full_metrics,

            "covered_record_metrics":
                covered_metrics,

            "total_records":
                total_records,

            "covered_records":
                covered_records,

            "abstained_records":
                abstained_records,

            "prediction_coverage":
                float(coverage),

            "abstention_rate":
                float(1.0 - coverage),

            "zero_feature_records": int(
                (counts == 0).sum()
            ),

            "minimum_available_features":
                self.minimum_available_features,

            "per_class_metrics":
                per_class,

            "confusion_matrix":
                matrix,

            "normalized_confusion_matrix":
                normalized_matrix,

            "gated_predictions":
                gated_predictions,

            "covered_mask":
                covered_mask,

            "fit_time_seconds":
                fit_time_seconds,

            "prediction_time_seconds":
                prediction_time_seconds,

            "prediction_ms_per_covered_record":
                milliseconds_per_record
        }

    # ========================================================
    # 10. TIMED MODEL PREDICTION
    # ========================================================

    def predict_with_abstention(
        self,
        estimator,
        X,
        available_features
    ):

        require(
            len(X) > 0,
            "Prediction input cannot be empty."
        )

        counts = self.validate_available_features(
            available_features,
            len(X)
        )

        eligible = self.eligibility_mask(
            counts
        )

        predictions = np.full(

            len(X),

            ABSTENTION_LABEL,

            dtype=np.int64
        )

        elapsed = 0.0

        if eligible.any():

            start = perf_counter()

            if isinstance(X, pd.DataFrame):

                eligible_X = X.iloc[
                    np.flatnonzero(eligible)
                ]

            else:

                eligible_X = np.asarray(X)[
                    eligible
                ]

            raw_predictions = estimator.predict(
                eligible_X
            )

            elapsed = (
                perf_counter() - start
            )

            raw_predictions = (
                validate_integer_vector(
                    raw_predictions,
                    "estimator predictions"
                )
            )

            require(
                len(raw_predictions)
                == int(eligible.sum()),
                "Estimator returned wrong prediction count."
            )

            require(
                np.isin(
                    raw_predictions,
                    self.labels
                ).all(),
                "Estimator returned unknown class."
            )

            predictions[
                eligible
            ] = raw_predictions

        return {

            "predictions": predictions,

            "eligible_mask": eligible,

            "prediction_time_seconds":
                float(elapsed),

            "classifier_prediction_calls":
                int(eligible.any())
        }

    # ========================================================
    # 11. FLATTEN EVALUATION RESULTS
    # ========================================================

    def flatten_result(
        self,
        result,
        metadata=None
    ):

        row = dict(
            metadata or {}
        )

        for name, value in result[
            "full_cohort_metrics"
        ].items():

            row[
                f"full_{name}"
            ] = value

        covered = result[
            "covered_record_metrics"
        ]

        for name in result[
            "full_cohort_metrics"
        ]:

            row[
                f"covered_{name}"
            ] = (

                covered[name]

                if covered is not None

                else None
            )

        for name in [

            "total_records",

            "covered_records",

            "abstained_records",

            "prediction_coverage",

            "abstention_rate",

            "zero_feature_records",

            "fit_time_seconds",

            "prediction_time_seconds",

            "prediction_ms_per_covered_record"
        ]:

            row[name] = result[name]

        return row

    # ========================================================
    # 12. CROSS-VALIDATION AGGREGATION
    # ========================================================

    def aggregate_cv_results(
        self,
        fold_results
    ):

        require(
            len(fold_results) >= 2,
            "At least two CV folds are required."
        )

        frame = pd.DataFrame([

            self.flatten_result(result)

            for result in fold_results
        ])

        metric_names = [

            "full_accuracy",

            "full_balanced_accuracy",

            "full_macro_precision",

            "full_macro_recall",

            "full_macro_f1",

            "full_weighted_f1",

            "full_matthews_correlation_coefficient",

            "covered_accuracy",

            "covered_balanced_accuracy",

            "covered_macro_f1",

            "prediction_coverage",

            "abstention_rate",

            "fit_time_seconds",

            "prediction_time_seconds",

            "prediction_ms_per_covered_record"
        ]

        rows = []

        for metric in metric_names:

            values = pd.to_numeric(
                frame[metric],
                errors="coerce"
            ).dropna()

            rows.append({

                "metric": metric,

                "folds_available":
                    int(len(values)),

                "mean": (
                    float(values.mean())
                    if len(values) > 0
                    else None
                ),

                "std": (
                    float(values.std(ddof=1))
                    if len(values) > 1
                    else None
                ),

                "minimum": (
                    float(values.min())
                    if len(values) > 0
                    else None
                ),

                "maximum": (
                    float(values.max())
                    if len(values) > 0
                    else None
                )
            })

        return pd.DataFrame(rows)


# ============================================================
# 13. OUT-OF-FOLD PREDICTION COLLECTOR
# ============================================================

class OutOfFoldPredictionCollector:

    def __init__(
        self,
        n_records,
        n_classes
    ):

        require(
            n_records > 0,
            "Invalid record count."
        )

        require(
            n_classes >= 2,
            "Invalid class count."
        )

        self.n_records = n_records

        self.n_classes = n_classes

        self.predictions = np.full(
            n_records,
            -2,
            dtype=np.int64
        )

        self.assignment_counts = np.zeros(
            n_records,
            dtype=np.int64
        )

        self.fold_ids = np.full(
            n_records,
            -1,
            dtype=np.int64
        )

    def add_fold(
        self,
        fold_id,
        indices,
        predictions
    ):

        indices = validate_integer_vector(
            indices,
            "OOF indices"
        )

        predictions = validate_integer_vector(
            predictions,
            "OOF predictions"
        )

        require(
            isinstance(
                fold_id,
                (int, np.integer)
            ) and fold_id > 0,
            "Invalid fold ID."
        )

        require(
            len(indices) > 0,
            "Empty OOF fold."
        )

        require(
            len(indices) == len(predictions),
            "OOF length mismatch."
        )

        require(
            len(np.unique(indices))
            == len(indices),
            "Duplicate indices within fold."
        )

        require(
            np.all(indices >= 0)
            and np.all(
                indices < self.n_records
            ),
            "OOF index out of range."
        )

        require(
            np.all(
                self.assignment_counts[
                    indices
                ] == 0
            ),
            "OOF record assigned more than once."
        )

        allowed = np.arange(
            -1,
            self.n_classes
        )

        require(
            np.isin(
                predictions,
                allowed
            ).all(),
            "Invalid OOF predicted class."
        )

        self.predictions[
            indices
        ] = predictions

        self.fold_ids[
            indices
        ] = fold_id

        self.assignment_counts[
            indices
        ] += 1

    def finalize(self):

        require(
            np.all(
                self.assignment_counts == 1
            ),
            "OOF predictions are incomplete."
        )

        return {

            "predictions":
                self.predictions.copy(),

            "fold_ids":
                self.fold_ids.copy(),

            "assignment_counts":
                self.assignment_counts.copy(),

            "records":
                self.n_records
        }


# ============================================================
# 14. TIMED CLASSIFIER FITTING UTILITY
# ============================================================

def fit_classifier_timed(
    estimator,
    X,
    y,
    sample_weight=None
):

    start = perf_counter()

    if sample_weight is None:

        estimator.fit(
            X,
            y
        )

    else:

        estimator.fit(
            X,
            y,
            sample_weight=sample_weight
        )

    elapsed = (
        perf_counter() - start
    )

    return estimator, float(elapsed)
