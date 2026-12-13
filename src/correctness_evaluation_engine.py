
"""
Phase 11.2: Binary correctness classification evaluation.

Supports:
- Wrong = 0, Right = 1, Abstained = -1
- Full-cohort and covered-record metrics
- False acceptance and rejection rates
- Per-asana evaluation
- Optional ROC AUC and average precision
- Frozen-fold OOF prediction collection
- Feature-availability-based abstention

No classifier training is performed.
"""

import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef
)

from threadpoolctl import threadpool_limits

from correctness_training_config import (
    CLASS_NAMES,
    SUPPORTED_ASANAS,
    REFERENCE_ONLY_ASANAS,
    MINIMUM_AVAILABLE_FEATURES,
    N_GEOMETRIC_FEATURES,
    N_JOBS
)


WRONG_LABEL = 0
RIGHT_LABEL = 1
ABSTENTION_LABEL = -1
UNASSIGNED_LABEL = -2


def require(condition, message):

    if not condition:
        raise ValueError(message)


def safe_divide(numerator, denominator):

    if denominator == 0:
        return 0.0

    return float(numerator / denominator)


def validate_integer_vector(values, name):

    array = np.asarray(values)

    require(
        array.ndim == 1,
        f"{name} must be one-dimensional."
    )

    require(
        np.issubdtype(array.dtype, np.number),
        f"{name} must contain numeric values."
    )

    require(
        np.isfinite(array).all(),
        f"{name} contains non-finite values."
    )

    require(
        np.equal(array, np.floor(array)).all(),
        f"{name} must contain integer values."
    )

    return array.astype(np.int64)


class CorrectnessEvaluationEngine:

    def __init__(
        self,
        minimum_available_features=MINIMUM_AVAILABLE_FEATURES,
        maximum_available_features=N_GEOMETRIC_FEATURES
    ):

        require(
            1 <= minimum_available_features
            <= maximum_available_features,
            "Invalid feature availability threshold."
        )

        self.class_names = list(CLASS_NAMES)

        self.minimum_available_features = (
            minimum_available_features
        )

        self.maximum_available_features = (
            maximum_available_features
        )

        self.supported_asanas = list(
            SUPPORTED_ASANAS
        )

    # ========================================================
    # INPUT VALIDATION
    # ========================================================

    def validate_inputs(self, y_true, y_pred):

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
            "Evaluation dataset is empty."
        )

        require(
            len(y_true) == len(y_pred),
            "Target and prediction lengths differ."
        )

        require(
            np.isin(y_true, [0, 1]).all(),
            "Actual targets must be Wrong=0 or Right=1."
        )

        require(
            np.isin(y_pred, [-1, 0, 1]).all(),
            "Predictions must be -1, 0 or 1."
        )

        return y_true, y_pred

    def validate_available_features(
        self,
        available_features,
        expected_records=None
    ):

        available = validate_integer_vector(
            available_features,
            "available_features"
        )

        if expected_records is not None:

            require(
                len(available) == expected_records,
                "Feature availability length mismatch."
            )

        require(
            (
                (available >= 0)
                &
                (
                    available
                    <= self.maximum_available_features
                )
            ).all(),
            "Feature availability outside valid range."
        )

        return available

    def validate_asana_names(
        self,
        asana_names,
        expected_records
    ):

        names = np.asarray(
            asana_names,
            dtype=object
        )

        require(
            names.ndim == 1,
            "Asana names must be one-dimensional."
        )

        require(
            len(names) == expected_records,
            "Asana name length mismatch."
        )

        require(
            not pd.isna(names).any(),
            "Missing asana names."
        )

        require(
            np.isin(
                names,
                self.supported_asanas
            ).all(),
            "Unsupported supervised correctness asana."
        )

        return names

    # ========================================================
    # ABSTENTION
    # ========================================================

    def eligibility_mask(self, available_features):

        available = self.validate_available_features(
            available_features
        )

        return (
            available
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
            np.isin(predictions, [-1, 0, 1]).all(),
            "Invalid prediction values."
        )

        available = self.validate_available_features(
            available_features,
            len(predictions)
        )

        predictions[
            available < self.minimum_available_features
        ] = ABSTENTION_LABEL

        return predictions

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    def calculate_confusion_matrix(
        self,
        y_true,
        y_pred
    ):

        y_true, y_pred = self.validate_inputs(
            y_true,
            y_pred
        )

        matrix = np.zeros(
            (2, 3),
            dtype=np.int64
        )

        prediction_columns = {
            0: 0,
            1: 1,
            -1: 2
        }

        for actual in [0, 1]:

            for predicted, column in (
                prediction_columns.items()
            ):

                matrix[actual, column] = int(
                    np.sum(
                        (y_true == actual)
                        &
                        (y_pred == predicted)
                    )
                )

        return matrix

    @staticmethod
    def normalize_confusion_matrix(matrix):

        matrix = np.asarray(
            matrix,
            dtype=float
        )

        require(
            matrix.shape == (2, 3),
            "Expected a 2 x 3 confusion matrix."
        )

        totals = matrix.sum(
            axis=1,
            keepdims=True
        )

        return np.divide(

            matrix,

            totals,

            out=np.zeros_like(matrix),

            where=totals != 0

        )

    # ========================================================
    # BINARY METRICS
    # ========================================================

    def calculate_metrics(
        self,
        y_true,
        y_pred
    ):

        y_true, y_pred = self.validate_inputs(
            y_true,
            y_pred
        )

        matrix = self.calculate_confusion_matrix(
            y_true,
            y_pred
        )

        tn, fp, aw = [
            int(value) for value in matrix[0]
        ]

        fn, tp, ar = [
            int(value) for value in matrix[1]
        ]

        records = len(y_true)

        wrong_support = tn + fp + aw

        right_support = tp + fn + ar

        covered_records = tn + fp + fn + tp

        abstained_records = aw + ar

        wrong_precision = safe_divide(
            tn,
            tn + fn
        )

        wrong_recall = safe_divide(
            tn,
            wrong_support
        )

        right_precision = safe_divide(
            tp,
            tp + fp
        )

        right_recall = safe_divide(
            tp,
            right_support
        )

        wrong_f1 = safe_divide(

            2 * wrong_precision * wrong_recall,

            wrong_precision + wrong_recall

        )

        right_f1 = safe_divide(

            2 * right_precision * right_recall,

            right_precision + right_recall

        )

        # Fixed two-class macro averaging.
        macro_f1 = (
            wrong_f1 + right_f1
        ) / 2

        macro_precision = (
            wrong_precision + right_precision
        ) / 2

        macro_recall = (
            wrong_recall + right_recall
        ) / 2

        # Balanced accuracy averages recall over
        # classes actually present in the cohort.
        present_recalls = []

        if wrong_support > 0:
            present_recalls.append(wrong_recall)

        if right_support > 0:
            present_recalls.append(right_recall)

        balanced_accuracy = float(
            np.mean(present_recalls)
        )

        weighted_f1 = safe_divide(

            wrong_f1 * wrong_support
            + right_f1 * right_support,

            records

        )

        # Binary MCC is reported only for a cohort
        # containing predictions in {0, 1}.
        if abstained_records == 0:

            mcc = float(
                matthews_corrcoef(
                    y_true,
                    y_pred
                )
            )

        else:

            mcc = None

        return {

            "records": records,

            "accuracy":
                safe_divide(tn + tp, records),

            "balanced_accuracy":
                balanced_accuracy,

            "macro_precision":
                macro_precision,

            "macro_recall":
                macro_recall,

            "macro_f1":
                macro_f1,

            "weighted_f1":
                weighted_f1,

            "wrong_precision":
                wrong_precision,

            "wrong_recall":
                wrong_recall,

            "wrong_f1":
                wrong_f1,

            "right_precision":
                right_precision,

            "right_recall":
                right_recall,

            "right_f1":
                right_f1,

            "false_acceptance_rate":
                safe_divide(fp, wrong_support),

            "false_rejection_rate":
                safe_divide(fn, right_support),

            "wrong_abstention_rate":
                safe_divide(aw, wrong_support),

            "right_abstention_rate":
                safe_divide(ar, right_support),

            "prediction_coverage":
                safe_divide(
                    covered_records,
                    records
                ),

            "abstention_rate":
                safe_divide(
                    abstained_records,
                    records
                ),

            "wrong_support": wrong_support,

            "right_support": right_support,

            "true_negative": tn,

            "false_positive": fp,

            "false_negative": fn,

            "true_positive": tp,

            "wrong_abstained": aw,

            "right_abstained": ar,

            "covered_records": covered_records,

            "abstained_records": abstained_records,

            "classes_present":
                int(wrong_support > 0)
                + int(right_support > 0),

            "matthews_correlation_coefficient": mcc

        }

    # ========================================================
    # OPTIONAL SCORE-BASED METRICS
    # ========================================================

    def calculate_score_metrics(
        self,
        y_true,
        y_pred,
        right_scores=None,
        score_type="probability"
    ):

        result = {

            "score_type": None,

            "roc_auc": None,

            "average_precision": None,

            "score_records": 0,

            "score_coverage": 0.0

        }

        if right_scores is None:

            return result

        require(
            score_type in {
                "probability",
                "decision_function"
            },
            "Unsupported score type."
        )

        scores = np.asarray(
            right_scores,
            dtype=float
        )

        require(
            scores.ndim == 1,
            "Right scores must be one-dimensional."
        )

        require(
            len(scores) == len(y_true),
            "Right score length mismatch."
        )

        require(
            not np.isinf(scores).any(),
            "Infinite classification scores."
        )

        finite = np.isfinite(scores)

        if score_type == "probability":

            require(
                (
                    (scores[finite] >= 0)
                    &
                    (scores[finite] <= 1)
                ).all(),
                "Probability scores must be in [0, 1]."
            )

        valid = (
            (y_pred != ABSTENTION_LABEL)
            & finite
        )

        result["score_type"] = score_type

        result["score_records"] = int(
            valid.sum()
        )

        result["score_coverage"] = safe_divide(
            valid.sum(),
            len(y_true)
        )

        if (
            valid.any()
            and len(np.unique(y_true[valid])) == 2
        ):

            result["roc_auc"] = float(
                roc_auc_score(
                    y_true[valid],
                    scores[valid]
                )
            )

            result["average_precision"] = float(
                average_precision_score(
                    y_true[valid],
                    scores[valid]
                )
            )

        return result

    # ========================================================
    # COMPLETE EVALUATION
    # ========================================================

    def evaluate(
        self,
        y_true,
        y_pred,
        available_features,
        asana_names=None,
        right_scores=None,
        score_type="probability",
        fit_time_seconds=None,
        prediction_time_seconds=None
    ):

        y_true, y_pred = self.validate_inputs(
            y_true,
            y_pred
        )

        available = self.validate_available_features(
            available_features,
            len(y_true)
        )

        gated_predictions = self.apply_abstention(
            y_pred,
            available
        )

        covered = (
            gated_predictions != ABSTENTION_LABEL
        )

        full_metrics = self.calculate_metrics(
            y_true,
            gated_predictions
        )

        if covered.any():

            covered_metrics = self.calculate_metrics(

                y_true[covered],

                gated_predictions[covered]

            )

        else:

            covered_metrics = None

        matrix = self.calculate_confusion_matrix(
            y_true,
            gated_predictions
        )

        per_class = pd.DataFrame([

            {

                "class_id": 0,

                "class_name": "Wrong",

                "precision":
                    full_metrics["wrong_precision"],

                "recall":
                    full_metrics["wrong_recall"],

                "f1":
                    full_metrics["wrong_f1"],

                "support":
                    full_metrics["wrong_support"],

                "abstained_records":
                    full_metrics["wrong_abstained"],

                "covered_records":
                    full_metrics["wrong_support"]
                    - full_metrics["wrong_abstained"],

                "coverage":
                    safe_divide(

                        full_metrics["wrong_support"]
                        - full_metrics["wrong_abstained"],

                        full_metrics["wrong_support"]

                    )

            },

            {

                "class_id": 1,

                "class_name": "Right",

                "precision":
                    full_metrics["right_precision"],

                "recall":
                    full_metrics["right_recall"],

                "f1":
                    full_metrics["right_f1"],

                "support":
                    full_metrics["right_support"],

                "abstained_records":
                    full_metrics["right_abstained"],

                "covered_records":
                    full_metrics["right_support"]
                    - full_metrics["right_abstained"],

                "coverage":
                    safe_divide(

                        full_metrics["right_support"]
                        - full_metrics["right_abstained"],

                        full_metrics["right_support"]

                    )

            }

        ])

        per_asana = pd.DataFrame()

        if asana_names is not None:

            names = self.validate_asana_names(
                asana_names,
                len(y_true)
            )

            rows = []

            for asana in self.supported_asanas:

                mask = names == asana

                if not mask.any():
                    continue

                local = self.calculate_metrics(

                    y_true[mask],

                    gated_predictions[mask]

                )

                local_covered = mask & covered

                row = {

                    "asana_name": asana,

                    **{
                        f"full_{key}": value

                        for key, value
                        in local.items()
                    }

                }

                if local_covered.any():

                    local_metrics = (
                        self.calculate_metrics(

                            y_true[local_covered],

                            gated_predictions[
                                local_covered
                            ]

                        )
                    )

                    row.update({

                        f"covered_{key}": value

                        for key, value
                        in local_metrics.items()

                    })

                else:

                    row.update({

                        f"covered_{key}": None

                        for key in local

                    })

                rows.append(row)

            per_asana = pd.DataFrame(rows)

        score_metrics = self.calculate_score_metrics(

            y_true,

            gated_predictions,

            right_scores,

            score_type

        )

        for name, value in [

            ("fit_time_seconds", fit_time_seconds),

            (
                "prediction_time_seconds",
                prediction_time_seconds
            )

        ]:

            if value is not None:

                require(
                    np.isfinite(value) and value >= 0,
                    f"Invalid {name}."
                )

        latency = None

        if (
            prediction_time_seconds is not None
            and covered.any()
        ):

            latency = float(

                prediction_time_seconds * 1000

                / covered.sum()

            )

        return {

            "full_cohort_metrics": full_metrics,

            "covered_record_metrics": covered_metrics,

            "score_metrics": score_metrics,

            "per_class_metrics": per_class,

            "per_asana_metrics": per_asana,

            "confusion_matrix": matrix,

            "normalized_confusion_matrix":
                self.normalize_confusion_matrix(matrix),

            "gated_predictions": gated_predictions,

            "covered_mask": covered,

            "total_records": len(y_true),

            "covered_records": int(covered.sum()),

            "abstained_records":
                int((~covered).sum()),

            "prediction_coverage":
                float(covered.mean()),

            "abstention_rate":
                float((~covered).mean()),

            "zero_feature_records":
                int(np.sum(available == 0)),

            "minimum_available_features":
                self.minimum_available_features,

            "fit_time_seconds":
                fit_time_seconds,

            "prediction_time_seconds":
                prediction_time_seconds,

            "prediction_ms_per_covered_record":
                latency

        }

    # ========================================================
    # INFERENCE WITH ABSTENTION
    # ========================================================

    def predict_with_abstention(
        self,
        estimator,
        X,
        available_features,
        include_scores=False
    ):

        X = np.asarray(X)

        require(
            X.ndim == 2,
            "Expected a two-dimensional feature matrix."
        )

        require(
            len(X) > 0,
            "Prediction matrix is empty."
        )

        available = self.validate_available_features(
            available_features,
            len(X)
        )

        eligible = self.eligibility_mask(
            available
        )

        predictions = np.full(

            len(X),

            ABSTENTION_LABEL,

            dtype=np.int64

        )

        right_scores = np.full(
            len(X),
            np.nan,
            dtype=float
        )

        score_type = None

        prediction_calls = 0

        score_calls = 0

        start = time.perf_counter()

        if eligible.any():

            with threadpool_limits(limits=N_JOBS):

                predicted = estimator.predict(
                    X[eligible]
                )

                predicted = validate_integer_vector(
                    predicted,
                    "estimator predictions"
                )

                require(
                    len(predicted) == int(eligible.sum()),
                    "Estimator prediction length mismatch."
                )

                require(
                    np.isin(predicted, [0, 1]).all(),
                    "Estimator returned invalid targets."
                )

                predictions[eligible] = predicted

                prediction_calls += 1

                if include_scores:

                    classes = np.asarray(
                        estimator.classes_
                    )

                    require(
                        set(classes.tolist()) == {0, 1},
                        "Unexpected estimator class encoding."
                    )

                    if hasattr(
                        estimator,
                        "predict_proba"
                    ):

                        probabilities = (
                            estimator.predict_proba(
                                X[eligible]
                            )
                        )

                        probabilities = np.asarray(
                            probabilities,
                            dtype=float
                        )

                        require(
                            probabilities.shape
                            == (int(eligible.sum()), 2),
                            "Invalid probability dimensions."
                        )

                        require(
                            np.isfinite(probabilities).all(),
                            "Non-finite probabilities."
                        )

                        require(
                            (
                                (probabilities >= 0)
                                &
                                (probabilities <= 1)
                            ).all(),
                            "Invalid probability range."
                        )

                        require(
                            np.allclose(
                                probabilities.sum(axis=1),
                                1.0
                            ),
                            "Probabilities do not sum to one."
                        )

                        right_column = int(
                            np.flatnonzero(
                                classes == 1
                            )[0]
                        )

                        right_scores[eligible] = (
                            probabilities[:, right_column]
                        )

                        score_type = "probability"

                        score_calls += 1

                    elif hasattr(
                        estimator,
                        "decision_function"
                    ):

                        scores = np.asarray(

                            estimator.decision_function(
                                X[eligible]
                            ),

                            dtype=float

                        )

                        require(
                            scores.ndim == 1,
                            "Expected binary decision scores."
                        )

                        require(
                            len(scores)
                            == int(eligible.sum()),
                            "Decision score length mismatch."
                        )

                        require(
                            np.isfinite(scores).all(),
                            "Non-finite decision scores."
                        )

                        # Binary decision scores correspond
                        # to classes_[1].
                        if classes[1] != RIGHT_LABEL:

                            scores = -scores

                        right_scores[eligible] = scores

                        score_type = "decision_function"

                        score_calls += 1

        elapsed = time.perf_counter() - start

        return {

            "predictions": predictions,

            "eligible_mask": eligible,

            "right_scores":
                right_scores
                if score_type is not None
                else None,

            "score_type": score_type,

            "prediction_time_seconds":
                float(elapsed),

            "classifier_prediction_calls":
                prediction_calls,

            "classifier_score_calls":
                score_calls

        }

    # ========================================================
    # FLATTEN RESULTS FOR EXPERIMENT REPORTS
    # ========================================================

    @staticmethod
    def flatten_result(
        result,
        metadata=None
    ):

        row = dict(metadata or {})

        full = result["full_cohort_metrics"]

        covered = result["covered_record_metrics"]

        row.update({

            f"full_{key}": value

            for key, value in full.items()

        })

        row.update({

            f"covered_{key}":

                covered.get(key)
                if covered is not None
                else None

            for key in full

        })

        for key in [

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

            row[key] = result[key]

        row.update({

            f"score_{key}": value

            for key, value
            in result["score_metrics"].items()

        })

        return row

    # ========================================================
    # CROSS-VALIDATION AGGREGATION
    # ========================================================

    @staticmethod
    def aggregate_cv_results(fold_results):

        require(
            len(fold_results) > 0,
            "No fold results supplied."
        )

        rows = []

        for result in fold_results:

            if "full_cohort_metrics" in result:

                rows.append(
                    CorrectnessEvaluationEngine
                    .flatten_result(result)
                )

            else:

                rows.append(dict(result))

        frame = pd.DataFrame(rows)

        metric_names = [

            "full_accuracy",

            "full_balanced_accuracy",

            "full_macro_f1",

            "full_weighted_f1",

            "full_wrong_recall",

            "full_wrong_precision",

            "full_wrong_f1",

            "full_right_recall",

            "full_right_precision",

            "full_right_f1",

            "full_false_acceptance_rate",

            "full_false_rejection_rate",

            "full_wrong_abstention_rate",

            "full_right_abstention_rate",

            "covered_accuracy",

            "covered_balanced_accuracy",

            "covered_macro_f1",

            "covered_wrong_recall",

            "covered_false_acceptance_rate",

            "prediction_coverage",

            "abstention_rate",

            "score_roc_auc",

            "score_average_precision",

            "fit_time_seconds",

            "prediction_time_seconds"

        ]

        aggregate_rows = []

        for metric in metric_names:

            if metric not in frame:
                continue

            values = pd.to_numeric(

                frame[metric],

                errors="coerce"

            ).dropna()

            values = values[
                np.isfinite(values)
            ]

            aggregate_rows.append({

                "metric": metric,

                "folds_available": len(values),

                "mean":
                    float(values.mean())
                    if len(values) else None,

                "std":
                    float(values.std(ddof=1))
                    if len(values) > 1 else None,

                "minimum":
                    float(values.min())
                    if len(values) else None,

                "maximum":
                    float(values.max())
                    if len(values) else None

            })

        return pd.DataFrame(aggregate_rows)


# ============================================================
# OUT-OF-FOLD PREDICTION COLLECTOR
# ============================================================

class CorrectnessOOFCollector:

    def __init__(
        self,
        n_records,
        expected_folds=None
    ):

        require(
            n_records > 0,
            "OOF collector requires records."
        )

        self.n_records = int(n_records)

        self.predictions = np.full(

            self.n_records,

            UNASSIGNED_LABEL,

            dtype=np.int64

        )

        self.assignment_counts = np.zeros(
            self.n_records,
            dtype=np.int64
        )

        self.fold_ids = np.full(
            self.n_records,
            -1,
            dtype=np.int64
        )

        self.right_scores = np.full(
            self.n_records,
            np.nan,
            dtype=float
        )

        self.expected_folds = None

        if expected_folds is not None:

            folds = validate_integer_vector(
                expected_folds,
                "expected_folds"
            )

            require(
                len(folds) == self.n_records,
                "Expected fold length mismatch."
            )

            require(
                (folds > 0).all(),
                "Invalid frozen fold identities."
            )

            self.expected_folds = folds.copy()

    def add_fold(
        self,
        fold,
        eval_indices,
        predictions,
        right_scores=None
    ):

        indices = validate_integer_vector(
            eval_indices,
            "eval_indices"
        )

        predictions = validate_integer_vector(
            predictions,
            "predictions"
        )

        require(
            len(indices) > 0,
            "Empty held-out fold."
        )

        require(
            len(indices) == len(predictions),
            "OOF prediction length mismatch."
        )

        require(
            np.isin(predictions, [-1, 0, 1]).all(),
            "Invalid OOF prediction labels."
        )

        require(
            len(np.unique(indices)) == len(indices),
            "Duplicate indices within fold."
        )

        require(
            (
                (indices >= 0)
                & (indices < self.n_records)
            ).all(),
            "OOF indices out of bounds."
        )

        require(
            self.assignment_counts[indices].eq(0).all()
            if isinstance(
                self.assignment_counts[indices],
                pd.Series
            )
            else np.all(
                self.assignment_counts[indices] == 0
            ),
            "Duplicate OOF assignment."
        )

        require(
            isinstance(fold, (int, np.integer))
            and fold > 0,
            "Invalid fold identity."
        )

        if self.expected_folds is not None:

            require(
                np.all(
                    self.expected_folds[indices] == fold
                ),
                "OOF assignment violates frozen folds."
            )

        scores = None

        if right_scores is not None:

            scores = np.asarray(
                right_scores,
                dtype=float
            ).copy()

            require(
                scores.shape == predictions.shape,
                "OOF score length mismatch."
            )

            require(
                not np.isinf(scores).any(),
                "Infinite OOF scores."
            )

            scores[
                predictions == ABSTENTION_LABEL
            ] = np.nan

        self.predictions[indices] = predictions

        self.assignment_counts[indices] += 1

        self.fold_ids[indices] = fold

        if scores is not None:

            self.right_scores[indices] = scores

    def finalize(self):

        require(
            np.all(self.assignment_counts == 1),
            "Incomplete OOF prediction assignments."
        )

        require(
            not np.any(
                self.predictions == UNASSIGNED_LABEL
            ),
            "Unassigned OOF predictions remain."
        )

        if self.expected_folds is not None:

            require(
                np.array_equal(
                    self.fold_ids,
                    self.expected_folds
                ),
                "Final OOF folds differ from frozen folds."
            )

        return {

            "predictions":
                self.predictions.copy(),

            "assignment_counts":
                self.assignment_counts.copy(),

            "fold_ids":
                self.fold_ids.copy(),

            "right_scores":
                self.right_scores.copy()

        }
