
"""
Phase 12.2: Probability Calibration Engine.

Lightweight temperature scaling for existing classifiers.
No classifier or preprocessing training.
"""

import numpy as np
import pandas as pd

from scipy.optimize import minimize_scalar
from scipy.special import softmax

from sklearn.metrics import (
    log_loss,
    accuracy_score,
    f1_score
)

from sklearn.model_selection import StratifiedGroupKFold


EPSILON = 1e-12
TEMPERATURE_BOUNDS = (0.25, 5.0)
RANDOM_STATE = 42
N_FOLDS = 3


def require(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


# ============================================================
# PROBABILITY VALIDATION
# ============================================================

def validate_probabilities(probabilities):

    p = np.asarray(probabilities, dtype=np.float64)

    require(
        p.ndim == 2 and p.shape[1] >= 2,
        "Invalid probability matrix dimensions."
    )

    require(
        not np.isinf(p).any(),
        "Infinite probabilities detected."
    )

    eligible = np.isfinite(p).all(axis=1)
    missing = np.isnan(p).all(axis=1)

    require(
        np.all(eligible | missing),
        "Partially missing probability rows detected."
    )

    valid = p[eligible]

    require(
        np.all((valid >= 0) & (valid <= 1)),
        "Probabilities outside [0, 1]."
    )

    require(
        np.allclose(
            valid.sum(axis=1),
            1.0,
            atol=1e-6
        ),
        "Probability normalization failed."
    )

    return p, eligible


# ============================================================
# TEMPERATURE SCALING
# ============================================================

def apply_temperature(probabilities, temperature):

    p, eligible = validate_probabilities(probabilities)

    temperature = float(temperature)

    require(
        np.isfinite(temperature) and temperature > 0,
        "Temperature must be positive and finite."
    )

    output = np.full_like(p, np.nan)

    if not eligible.any():
        return output

    if temperature == 1.0:
        output[eligible] = p[eligible]
        return output

    # Preserve exact zero probabilities.
    with np.errstate(divide="ignore"):
        logits = np.log(p[eligible])

    output[eligible] = softmax(
        logits / temperature,
        axis=1
    )

    require(
        np.array_equal(
            p[eligible].argmax(axis=1),
            output[eligible].argmax(axis=1)
        ),
        "Temperature scaling changed argmax predictions."
    )

    validate_probabilities(output)

    return output


# ============================================================
# TEMPERATURE OPTIMIZER
# ============================================================

class TemperatureScaler:

    def __init__(
        self,
        bounds=TEMPERATURE_BOUNDS,
        max_iterations=100
    ):

        self.bounds = tuple(bounds)
        self.max_iterations = int(max_iterations)
        self.temperature_ = None
        self.fitting_records_ = 0

    def fit(self, probabilities, targets):

        p, eligible = validate_probabilities(
            probabilities
        )

        y = np.asarray(
            targets,
            dtype=int
        ).reshape(-1)

        require(
            len(y) == len(p),
            "Target/probability alignment failed."
        )

        p = p[eligible]
        y = y[eligible]

        require(
            len(y) > 0,
            "No eligible calibration records."
        )

        require(
            np.all((y >= 0) & (y < p.shape[1])),
            "Invalid calibration targets."
        )

        labels = list(range(p.shape[1]))

        def objective(temperature):

            calibrated = apply_temperature(
                p,
                temperature
            )

            return float(
                log_loss(
                    y,
                    calibrated,
                    labels=labels
                )
            )

        result = minimize_scalar(
            objective,
            bounds=self.bounds,
            method="bounded",
            options={
                "maxiter": self.max_iterations,
                "xatol": 1e-5
            }
        )

        require(
            result.success,
            "Temperature optimization failed."
        )

        # Include identity transformation as a fallback.
        candidates = [
            (1.0, objective(1.0)),
            (float(result.x), float(result.fun))
        ]

        best_temperature, best_loss = min(
            candidates,
            key=lambda item: item[1]
        )

        self.temperature_ = best_temperature
        self.fitting_records_ = len(y)
        self.original_nll_ = objective(1.0)
        self.calibrated_nll_ = best_loss
        self.optimizer_evaluations_ = int(result.nfev)

        return self

    def transform(self, probabilities):

        require(
            self.temperature_ is not None,
            "TemperatureScaler has not been fitted."
        )

        return apply_temperature(
            probabilities,
            self.temperature_
        )

    def get_parameters(self):

        require(
            self.temperature_ is not None,
            "TemperatureScaler has not been fitted."
        )

        return {
            "method": "temperature_scaling",
            "temperature": float(self.temperature_),
            "fitting_records": int(self.fitting_records_),
            "original_nll": float(self.original_nll_),
            "calibrated_nll": float(self.calibrated_nll_),
            "optimizer_evaluations":
                self.optimizer_evaluations_
        }


# ============================================================
# CALIBRATION METRICS
# ============================================================

def calibration_metrics(
    targets,
    probabilities,
    n_bins=10
):

    p, eligible = validate_probabilities(
        probabilities
    )

    y = np.asarray(
        targets,
        dtype=int
    ).reshape(-1)

    require(
        len(y) == len(p),
        "Calibration metric alignment failed."
    )

    total_records = len(y)

    y = y[eligible]
    p = p[eligible]

    require(
        len(y) > 0,
        "No eligible probability records."
    )

    classes = p.shape[1]

    require(
        np.all((y >= 0) & (y < classes)),
        "Invalid metric target IDs."
    )

    predictions = p.argmax(axis=1)
    confidence = p.max(axis=1)

    correct = (
        predictions == y
    ).astype(float)

    one_hot = np.eye(classes)[y]

    brier = np.mean(
        np.sum(
            (p - one_hot) ** 2,
            axis=1
        )
    )

    edges = np.linspace(
        0,
        1,
        n_bins + 1
    )

    ece = 0.0
    mce = 0.0
    reliability = []

    for index in range(n_bins):

        lower = edges[index]
        upper = edges[index + 1]

        selected = (
            (confidence >= lower)
            & (confidence < upper)
        )

        if index == n_bins - 1:
            selected = (
                (confidence >= lower)
                & (confidence <= upper)
            )

        count = int(selected.sum())

        if count == 0:
            continue

        mean_confidence = float(
            confidence[selected].mean()
        )

        empirical_accuracy = float(
            correct[selected].mean()
        )

        gap = abs(
            mean_confidence
            - empirical_accuracy
        )

        ece += count / len(y) * gap
        mce = max(mce, gap)

        reliability.append({
            "bin_lower": float(lower),
            "bin_upper": float(upper),
            "records": count,
            "mean_confidence": mean_confidence,
            "empirical_accuracy": empirical_accuracy,
            "absolute_calibration_gap": float(gap)
        })

    metrics = {
        "records": total_records,
        "covered_records": len(y),
        "abstained_records": total_records - len(y),

        "prediction_coverage":
            float(len(y) / total_records),

        "negative_log_likelihood":
            float(
                log_loss(
                    y,
                    p,
                    labels=list(range(classes))
                )
            ),

        "brier_score": float(brier),

        "expected_calibration_error":
            float(ece),

        "maximum_calibration_error":
            float(mce),

        "mean_confidence":
            float(confidence.mean()),

        "covered_accuracy":
            float(accuracy_score(y, predictions)),

        "covered_macro_f1":
            float(
                f1_score(
                    y,
                    predictions,
                    labels=list(range(classes)),
                    average="macro",
                    zero_division=0
                )
            )
    }

    return metrics, reliability


# ============================================================
# SHARED GROUP-AWARE FOLD ASSIGNMENT
# ============================================================

def create_shared_calibration_folds(
    asana_frame,
    correctness_frame,
    n_folds=N_FOLDS,
    random_state=RANDOM_STATE
):

    require(
        asana_frame["sha256"].is_unique,
        "Duplicate asana validation identities."
    )

    require(
        correctness_frame["sha256"].is_unique,
        "Duplicate correctness validation identities."
    )

    binary_lookup = correctness_frame.set_index(
        "sha256"
    )["actual_correctness_id"]

    frame = asana_frame[
        [
            "sha256",
            "similarity_group_id",
            "actual_asana_id"
        ]
    ].copy()

    frame["actual_correctness_id"] = (
        frame["sha256"]
        .map(binary_lookup)
        .fillna(-1)
        .astype(int)
    )

    # Joint stratification where correctness labels exist.
    stratification = (
        frame["actual_asana_id"].astype(str)
        + "_"
        + frame["actual_correctness_id"].astype(str)
    )

    # Rare joint strata fall back to the asana label.
    group_counts = (
        pd.DataFrame({
            "stratum": stratification,
            "group": frame["similarity_group_id"]
        })
        .groupby("stratum")["group"]
        .nunique()
    )

    rare = stratification.map(group_counts) < n_folds

    stratification.loc[rare] = (
        "asana_"
        + frame.loc[
            rare,
            "actual_asana_id"
        ].astype(str)
    )

    splitter = StratifiedGroupKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=random_state
    )

    frame["calibration_fold"] = -1

    for fold, (fit_indices, eval_indices) in enumerate(
        splitter.split(
            np.zeros((len(frame), 1)),
            stratification,
            groups=frame["similarity_group_id"]
        ),
        start=1
    ):

        fit_groups = set(
            frame.iloc[fit_indices][
                "similarity_group_id"
            ]
        )

        eval_groups = set(
            frame.iloc[eval_indices][
                "similarity_group_id"
            ]
        )

        require(
            not fit_groups.intersection(eval_groups),
            f"Calibration fold {fold}: group leakage."
        )

        frame.loc[
            frame.index[eval_indices],
            "calibration_fold"
        ] = fold

    require(
        frame["calibration_fold"].between(
            1,
            n_folds
        ).all(),
        "Incomplete calibration fold assignment."
    )

    require(
        frame.groupby("similarity_group_id")[
            "calibration_fold"
        ].nunique().max() == 1,
        "Similarity group assigned to multiple folds."
    )

    return frame


# ============================================================
# CROSS-FITTED TEMPERATURE SCALING
# ============================================================

def cross_fit_temperature(
    probabilities,
    targets,
    groups,
    folds,
    n_folds=N_FOLDS,
    bounds=TEMPERATURE_BOUNDS,
    max_iterations=100
):

    p, eligible = validate_probabilities(
        probabilities
    )

    y = np.asarray(targets, dtype=int)
    groups = np.asarray(groups)
    folds = np.asarray(folds, dtype=int)

    require(
        len(p) == len(y) == len(groups) == len(folds),
        "Cross-fitting record alignment failed."
    )

    require(
        np.isin(
            folds,
            np.arange(1, n_folds + 1)
        ).all(),
        "Invalid calibration fold IDs."
    )

    output = np.full_like(p, np.nan)
    assignments = np.zeros(len(p), dtype=int)

    fold_reports = []

    for fold in range(1, n_folds + 1):

        fit_mask = (
            (folds != fold) & eligible
        )

        eval_mask = (
            (folds == fold) & eligible
        )

        fit_groups = set(groups[fit_mask])
        eval_groups = set(groups[eval_mask])

        require(
            not fit_groups.intersection(eval_groups),
            f"Fold {fold}: calibration group leakage."
        )

        require(
            fit_mask.any() and eval_mask.any(),
            f"Fold {fold}: empty calibration partition."
        )

        scaler = TemperatureScaler(
            bounds=bounds,
            max_iterations=max_iterations
        )

        scaler.fit(
            p[fit_mask],
            y[fit_mask]
        )

        output[eval_mask] = scaler.transform(
            p[eval_mask]
        )

        assignments[eval_mask] += 1

        before, _ = calibration_metrics(
            y[eval_mask],
            p[eval_mask]
        )

        after, _ = calibration_metrics(
            y[eval_mask],
            output[eval_mask]
        )

        fold_reports.append({
            "fold": fold,

            "fitting_records":
                int(fit_mask.sum()),

            "evaluation_records":
                int(eval_mask.sum()),

            "fitting_groups":
                len(fit_groups),

            "evaluation_groups":
                len(eval_groups),

            "group_overlap": 0,

            "temperature":
                scaler.temperature_,

            "uncalibrated_nll":
                before["negative_log_likelihood"],

            "calibrated_nll":
                after["negative_log_likelihood"],

            "uncalibrated_brier":
                before["brier_score"],

            "calibrated_brier":
                after["brier_score"],

            "uncalibrated_ece":
                before["expected_calibration_error"],

            "calibrated_ece":
                after["expected_calibration_error"]
        })

    require(
        np.all(assignments[eligible] == 1),
        "Eligible records not calibrated exactly once."
    )

    require(
        np.all(assignments[~eligible] == 0),
        "Abstained records were incorrectly calibrated."
    )

    validate_probabilities(output)

    require(
        np.array_equal(
            p[eligible].argmax(axis=1),
            output[eligible].argmax(axis=1)
        ),
        "Cross-fitting changed predicted classes."
    )

    return output, fold_reports


# ============================================================
# CALIBRATION METHOD SELECTION
# ============================================================

def select_calibration_method(
    uncalibrated_metrics,
    calibrated_metrics,
    tolerance=1e-8
):

    raw_nll = uncalibrated_metrics[
        "negative_log_likelihood"
    ]

    calibrated_nll = calibrated_metrics[
        "negative_log_likelihood"
    ]

    if calibrated_nll < raw_nll - tolerance:
        return "temperature_scaling"

    if abs(calibrated_nll - raw_nll) <= tolerance:

        if (
            calibrated_metrics["brier_score"]
            < uncalibrated_metrics["brier_score"]
            - tolerance
        ):
            return "temperature_scaling"

    return "uncalibrated"


# ============================================================
# SYNTHETIC CONTRACT TESTS
# ============================================================

def run_synthetic_tests():

    p = np.array([
        [0.90, 0.10],
        [0.30, 0.70],
        [0.50, 0.50],
        [np.nan, np.nan]
    ])

    identity = apply_temperature(p, 1.0)
    softened = apply_temperature(p, 2.0)
    sharpened = apply_temperature(p, 0.5)

    tests = {
        "identity_temperature":
            np.allclose(
                identity,
                p,
                equal_nan=True
            ),

        "softening_reduces_confidence":
            softened[0, 0] < p[0, 0],

        "sharpening_increases_confidence":
            sharpened[0, 0] > p[0, 0],

        "argmax_preserved":
            np.array_equal(
                softened[:3].argmax(axis=1),
                p[:3].argmax(axis=1)
            ),

        "probability_normalization":
            np.allclose(
                softened[:3].sum(axis=1),
                1.0
            ),

        "abstention_preserved":
            np.isnan(softened[3]).all(),

        "equal_probabilities_preserved":
            np.allclose(
                softened[2],
                [0.5, 0.5]
            ),

        "zero_probabilities_preserved":
            np.array_equal(
                apply_temperature(
                    [[1.0, 0.0]],
                    2.0
                ),
                [[1.0, 0.0]]
            )
    }

    try:
        apply_temperature(p, 0)
        tests["invalid_temperature_rejected"] = False

    except RuntimeError:
        tests["invalid_temperature_rejected"] = True

    try:
        validate_probabilities(
            [[0.9, np.nan]]
        )
        tests["partial_missing_rejected"] = False

    except RuntimeError:
        tests["partial_missing_rejected"] = True

    for name, passed in tests.items():

        require(
            passed,
            f"Synthetic test failed: {name}"
        )

    return [
        {
            "test_name": name,
            "status": "PASS"
        }
        for name in tests
    ]
