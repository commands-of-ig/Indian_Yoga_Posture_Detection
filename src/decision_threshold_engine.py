
"""
Phase 12.3: Decision Threshold Engine.

Lightweight confidence and feature availability gating.
No model training or classifier inference.
"""

from itertools import product

import numpy as np

from probability_calibration_engine import (
    validate_probabilities
)


ABSTAIN_ID = -1

DEFAULT_GRID = {
    "minimum_available_features": [
        1, 10, 20, 30, 40
    ],
    "asana_confidence_threshold": [
        0.0, 0.50, 0.60, 0.70, 0.80, 0.90
    ],
    "right_probability_threshold": [
        0.50, 0.60, 0.70, 0.80, 0.85, 0.90
    ],
    "wrong_probability_threshold": [
        0.50, 0.60, 0.70, 0.80
    ]
}

DEFAULT_CONSTRAINTS = {
    "maximum_false_acceptance_rate": 0.15,
    "minimum_correctness_coverage": 0.70,
    "minimum_asana_coverage": 0.85,
    "minimum_wrong_recall": 0.60,
    "minimum_asana_accuracy": 0.80
}


def require(condition, message):

    if not bool(condition):
        raise RuntimeError(message)


def safe_divide(numerator, denominator):

    if denominator == 0:
        return 0.0

    return float(numerator / denominator)


# ============================================================
# THRESHOLD CONFIGURATION
# ============================================================

def validate_configuration(configuration):

    features = configuration[
        "minimum_available_features"
    ]

    require(
        int(features) == features
        and 1 <= features <= 125,
        "Invalid minimum feature threshold."
    )

    require(
        0 <= configuration[
            "asana_confidence_threshold"
        ] <= 1,
        "Invalid asana confidence threshold."
    )

    for key in [
        "right_probability_threshold",
        "wrong_probability_threshold"
    ]:

        require(
            0.5 <= configuration[key] <= 1,
            f"Invalid threshold: {key}"
        )

    return configuration


def generate_configurations(grid=None):

    if grid is None:
        grid = DEFAULT_GRID

    keys = list(DEFAULT_GRID)

    require(
        all(key in grid for key in keys),
        "Threshold grid is incomplete."
    )

    configurations = []

    for index, values in enumerate(
        product(*(grid[key] for key in keys)),
        start=1
    ):

        configuration = dict(zip(keys, values))

        configuration[
            "minimum_available_features"
        ] = int(configuration[
            "minimum_available_features"
        ])

        for key in keys[1:]:
            configuration[key] = float(
                configuration[key]
            )

        configuration["configuration_id"] = (
            f"TH{index:04d}"
        )

        validate_configuration(configuration)

        configurations.append(configuration)

    require(
        len(configurations) <= 1000,
        "Threshold grid exceeds computational budget."
    )

    return configurations


# ============================================================
# PREPARE CACHED PROBABILITIES
# ============================================================

def prepare_probabilities(probabilities):

    p, eligible = validate_probabilities(
        probabilities
    )

    predictions = np.full(
        len(p),
        ABSTAIN_ID,
        dtype=int
    )

    confidence = np.full(
        len(p),
        np.nan
    )

    predictions[eligible] = (
        p[eligible].argmax(axis=1)
    )

    confidence[eligible] = (
        p[eligible].max(axis=1)
    )

    return {
        "probabilities": p,
        "eligible": eligible,
        "predictions": predictions,
        "confidence": confidence
    }


# ============================================================
# ASANA CONFIDENCE GATING
# ============================================================

def gate_asana(
    prepared,
    available_features,
    configuration
):

    features = np.asarray(
        available_features
    )

    require(
        len(features)
        == len(prepared["predictions"]),
        "Asana feature alignment failed."
    )

    sufficient = (
        features >= configuration[
            "minimum_available_features"
        ]
    )

    confident = (
        prepared["confidence"]
        >= configuration[
            "asana_confidence_threshold"
        ]
    )

    accepted = (
        prepared["eligible"]
        & sufficient
        & confident
    )

    predictions = np.where(
        accepted,
        prepared["predictions"],
        ABSTAIN_ID
    )

    return predictions


# ============================================================
# CORRECTNESS CONFIDENCE GATING
# ============================================================

def gate_correctness(
    prepared,
    asana_predictions,
    available_features,
    supported_asana_ids,
    configuration
):

    p = prepared["probabilities"]

    original = prepared["predictions"]

    features = np.asarray(
        available_features
    )

    asana_predictions = np.asarray(
        asana_predictions
    )

    require(
        p.shape[1] == 2,
        "Correctness probabilities must be binary."
    )

    require(
        len(p) == len(features)
        == len(asana_predictions),
        "Correctness input alignment failed."
    )

    sufficient = (
        features >= configuration[
            "minimum_available_features"
        ]
    )

    supported = np.isin(
        asana_predictions,
        supported_asana_ids
    )

    eligible = (
        prepared["eligible"]
        & sufficient
        & supported
    )

    right = (
        eligible
        & (original == 1)
        & (
            p[:, 1]
            >= configuration[
                "right_probability_threshold"
            ]
        )
    )

    wrong = (
        eligible
        & (original == 0)
        & (
            p[:, 0]
            >= configuration[
                "wrong_probability_threshold"
            ]
        )
    )

    predictions = np.full(
        len(p),
        ABSTAIN_ID,
        dtype=int
    )

    predictions[right] = 1
    predictions[wrong] = 0

    require(
        np.all(
            predictions[predictions != -1]
            == original[predictions != -1]
        ),
        "Threshold gating changed an original class."
    )

    return predictions


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def classification_metrics(
    targets,
    predictions,
    classes
):

    y = np.asarray(
        targets,
        dtype=int
    )

    pred = np.asarray(
        predictions,
        dtype=int
    )

    require(
        len(y) == len(pred) and len(y) > 0,
        "Invalid classification metric input."
    )

    covered = pred != ABSTAIN_ID

    correct = y == pred

    f1_values = []
    recalls = []

    for class_id in classes:

        tp = int(
            ((y == class_id)
             & (pred == class_id)).sum()
        )

        fp = int(
            ((y != class_id)
             & (pred == class_id)).sum()
        )

        fn = int(
            ((y == class_id)
             & (pred != class_id)).sum()
        )

        f1_values.append(
            safe_divide(
                2 * tp,
                2 * tp + fp + fn
            )
        )

        if (y == class_id).any():

            recalls.append(
                safe_divide(tp, tp + fn)
            )

    return {
        "records": len(y),

        "covered_records":
            int(covered.sum()),

        "abstained_records":
            int((~covered).sum()),

        "coverage":
            float(covered.mean()),

        "accuracy":
            float(correct.mean()),

        "covered_accuracy":
            safe_divide(
                correct[covered].sum(),
                covered.sum()
            ),

        "macro_f1":
            float(np.mean(f1_values)),

        "balanced_accuracy":
            float(np.mean(recalls))
            if recalls else 0.0
    }


def correctness_metrics(targets, predictions):

    y = np.asarray(targets, dtype=int)
    pred = np.asarray(predictions, dtype=int)

    metrics = classification_metrics(
        y,
        pred,
        classes=[0, 1]
    )

    wrong = y == 0
    right = y == 1

    false_acceptances = (
        wrong & (pred == 1)
    )

    false_rejections = (
        right & (pred == 0)
    )

    metrics.update({

        "wrong_records":
            int(wrong.sum()),

        "right_records":
            int(right.sum()),

        "false_acceptances":
            int(false_acceptances.sum()),

        "false_rejections":
            int(false_rejections.sum()),

        "false_acceptance_rate":
            safe_divide(
                false_acceptances.sum(),
                wrong.sum()
            ),

        "false_rejection_rate":
            safe_divide(
                false_rejections.sum(),
                right.sum()
            ),

        "wrong_recall":
            safe_divide(
                (wrong & (pred == 0)).sum(),
                wrong.sum()
            ),

        "right_recall":
            safe_divide(
                (right & (pred == 1)).sum(),
                right.sum()
            ),

        "wrong_precision":
            safe_divide(
                (wrong & (pred == 0)).sum(),
                (pred == 0).sum()
            ),

        "right_precision":
            safe_divide(
                (right & (pred == 1)).sum(),
                (pred == 1).sum()
            ),

        "wrong_abstention_rate":
            safe_divide(
                (wrong & (pred == -1)).sum(),
                wrong.sum()
            ),

        "right_abstention_rate":
            safe_divide(
                (right & (pred == -1)).sum(),
                right.sum()
            ),

        "covered_false_acceptance_rate":
            safe_divide(
                false_acceptances.sum(),
                (wrong & (pred != -1)).sum()
            ),

        "wrong_coverage":
            safe_divide(
                (wrong & (pred != -1)).sum(),
                wrong.sum()
            ),

        "right_coverage":
            safe_divide(
                (right & (pred != -1)).sum(),
                right.sum()
            )
    })

    return metrics


# ============================================================
# EVALUATE ONE THRESHOLD CONFIGURATION
# ============================================================

def evaluate_configuration(
    configuration,
    asana,
    integrated,
    supported_asana_ids
):

    asana_predictions = gate_asana(
        asana["prepared"],
        asana["features"],
        configuration
    )

    integrated_asana_predictions = gate_asana(
        integrated["asana_prepared"],
        integrated["features"],
        configuration
    )

    correctness_predictions = gate_correctness(
        integrated["correctness_prepared"],
        integrated_asana_predictions,
        integrated["features"],
        supported_asana_ids,
        configuration
    )

    asana_metrics = classification_metrics(
        asana["targets"],
        asana_predictions,
        classes=list(range(10))
    )

    binary_metrics = correctness_metrics(
        integrated["correctness_targets"],
        correctness_predictions
    )

    joint_correct = (
        (
            integrated_asana_predictions
            == integrated["asana_targets"]
        )
        & (
            correctness_predictions
            == integrated["correctness_targets"]
        )
    )

    joint_covered = (
        (integrated_asana_predictions != -1)
        & (correctness_predictions != -1)
    )

    row = dict(configuration)

    row.update({
        f"asana_{key}": value
        for key, value in asana_metrics.items()
    })

    row.update({
        f"correctness_{key}": value
        for key, value in binary_metrics.items()
    })

    row.update({

        "joint_accuracy":
            float(joint_correct.mean()),

        "joint_coverage":
            float(joint_covered.mean()),

        "joint_covered_accuracy":
            safe_divide(
                joint_correct.sum(),
                joint_covered.sum()
            )
    })

    return row, {
        "asana_predictions":
            asana_predictions,

        "integrated_asana_predictions":
            integrated_asana_predictions,

        "correctness_predictions":
            correctness_predictions
    }


# ============================================================
# CONSTRAINT EVALUATION
# ============================================================

def evaluate_constraints(row, constraints):

    violations = {

        "false_acceptance_violation":
            max(
                0.0,
                row[
                    "correctness_false_acceptance_rate"
                ]
                - constraints[
                    "maximum_false_acceptance_rate"
                ]
            ),

        "correctness_coverage_violation":
            max(
                0.0,
                constraints[
                    "minimum_correctness_coverage"
                ]
                - row["correctness_coverage"]
            ),

        "asana_coverage_violation":
            max(
                0.0,
                constraints[
                    "minimum_asana_coverage"
                ]
                - row["asana_coverage"]
            ),

        "wrong_recall_violation":
            max(
                0.0,
                constraints[
                    "minimum_wrong_recall"
                ]
                - row["correctness_wrong_recall"]
            ),

        "asana_accuracy_violation":
            max(
                0.0,
                constraints[
                    "minimum_asana_accuracy"
                ]
                - row["asana_accuracy"]
            )
    }

    total = float(
        sum(violations.values())
    )

    return {
        **violations,

        "total_constraint_violation":
            total,

        "constraints_satisfied":
            total <= 1e-12
    }


# ============================================================
# PARETO FRONTIER
# ============================================================

def pareto_frontier(frame):

    # Minimize false acceptance.
    # Maximize coverage and Wrong recall.

    values = np.column_stack([

        frame[
            "correctness_false_acceptance_rate"
        ].to_numpy(),

        -frame[
            "correctness_coverage"
        ].to_numpy(),

        -frame[
            "correctness_wrong_recall"
        ].to_numpy()
    ])

    efficient = np.ones(
        len(values),
        dtype=bool
    )

    for index, point in enumerate(values):

        dominated = (
            np.all(values <= point, axis=1)
            & np.any(values < point, axis=1)
        )

        efficient[index] = not dominated.any()

    return efficient


# ============================================================
# SYNTHETIC CONTRACT TESTS
# ============================================================

def run_threshold_tests():

    configuration = {
        "minimum_available_features": 20,
        "asana_confidence_threshold": 0.70,
        "right_probability_threshold": 0.80,
        "wrong_probability_threshold": 0.70
    }

    asana = prepare_probabilities([
        [0.90, 0.10],
        [0.60, 0.40],
        [0.90, 0.10],
        [0.10, 0.90],
        [0.90, 0.10],
        [np.nan, np.nan],
        [0.90, 0.10],
        [0.90, 0.10]
    ])

    correctness = prepare_probabilities([
        [0.10, 0.90],
        [0.10, 0.90],
        [0.10, 0.90],
        [0.10, 0.90],
        [0.25, 0.75],
        [np.nan, np.nan],
        [0.85, 0.15],
        [0.60, 0.40]
    ])

    features = np.array([
        40, 40, 10, 40, 40, 40, 40, 40
    ])

    ap = gate_asana(
        asana,
        features,
        configuration
    )

    cp = gate_correctness(
        correctness,
        ap,
        features,
        supported_asana_ids=[0],
        configuration=configuration
    )

    tests = {
        "confident_right_accepted":
            cp[0] == 1,

        "low_asana_confidence_rejected":
            ap[1] == -1 and cp[1] == -1,

        "insufficient_features_rejected":
            ap[2] == -1 and cp[2] == -1,

        "unsupported_asana_rejected":
            cp[3] == -1,

        "low_right_confidence_abstained":
            cp[4] == -1,

        "missing_probabilities_preserved":
            cp[5] == -1,

        "confident_wrong_accepted":
            cp[6] == 0,

        "low_wrong_confidence_abstained":
            cp[7] == -1,

        "original_class_preserved":
            np.array_equal(
                cp[cp != -1],
                correctness[
                    "predictions"
                ][cp != -1]
            ),

        "default_grid_has_720_configurations":
            len(generate_configurations()) == 720
    }

    for name, passed in tests.items():

        require(
            passed,
            f"Threshold test failed: {name}"
        )

    return [
        {
            "test_name": name,
            "status": "PASS"
        }
        for name in tests
    ]
