"""
Phase 12.9.5
Lightweight asana-conditioned correctness refinement.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score
)


SUPPORTED_ASANAS = [
    "Anantasana",
    "Ardhakati Chakrasana",
    "Bhujangasana",
    "Kati Chakrasana",
    "Marjariasana",
    "Parvatasana",
    "Tadasana",
    "Vajrasana"
]

REFERENCE_ONLY_ASANAS = [
    "Sarvangasana",
    "Viparita Karani"
]

THRESHOLD_GRID = [
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    None
]

MINIMUM_GROUPS_PER_CLASS = 5

MINIMUM_COVERAGE_RETENTION = 0.90

MINIMUM_RIGHT_RECALL_RETENTION = 0.90


def apply_refinement(frame, thresholds):

    output = frame.copy()

    output["refined_correctness"] = (
        output["base_correctness"]
    )

    output["geometric_rejection"] = False

    output["refinement_status"] = (
        "baseline_retained"
    )

    for asana, threshold in thresholds.items():

        if threshold is None:
            continue

        rejected = (
            output["predicted_asana"].eq(asana)
            & output["base_correctness"].eq("Right")
            & output["score_available"]
            & output["median_deviation"].gt(threshold)
        )

        output.loc[
            rejected,
            "refined_correctness"
        ] = "Uncertain"

        output.loc[
            rejected,
            "geometric_rejection"
        ] = True

        output.loc[
            rejected,
            "refinement_status"
        ] = "geometric_disagreement"

    unsupported = ~output[
        "predicted_asana"
    ].isin(SUPPORTED_ASANAS)

    output.loc[
        unsupported,
        "refined_correctness"
    ] = "Uncertain"

    output.loc[
        unsupported,
        "refinement_status"
    ] = "unsupported_correctness_asana"

    return output


def calculate_metrics(frame, prediction_column):

    actual = frame[
        "actual_correctness"
    ].to_numpy()

    predicted = frame[
        prediction_column
    ].to_numpy()

    covered = np.isin(
        predicted,
        ["Right", "Wrong"]
    )

    wrong = actual == "Wrong"

    right = actual == "Right"

    false_acceptance = (
        wrong & (predicted == "Right")
    )

    false_rejection = (
        right & (predicted == "Wrong")
    )

    # Equal total weight per similarity group.

    group_sizes = frame.groupby(
        "similarity_group_id"
    )["sha256"].transform("size")

    weights = (
        1.0 / group_sizes.to_numpy()
    )

    def rate(numerator, denominator):

        total = weights[denominator].sum()

        if total == 0:
            return None

        return float(
            weights[numerator].sum() / total
        )

    return {
        "records": int(len(frame)),

        "groups": int(
            frame["similarity_group_id"].nunique()
        ),

        "accuracy": float(
            accuracy_score(
                actual,
                predicted,
                sample_weight=weights
            )
        ),

        "macro_f1": float(
            f1_score(
                actual,
                predicted,
                labels=["Wrong", "Right"],
                average="macro",
                sample_weight=weights,
                zero_division=0
            )
        ),

        "coverage": float(
            np.average(
                covered,
                weights=weights
            )
        ),

        "covered_accuracy": (
            float(
                accuracy_score(
                    actual[covered],
                    predicted[covered],
                    sample_weight=weights[covered]
                )
            )
            if covered.any()
            else None
        ),

        "false_acceptance_rate": rate(
            false_acceptance,
            wrong
        ),

        "false_rejection_rate": rate(
            false_rejection,
            right
        ),

        "right_recall": rate(
            right & (predicted == "Right"),
            right
        ),

        "wrong_recall": rate(
            wrong & (predicted == "Wrong"),
            wrong
        ),

        "false_acceptance_records": int(
            false_acceptance.sum()
        ),

        "false_rejection_records": int(
            false_rejection.sum()
        ),

        "abstained_records": int(
            (~covered).sum()
        )
    }


def select_asana_threshold(frame, asana):

    subset = frame[
        frame["predicted_asana"].eq(asana)
    ].copy()

    if subset.empty:
        return None, []

    support = subset.groupby(
        "actual_correctness"
    )["similarity_group_id"].nunique()

    if (
        support.get("Right", 0)
        < MINIMUM_GROUPS_PER_CLASS
        or support.get("Wrong", 0)
        < MINIMUM_GROUPS_PER_CLASS
    ):
        return None, []

    baseline = calculate_metrics(
        subset,
        "base_correctness"
    )

    records = []

    for index, threshold in enumerate(
        THRESHOLD_GRID
    ):

        evaluated = apply_refinement(
            subset,
            {asana: threshold}
        )

        metrics = calculate_metrics(
            evaluated,
            "refined_correctness"
        )

        feasible = (
            metrics["coverage"]
            >= baseline["coverage"]
            * MINIMUM_COVERAGE_RETENTION

            and metrics["right_recall"]
            >= baseline["right_recall"]
            * MINIMUM_RIGHT_RECALL_RETENTION
        )

        records.append({
            "asana": asana,
            "configuration_id": f"CR{index:03d}",
            "threshold": threshold,
            "baseline_policy": threshold is None,
            "feasible": bool(feasible),
            **metrics
        })

    feasible_records = [
        row for row in records
        if row["feasible"]
    ]

    if not feasible_records:
        return None, records

    feasible_records.sort(
        key=lambda row: (
            row["false_acceptance_rate"],
            -row["macro_f1"],
            -row["coverage"],
            not row["baseline_policy"]
        )
    )

    selected = feasible_records[0]

    return selected["threshold"], records


def run_refinement_tests():

    frame = pd.DataFrame({
        "sha256": ["a", "b", "c", "d", "e"],
        "similarity_group_id": [1, 2, 3, 4, 5],

        "predicted_asana": [
            "Tadasana",
            "Tadasana",
            "Tadasana",
            "Tadasana",
            "Sarvangasana"
        ],

        "base_correctness": [
            "Right",
            "Right",
            "Wrong",
            "Uncertain",
            "Right"
        ],

        "actual_correctness": [
            "Right",
            "Wrong",
            "Wrong",
            "Right",
            "Right"
        ],

        "score_available": [
            True,
            True,
            True,
            False,
            True
        ],

        "median_deviation": [
            0.5,
            5.0,
            5.0,
            np.nan,
            0.5
        ]
    })

    output = apply_refinement(
        frame,
        {"Tadasana": 2.0}
    )

    assert output[
        "refined_correctness"
    ].tolist() == [
        "Right",
        "Uncertain",
        "Wrong",
        "Uncertain",
        "Uncertain"
    ]

    assert output[
        "geometric_rejection"
    ].sum() == 1

    metrics = calculate_metrics(
        output,
        "refined_correctness"
    )

    assert metrics[
        "false_acceptance_rate"
    ] == 0

    assert metrics[
        "coverage"
    ] == 0.4

    assert metrics[
        "wrong_recall"
    ] == 0.5

    threshold, records = select_asana_threshold(
        frame,
        "Tadasana"
    )

    assert threshold is None

    assert records == []

    return 7


if __name__ == "__main__":

    print(
        f"[PASS] {run_refinement_tests()} "
        "synthetic refinement tests."
    )