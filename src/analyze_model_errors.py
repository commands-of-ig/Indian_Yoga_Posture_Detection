
"""
Phase 12.6: Detailed Error Analysis
and Generalization Assessment.

Computational policy:
    No classifier training.
    No model inference.
    No calibration refitting.
    No threshold optimization.
    Reuse frozen test predictions.
    Maximum two CPU threads.
"""

import os

for variable in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import json
import time
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TEST = (
    ROOT / "results/reports/optimization/test"
)

REPORT = (
    ROOT / "results/reports/optimization/error_analysis"
)

SUMMARY = REPORT / "error_analysis_summary.json"

HANDOVER = REPORT / "final_performance_reporting_handover.json"

RANDOM_STATE = 42

BOOTSTRAP_ITERATIONS = 500

HIGH_CONFIDENCE = 0.90

MAXIMUM_FEATURES = 125

CHECKS = []

START = time.perf_counter()


# ============================================================
# UTILITIES
# ============================================================

def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check_name": name,
        "status": "PASS" if passed else "FAIL"
    })

    print(
        "[PASS]" if passed else "[FAIL]",
        name,
        flush=True
    )

    if not passed:
        raise RuntimeError(name)


def read_json(path):

    with Path(path).open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


def sha256_file(path):

    with Path(path).open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def relative(path):

    return Path(path).relative_to(
        ROOT
    ).as_posix()


def json_safe(value):

    if isinstance(value, dict):

        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            json_safe(v) for v in value
        ]

    if isinstance(value, np.ndarray):

        return json_safe(value.tolist())

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, float):

        return (
            value
            if np.isfinite(value)
            else None
        )

    return value


def write_json(path, payload):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            json_safe(payload),
            file,
            indent=4,
            allow_nan=False
        )

    temporary.replace(path)


def save_csv(path, frame):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(
        temporary,
        index=False
    )

    temporary.replace(path)


def safe_divide(a, b):

    return (
        float(a / b)
        if b > 0
        else np.nan
    )


def verify_registry(registry):

    for filename, expected in registry.items():

        path = ROOT / filename

        if not path.is_file():

            raise RuntimeError(
                f"Missing artifact: {filename}"
            )

        if sha256_file(path) != expected:

            raise RuntimeError(
                f"Hash mismatch: {filename}"
            )

    return len(registry)


def merge_registry(destination, source):

    for filename, digest in source.items():

        if (
            filename in destination
            and destination[filename] != digest
        ):

            raise RuntimeError(
                f"Conflicting artifact hashes: {filename}"
            )

        destination[filename] = digest


# ============================================================
# VERIFY PHASE 12.5
# ============================================================

def verify_prerequisites():

    summary_path = (
        TEST / "heldout_test_summary.json"
    )

    handover_path = (
        TEST / "error_analysis_handover.json"
    )

    check(
        "Phase 12.5 summary exists",
        summary_path.is_file()
    )

    check(
        "Phase 12.5 handover exists",
        handover_path.is_file()
    )

    previous = read_json(summary_path)

    handover = read_json(handover_path)

    conditions = {

        "Correct previous phase":
            previous["phase"] == "12.5",

        "Held-out evaluation completed":
            previous["final_test_evaluation_completed"],

        "Ready for Phase 12.6":
            previous["ready_for_phase_12_6"],

        "Correct handover destination":
            handover["destination_phase"] == "12.6",

        "Final models frozen":
            previous["final_models_frozen"],

        "SC001 preserved":
            previous["asana_candidate_id"] == "SC001",

        "CH001 preserved":
            previous["correctness_candidate_id"] == "CH001",

        "All previous integrity checks passed":
            previous["integrity_checks_total"]
            == previous["integrity_checks_passed"],

        "Test group isolation verified":
            previous["group_isolation_verified"],

        "No test-based model selection":
            not previous["test_used_for_model_selection"],

        "No test-based threshold optimization":
            not previous[
                "test_used_for_threshold_optimization"
            ],

        "No test-based calibration":
            not previous["test_used_for_calibration"],

        "No test-based retraining":
            not previous["test_used_for_retraining"],

        "No additional classifier fits":
            previous["additional_classifier_fits"] == 0
    }

    for name, condition in conditions.items():

        check(name, condition)

    protected = {}

    for registry in [

        previous["protected_artifact_sha256"],

        previous["source_code_sha256"],

        previous["output_artifact_sha256"]
    ]:

        merge_registry(
            protected,
            registry
        )

    protected[relative(summary_path)] = (
        sha256_file(summary_path)
    )

    protected[relative(handover_path)] = (
        sha256_file(handover_path)
    )

    check(
        "All previous artifacts verified",
        verify_registry(protected)
        == len(protected)
    )

    return previous, handover, protected


# ============================================================
# LOAD EXISTING TEST PREDICTIONS
# ============================================================

def load_predictions():

    asana = pd.read_csv(

        TEST / "heldout_test_asana_predictions.csv",

        dtype={
            "sha256": str,
            "similarity_group_id": str
        }
    )

    correctness = pd.read_csv(

        TEST / "heldout_test_correctness_predictions.csv",

        dtype={
            "sha256": str,
            "similarity_group_id": str
        }
    )

    check(
        "939 cached asana predictions",
        len(asana) == 939
    )

    check(
        "915 cached correctness predictions",
        len(correctness) == 915
    )

    for name, frame in [

        ("asana", asana),

        ("correctness", correctness)
    ]:

        check(
            f"{name}: unique image identities",
            frame["sha256"].is_unique
        )

        check(
            f"{name}: test split only",
            frame["split"].eq("test").all()
        )

        check(
            f"{name}: group identities available",
            frame["similarity_group_id"].notna().all()
        )

        check(
            f"{name}: feature counts valid",
            frame["available_features"]
            .between(0, MAXIMUM_FEATURES).all()
        )

    check(
        "Asana prediction IDs valid",
        asana["final_asana_id"]
        .isin(range(-1, 10)).all()
    )

    check(
        "Correctness prediction IDs valid",
        correctness["final_correctness_id"]
        .isin([-1, 0, 1]).all()
    )

    check(
        "Correctness actual targets valid",
        correctness["actual_correctness_id"]
        .isin([0, 1]).all()
    )

    return asana, correctness


# ============================================================
# ANNOTATE ERRORS
# ============================================================

def annotate_errors(asana, correctness):

    asana = asana.copy()

    correctness = correctness.copy()

    asana["covered"] = (
        asana["final_asana_id"] != -1
    )

    asana["correct"] = (
        asana["actual_asana_id"]
        == asana["final_asana_id"]
    )

    asana["incorrect_accepted"] = (

        asana["covered"]

        & ~asana["correct"]
    )

    asana["high_confidence_error"] = (

        asana["incorrect_accepted"]

        & (
            asana["asana_confidence"]
            >= HIGH_CONFIDENCE
        )
    )

    asana["error_category"] = np.select(

        [
            ~asana["covered"],
            asana["correct"]
        ],

        [
            "abstained",
            "correct"
        ],

        default="asana_misclassification"
    )

    correctness["covered"] = (
        correctness["final_correctness_id"] != -1
    )

    correctness["correctness_correct"] = (

        correctness["actual_correctness_id"]

        == correctness["final_correctness_id"]
    )

    correctness["asana_correct"] = (

        correctness["actual_asana_id"]

        == correctness["final_asana_id"]
    )

    correctness["joint_correct"] = (

        correctness["asana_correct"]

        & correctness["correctness_correct"]
    )

    correctness["false_acceptance"] = (

        correctness["actual_correctness_id"].eq(0)

        & correctness["final_correctness_id"].eq(1)
    )

    correctness["false_rejection"] = (

        correctness["actual_correctness_id"].eq(1)

        & correctness["final_correctness_id"].eq(0)
    )

    correctness["incorrect_accepted"] = (

        correctness["covered"]

        & ~correctness["correctness_correct"]
    )

    correctness["high_confidence_error"] = (

        correctness["incorrect_accepted"]

        & (
            correctness["correctness_confidence"]
            >= HIGH_CONFIDENCE
        )
    )

    correctness["error_category"] = np.select(

        [
            ~correctness["covered"],

            correctness["false_acceptance"],

            correctness["false_rejection"]
        ],

        [
            "abstained",

            "false_acceptance",

            "false_rejection"
        ],

        default="correct"
    )

    for frame in [asana, correctness]:

        frame["feature_availability_percentage"] = (

            frame["available_features"]

            / MAXIMUM_FEATURES * 100
        )

    return asana, correctness


# ============================================================
# GENERAL METRIC AGGREGATION
# ============================================================

def aggregate(frame, task):

    correct_column = (

        "correct"

        if task == "asana"

        else "correctness_correct"
    )

    n = len(frame)

    covered = int(
        frame["covered"].sum()
    )

    correct = int(
        frame[correct_column].sum()
    )

    result = {

        "records": n,

        "similarity_groups":
            frame["similarity_group_id"].nunique(),

        "covered_records": covered,

        "abstained_records":
            n - covered,

        "correct_predictions": correct,

        "incorrect_accepted_predictions":
            int(
                frame["incorrect_accepted"].sum()
            ),

        "high_confidence_errors":
            int(
                frame["high_confidence_error"].sum()
            ),

        "accuracy":
            safe_divide(correct, n),

        "coverage":
            safe_divide(covered, n),

        "covered_accuracy":
            safe_divide(correct, covered),

        "mean_available_features":
            frame["available_features"].mean()
    }

    if task == "correctness":

        wrong = frame[
            "actual_correctness_id"
        ].eq(0)

        right = frame[
            "actual_correctness_id"
        ].eq(1)

        false_acceptance = int(
            frame["false_acceptance"].sum()
        )

        false_rejection = int(
            frame["false_rejection"].sum()
        )

        result.update({

            "wrong_records":
                int(wrong.sum()),

            "right_records":
                int(right.sum()),

            "false_acceptances":
                false_acceptance,

            "false_rejections":
                false_rejection,

            "false_acceptance_rate":
                safe_divide(
                    false_acceptance,
                    wrong.sum()
                ),

            "covered_false_acceptance_rate":
                safe_divide(

                    false_acceptance,

                    (
                        wrong
                        & frame["covered"]
                    ).sum()
                ),

            "false_rejection_rate":
                safe_divide(
                    false_rejection,
                    right.sum()
                ),

            "joint_accuracy":
                safe_divide(
                    frame["joint_correct"].sum(),
                    n
                )
        })

    return result


# ============================================================
# CONFUSION PAIR ANALYSIS
# ============================================================

def analyze_confusion_pairs(asana):

    errors = asana.loc[
        asana["incorrect_accepted"]
    ]

    columns = [

        "actual_asana",

        "predicted_asana",

        "error_records",

        "mean_confidence",

        "mean_available_features",

        "actual_class_records",

        "class_confusion_rate"
    ]

    if errors.empty:

        return pd.DataFrame(
            columns=columns
        )

    result = (

        errors.groupby(
            ["actual_asana", "final_asana"]
        )

        .agg(

            error_records=(
                "sha256", "size"
            ),

            mean_confidence=(
                "asana_confidence", "mean"
            ),

            mean_available_features=(
                "available_features", "mean"
            )
        )

        .reset_index()

        .rename(columns={
            "final_asana": "predicted_asana"
        })
    )

    class_counts = (
        asana["actual_asana"].value_counts()
    )

    result["actual_class_records"] = (

        result["actual_asana"]

        .map(class_counts)
    )

    result["class_confusion_rate"] = (

        result["error_records"]

        / result["actual_class_records"]
    )

    return result.sort_values(

        ["error_records", "class_confusion_rate"],

        ascending=False

    ).reset_index(drop=True)


# ============================================================
# FEATURE AVAILABILITY ANALYSIS
# ============================================================

def analyze_feature_availability(
    asana,
    correctness
):

    intervals = [

        (0, 25, "0-25"),

        (26, 50, "26-50"),

        (51, 75, "51-75"),

        (76, 100, "76-100"),

        (101, 125, "101-125")
    ]

    rows = []

    for task, frame in [

        ("asana", asana),

        ("correctness", correctness)
    ]:

        for lower, upper, label in intervals:

            selected = frame.loc[

                frame["available_features"]

                .between(lower, upper)
            ]

            rows.append({

                "task": task,

                "feature_interval": label,

                "minimum_features": lower,

                "maximum_features": upper,

                **aggregate(selected, task)
            })

    return pd.DataFrame(rows)


# ============================================================
# CONFIDENCE STRATIFICATION
# ============================================================

def analyze_confidence(asana, correctness):

    intervals = [

        (0.00, 0.50, "Below 0.50"),

        (0.50, 0.70, "0.50-0.69"),

        (0.70, 0.80, "0.70-0.79"),

        (0.80, 0.90, "0.80-0.89"),

        (0.90, 1.00, "0.90-1.00")
    ]

    rows = []

    for task, frame, column in [

        (
            "asana",
            asana,
            "asana_confidence"
        ),

        (
            "correctness",
            correctness,
            "correctness_confidence"
        )
    ]:

        # Only accepted predictions are stratified.
        # Abstentions are reported separately.

        accepted = frame.loc[
            frame["covered"]
        ]

        valid = accepted[column].notna()

        check(
            f"{task}: accepted confidence available",
            valid.all()
        )

        check(
            f"{task}: confidence values valid",
            accepted[column].between(0, 1).all()
        )

        for lower, upper, label in intervals:

            mask = (

                accepted[column].ge(lower)

                & (
                    accepted[column].le(upper)

                    if upper == 1.00

                    else accepted[column].lt(upper)
                )
            )

            selected = accepted.loc[mask]

            rows.append({

                "task": task,

                "confidence_interval": label,

                "mean_confidence":
                    selected[column].mean(),

                **aggregate(selected, task)
            })

    return pd.DataFrame(rows)


# ============================================================
# PER-ASANA ERROR PROFILE
# ============================================================

def analyze_per_asana(asana, correctness):

    rows = []

    for task, frame in [

        ("asana", asana),

        ("correctness", correctness)
    ]:

        for name, selected in frame.groupby(
            "actual_asana"
        ):

            metrics = aggregate(
                selected,
                task
            )

            rows.append({

                "task": task,

                "asana_name": name,

                **metrics,

                "small_sample_warning":

                    len(selected) < 30

                    or metrics["similarity_groups"] < 20
            })

    return pd.DataFrame(rows)


# ============================================================
# ERROR PROPAGATION ANALYSIS
# ============================================================

def analyze_error_propagation(correctness):

    scenarios = {

        "asana_recognized_correctly":

            correctness["asana_correct"],

        "asana_misclassified":

            (
                correctness["final_asana_id"] != -1
            )

            & ~correctness["asana_correct"],

        "asana_abstained":

            correctness["final_asana_id"].eq(-1)
    }

    rows = []

    for scenario, mask in scenarios.items():

        selected = correctness.loc[mask]

        rows.append({

            "asana_outcome": scenario,

            **aggregate(
                selected,
                "correctness"
            )
        })

    return pd.DataFrame(rows)


# ============================================================
# ABSTENTION ANALYSIS
# ============================================================

def analyze_abstentions(asana, correctness):

    rows = []

    for task, frame in [

        ("asana", asana),

        ("correctness", correctness)
    ]:

        for name, selected in frame.groupby(
            "actual_asana"
        ):

            abstained = selected.loc[
                ~selected["covered"]
            ]

            rows.append({

                "task": task,

                "asana_name": name,

                "records": len(selected),

                "abstained_records":
                    len(abstained),

                "abstention_rate":
                    safe_divide(
                        len(abstained),
                        len(selected)
                    ),

                "mean_features_abstained":
                    abstained[
                        "available_features"
                    ].mean(),

                "mean_features_accepted":
                    selected.loc[
                        selected["covered"],
                        "available_features"
                    ].mean()
            })

    return pd.DataFrame(rows)


# ============================================================
# GROUP BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

def group_bootstrap(frame, task):

    correct_column = (

        "correct"

        if task == "asana"

        else "correctness_correct"
    )

    work = pd.DataFrame({

        "group":
            frame["similarity_group_id"],

        "records":
            np.ones(len(frame), dtype=int),

        "covered":
            frame["covered"].astype(int),

        "correct":
            frame[correct_column].astype(int)
    })

    if task == "correctness":

        work["wrong"] = (

            frame["actual_correctness_id"]

            .eq(0).astype(int)
        )

        work["false_acceptance"] = (

            frame["false_acceptance"]

            .astype(int)
        )

        work["joint_correct"] = (

            frame["joint_correct"]

            .astype(int)
        )

    # Aggregate once to avoid repeated DataFrame sampling.

    groups = work.groupby("group").sum()

    columns = list(groups.columns)

    values = groups.to_numpy(
        dtype=np.int64
    )

    n_groups = len(groups)

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    metric_definitions = {

        "accuracy":
            ("correct", "records"),

        "coverage":
            ("covered", "records"),

        "covered_accuracy":
            ("correct", "covered")
    }

    if task == "correctness":

        metric_definitions.update({

            "false_acceptance_rate":
                ("false_acceptance", "wrong"),

            "joint_accuracy":
                ("joint_correct", "records")
        })

    distributions = {

        metric: []

        for metric in metric_definitions
    }

    totals = values.sum(axis=0)

    for _ in range(BOOTSTRAP_ITERATIONS):

        indices = rng.integers(

            0,

            n_groups,

            size=n_groups
        )

        sampled = values[
            indices
        ].sum(axis=0)

        for metric, (numerator, denominator) in (
            metric_definitions.items()
        ):

            value = safe_divide(

                sampled[
                    columns.index(numerator)
                ],

                sampled[
                    columns.index(denominator)
                ]
            )

            distributions[metric].append(
                value
            )

    rows = []

    for metric, (numerator, denominator) in (
        metric_definitions.items()
    ):

        samples = np.asarray(

            distributions[metric],

            dtype=float
        )

        valid = samples[
            np.isfinite(samples)
        ]

        point = safe_divide(

            totals[
                columns.index(numerator)
            ],

            totals[
                columns.index(denominator)
            ]
        )

        rows.append({

            "task": task,

            "metric": metric,

            "point_estimate": point,

            "ci_lower_95":

                float(np.percentile(valid, 2.5))

                if len(valid) else np.nan,

            "ci_upper_95":

                float(np.percentile(valid, 97.5))

                if len(valid) else np.nan,

            "bootstrap_iterations":
                BOOTSTRAP_ITERATIONS,

            "valid_bootstrap_iterations":
                len(valid),

            "similarity_groups":
                n_groups,

            "random_state":
                RANDOM_STATE,

            "method":
                "similarity_group_percentile_bootstrap",

            "independent_subject_ci":
                False
        })

    return pd.DataFrame(rows)


# ============================================================
# GROUP-WEIGHTED SENSITIVITY ANALYSIS
# ============================================================

def analyze_group_weighting(
    asana,
    correctness
):

    rows = []

    for task, frame, column in [

        ("asana", asana, "correct"),

        (
            "correctness",
            correctness,
            "correctness_correct"
        )
    ]:

        grouped = (

            frame.groupby("similarity_group_id")

            .agg(

                records=("sha256", "size"),

                accuracy=(column, "mean"),

                coverage=("covered", "mean")
            )
        )

        rows.append({

            "task": task,

            "records": len(frame),

            "similarity_groups": len(grouped),

            "largest_group_records":
                int(grouped["records"].max()),

            "largest_group_fraction":
                grouped["records"].max()
                / len(frame),

            "image_weighted_accuracy":
                frame[column].mean(),

            "equal_group_weighted_accuracy":
                grouped["accuracy"].mean(),

            "image_weighted_coverage":
                frame["covered"].mean(),

            "equal_group_weighted_coverage":
                grouped["coverage"].mean(),

            "accuracy_difference_percentage_points":

                100 * (

                    grouped["accuracy"].mean()

                    - frame[column].mean()
                )
        })

    return pd.DataFrame(rows)


# ============================================================
# GENERALIZATION LIMITATIONS
# ============================================================

def generalization_assessment():

    return pd.DataFrame([

        {
            "dimension": "Exact image isolation",

            "status": "verified",

            "limitation":
                "Does not establish subject independence"
        },

        {
            "dimension": "Similarity group isolation",

            "status": "verified",

            "limitation":
                "Perceptual grouping is heuristic"
        },

        {
            "dimension": "Independent participant testing",

            "status": "not_evaluated",

            "limitation":
                "Source dataset has a single-performer limitation"
        },

        {
            "dimension": "Camera viewpoint robustness",

            "status": "not_evaluated",

            "limitation":
                "No controlled multi-view test protocol"
        },

        {
            "dimension": "Lighting and background robustness",

            "status": "not_evaluated",

            "limitation":
                "No independent environmental stress test"
        },

        {
            "dimension": "Body diversity",

            "status": "not_evaluated",

            "limitation":
                "No representative multi-participant evaluation"
        },

        {
            "dimension": "Pose detection failures",

            "status": "conditional_evaluation",

            "limitation":
                "Model-ready test data excludes failed pose extraction"
        },

        {
            "dimension": "Reference-only asana correctness",

            "status": "unsupported",

            "limitation":
                "Sarvangasana and Viparita Karani lack reliable supervised Wrong labels"
        },

        {
            "dimension": "Real-time generalization",

            "status": "preliminary_smoke_test_only",

            "limitation":
                "Webcam throughput is not webcam accuracy"
        },

        {
            "dimension": "Clinical safety",

            "status": "not_validated",

            "limitation":
                "Classifier outputs are not clinical assessments"
        }
    ])


# ============================================================
# PHASE 13 FEEDBACK RECOMMENDATIONS
# ============================================================

def build_feedback_recommendations():

    return {

        "source_phase": "12.6",

        "intended_phase": "13",

        "policy_status":
            "development_recommendations_only",

        "frozen_thresholds_modified": False,

        "test_used_for_model_selection": False,

        "rules": [

            {
                "condition": "asana_abstained",

                "feedback":
                    "Posture not recognized confidently. Reposition yourself.",

                "allow_joint_correction": False
            },

            {
                "condition": "insufficient_features",

                "feedback":
                    "Ensure your full body is visible to the camera.",

                "allow_joint_correction": False
            },

            {
                "condition": "reference_only_asana",

                "feedback":
                    "Asana recognized. Correctness assessment unavailable.",

                "allow_joint_correction": False
            },

            {
                "condition": "correctness_abstained",

                "feedback":
                    "Unable to assess posture reliably.",

                "allow_joint_correction": False
            },

            {
                "condition": "predicted_wrong",

                "feedback":
                    "Your posture may differ from the reference posture.",

                "allow_joint_correction":
                    "only_after_reference_validation"
            },

            {
                "condition": "predicted_right",

                "feedback":
                    "Your posture appears consistent with the learned pattern.",

                "allow_joint_correction": False
            }
        ],

        "required_future_validation": [

            "Independent participant evaluation",

            "Reference joint-angle validation",

            "Camera viewpoint compatibility",

            "Landmark reliability checks",

            "Feedback usability testing"
        ],

        "clinical_safety_validated": False
    }


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    REPORT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)

    print(
        "PHASE 12.6: ERROR AND GENERALIZATION ANALYSIS"
    )

    print("=" * 70)

    if SUMMARY.exists():

        existing = read_json(SUMMARY)

        verify_registry(
            existing["protected_artifact_sha256"]
        )

        verify_registry(
            existing["source_code_sha256"]
        )

        verify_registry(
            existing["output_artifact_sha256"]
        )

        check(
            "Existing analysis completed",
            existing["error_analysis_completed"]
        )

        print("Existing error analysis verified.")
        print("READY FOR PHASE 12.7")

        return

    previous, handover, protected = (
        verify_prerequisites()
    )

    asana, correctness = load_predictions()

    asana, correctness = annotate_errors(
        asana,
        correctness
    )

    # Reproduce previous test metrics.

    asana_metrics = aggregate(
        asana,
        "asana"
    )

    correctness_metrics = aggregate(
        correctness,
        "correctness"
    )

    check(
        "Asana test accuracy reproduced",
        np.isclose(

            asana_metrics["accuracy"],

            previous["final_asana_test_accuracy"]
        )
    )

    check(
        "Correctness test accuracy reproduced",
        np.isclose(

            correctness_metrics["accuracy"],

            previous[
                "final_correctness_test_accuracy"
            ]
        )
    )

    check(
        "Joint test accuracy reproduced",
        np.isclose(

            correctness_metrics["joint_accuracy"],

            previous["final_joint_test_accuracy"]
        )
    )

    check(
        "False acceptance rate reproduced",
        np.isclose(

            correctness_metrics[
                "false_acceptance_rate"
            ],

            previous[
                "final_correctness_false_acceptance_rate"
            ],

            equal_nan=True
        )
    )

    # --------------------------------------------------------
    # GENERATE ERROR REPORTS
    # --------------------------------------------------------

    print("\nAnalyzing confusion pairs...")

    confusion_pairs = analyze_confusion_pairs(
        asana
    )

    print("Analyzing feature availability...")

    feature_analysis = (
        analyze_feature_availability(
            asana,
            correctness
        )
    )

    print("Analyzing prediction confidence...")

    confidence_analysis = analyze_confidence(
        asana,
        correctness
    )

    per_asana = analyze_per_asana(
        asana,
        correctness
    )

    propagation = analyze_error_propagation(
        correctness
    )

    abstentions = analyze_abstentions(
        asana,
        correctness
    )

    high_confidence_asana = asana.loc[

        asana["high_confidence_error"]

    ].sort_values(

        "asana_confidence",

        ascending=False
    )

    high_confidence_correctness = (
        correctness.loc[

            correctness["high_confidence_error"]

        ].sort_values(

            "correctness_confidence",

            ascending=False
        )
    )

    false_acceptances = correctness.loc[

        correctness["false_acceptance"]

    ].sort_values(

        "right_probability",

        ascending=False
    )

    false_rejections = correctness.loc[

        correctness["false_rejection"]

    ].sort_values(

        "wrong_probability",

        ascending=False
    )

    print("Running group bootstrap analysis...")

    confidence_intervals = pd.concat([

        group_bootstrap(
            asana,
            "asana"
        ),

        group_bootstrap(
            correctness,
            "correctness"
        )

    ], ignore_index=True)

    group_weighting = analyze_group_weighting(
        asana,
        correctness
    )

    generalization = (
        generalization_assessment()
    )

    feedback = (
        build_feedback_recommendations()
    )

    # --------------------------------------------------------
    # VALIDATION VS TEST GENERALIZATION GAP
    # --------------------------------------------------------

    gap = pd.read_csv(

        TEST / "validation_vs_heldout_test.csv"
    )

    gap["interpretation"] = np.where(

        gap["percentage_point_change"].isna(),

        "comparison_unavailable",

        "descriptive_validation_test_difference"
    )

    gap["independent_subject_comparison"] = False

    # --------------------------------------------------------
    # ACCOUNTING CHECKS
    # --------------------------------------------------------

    check(
        "All asana misclassifications accounted for",
        confusion_pairs["error_records"].sum()

        == asana["incorrect_accepted"].sum()
    )

    check(
        "All feature interval records accounted for",
        feature_analysis["records"].sum() == 1854
    )

    check(
        "All accepted confidence records accounted for",
        confidence_analysis["records"].sum()

        == (
            asana["covered"].sum()

            + correctness["covered"].sum()
        )
    )

    check(
        "Error propagation records accounted for",
        propagation["records"].sum() == 915
    )

    check(
        "False acceptance records accounted for",
        len(false_acceptances)

        == correctness_metrics["false_acceptances"]
    )

    check(
        "False rejection records accounted for",
        len(false_rejections)

        == correctness_metrics["false_rejections"]
    )

    check(
        "Per-asana records accounted for",
        per_asana["records"].sum() == 1854
    )

    check(
        "Abstention records accounted for",
        abstentions["abstained_records"].sum()

        == (

            asana_metrics["abstained_records"]

            + correctness_metrics["abstained_records"]
        )
    )

    check(
        "Eight bootstrap metric intervals generated",
        len(confidence_intervals) == 8
    )

    check(
        "Bootstrap confidence interval bounds valid",
        (

            confidence_intervals["ci_lower_95"]

            <= confidence_intervals["ci_upper_95"]

        ).fillna(False).all()

        or (

            confidence_intervals["ci_lower_95"].isna()

            & confidence_intervals["ci_upper_95"].isna()

        ).sum()

        == confidence_intervals["ci_lower_95"].isna().sum()

        and (

            confidence_intervals["ci_lower_95"].dropna()

            <= confidence_intervals["ci_upper_95"].dropna()

        ).all()
    )

    check(
        "All frozen and historical artifacts unchanged",
        verify_registry(protected)
        == len(protected)
    )

    # --------------------------------------------------------
    # SAVE OUTPUT REPORTS
    # --------------------------------------------------------

    reports = {

        "asana_error_predictions.csv":
            asana,

        "correctness_error_predictions.csv":
            correctness,

        "asana_confusion_pairs.csv":
            confusion_pairs,

        "feature_availability_error_analysis.csv":
            feature_analysis,

        "confidence_error_analysis.csv":
            confidence_analysis,

        "per_asana_error_profile.csv":
            per_asana,

        "error_propagation_analysis.csv":
            propagation,

        "abstention_analysis.csv":
            abstentions,

        "high_confidence_asana_errors.csv":
            high_confidence_asana,

        "high_confidence_correctness_errors.csv":
            high_confidence_correctness,

        "false_acceptance_errors.csv":
            false_acceptances,

        "false_rejection_errors.csv":
            false_rejections,

        "group_bootstrap_confidence_intervals.csv":
            confidence_intervals,

        "group_weighted_sensitivity_analysis.csv":
            group_weighting,

        "generalization_assessment.csv":
            generalization,

        "validation_test_generalization_gap.csv":
            gap,

        "error_analysis_integrity_checks.csv":
            pd.DataFrame(CHECKS)
    }

    output_registry = {}

    for filename, frame in reports.items():

        path = REPORT / filename

        save_csv(path, frame)

        output_registry[relative(path)] = (
            sha256_file(path)
        )

    feedback_path = (

        REPORT / "phase13_feedback_recommendations.json"
    )

    write_json(
        feedback_path,
        feedback
    )

    output_registry[relative(feedback_path)] = (
        sha256_file(feedback_path)
    )

    source_registry = {

        relative(Path(__file__)):

            sha256_file(Path(__file__))
    }

    # --------------------------------------------------------
    # NEXT PHASE HANDOVER
    # --------------------------------------------------------

    next_handover = {

        "source_phase": "12.6",

        "destination_phase": "12.7",

        "destination_task":
            "final_performance_reporting_and_completion",

        "asana_candidate_id": "SC001",

        "correctness_candidate_id": "CH001",

        "asana_test_records": 939,

        "correctness_test_records": 915,

        "final_models_frozen": True,

        "final_test_evaluation_completed": True,

        "asana_error_metrics":
            asana_metrics,

        "correctness_error_metrics":
            correctness_metrics,

        "bootstrap_iterations":
            BOOTSTRAP_ITERATIONS,

        "bootstrap_random_state":
            RANDOM_STATE,

        "bootstrap_confidence_intervals_path":

            relative(

                REPORT
                / "group_bootstrap_confidence_intervals.csv"
            ),

        "feedback_recommendations_path":
            relative(feedback_path),

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "additional_calibration_fits": 0,

        "additional_inference_batches": 0,

        "test_used_for_model_selection": False,

        "test_used_for_threshold_optimization": False,

        "test_used_for_calibration": False,

        "test_used_for_retraining": False,

        "independent_subject_evaluation_completed":
            False,

        "clinical_safety_validated": False,

        "provisional_policy":
            previous["provisional_policy"],

        "protected_artifact_sha256":
            protected,

        "source_code_sha256":
            source_registry,

        "error_analysis_report_sha256":
            dict(output_registry),

        "error_analysis_completed": True,

        "ready_for_phase_12_7": True
    }

    write_json(
        HANDOVER,
        next_handover
    )

    output_registry[relative(HANDOVER)] = (
        sha256_file(HANDOVER)
    )

    # --------------------------------------------------------
    # COMPLETION SUMMARY
    # --------------------------------------------------------

    summary = {

        "phase": "12.6",

        "phase_name":
            "Detailed Error and Generalization Analysis",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "asana_candidate_id": "SC001",

        "correctness_candidate_id": "CH001",

        "asana_test_records": len(asana),

        "correctness_test_records": len(correctness),

        "test_records_analyzed": 1854,

        "new_test_records_analyzed": 0,

        "unique_test_images_analyzed":

            len(

                set(asana["sha256"])

                | set(correctness["sha256"])
            ),

        "asana_similarity_groups":

            asana["similarity_group_id"].nunique(),

        "correctness_similarity_groups":

            correctness[
                "similarity_group_id"
            ].nunique(),

        "asana_misclassifications":

            int(
                asana["incorrect_accepted"].sum()
            ),

        "asana_abstentions":

            asana_metrics["abstained_records"],

        "distinct_asana_confusion_pairs":

            len(confusion_pairs),

        "correctness_false_acceptances":

            len(false_acceptances),

        "correctness_false_rejections":

            len(false_rejections),

        "correctness_abstentions":

            correctness_metrics["abstained_records"],

        "high_confidence_error_threshold":
            HIGH_CONFIDENCE,

        "high_confidence_asana_errors":

            len(high_confidence_asana),

        "high_confidence_correctness_errors":

            len(high_confidence_correctness),

        "asana_test_accuracy":

            asana_metrics["accuracy"],

        "asana_test_coverage":

            asana_metrics["coverage"],

        "correctness_test_accuracy":

            correctness_metrics["accuracy"],

        "correctness_test_coverage":

            correctness_metrics["coverage"],

        "correctness_false_acceptance_rate":

            correctness_metrics[
                "false_acceptance_rate"
            ],

        "joint_test_accuracy":

            correctness_metrics["joint_accuracy"],

        "feature_availability_intervals": 5,

        "confidence_intervals_analyzed": 5,

        "bootstrap_iterations_per_task":
            BOOTSTRAP_ITERATIONS,

        "bootstrap_metrics_reported":
            len(confidence_intervals),

        "bootstrap_random_state":
            RANDOM_STATE,

        "group_weighted_analysis_completed": True,

        "generalization_dimensions_assessed":
            len(generalization),

        "feedback_recommendations_generated":
            len(feedback["rules"]),

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "additional_calibration_fits": 0,

        "additional_inference_batches": 0,

        "maximum_threads": 2,

        "test_used_for_model_selection": False,

        "test_used_for_threshold_optimization": False,

        "test_used_for_calibration": False,

        "test_used_for_retraining": False,

        "independent_subject_evaluation_completed":
            False,

        "clinical_safety_validated": False,

        "provisional_policy":
            previous["provisional_policy"],

        "integrity_checks_total":
            len(CHECKS),

        "integrity_checks_passed":

            sum(
                row["status"] == "PASS"

                for row in CHECKS
            ),

        "protected_artifacts_verified":
            len(protected),

        "protected_artifacts_unchanged": True,

        "csv_reports_generated":
            len(reports),

        "json_reports_generated": 3,

        "protected_artifact_sha256":
            protected,

        "source_code_sha256":
            source_registry,

        "output_artifact_sha256":
            output_registry,

        "wall_time_seconds":
            time.perf_counter() - START,

        "final_models_frozen": True,

        "final_test_evaluation_completed": True,

        "error_analysis_completed": True,

        "ready_for_phase_12_7": True
    }

    write_json(
        SUMMARY,
        summary
    )

    # --------------------------------------------------------
    # TERMINAL OUTPUT
    # --------------------------------------------------------

    print("\nMOST FREQUENT ASANA CONFUSION PAIRS")

    print(

        confusion_pairs.head(10)

        .round(6)

        .to_string(index=False)
    )

    print("\nGROUP BOOTSTRAP CONFIDENCE INTERVALS")

    print(

        confidence_intervals[[
            "task",
            "metric",
            "point_estimate",
            "ci_lower_95",
            "ci_upper_95"
        ]]

        .round(6)

        .to_string(index=False)
    )

    print("\nERROR PROPAGATION ANALYSIS")

    print(

        propagation[[
            "asana_outcome",
            "records",
            "accuracy",
            "coverage",
            "joint_accuracy"
        ]]

        .round(6)

        .to_string(index=False)
    )

    print("\nPHASE 12.6 COMPLETION SUMMARY")

    for key, value in summary.items():

        if not isinstance(value, (dict, list)):

            print(f"{key}: {value}")

    print("\nPHASE 12.6 COMPLETED SUCCESSFULLY")

    print("NO ADDITIONAL MODEL INFERENCE")

    print("FROZEN MODELS REMAIN UNCHANGED")

    print("READY FOR PHASE 12.7")

    print("=" * 70)


if __name__ == "__main__":

    main()
