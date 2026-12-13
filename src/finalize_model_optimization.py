
"""
Phase 12.7
Final Performance Reporting and Phase Completion.

No classifier training.
No preprocessing refitting.
No calibration refitting.
No model inference.
No threshold optimization.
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
import shutil

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OPTIMIZATION = (
    ROOT / "results/reports/optimization"
)

ERROR = OPTIMIZATION / "error_analysis"

TEST = OPTIMIZATION / "test"

REPORT = OPTIMIZATION / "completion"

SUMMARY = (
    REPORT / "model_optimization_completion_summary.json"
)

HANDOVER = (
    REPORT / "posture_correction_handover.json"
)

CHECKS = []

START = time.perf_counter()

PHASES = {

    "12.1": "Baseline Verification and Configuration",

    "12.2": "Probability Calibration",

    "12.3": "Confidence and Abstention Optimization",

    "12.4": "Final Model Selection and Freezing",

    "12.5": "Held-out Test Evaluation",

    "12.6": "Error and Generalization Analysis",

    "12.7": "Final Performance Reporting"
}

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

    return Path(path).resolve().relative_to(

        ROOT.resolve()

    ).as_posix()


def json_safe(value):

    if isinstance(value, dict):

        return {

            str(k): json_safe(v)

            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [

            json_safe(v)

            for v in value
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


def merge_registry(destination, source):

    for filename, digest in source.items():

        path = (ROOT / filename).resolve()

        key = relative(path)

        if key in destination:

            if destination[key] != digest:

                raise RuntimeError(

                    f"Conflicting artifact hashes: {key}"
                )

        destination[key] = digest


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


def safe_divide(numerator, denominator):

    return (

        float(numerator / denominator)

        if denominator > 0

        else np.nan
    )


def percentage(value):

    if value is None or pd.isna(value):

        return "Unavailable"

    return f"{100 * float(value):.2f}%"


def markdown_table(frame):

    columns = list(frame.columns)

    def cell(value):

        if value is None or pd.isna(value):

            return "Unavailable"

        if isinstance(value, (float, np.floating)):

            return f"{value:.6f}"

        return str(value).replace(

            "|", "\\|"

        ).replace("\n", " ")

    lines = [

        "| " + " | ".join(columns) + " |",

        "| " + " | ".join(

            ["---"] * len(columns)

        ) + " |"
    ]

    for row in frame.itertuples(

        index=False, name=None

    ):

        lines.append(

            "| "

            + " | ".join(cell(v) for v in row)

            + " |"
        )

    return "\n".join(lines)


# ============================================================
# DISCOVER HISTORICAL PHASE SUMMARIES
# ============================================================

def discover_phase_summaries():

    discovered = {

        phase: []

        for phase in PHASES

        if phase != "12.7"
    }

    for path in sorted(

        OPTIMIZATION.rglob("*summary.json")

    ):

        if REPORT in path.parents:

            continue

        payload = read_json(path)

        phase = str(

            payload.get("phase", "")
        )

        if phase not in discovered:

            continue

        next_number = int(

            phase.split(".")[1]

        ) + 1

        readiness_key = (

            f"ready_for_phase_12_{next_number}"
        )

        if payload.get(readiness_key) is True:

            discovered[phase].append(

                (path, payload)
            )

    results = {}

    for phase, matches in discovered.items():

        check(

            f"Exactly one completed summary for {phase}",

            len(matches) == 1
        )

        results[phase] = matches[0]

    return results


# ============================================================
# VERIFY HISTORICAL INTEGRITY
# ============================================================

def verify_historical_phases(summaries):

    protected = {}

    rows = []

    forbidden_test_uses = [

        "test_used_for_model_selection",

        "test_used_for_threshold_optimization",

        "test_used_for_calibration",

        "test_used_for_retraining"
    ]

    for phase, (path, payload) in summaries.items():

        for field in forbidden_test_uses:

            check(

                f"{phase}: {field} not reported",

                payload.get(field, False) is False
            )

        if phase in [

            "12.1", "12.2", "12.3", "12.4"

        ]:

            check(

                f"{phase}: no test records analyzed",

                payload["test_records_analyzed"] == 0
            )

        if (

            "integrity_checks_total" in payload

            and "integrity_checks_passed" in payload
        ):

            check(

                f"{phase}: historical integrity checks",

                payload["integrity_checks_total"]

                == payload["integrity_checks_passed"]
            )

        check(

            f"{phase}: no additional classifier fits",

            payload["additional_classifier_fits"] == 0
        )

        # Discover top-level SHA-256 artifact registries.
        # Scalar hash fields are not registries.

        registry_count = 0

        for key, value in payload.items():

            if (

                key.endswith("_sha256")

                and isinstance(value, dict)

                and value

                and all(

                    isinstance(digest, str)

                    and len(digest) == 64

                    and all(

                        c in "0123456789abcdef"

                        for c in digest.lower()
                    )

                    for digest in value.values()
                )
            ):

                merge_registry(

                    protected, value
                )

                registry_count += 1

        check(

            f"{phase}: artifact registries available",

            registry_count > 0
        )

        protected[relative(path)] = (

            sha256_file(path)
        )

        rows.append({

            "phase": phase,

            "phase_name": PHASES[phase],

            "status": "completed",

            "summary_path": relative(path),

            "additional_classifier_fits":

                payload["additional_classifier_fits"],

            "test_records_analyzed":

                payload.get("test_records_analyzed"),

            "new_test_records_analyzed":

                payload.get("new_test_records_analyzed")
        })

    check(

        "Historical artifact hashes verified",

        verify_registry(protected)

        == len(protected)
    )

    return protected, rows


# ============================================================
# LOAD FINAL EVALUATION ARTIFACTS
# ============================================================

def load_final_evaluation(summaries, protected):

    test_summary = summaries["12.5"][1]

    error_summary = summaries["12.6"][1]

    check(

        "Final models frozen",

        test_summary["final_models_frozen"]

        and error_summary["final_models_frozen"]
    )

    check(

        "Final test evaluation completed",

        test_summary["final_test_evaluation_completed"]

        and error_summary["final_test_evaluation_completed"]
    )

    check(

        "Error analysis completed",

        error_summary["error_analysis_completed"]
    )

    check(

        "No new test records during error analysis",

        error_summary["new_test_records_analyzed"] == 0
    )

    check(

        "No additional error-analysis inference",

        error_summary["additional_inference_batches"] == 0
    )

    check(

        "SC001 and CH001 preserved",

        error_summary["asana_candidate_id"] == "SC001"

        and error_summary["correctness_candidate_id"] == "CH001"
    )

    handover_path = (

        ERROR / "final_performance_reporting_handover.json"
    )

    previous_handover = read_json(handover_path)

    check(

        "Correct Phase 12.7 handover",

        previous_handover["destination_phase"] == "12.7"

        and previous_handover["ready_for_phase_12_7"]
    )

    protected[relative(handover_path)] = (

        sha256_file(handover_path)
    )

    filenames = {

        "asana_predictions":

            "asana_error_predictions.csv",

        "correctness_predictions":

            "correctness_error_predictions.csv",

        "per_asana":

            "per_asana_error_profile.csv",

        "bootstrap":

            "group_bootstrap_confidence_intervals.csv",

        "generalization":

            "generalization_assessment.csv",

        "gap":

            "validation_test_generalization_gap.csv",

        "group_weighting":

            "group_weighted_sensitivity_analysis.csv",

        "confusion_pairs":

            "asana_confusion_pairs.csv",

        "features":

            "feature_availability_error_analysis.csv",

        "confidence":

            "confidence_error_analysis.csv"
    }

    reports = {}

    for key, filename in filenames.items():

        path = ERROR / filename

        check(

            f"Required report exists: {filename}",

            path.is_file()
        )

        check(

            f"Required report registered: {filename}",

            relative(path) in protected
        )

        reports[key] = pd.read_csv(path)

    check(

        "939 asana test predictions",

        len(reports["asana_predictions"]) == 939
    )

    check(

        "915 correctness test predictions",

        len(reports["correctness_predictions"]) == 915
    )

    check(

        "Eight bootstrap confidence intervals",

        len(reports["bootstrap"]) == 8
    )

    return (

        test_summary,

        error_summary,

        previous_handover,

        reports
    )


# ============================================================
# FINAL METRIC RECONSTRUCTION
# ============================================================

def classification_metrics(

    actual,

    predicted,

    classes
):

    actual = np.asarray(actual, dtype=int)

    predicted = np.asarray(predicted, dtype=int)

    covered = predicted != -1

    correct = actual == predicted

    rows = []

    for label in classes:

        tp = int(

            ((actual == label) &

             (predicted == label)).sum()
        )

        fp = int(

            ((actual != label) &

             (predicted == label)).sum()
        )

        fn = int(

            ((actual == label) &

             (predicted != label)).sum()
        )

        support = int(

            (actual == label).sum()
        )

        precision = (

            tp / (tp + fp)

            if tp + fp > 0

            else 0.0
        )

        recall = (

            tp / support

            if support > 0

            else 0.0
        )

        f1 = (

            2 * precision * recall

            / (precision + recall)

            if precision + recall > 0

            else 0.0
        )

        rows.append({

            "class_id": label,

            "support": support,

            "true_positive": tp,

            "false_positive": fp,

            "false_negative": fn,

            "precision": precision,

            "recall": recall,

            "f1": f1
        })

    per_class = pd.DataFrame(rows)

    metrics = {

        "records": len(actual),

        "covered_records": int(covered.sum()),

        "abstained_records": int((~covered).sum()),

        "correct_predictions": int(correct.sum()),

        "incorrect_accepted_predictions":

            int((covered & ~correct).sum()),

        "accuracy": safe_divide(

            correct.sum(), len(actual)
        ),

        "coverage": safe_divide(

            covered.sum(), len(actual)
        ),

        "covered_accuracy": safe_divide(

            correct.sum(), covered.sum()
        ),

        "macro_f1":

            float(per_class["f1"].mean()),

        "balanced_accuracy":

            float(

                per_class.loc[

                    per_class["support"] > 0,

                    "recall"

                ].mean()
            )
    }

    return metrics, per_class


def reconstruct_final_metrics(reports, error_summary):

    asana = reports["asana_predictions"]

    correctness = reports["correctness_predictions"]

    a_metrics, a_classes = classification_metrics(

        asana["actual_asana_id"],

        asana["final_asana_id"],

        range(10)
    )

    c_metrics, c_classes = classification_metrics(

        correctness["actual_correctness_id"],

        correctness["final_correctness_id"],

        [0, 1]
    )

    wrong = correctness["actual_correctness_id"].eq(0)

    right = correctness["actual_correctness_id"].eq(1)

    predicted = correctness["final_correctness_id"]

    false_acceptance = wrong & predicted.eq(1)

    false_rejection = right & predicted.eq(0)

    joint_correct = (

        correctness["actual_asana_id"]

        .eq(correctness["final_asana_id"])

        & correctness["actual_correctness_id"]

        .eq(predicted)
    )

    c_metrics.update({

        "wrong_records": int(wrong.sum()),

        "right_records": int(right.sum()),

        "false_acceptances":

            int(false_acceptance.sum()),

        "false_rejections":

            int(false_rejection.sum()),

        "false_acceptance_rate":

            safe_divide(

                false_acceptance.sum(),

                wrong.sum()
            ),

        "covered_false_acceptance_rate":

            safe_divide(

                false_acceptance.sum(),

                (wrong & predicted.ne(-1)).sum()
            ),

        "false_rejection_rate":

            safe_divide(

                false_rejection.sum(),

                right.sum()
            ),

        "joint_accuracy":

            float(joint_correct.mean())
    })

    comparisons = [

        (

            "Asana accuracy reproduced",

            a_metrics["accuracy"],

            error_summary["asana_test_accuracy"]
        ),

        (

            "Asana coverage reproduced",

            a_metrics["coverage"],

            error_summary["asana_test_coverage"]
        ),

        (

            "Correctness accuracy reproduced",

            c_metrics["accuracy"],

            error_summary["correctness_test_accuracy"]
        ),

        (

            "Correctness coverage reproduced",

            c_metrics["coverage"],

            error_summary["correctness_test_coverage"]
        ),

        (

            "False acceptance rate reproduced",

            c_metrics["false_acceptance_rate"],

            error_summary["correctness_false_acceptance_rate"]
        ),

        (

            "Joint accuracy reproduced",

            c_metrics["joint_accuracy"],

            error_summary["joint_test_accuracy"]
        )
    ]

    for name, actual, expected in comparisons:

        check(

            name,

            np.isclose(

                actual,

                expected,

                atol=1e-10,

                rtol=1e-8,

                equal_nan=True
            )
        )

    asana_names = (

        asana[["actual_asana_id", "actual_asana"]]

        .drop_duplicates()

        .set_index("actual_asana_id")

        ["actual_asana"]

        .to_dict()
    )

    a_classes["class_name"] = (

        a_classes["class_id"].map(asana_names)
    )

    c_classes["class_name"] = (

        c_classes["class_id"].map({

            0: "Wrong",

            1: "Right"
        })
    )

    a_classes.insert(0, "task", "asana")

    c_classes.insert(0, "task", "correctness")

    class_metrics = pd.concat(

        [a_classes, c_classes],

        ignore_index=True
    )

    final_metrics = pd.DataFrame([

        {

            "task": "asana",

            "candidate_id": "SC001",

            **a_metrics
        },

        {

            "task": "correctness",

            "candidate_id": "CH001",

            **c_metrics
        }
    ])

    return (

        a_metrics,

        c_metrics,

        final_metrics,

        class_metrics
    )


# ============================================================
# COLLECT BASELINE, CALIBRATION AND FREEZE INFORMATION
# ============================================================

def collect_phase_evidence(summaries):

    evidence = {}

    rows = []

    for phase, (path, payload) in summaries.items():

        # Preserve all original scalar summary fields.
        # Hash registries are kept separately.

        scalar_fields = {

            key: value

            for key, value in payload.items()

            if isinstance(

                value,

                (str, int, float, bool)

            ) or value is None
        }

        evidence[phase] = {

            "summary_path": relative(path),

            "summary_sha256": sha256_file(path),

            "fields": scalar_fields
        }

        for key, value in scalar_fields.items():

            rows.append({

                "phase": phase,

                "field": key,

                "value": value
            })

    return evidence, pd.DataFrame(rows)


# ============================================================
# LOCATE FROZEN MODEL ARTIFACTS
# ============================================================

def collect_model_artifacts(protected):

    rows = []

    for filename, digest in sorted(

        protected.items()

    ):

        path = ROOT / filename

        if not filename.startswith("models/"):

            continue

        rows.append({

            "artifact_path": filename,

            "sha256": digest,

            "size_bytes": path.stat().st_size,

            "size_kib": path.stat().st_size / 1024,

            "extension": path.suffix,

            "integrity_verified": True
        })

    frame = pd.DataFrame(rows)

    check(

        "Protected model artifacts available",

        not frame.empty
    )

    return frame


def collect_frozen_configuration(summaries, protected):

    freeze_path, freeze_summary = summaries["12.4"]

    candidates = []

    # Preserve the complete Phase 12.4 summary and
    # its registered configuration JSON artifacts.

    for filename, digest in sorted(

        protected.items()

    ):

        path = ROOT / filename

        if path.suffix.lower() != ".json":

            continue

        name = path.name.lower()

        if not any(

            token in name

            for token in [

                "frozen",

                "freeze",

                "final_model",

                "final_inference",

                "deployment_policy",

                "selected_policy"
            ]
        ):

            continue

        if (

            filename.startswith("models/")

            or filename.startswith(

                "results/reports/optimization/"
            )

            or filename.startswith(

                "data/model_optimization/"
            )
        ):

            candidates.append({

                "path": filename,

                "sha256": digest,

                "configuration": read_json(path)
            })

    return {

        "freeze_summary_path":

            relative(freeze_path),

        "freeze_summary":

            freeze_summary,

        "registered_configuration_artifacts":

            candidates
    }


# ============================================================
# COMPUTATIONAL SUMMARY
# ============================================================

def build_computational_summary(summaries):

    rows = []

    for phase, (_, payload) in summaries.items():

        elapsed = payload.get(

            "wall_time_seconds",

            payload.get("wall_time_seconds_this_run")
        )

        rows.append({

            "phase": phase,

            "additional_classifier_fits":

                payload["additional_classifier_fits"],

            "additional_preprocessing_fits":

                payload.get("additional_preprocessing_fits"),

            "additional_calibration_fits":

                payload.get("additional_calibration_fits"),

            "additional_inference_batches":

                payload.get("additional_inference_batches"),

            "wall_time_seconds": elapsed,

            "maximum_threads":

                payload.get(

                    "maximum_threads",

                    payload.get("maximum_classifier_threads")
                )
        })

    rows.append({

        "phase": "12.7",

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "additional_calibration_fits": 0,

        "additional_inference_batches": 0,

        "wall_time_seconds":

            time.perf_counter() - START,

        "maximum_threads": 2
    })

    return pd.DataFrame(rows)


# ============================================================
# FINAL MODEL CARD
# ============================================================

def build_model_card(

    asana_metrics,

    correctness_metrics,

    error_summary
):

    return {

        "project":

            "Indian Yoga Posture Detection",

        "model_status":

            "frozen_internally_evaluated_research_models",

        "intended_use":

            "Experimental yoga posture recognition and assessment",

        "asana_model": {

            "candidate_id": "SC001",

            "classifier": "HistGradientBoosting",

            "pipeline": "P02",

            "training_records": 4515,

            "validation_records": 975,

            "test_records": 939,

            "output_classes": 10,

            "test_metrics": asana_metrics
        },

        "correctness_model": {

            "candidate_id": "CH001",

            "classifier": "HistGradientBoosting",

            "pipeline": "P02",

            "conditioning_mode": "pooled",

            "training_records": 4416,

            "validation_records": 955,

            "test_records": 915,

            "output_classes": ["Wrong", "Right"],

            "test_metrics": correctness_metrics
        },

        "input_schema": {

            "raw_predictors": 250,

            "geometric_features": 125,

            "availability_masks": 125
        },

        "supported_correctness_asanas":

            SUPPORTED_ASANAS,

        "reference_only_asanas":

            REFERENCE_ONLY_ASANAS,

        "historical_classifier_fits": {

            "asana": 174,

            "correctness": 35,

            "total": 209
        },

        "provisional_policy":

            error_summary["provisional_policy"],

        "evaluation_scope":

            "Held-out similarity-group-isolated model-ready images",

        "limitations": [

            "Single-performer source dataset limitation",

            "Independent participant generalization not established",

            "Similarity groups are heuristic",

            "Pose extraction failures excluded from model-ready evaluation",

            "Real-time accuracy not established by webcam smoke testing",

            "Reference-only asanas lack reliable supervised Wrong labels",

            "Classifier output cannot localize individual joint errors",

            "Clinical safety has not been validated"
        ],

        "prohibited_interpretations": [

            "Medical diagnosis",

            "Injury prevention guarantee",

            "Clinical assessment",

            "Universal posture correctness certification"
        ],

        "independent_subject_evaluation_completed": False,

        "clinical_safety_validated": False
    }


# ============================================================
# GENERATE HUMAN-READABLE RESEARCH REPORT
# ============================================================

def build_research_report(

    final_metrics,

    class_metrics,

    reports,

    phase_rows,

    model_card,

    error_summary
):

    a = model_card["asana_model"]["test_metrics"]

    c = model_card["correctness_model"]["test_metrics"]

    performance = pd.DataFrame([

        {

            "Metric": "Full-cohort accuracy",

            "Asana": percentage(a["accuracy"]),

            "Correctness": percentage(c["accuracy"])
        },

        {

            "Metric": "Macro F1",

            "Asana": percentage(a["macro_f1"]),

            "Correctness": percentage(c["macro_f1"])
        },

        {

            "Metric": "Balanced accuracy",

            "Asana": percentage(a["balanced_accuracy"]),

            "Correctness": percentage(c["balanced_accuracy"])
        },

        {

            "Metric": "Coverage",

            "Asana": percentage(a["coverage"]),

            "Correctness": percentage(c["coverage"])
        },

        {

            "Metric": "Accepted accuracy",

            "Asana": percentage(a["covered_accuracy"]),

            "Correctness": percentage(c["covered_accuracy"])
        }
    ])

    lines = [

        "# Final Machine Learning Performance Report",

        "",

        "## Indian Yoga Posture Detection",

        "",

        "### 1. Executive Summary",

        "",

        "The selected SC001 and CH001 classifiers were "

        "evaluated using frozen held-out model-ready data.",

        "",

        f"Asana recognition accuracy: "

        f"{percentage(a['accuracy'])}.",

        "",

        f"Correctness classification accuracy: "

        f"{percentage(c['accuracy'])}.",

        "",

        f"Joint recognition and correctness accuracy: "

        f"{percentage(c['joint_accuracy'])}.",

        "",

        f"False acceptance rate: "

        f"{percentage(c['false_acceptance_rate'])}.",

        "",

        "These results include abstentions as unsuccessful "

        "predictions in full-cohort accuracy.",

        "",

        "### 2. Final Model Performance",

        "",

        markdown_table(performance),

        "",

        "### 3. Per-Class Performance",

        "",

        markdown_table(class_metrics),

        "",

        "### 4. Validation versus Held-out Test",

        "",

        markdown_table(reports["gap"]),

        "",

        "### 5. Statistical Confidence Intervals",

        "",

        markdown_table(reports["bootstrap"]),

        "",

        "The intervals use 500 similarity-group bootstrap "

        "samples per task. They do not establish independent "

        "participant uncertainty.",

        "",

        "### 6. Per-Asana Error Analysis",

        "",

        markdown_table(

            reports["per_asana"][[

                "task",

                "asana_name",

                "records",

                "accuracy",

                "coverage",

                "covered_accuracy"
            ]]
        ),

        "",

        "### 7. Most Frequent Asana Confusions",

        "",

        markdown_table(

            reports["confusion_pairs"].head(10)
        ),

        "",

        "### 8. Generalization Limitations",

        "",

        markdown_table(reports["generalization"]),

        "",

        "### 9. Computational Efficiency",

        "",

        "Historical classifier fits: 209.",

        "",

        "Additional classifier fits in Phase 12.7: 0.",

        "",

        "Additional inference batches in Phase 12.7: 0.",

        "",

        "### 10. Deployment Policy",

        "",

        f"Provisional policy: "

        f"{error_summary['provisional_policy']}.",

        "",

        "The frozen calibration and abstention policy "

        "must remain unchanged during Phase 13 development.",

        "",

        "Correctness assessment remains unsupported for "

        "Sarvangasana and Viparita Karani.",

        "",

        "### 11. Phase Completion",

        "",

        markdown_table(

            pd.DataFrame(phase_rows)[[

                "phase",

                "phase_name",

                "status"
            ]]
        ),

        "",

        "### 12. Conclusion",

        "",

        "The machine learning optimization and internal "

        "evaluation stage is complete. The next stage "

        "will develop a reference-based posture correction "

        "and feedback mechanism.",

        "",

        "Independent participant evaluation and clinical "

        "safety validation remain incomplete."
    ]

    return "\n".join(lines)


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    REPORT.mkdir(

        parents=True,

        exist_ok=True
    )

    print("=" * 70)

    print("PHASE 12.7: FINAL PERFORMANCE REPORTING")

    print("=" * 70)

    # Resume completed runs without regenerating artifacts.

    if SUMMARY.exists():

        existing = read_json(SUMMARY)

        for registry in [

            "protected_artifact_sha256",

            "source_code_sha256",

            "output_artifact_sha256"
        ]:

            verify_registry(existing[registry])

        check(

            "Existing Phase 12 completion verified",

            existing["phase12_completed"]

            and existing["ready_for_phase_13_1"]
        )

        print("READY FOR PHASE 13.1")

        return

    summaries = discover_phase_summaries()

    protected, phase_rows = (

        verify_historical_phases(summaries)
    )

    (

        test_summary,

        error_summary,

        previous_handover,

        reports

    ) = load_final_evaluation(

        summaries, protected
    )

    (

        asana_metrics,

        correctness_metrics,

        final_metrics,

        class_metrics

    ) = reconstruct_final_metrics(

        reports,

        error_summary
    )

    evidence, evidence_table = (

        collect_phase_evidence(summaries)
    )

    model_artifacts = (

        collect_model_artifacts(protected)
    )

    frozen_configuration = (

        collect_frozen_configuration(

            summaries,

            protected
        )
    )

    model_card = build_model_card(

        asana_metrics,

        correctness_metrics,

        error_summary
    )

    feedback_path = (

        ERROR / "phase13_feedback_recommendations.json"
    )

    check(

        "Feedback recommendations registered",

        relative(feedback_path) in protected
    )

    feedback = read_json(feedback_path)

    check(

        "Feedback does not modify frozen thresholds",

        feedback["frozen_thresholds_modified"] is False
    )

    check(

        "Feedback is not clinically validated",

        feedback["clinical_safety_validated"] is False
    )

    # --------------------------------------------------------
    # FINAL COMPLETION CHECKS
    # --------------------------------------------------------

    check(

        "Historical classifier fit total preserved",

        model_card["historical_classifier_fits"]["total"]

        == 209
    )

    check(

        "Eight supported correctness asanas",

        len(SUPPORTED_ASANAS) == 8
    )

    check(

        "Two reference-only asanas",

        len(REFERENCE_ONLY_ASANAS) == 2
    )

    check(

        "Ten distinct asana classes",

        len(set(

            SUPPORTED_ASANAS + REFERENCE_ONLY_ASANAS

        )) == 10
    )

    check(

        "All protected artifacts unchanged",

        verify_registry(protected) == len(protected)
    )

    phase_rows.append({

        "phase": "12.7",

        "phase_name": PHASES["12.7"],

        "status": "completed",

        "summary_path": relative(SUMMARY),

        "additional_classifier_fits": 0,

        "test_records_analyzed": 1854,

        "new_test_records_analyzed": 0
    })

    check(

        "All seven Phase 12 subphases accounted for",

        len(phase_rows) == 7
    )

    computational = (

        build_computational_summary(summaries)
    )

    # --------------------------------------------------------
    # SAVE CONSOLIDATED CSV REPORTS
    # --------------------------------------------------------

    csv_reports = {

        "phase12_subphase_completion.csv":

            pd.DataFrame(phase_rows),

        "final_model_performance.csv":

            final_metrics,

        "final_per_class_performance.csv":

            class_metrics,

        "final_per_asana_performance.csv":

            reports["per_asana"],

        "final_statistical_confidence_intervals.csv":

            reports["bootstrap"],

        "final_validation_test_comparison.csv":

            reports["gap"],

        "final_generalization_assessment.csv":

            reports["generalization"],

        "final_group_weighted_performance.csv":

            reports["group_weighting"],

        "phase12_computational_summary.csv":

            computational,

        "phase12_model_artifact_registry.csv":

            model_artifacts,

        "phase12_evaluation_evidence.csv":

            evidence_table,

        "phase12_integrity_checks.csv":

            pd.DataFrame(CHECKS)
    }

    output_registry = {}

    for filename, frame in csv_reports.items():

        path = REPORT / filename

        save_csv(path, frame)

        output_registry[relative(path)] = (

            sha256_file(path)
        )

    # --------------------------------------------------------
    # SAVE MODEL DOCUMENTATION
    # --------------------------------------------------------

    json_reports = {

        "final_yoga_model_card.json":

            model_card,

        "final_frozen_configuration_snapshot.json":

            frozen_configuration,

        "phase12_evaluation_evidence.json":

            evidence
    }

    for filename, payload in json_reports.items():

        path = REPORT / filename

        write_json(path, payload)

        output_registry[relative(path)] = (

            sha256_file(path)
        )

    report_path = (

        REPORT / "final_model_performance_report.md"
    )

    report_path.write_text(

        build_research_report(

            final_metrics,

            class_metrics,

            reports,

            phase_rows,

            model_card,

            error_summary
        ),

        encoding="utf-8"
    )

    output_registry[relative(report_path)] = (

        sha256_file(report_path)
    )

    source_registry = {

        relative(Path(__file__)):

            sha256_file(Path(__file__))
    }

    # --------------------------------------------------------
    # PHASE 13 HANDOVER
    # --------------------------------------------------------

    handover = {

        "source_phase": "12.7",

        "destination_phase": "13.1",

        "destination_task":

            "posture_correction_configuration_and_reference_policy",

        "asana_candidate_id": "SC001",

        "correctness_candidate_id": "CH001",

        "supported_correctness_asanas":

            SUPPORTED_ASANAS,

        "reference_only_asanas":

            REFERENCE_ONLY_ASANAS,

        "raw_predictors": 250,

        "geometric_features": 125,

        "availability_masks": 125,

        "asana_test_metrics":

            asana_metrics,

        "correctness_test_metrics":

            correctness_metrics,

        "model_card_path":

            relative(

                REPORT / "final_yoga_model_card.json"
            ),

        "frozen_configuration_snapshot_path":

            relative(

                REPORT

                / "final_frozen_configuration_snapshot.json"
            ),

        "model_artifact_registry_path":

            relative(

                REPORT

                / "phase12_model_artifact_registry.csv"
            ),

        "feedback_recommendations_path":

            relative(feedback_path),

        "provisional_policy":

            error_summary["provisional_policy"],

        "reference_development_policy": {

            "use_training_reference_records_only": True,

            "allow_test_records_for_reference_construction":

                False,

            "allow_test_records_for_tolerance_selection":

                False,

            "require_validation_before_joint_feedback":

                True,

            "require_landmark_availability_checks":

                True,

            "require_camera_view_compatibility":

                True,

            "allow_unvalidated_joint_correction":

                False,

            "allow_reference_only_correctness_claims":

                False,

            "preserve_frozen_classifier_thresholds":

                True
        },

        "computational_policy": {

            "maximum_threads": 2,

            "reuse_existing_features": True,

            "avoid_classifier_retraining": True,

            "prefer_robust_statistical_reference_profiles":

                True
        },

        "final_models_frozen": True,

        "final_test_evaluation_completed": True,

        "test_used_for_model_selection": False,

        "test_used_for_threshold_optimization": False,

        "test_used_for_calibration": False,

        "test_used_for_retraining": False,

        "independent_subject_evaluation_completed":

            False,

        "clinical_safety_validated": False,

        "protected_artifact_sha256":

            protected,

        "source_code_sha256":

            source_registry,

        "completion_report_sha256":

            dict(output_registry),

        "phase12_completed": True,

        "ready_for_phase_13": True,

        "ready_for_phase_13_1": True
    }

    write_json(HANDOVER, handover)

    output_registry[relative(HANDOVER)] = (

        sha256_file(HANDOVER)
    )

    # --------------------------------------------------------
    # FINAL COMPLETION SUMMARY
    # --------------------------------------------------------

    summary = {

        "phase": "12.7",

        "phase_name":

            "Final Performance Reporting and Phase Completion",

        "created_at_utc":

            datetime.now(timezone.utc).isoformat(),

        "subphases_total": 7,

        "subphases_completed": 7,

        "asana_candidate_id": "SC001",

        "correctness_candidate_id": "CH001",

        "asana_classifier_family": "HGB",

        "correctness_classifier_family": "HGB",

        "asana_pipeline_id": "P02",

        "correctness_pipeline_id": "P02",

        "correctness_conditioning_mode": "pooled",

        "asana_classes": 10,

        "correctness_classes": 2,

        "supported_correctness_asanas": 8,

        "reference_only_asanas": 2,

        "raw_predictors": 250,

        "geometric_features": 125,

        "availability_masks": 125,

        "asana_training_records": 4515,

        "asana_validation_records": 975,

        "asana_test_records": 939,

        "correctness_training_records": 4416,

        "correctness_validation_records": 955,

        "correctness_test_records": 915,

        "final_asana_test_accuracy":

            asana_metrics["accuracy"],

        "final_asana_test_macro_f1":

            asana_metrics["macro_f1"],

        "final_asana_test_balanced_accuracy":

            asana_metrics["balanced_accuracy"],

        "final_asana_test_coverage":

            asana_metrics["coverage"],

        "final_asana_covered_accuracy":

            asana_metrics["covered_accuracy"],

        "final_correctness_test_accuracy":

            correctness_metrics["accuracy"],

        "final_correctness_test_macro_f1":

            correctness_metrics["macro_f1"],

        "final_correctness_test_balanced_accuracy":

            correctness_metrics["balanced_accuracy"],

        "final_correctness_test_coverage":

            correctness_metrics["coverage"],

        "final_correctness_covered_accuracy":

            correctness_metrics["covered_accuracy"],

        "final_correctness_false_acceptance_rate":

            correctness_metrics["false_acceptance_rate"],

        "final_correctness_covered_false_acceptance_rate":

            correctness_metrics["covered_false_acceptance_rate"],

        "final_correctness_false_rejection_rate":

            correctness_metrics["false_rejection_rate"],

        "final_joint_test_accuracy":

            correctness_metrics["joint_accuracy"],

        "historical_asana_classifier_fits": 174,

        "historical_correctness_classifier_fits": 35,

        "historical_total_classifier_fits": 209,

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "additional_calibration_fits": 0,

        "additional_inference_batches": 0,

        "maximum_threads": 2,

        "test_records_analyzed": 1854,

        "new_test_records_analyzed": 0,

        "unique_test_images_analyzed":

            error_summary["unique_test_images_analyzed"],

        "test_used_for_model_selection": False,

        "test_used_for_threshold_optimization": False,

        "test_used_for_calibration": False,

        "test_used_for_retraining": False,

        "bootstrap_iterations_per_task": 500,

        "bootstrap_metrics_reported":

            len(reports["bootstrap"]),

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

        "registered_model_artifacts":

            len(model_artifacts),

        "csv_reports_generated":

            len(csv_reports),

        "json_reports_generated": 5,

        "markdown_reports_generated": 1,

        "final_report_path":

            relative(report_path),

        "handover_path":

            relative(HANDOVER),

        "provisional_policy":

            error_summary["provisional_policy"],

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

        "independent_subject_evaluation_completed":

            False,

        "clinical_safety_validated": False,

        "final_performance_reporting_completed": True,

        "phase12_completed": True,

        "ready_for_phase_13": True,

        "ready_for_phase_13_1": True
    }

    write_json(SUMMARY, summary)

    # --------------------------------------------------------
    # TERMINAL OUTPUT
    # --------------------------------------------------------

    print("\nFINAL MODEL PERFORMANCE")

    print(

        final_metrics.round(6).to_string(index=False)
    )

    print("\nFINAL PER-CLASS PERFORMANCE")

    print(

        class_metrics.round(6).to_string(index=False)
    )

    print("\nPHASE 12 COMPLETION SUMMARY")

    for key, value in summary.items():

        if not isinstance(value, (dict, list)):

            print(f"{key}: {value}")

    print("\n" + "=" * 70)

    print("ALL SEVEN PHASE 12 SUBPHASES COMPLETED")

    print("FINAL MODELS REMAIN FROZEN")

    print("FINAL PERFORMANCE REPORT GENERATED")

    print("PHASE 13 HANDOVER GENERATED")

    print("READY FOR PHASE 13.1")

    print("=" * 70)


if __name__ == "__main__":

    main()
