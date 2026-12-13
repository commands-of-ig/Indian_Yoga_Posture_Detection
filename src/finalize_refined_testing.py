"""
Phase 12.9.8
Final refinement testing report and handover.
"""

import time

import pandas as pd

from refined_model_registry import (
    ROOT,
    RefinedModelRegistry,
    read_json,
    write_json,
    sha256_file,
    verify_registry
)


START = time.perf_counter()

REPORT_DIR = (
    ROOT
    / "results/reports/refinement/final_testing"
)

PREVIOUS_DIR = (
    ROOT
    / "results/reports/refinement/completion"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


registry = RefinedModelRegistry(
    verify_integrity=True
)

previous_summary = read_json(
    PREVIOUS_DIR
    / "model_refinement_completion_summary.json"
)

handover_path = (
    PREVIOUS_DIR
    / "final_refined_testing_handover.json"
)

previous_handover = read_json(
    handover_path
)

assert previous_summary[
    "phase_12_9_7_completed"
] is True

assert sha256_file(handover_path) == (
    previous_summary["handover_sha256"]
)

protected = previous_handover[
    "protected_artifact_sha256"
]

verify_registry(protected)

session_paths = sorted(
    REPORT_DIR.glob(
        "*/refined_testing_summary.json"
    )
)

if not session_paths:

    raise RuntimeError(
        "No completed testing sessions"
    )


session_records = []

session_registry = {}

all_metrics = []

for path in session_paths:

    report = read_json(path)

    assert report["phase"] == "12.9.8"

    assert report[
        "identity_control_passed"
    ] is True

    assert report[
        "additional_classifier_fits"
    ] == 0

    assert report[
        "test_records_used_for_refinement"
    ] == 0

    verify_registry(
        report["output_artifact_sha256"]
    )

    verify_registry({
        report["source_prediction_path"]:

            report["source_prediction_sha256"]
    })

    session_registry[
        path.relative_to(ROOT).as_posix()
    ] = sha256_file(path)

    session_registry.update(
        report["output_artifact_sha256"]
    )

    session_registry[
        report["source_prediction_path"]
    ] = report[
        "source_prediction_sha256"
    ]

    session_records.append({
        "session": path.parent.name,

        "mode": report["mode"],

        "processed_records":
            report["processed_records"],

        "pose_detected_records":
            report["pose_detected_records"],

        "pose_detection_rate":
            report["pose_detection_rate"],

        "mean_available_features":
            report["mean_available_features"],

        "baseline_mean_processing_ms":
            report.get(
                "baseline_mean_processing_ms"
            ),

        "baseline_p95_processing_ms":
            report.get(
                "baseline_p95_processing_ms"
            ),

        "identity_control_passed":
            report["identity_control_passed"],

        "active_refinement_comparison_completed":
            report[
                "active_refinement_comparison_completed"
            ]
    })

    for version, key in [
        (
            "Version 1",
            "version_1_metrics"
        ),

        (
            "Version 2 identity control",
            "version_2_control_metrics"
        )
    ]:

        all_metrics.append({
            "session": path.parent.name,

            "mode": report["mode"],

            "version": version,

            **report[key]
        })


sessions = pd.DataFrame(
    session_records
)

metrics = pd.DataFrame(
    all_metrics
)

output_registry = {}


def save_csv(frame, filename):

    path = REPORT_DIR / filename

    frame.to_csv(
        path,

        index=False
    )

    output_registry[
        path.relative_to(ROOT).as_posix()
    ] = sha256_file(path)

    print("[SAVED]", filename)


def save_json(content, filename):

    path = REPORT_DIR / filename

    write_json(
        path,
        content
    )

    output_registry[
        path.relative_to(ROOT).as_posix()
    ] = sha256_file(path)

    print("[SAVED]", filename)

    return path


save_csv(
    sessions,

    "final_testing_session_summary.csv"
)

save_csv(
    metrics,

    "final_testing_classification_metrics.csv"
)

image_sessions = int(
    sessions["mode"].isin([
        "image",
        "folder"
    ]).sum()
)

webcam_sessions = int(
    sessions["mode"].eq(
        "webcam"
    ).sum()
)

video_sessions = int(
    sessions["mode"].eq(
        "video"
    ).sum()
)

eligible = (
    registry.get_experimental_components()
)

practical_testing_completed = (
    image_sessions > 0

    and webcam_sessions > 0
)

readiness = pd.DataFrame([
    {
        "requirement":
            "Version 1 artifacts verified",

        "satisfied": True
    },

    {
        "requirement":
            "Image testing performed",

        "satisfied": image_sessions > 0
    },

    {
        "requirement":
            "Webcam testing performed",

        "satisfied": webcam_sessions > 0
    },

    {
        "requirement":
            "Identity control verified",

        "satisfied": True
    },

    {
        "requirement":
            "Independent inference parity verified",

        "satisfied": False
    },

    {
        "requirement":
            "Active Version 2 integration verified",

        "satisfied": False
    },

    {
        "requirement":
            "Real temporal accuracy validated",

        "satisfied": False
    },

    {
        "requirement":
            "Independent subject evaluation verified",

        "satisfied": False
    }
])

save_csv(
    readiness,

    "final_refinement_validation_status.csv"
)

verify_registry(protected)

total_records = int(
    sessions["processed_records"].sum()
)

total_pose_records = int(
    sessions["pose_detected_records"].sum()
)

# Phase 13 can use the existing frozen Version 1
# models without depending on unvalidated refinements.

phase13_handover = {
    "source_phase": "12.9.8",

    "destination_phase": "13.1",

    "destination_task":
        "correction_configuration_and_reference_policy",

    "default_inference_version": "1.0",

    "asana_classifier_id": "SC001",

    "correctness_classifier_id": "CH001",

    "geometric_features": 125,

    "availability_masks": 125,

    "raw_predictors": 250,

    "supported_correctness_asanas": [
        "Anantasana",

        "Ardhakati Chakrasana",

        "Bhujangasana",

        "Kati Chakrasana",

        "Marjariasana",

        "Parvatasana",

        "Tadasana",

        "Vajrasana"
    ],

    "reference_only_asanas": [
        "Sarvangasana",

        "Viparita Karani"
    ],

    "reference_profile_split": "train",

    "tolerance_selection_split":
        "validation",

    "reference_profile_correctness":
        "Right",

    "require_step_aware_references": True,

    "require_landmark_reliability": True,

    "require_minimum_group_support": True,

    "require_view_compatibility": True,

    "allow_test_records_for_refinement":
        False,

    "allow_frozen_model_modification":
        False,

    "allow_unvalidated_refinement_deployment":
        False,

    "recommended_reference_statistics": [
        "median",

        "interquartile_range",

        "median_absolute_deviation",

        "robust_percentiles"
    ],

    "maximum_threads": 2,

    "eligible_experimental_components":
        eligible,

    "active_refinement_integration_completed":
        False,

    "practical_baseline_testing_completed":
        practical_testing_completed,

    "clinical_safety_validated": False,

    "protected_artifact_sha256":
        protected,

    "testing_evidence_sha256":
        session_registry,

    "ready_for_phase_13_1":
        practical_testing_completed
}

next_handover_path = save_json(
    phase13_handover,

    "posture_correction_refinement_handover.json"
)

summary = {
    "phase": "12.9.8",

    "phase_name":
        "Final Image and Webcam Retesting",

    "testing_sessions":
        len(sessions),

    "image_sessions":
        image_sessions,

    "webcam_sessions":
        webcam_sessions,

    "video_sessions":
        video_sessions,

    "processed_records":
        total_records,

    "pose_detected_records":
        total_pose_records,

    "pooled_observed_pose_detection_rate":
        total_pose_records / total_records,

    "eligible_experimental_components":
        eligible,

    "identity_control_completed":
        True,

    "practical_baseline_testing_completed":
        practical_testing_completed,

    "independent_inference_parity_verified":
        False,

    "active_refined_pipeline_validated":
        False,

    "version_2_superiority_established":
        False,

    "independent_subject_evaluation_completed":
        False,

    "real_temporal_accuracy_validated":
        False,

    "additional_classifier_fits": 0,

    "additional_calibration_fits": 0,

    "test_records_used_for_refinement": 0,

    "maximum_threads": 2,

    "frozen_deployment_artifacts_unchanged":
        True,

    "deployment_approved": False,

    "clinical_safety_validated": False,

    "protected_artifact_sha256":
        protected,

    "testing_evidence_sha256":
        session_registry,

    "output_artifact_sha256":
        dict(output_registry),

    "handover_sha256":
        sha256_file(next_handover_path),

    "wall_time_seconds":
        time.perf_counter() - START,

    "phase_12_9_8_baseline_testing_completed":
        practical_testing_completed,

    "phase_12_9_8_completed":
        False,

    "ready_for_phase_13_1":
        practical_testing_completed
}

save_json(
    summary,

    "final_refined_testing_completion_summary.json"
)

print()
print("=" * 70)
print("FINAL REFINEMENT TESTING REPORT")
print("=" * 70)

print("Sessions:", len(sessions))

print("Image sessions:", image_sessions)

print("Webcam sessions:", webcam_sessions)

print("Processed records:", total_records)

print(
    "Observed pooled pose detection rate:",

    round(
        summary[
            "pooled_observed_pose_detection_rate"
        ] * 100,
        2
    ),
    "%"
)

print("Identity control: PASSED")

print("Frozen models unchanged: True")

print("Active Version 2 validation: PENDING")

print("Additional classifier fits: 0")

print(
    "Ready for Phase 13.1 using Version 1:",

    practical_testing_completed
)