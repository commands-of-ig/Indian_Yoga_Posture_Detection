
"""
Phase 11.8: Finalize Correctness Training.

Completes Phase 11 after:
- Successful model serialization
- Integrated inference verification
- Preliminary webcam smoke test

No additional model fitting.
No independent test dataset evaluation.
"""

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

from correctness_cv_engine import (
    require,
    read_json,
    write_json,
    save_csv,
    sha256_file,
    merge_registry,
    verify_hash_registry
)

from integrated_yoga_inference_engine import (
    IntegratedYogaInferenceEngine
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_ROOT = PROJECT_ROOT / (
    "results/reports/correctness"
)

OUTPUT_DIR = REPORT_ROOT / "completion"

SUMMARY_PATH = OUTPUT_DIR / (
    "correctness_phase_completion_summary.json"
)

HANDOVER_PATH = OUTPUT_DIR / (
    "model_optimization_handover.json"
)

CHECKS = []


# ============================================================
# UTILITIES
# ============================================================

def relative_path(path):

    return Path(path).relative_to(
        PROJECT_ROOT
    ).as_posix()


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check_name": name,

        "status":
            "PASS" if passed else "FAIL"
    })

    print(
        "[PASS]" if passed else "[FAIL]",
        name
    )

    require(passed, name)


# ============================================================
# HISTORICAL PHASE SUMMARY DISCOVERY
# ============================================================

def discover_phase_summaries():

    expected = [
        "11.1",
        "11.2",
        "11.3",
        "11.4",
        "11.5",
        "11.6",
        "11.7"
    ]

    discovered = {
        phase: []
        for phase in expected
    }

    for path in sorted(
        REPORT_ROOT.rglob("*summary.json")
    ):

        if OUTPUT_DIR in path.parents:

            continue

        data = read_json(path)

        phase = str(data.get("phase", ""))

        if phase not in discovered:

            continue

        next_phase = (
            f"11.{int(phase.split('.')[1]) + 1}"
        )

        ready_key = (
            "ready_for_phase_"
            + next_phase.replace(".", "_")
        )

        if data.get(ready_key) is True:

            discovered[phase].append(
                (path, data)
            )

    selected = {}

    for phase in expected:

        candidates = discovered[phase]

        check(
            f"Unique completed summary for {phase}",
            len(candidates) == 1
        )

        selected[phase] = candidates[0]

    return selected


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print("PHASE 11.8: CORRECTNESS TRAINING COMPLETION")

    print("=" * 75)

    require(
        not SUMMARY_PATH.exists(),
        "Phase 11 completion summary already exists."
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summaries = discover_phase_summaries()

    serialization_path, serialization = (
        summaries["11.7"]
    )

    serialization_handover_path = (
        REPORT_ROOT
        / "serialization"
        / "correctness_serialization_handover.json"
    )

    handover = read_json(
        serialization_handover_path
    )

    webcam_path = (
        REPORT_ROOT
        / "webcam"
        / "webcam_session_summary.json"
    )

    webcam = read_json(webcam_path)

    # --------------------------------------------------------
    # VERIFY HISTORICAL PHASES
    # --------------------------------------------------------

    protected = {}

    completion_rows = []

    for phase, (path, summary) in summaries.items():

        check(
            f"{phase}: test dataset untouched",
            summary["test_records_analyzed"] == 0
        )

        if (
            "integrity_checks_total" in summary
            and "integrity_checks_passed" in summary
        ):

            check(
                f"{phase}: historical integrity checks",
                summary["integrity_checks_total"]
                == summary["integrity_checks_passed"]
            )

        if "protected_artifacts_unchanged" in summary:

            check(
                f"{phase}: protected artifacts unchanged",
                summary["protected_artifacts_unchanged"]
            )

        for key in [
            "protected_artifact_sha256",
            "source_code_sha256",
            "output_report_sha256",
            "checkpoint_sha256",
            "model_artifact_sha256"
        ]:

            merge_registry(
                protected,
                summary.get(key, {})
            )

        merge_registry(
            protected,
            {
                relative_path(path):
                    sha256_file(path)
            }
        )

        completion_rows.append({
            "phase": phase,

            "phase_name":
                summary.get(
                    "phase_name",
                    "Correctness training subphase"
                ),

            "status": "COMPLETED",

            "summary_path":
                relative_path(path),

            "test_records_analyzed": 0
        })

    # --------------------------------------------------------
    # VERIFY SERIALIZATION
    # --------------------------------------------------------

    conditions = {
        "Serialization completed":
            serialization[
                "correctness_serialization_completed"
            ],

        "Integrated inference validated":
            serialization[
                "integrated_inference_validated"
            ],

        "Correct asana candidate":
            serialization["asana_candidate_id"]
            == "SC001",

        "Correct correctness candidate":
            serialization["correctness_candidate_id"]
            == "CH001",

        "Global correctness architecture":
            serialization["conditioning_mode"]
            == "pooled",

        "Thirty-five cumulative correctness fits":
            serialization["cumulative_classifier_fits"]
            == 35,

        "955 correctness predictions reproduced":
            serialization[
                "validation_predictions_reproduced"
            ] == 955,

        "955 asana predictions reproduced":
            serialization[
                "asana_predictions_reproduced"
            ] == 955,

        "All inference tests passed":
            serialization["inference_tests_total"]
            == serialization["inference_tests_passed"],

        "Correctness model not retrained":
            not serialization["classifier_retrained"],

        "Final model remains unfrozen":
            not serialization["final_model_frozen"]
    }

    for name, passed in conditions.items():

        check(name, passed)

    # --------------------------------------------------------
    # VERIFY WEBCAM SESSION
    # --------------------------------------------------------

    webcam_conditions = {
        "Correct webcam phase":
            webcam["phase"] == "11.8",

        "Webcam smoke test passed":
            webcam["webcam_smoke_test_passed"],

        "Webcam test completed":
            webcam["webcam_test_completed"],

        "Webcam ready for phase completion":
            webcam["ready_for_phase_completion"],

        "Correct webcam asana candidate":
            webcam["asana_candidate_id"]
            == serialization["asana_candidate_id"],

        "Correct webcam correctness candidate":
            webcam["correctness_candidate_id"]
            == serialization["correctness_candidate_id"],

        "At least 30 processed frames":
            webcam["processed_frames"] >= 30,

        "At least 10 correctness predictions":
            webcam["correctness_prediction_frames"] >= 10,

        "Webcam displayed frames":
            webcam["displayed_frames"] > 0,

        "Positive session duration":
            webcam["session_duration_seconds"] > 0,

        "No webcam runtime errors":
            webcam["error_message"] is None,

        "No additional webcam classifier fits":
            webcam["additional_classifier_fits"] == 0,

        "No additional webcam preprocessing fits":
            webcam["additional_preprocessing_fits"] == 0,

        "No webcam test dataset access":
            webcam["test_records_analyzed"] == 0,

        "No video recording":
            not webcam["video_recorded"],

        "No landmark coordinates saved":
            not webcam["landmark_coordinates_saved"],

        "No unsupported accuracy claim":
            not webcam["webcam_accuracy_measured"]
    }

    for name, passed in webcam_conditions.items():

        check(name, passed)

    webcam_frame_path = (
        REPORT_ROOT
        / "webcam"
        / "webcam_frame_metrics.csv"
    )

    frames = pd.read_csv(webcam_frame_path)

    check(
        "Webcam frame count reproduced",
        len(frames) == webcam["processed_frames"]
    )

    check(
        "Webcam frame identities unique",
        frames["frame_index"].is_unique
    )

    check(
        "Correctness prediction count reproduced",
        int(
            frames["status"]
            .eq("prediction_available")
            .sum()
        ) == webcam["correctness_prediction_frames"]
    )

    check(
        "Right/Wrong prediction accounting",
        webcam["right_predictions"]
        + webcam["wrong_predictions"]
        == webcam["correctness_prediction_frames"]
    )

    check(
        "Correctness abstention accounting",
        webcam["correctness_prediction_frames"]
        + webcam["correctness_abstentions"]
        == webcam["processed_frames"]
    )

    check(
        "Feature availability within frozen bounds",
        frames["available_features"]
        .between(0, 125).all()
    )

    # --------------------------------------------------------
    # PROTECT HANDOVER AND WEBCAM ARTIFACTS
    # --------------------------------------------------------

    for key in [
        "protected_artifact_sha256",
        "source_code_sha256",
        "serialization_report_sha256",
        "model_artifact_sha256",
        "checkpoint_sha256"
    ]:

        merge_registry(
            protected,
            handover.get(key, {})
        )

    merge_registry(
        protected,
        webcam["output_report_sha256"]
    )

    source_files = [
        "src/preliminary_webcam_engine.py",
        "src/test_yoga_webcam.py",
        "src/finalize_correctness_training.py"
    ]

    source_registry = {
        filename:
            sha256_file(
                PROJECT_ROOT / filename
            )

        for filename in source_files
    }

    merge_registry(
        protected,
        source_registry
    )

    merge_registry(
        protected,
        {
            relative_path(
                serialization_handover_path
            ):
                sha256_file(
                    serialization_handover_path
                ),

            relative_path(webcam_path):
                sha256_file(webcam_path)
        }
    )

    check(
        "Historical and webcam artifact hashes verified",
        verify_hash_registry(protected)
        == len(protected)
    )

    # --------------------------------------------------------
    # FINAL MODEL RELOAD
    # --------------------------------------------------------

    engine = IntegratedYogaInferenceEngine.load()

    information = engine.get_model_information()

    check(
        "Asana candidate reload successful",
        information["asana_model"]["experiment_id"]
        == "SC001"
    )

    check(
        "Correctness candidate reload successful",
        information["correctness_model"]["experiment_id"]
        == "CH001"
    )

    check(
        "Frozen feature schema retained",
        information["raw_predictors"] == 250
    )

    check(
        "Eight supported correctness asanas",
        len(
            information["correctness_model"][
                "supported_asanas"
            ]
        ) == 8
    )

    check(
        "Reference-only asana policy preserved",
        set(
            information["correctness_model"][
                "reference_only_asanas"
            ]
        ) == {
            "Sarvangasana",
            "Viparita Karani"
        }
    )

    completion_rows.append({
        "phase": "11.8",

        "phase_name":
            "Preliminary Webcam Testing and Completion",

        "status": "COMPLETED",

        "summary_path":
            relative_path(webcam_path),

        "test_records_analyzed": 0
    })

    check(
        "All eight optimized subphases completed",
        len(completion_rows) == 8
    )

    check(
        "Protected artifacts remain unchanged",
        verify_hash_registry(protected)
        == len(protected)
    )

    # --------------------------------------------------------
    # GENERATE REPORTS
    # --------------------------------------------------------

    model_comparison = pd.DataFrame([
        {
            "task": "asana",

            "candidate_id": "SC001",

            "classifier_family": "HGB",

            "pipeline_id": "P02",

            "training_records": 4515,

            "validation_records": 975,

            "output_classes": 10,

            "model_path":
                handover["asana_model_path"],

            "model_sha256":
                handover["asana_model_sha256"]
        },

        {
            "task": "supervised_correctness",

            "candidate_id": "CH001",

            "classifier_family": "HGB",

            "pipeline_id": "P02",

            "training_records": 4416,

            "validation_records": 955,

            "output_classes": 2,

            "model_path":
                handover["correctness_model_path"],

            "model_sha256":
                handover["correctness_model_sha256"]
        }
    ])

    webcam_performance = pd.DataFrame([
        {
            "stage": stage,
            **values
        }

        for stage, values in webcam["latency"].items()
    ])

    reports = {
        "phase11_subphase_completion.csv":
            pd.DataFrame(completion_rows),

        "phase11_integrity_checks.csv":
            pd.DataFrame(CHECKS),

        "phase11_selected_models.csv":
            model_comparison,

        "phase11_webcam_performance.csv":
            webcam_performance
    }

    output_registry = {}

    for filename, frame in reports.items():

        path = OUTPUT_DIR / filename

        save_csv(path, frame)

        output_registry[
            relative_path(path)
        ] = sha256_file(path)

    # --------------------------------------------------------
    # PHASE 12 HANDOVER
    # --------------------------------------------------------

    next_handover = {
        "source_phase": "11.8",

        "destination_phase": "12.1",

        "destination_task":
            "model_optimization_and_evaluation",

        "asana_candidate_id": "SC001",

        "correctness_candidate_id": "CH001",

        "asana_model_path":
            handover["asana_model_path"],

        "asana_model_sha256":
            handover["asana_model_sha256"],

        "correctness_model_path":
            handover["correctness_model_path"],

        "correctness_model_sha256":
            handover["correctness_model_sha256"],

        "integration_manifest_path":
            handover["integration_manifest_path"],

        "integration_manifest_sha256":
            handover["integration_manifest_sha256"],

        "correctness_conditioning_mode": "pooled",

        "supported_asanas":
            handover["supported_asanas"],

        "reference_only_asanas":
            handover["reference_only_asanas"],

        "asana_training_records": 4515,

        "asana_validation_records": 975,

        "asana_test_records_reserved": 939,

        "correctness_training_records": 4416,

        "correctness_validation_records": 955,

        "correctness_test_records_reserved": 915,

        "raw_predictors": 250,

        "geometric_features": 125,

        "availability_masks": 125,

        "minimum_available_features": 1,

        "target_encoding":
            {"Wrong": 0, "Right": 1},

        "asana_historical_classifier_fits": 174,

        "correctness_historical_classifier_fits":
            serialization["cumulative_classifier_fits"],

        "maximum_classifier_threads": 2,

        "correctness_validation_metrics":
            handover["validation_metrics"],

        "integrated_model_latency":
            handover["latency_metrics"],

        "preliminary_webcam_summary":
            webcam,

        "evaluation_policy":
            handover["evaluation_policy"],

        "computational_policy":
            handover["computational_policy"],

        "preserve_frozen_dataset_assignments": True,

        "test_model_selection_allowed": False,

        "freeze_models_before_test_evaluation": True,

        "avoid_unnecessary_retraining": True,

        "probability_calibration_pending": True,

        "confidence_threshold_validation_pending": True,

        "independent_subject_evaluation_pending": True,

        "reference_only_correctness_validation_pending": True,

        "protected_artifact_sha256":
            protected,

        "source_code_sha256":
            source_registry,

        "completion_report_sha256":
            dict(output_registry),

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "final_models_frozen": False,

        "final_test_evaluation_completed": False,

        "clinical_safety_validated": False,

        "phase11_completed": True,

        "ready_for_phase_12": True,

        "ready_for_phase_12_1": True
    }

    write_json(
        HANDOVER_PATH,
        next_handover
    )

    output_registry[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(HANDOVER_PATH)

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    summary = {
        "phase": "11.8",

        "phase_name":
            "Correctness Training Completion",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "roadmap_version":
            "optimized_8_subphases",

        "historical_subphase_summaries": 7,

        "subphases_completed": 8,

        "subphases_expected": 8,

        "asana_candidate_id": "SC001",

        "correctness_candidate_id": "CH001",

        "correctness_classifier_family": "HGB",

        "correctness_pipeline_id": "P02",

        "correctness_conditioning_mode": "pooled",

        "asana_classes": 10,

        "correctness_classes": 2,

        "supported_correctness_asanas": 8,

        "reference_only_asanas": 2,

        "correctness_training_records": 4416,

        "correctness_validation_records": 955,

        "correctness_test_records_reserved": 915,

        "asana_test_records_reserved": 939,

        "raw_predictors": 250,

        "historical_correctness_classifier_fits":
            serialization["cumulative_classifier_fits"],

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "integrated_models_reloaded": 2,

        "validation_predictions_reproduced": 955,

        "asana_predictions_reproduced": 955,

        "correctness_validation_accuracy":
            serialization["validation_accuracy"],

        "correctness_validation_macro_f1":
            serialization["validation_macro_f1"],

        "correctness_validation_balanced_accuracy":
            serialization[
                "validation_balanced_accuracy"
            ],

        "correctness_validation_false_acceptance_rate":
            serialization[
                "validation_false_acceptance_rate"
            ],

        "joint_validation_accuracy":
            serialization[
                "joint_asana_correctness_accuracy"
            ],

        "model_only_mean_inference_ms":
            serialization["single_record_mean_ms"],

        "webcam_session_duration_seconds":
            webcam["session_duration_seconds"],

        "webcam_processed_frames":
            webcam["processed_frames"],

        "webcam_pose_detected_frames":
            webcam["pose_detected_frames"],

        "webcam_correctness_predictions":
            webcam["correctness_prediction_frames"],

        "webcam_display_fps":
            webcam["display_fps"],

        "webcam_prediction_updates_per_second":
            webcam["prediction_updates_per_second"],

        "webcam_mean_total_processing_ms":
            webcam["latency"][
                "total_processing_ms"
            ]["mean"],

        "webcam_accuracy_measured": False,

        "webcam_smoke_test_passed": True,

        "webcam_test_completed": True,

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

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "probabilities_are_calibrated": False,

        "clinical_safety_validated": False,

        "final_models_frozen": False,

        "final_test_evaluation_completed": False,

        "csv_reports_generated": 4,

        "json_reports_generated": 2,

        "source_code_sha256":
            source_registry,

        "output_report_sha256":
            output_registry,

        "phase11_completed": True,

        "ready_for_phase_12": True,

        "ready_for_phase_12_1": True
    }

    write_json(
        SUMMARY_PATH,
        summary
    )

    print("\n" + "=" * 75)

    print("PHASE 11 COMPLETED SUCCESSFULLY")

    print("=" * 75)

    for key, value in summary.items():

        if not isinstance(value, dict):

            print(f"{key}: {value}")

    print("\nREADY FOR PHASE 12.1")


if __name__ == "__main__":

    main()
