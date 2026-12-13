"""
Phase 6B.29:
Final Landmark Dataset Selection Policy

Preserves all existing datasets.
Uses baseline landmarks for primary model development.
Keeps recovery experiments separate.
"""

import json
from datetime import datetime, timezone

from config import REPORTS_DIR


def load_json(filename):

    path = REPORTS_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Required report missing: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        return json.load(file)


def main():

    print("=" * 70)
    print("PHASE 6B.29: FINAL LANDMARK DATASET POLICY")
    print("=" * 70)

    baseline = load_json(
        "pose_extraction_summary.json"
    )

    validation = load_json(
        "landmark_validation_summary.json"
    )

    recovery = load_json(
        "validation_recovery_summary.json"
    )

    manual = load_json(
        "manual_landmark_review_summary.json"
    )

    anatomical = load_json(
        "recovery_experiment_anatomical_summary.json"
    )

    synthetic = load_json(
        "coordinate_transformation_verification.json"
    )

    consistency = load_json(
        "real_image_consistency_summary.json"
    )

    # Verify prerequisite phases.

    assert baseline["extraction_complete"]

    assert validation[
        "phase_6_core_validation_passed"
    ]

    assert validation[
        "principal_tasks_complete_coverage"
    ]

    assert validation[
        "similarity_group_leakage"
    ] == 0

    assert synthetic[
        "synthetic_coordinate_verification_passed"
    ]

    assert consistency[
        "real_image_consistency_evaluation_completed"
    ]

    assert consistency[
        "test_images_processed"
    ] == 0

    assert recovery[
        "test_images_processed"
    ] == 0

    assert manual[
        "low_reliability_images_remaining"
    ] == 0

    assert anatomical[
        "manual_sample_review_completed"
    ]

    # Verify consistency of baseline reports.

    total = baseline[
        "total_master_images"
    ]

    successful = baseline[
        "successful_detections"
    ]

    failed = baseline[
        "failed_detections"
    ]

    assert successful + failed == total

    assert successful == validation[
        "successful_detections"
    ]

    split_counts = baseline[
        "successful_detections_by_split"
    ]

    assert sum(split_counts.values()) == successful

    # Verify manual review accounting.

    reviewed = manual[
        "manually_reviewed_images"
    ]

    acceptable = manual[
        "acceptable_images"
    ]

    partial = manual[
        "partially_acceptable_images"
    ]

    incorrect = manual[
        "anatomically_incorrect_images"
    ]

    uncertain = manual[
        "uncertain_images"
    ]

    assert (
        acceptable
        + partial
        + incorrect
        + uncertain
    ) == reviewed

    assert (
        reviewed
        + manual["unreviewed_images"]
    ) == recovery["accepted_recovered_images"]

    # Record the selected dataset policy.

    policy = {

        "policy_version": "1.0",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "project_phase": "6B.29",

        "primary_landmark_source":
            "baseline_mediapipe_full",

        "mediapipe_version":
            baseline["mediapipe_version"],

        "pose_model":
            baseline["model"],

        "primary_landmark_images":
            successful,

        "primary_detection_rate_percentage":
            baseline["detection_rate_percentage"],

        "primary_split_distribution":
            split_counts,

        "baseline_failed_images":
            failed,

        "landmarks_per_image":
            baseline["landmarks_per_image"],

        "normalized_features":
            validation["normalized_features"],

        "world_features":
            validation["world_features"],

        "all_principal_classes_retained":
            validation[
                "principal_tasks_complete_coverage"
            ],

        "similarity_group_leakage":
            validation["similarity_group_leakage"],

        "recovery_research": {

            "validation_recovered_images":
                recovery["accepted_recovered_images"],

            "optimized_validation_detection_rate":
                recovery[
                    "optimized_validation_detection_rate"
                ],

            "manually_reviewed_images":
                reviewed,

            "acceptable_images":
                acceptable,

            "partially_acceptable_images":
                partial,

            "anatomically_incorrect_images":
                incorrect,

            "uncertain_images":
                uncertain,

            "unreviewed_images":
                manual["unreviewed_images"],

            "synthetic_transformation_tests_passed":
                synthetic["total_verification_tests"],

            "real_image_inference_attempts":
                consistency[
                    "transformed_inference_attempts"
                ],

            "recovery_anatomical_accuracy_established":
                False,

            "recovery_enabled_for_primary_dataset":
                False,

            "recovery_configuration_frozen":
                False,

            "preserve_recovery_artifacts":
                True
        },

        "selection_rules": {

            "use_baseline_landmarks":
                True,

            "merge_recovered_landmarks":
                False,

            "preserve_original_split_assignments":
                True,

            "preserve_similarity_groups":
                True,

            "retain_visibility_and_presence":
                True,

            "fit_preprocessing_on_training_only":
                True,

            "mask_unreliable_joint_angles":
                True,

            "use_test_for_pipeline_selection":
                False,

            "delete_original_images":
                False
        },

        "limitations": [

            "Baseline predictions are not "
            "manually annotated ground truth.",

            "Pose detection success does not "
            "guarantee anatomical accuracy.",

            "Recovery confidence scores do not "
            "guarantee correct joint localization.",

            "Detection failures may introduce "
            "class-dependent selection bias.",

            "Manual review sample is not a "
            "representative random sample.",

            "Independent participant validation "
            "is required before generalization claims.",

            "The system is not clinically validated."
        ],

        "primary_dataset_policy_frozen":
            True,

        "ready_for_landmark_normalization":
            True,

        "anatomical_accuracy_established":
            False,

        "test_images_processed_by_this_script":
            0,

        "raw_images_modified":
            0,

        "raw_images_deleted":
            0,

        "baseline_landmarks_modified":
            0,

        "recovered_landmarks_modified":
            0
    }

    output = (
        REPORTS_DIR
        / "final_landmark_dataset_policy.json"
    )

    output.write_text(

        json.dumps(
            policy,
            indent=4
        ),

        encoding="utf-8"
    )

    print("\nFINAL DATASET POLICY")

    print(
        json.dumps(
            policy,
            indent=4
        )
    )

    print("\nPRIMARY DATASET DISTRIBUTION")

    for split, count in split_counts.items():

        print(
            f"{split.capitalize():<15}"
            f"{count:>6}"
            f" ({count / successful * 100:.2f}%)"
        )

    print(
        f"\nTotal primary landmark images: "
        f"{successful}"
    )

    print(
        "\nRecovery dataset preserved separately."
    )

    print(
        "\nPolicy saved:",
        output
    )

    print(
        "\nPHASE 6B.29 COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":

    main()