"""
Phase 7.3B: Freeze Normalization Policy

Finalize the normalization configuration using
training-only coverage analysis.

No original images or baseline landmarks are modified.
"""

import json
import hashlib

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import (
    REPORTS_DIR,
    NORMALIZATION_POLICY_PATH,
    NORMALIZATION_CONFIG_SUMMARY_PATH,
    NORMALIZATION_SCALE_CANDIDATES_PATH,
    NORMALIZATION_SCALE_CLASS_REPORT_PATH,
    FINAL_NORMALIZATION_POLICY_PATH,
    NORMALIZATION_POLICY_FREEZE_SUMMARY_PATH,
    NORMALIZATION_VISIBILITY_THRESHOLD,
    NORMALIZATION_PRESENCE_THRESHOLD,
    NORMALIZATION_EPSILON,
    IMAGE_MIN_TORSO_SCALE,
    WORLD_MIN_TORSO_SCALE
)


# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================

def read_json(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def write_json(path, content):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(
            content,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def calculate_sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ============================================================
# 2. LOAD PREREQUISITES
# ============================================================

def load_prerequisites():

    draft_policy = read_json(
        NORMALIZATION_POLICY_PATH
    )

    analysis = read_json(
        NORMALIZATION_CONFIG_SUMMARY_PATH
    )

    dataset_policy_path = (
        REPORTS_DIR /
        "final_landmark_dataset_policy.json"
    )

    dataset_policy = read_json(
        dataset_policy_path
    )

    candidates = pd.read_csv(
        NORMALIZATION_SCALE_CANDIDATES_PATH
    )

    class_report = pd.read_csv(
        NORMALIZATION_SCALE_CLASS_REPORT_PATH
    )

    return (
        draft_policy,
        analysis,
        dataset_policy,
        candidates,
        class_report
    )


# ============================================================
# 3. VERIFY PREREQUISITES
# ============================================================

def verify_prerequisites(
    draft_policy,
    analysis,
    dataset_policy,
    candidates,
    class_report
):

    assert dataset_policy[
        "primary_dataset_policy_frozen"
    ]

    assert dataset_policy[
        "ready_for_landmark_normalization"
    ]

    assert not dataset_policy[
        "selection_rules"
    ]["merge_recovered_landmarks"]

    assert dataset_policy[
        "primary_landmark_images"
    ] == 6920

    assert analysis[
        "configuration_analysis_completed"
    ]

    assert analysis[
        "analysis_partition"
    ] == "train"

    assert analysis[
        "training_images"
    ] == dataset_policy[
        "primary_split_distribution"
    ]["train"]

    assert analysis[
        "validation_feature_values_analyzed"
    ] == 0

    assert analysis[
        "test_feature_values_analyzed"
    ] == 0

    assert not analysis[
        "recovered_landmarks_merged"
    ]

    assert analysis[
        "images_removed_from_primary_dataset"
    ] == 0

    assert analysis[
        "asana_classes_analyzed"
    ] == 10

    assert analysis[
        "all_asana_classes_retain_image_geometry"
    ]

    assert analysis[
        "all_asana_classes_retain_world_geometry"
    ]

    assert np.isclose(
        analysis["visibility_threshold"],
        NORMALIZATION_VISIBILITY_THRESHOLD
    )

    assert np.isclose(
        analysis["presence_threshold"],
        NORMALIZATION_PRESENCE_THRESHOLD
    )

    assert np.isclose(
        analysis["proposed_image_minimum_scale"],
        IMAGE_MIN_TORSO_SCALE
    )

    assert np.isclose(
        analysis["proposed_world_minimum_scale"],
        WORLD_MIN_TORSO_SCALE
    )

    assert np.isclose(
        draft_policy[
            "scale_normalization"
        ]["numerical_epsilon"],
        NORMALIZATION_EPSILON
    )

    assert len(candidates) == 8

    assert len(class_report) == 80

    assert not candidates.duplicated(
        subset=[
            "source",
            "minimum_torso_scale"
        ]
    ).any()

    assert not class_report.duplicated(
        subset=[
            "asana_name",
            "source",
            "minimum_torso_scale"
        ]
    ).any()

    print("Prerequisite verification: PASSED")


# ============================================================
# 4. VERIFY SELECTED THRESHOLDS
# ============================================================

def verify_selected_thresholds(
    analysis,
    candidates,
    class_report
):

    selected_thresholds = {
        "image": IMAGE_MIN_TORSO_SCALE,
        "world": WORLD_MIN_TORSO_SCALE
    }

    records = {}

    for source, threshold in (
        selected_thresholds.items()
    ):

        selected = candidates.loc[
            candidates["source"].eq(source)
            & np.isclose(
                candidates["minimum_torso_scale"],
                threshold
            )
        ]

        assert len(selected) == 1

        row = selected.iloc[0]

        eligible = int(
            row["eligible_images"]
        )

        ineligible = int(
            row["ineligible_images"]
        )

        total = int(
            row["training_images"]
        )

        coverage = float(
            row["coverage_percentage"]
        )

        assert total == analysis[
            "training_images"
        ]

        assert eligible + ineligible == total

        assert eligible == analysis[
            f"{source}_normalization_eligible"
        ]

        assert np.isclose(
            coverage,
            100.0 * eligible / total,
            atol=0.0001,
            rtol=0
        )

        assert int(
            row["invalid_numerical_scales"]
        ) == 0

        selected_classes = class_report.loc[
            class_report["source"].eq(source)
            & np.isclose(
                class_report["minimum_torso_scale"],
                threshold
            )
        ]

        assert len(selected_classes) == 10

        assert selected_classes[
            "asana_name"
        ].nunique() == 10

        assert selected_classes[
            "eligible_images"
        ].gt(0).all()

        assert int(
            selected_classes[
                "training_images"
            ].sum()
        ) == analysis[
            "asana_labeled_training_images"
        ]

        assert (
            selected_classes["eligible_images"]
            + selected_classes["ineligible_images"]
        ).eq(
            selected_classes["training_images"]
        ).all()

        minimum_class_coverage = float(
            selected_classes[
                "coverage_percentage"
            ].min()
        )

        assert np.isclose(
            minimum_class_coverage,
            analysis[
                f"minimum_asana_{source}_coverage"
            ]
        )

        records[source] = {

            "minimum_torso_scale":
                float(threshold),

            "training_images":
                total,

            "eligible_images":
                eligible,

            "ineligible_images":
                ineligible,

            "coverage_percentage":
                coverage,

            "unavailable_anchors":
                int(
                    row["unavailable_anchors"]
                ),

            "scales_below_threshold":
                int(
                    row["scales_below_threshold"]
                ),

            "minimum_retained_scale":
                float(
                    row["minimum_retained_scale"]
                ),

            "minimum_class_coverage":
                minimum_class_coverage,

            "asana_classes_retained":
                int(
                    selected_classes[
                        "asana_name"
                    ].nunique()
                )
        }

        print(
            f"{source.upper()} threshold: "
            f"{threshold:.2f}"
        )

        print(
            f"Coverage: {coverage:.4f}%"
        )

    return records


# ============================================================
# 5. CREATE FINAL POLICY
# ============================================================

def create_final_policy(
    draft_policy,
    analysis,
    dataset_policy,
    selected_results
):

    # Create an independent copy of the draft.

    policy = json.loads(
        json.dumps(draft_policy)
    )

    policy["policy_version"] = "1.0"

    policy["phase"] = "7.3B"

    policy["created_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    policy["policy_status"] = "frozen"

    policy[
        "normalization_configuration_frozen"
    ] = True

    policy[
        "ready_for_normalization_implementation"
    ] = True

    policy["primary_dataset"].update({

        "total_images":
            dataset_policy[
                "primary_landmark_images"
            ],

        "split_distribution":
            dataset_policy[
                "primary_split_distribution"
            ],

        "source":
            dataset_policy[
                "primary_landmark_source"
            ],

        "merge_recovered_landmarks":
            False,

        "drop_images_during_normalization":
            False
    })

    scale_policy = policy[
        "scale_normalization"
    ]

    # Remove provisional threshold names.

    scale_policy.pop(
        "proposed_image_minimum_scale",
        None
    )

    scale_policy.pop(
        "proposed_world_minimum_scale",
        None
    )

    scale_policy.update({

        "image_minimum_scale":
            IMAGE_MIN_TORSO_SCALE,

        "world_minimum_scale":
            WORLD_MIN_TORSO_SCALE,

        "numerical_epsilon":
            NORMALIZATION_EPSILON,

        "threshold_selection_partition":
            "train",

        "threshold_selection_method":
            "training_coverage_and_numerical_stability"
    })

    policy["training_coverage"] = (
        selected_results
    )

    policy["source_availability"] = {

        "both_sources_eligible":
            analysis[
                "both_sources_eligible"
            ],

        "image_only_eligible":
            analysis[
                "image_only_eligible"
            ],

        "world_only_eligible":
            analysis[
                "world_only_eligible"
            ],

        "neither_source_eligible":
            analysis[
                "neither_source_eligible"
            ],

        "at_least_one_source_eligible":
            analysis[
                "at_least_one_source_eligible"
            ]
    }

    policy["source_report_hashes"] = {

        "draft_policy_sha256":
            calculate_sha256(
                NORMALIZATION_POLICY_PATH
            ),

        "configuration_summary_sha256":
            calculate_sha256(
                NORMALIZATION_CONFIG_SUMMARY_PATH
            ),

        "scale_candidates_sha256":
            calculate_sha256(
                NORMALIZATION_SCALE_CANDIDATES_PATH
            ),

        "class_analysis_sha256":
            calculate_sha256(
                NORMALIZATION_SCALE_CLASS_REPORT_PATH
            ),

        "primary_dataset_policy_sha256":
            calculate_sha256(
                REPORTS_DIR /
                "final_landmark_dataset_policy.json"
            )
    }

    policy["limitations"] = [

        "Normalization coverage is not anatomical accuracy.",

        "Confidence thresholds are engineering choices.",

        "Minimum torso scales are not clinically validated.",

        "Unreliable landmarks remain unavailable.",

        "Baseline landmarks are model predictions, "
        "not manually annotated ground truth.",

        "Independent participant validation remains necessary."
    ]

    return policy


# ============================================================
# 6. VERIFY FINAL POLICY
# ============================================================

def verify_final_policy(policy):

    assert policy[
        "normalization_configuration_frozen"
    ]

    assert policy[
        "ready_for_normalization_implementation"
    ]

    assert policy[
        "policy_status"
    ] == "frozen"

    assert policy[
        "landmark_schema"
    ]["landmark_count"] == 33

    assert policy[
        "translation"
    ]["hip_indices"] == [23, 24]

    assert policy[
        "scale_normalization"
    ]["shoulder_indices"] == [11, 12]

    assert policy[
        "orientation_policy"
    ]["preserve_body_orientation"]

    assert not policy[
        "orientation_policy"
    ]["rotation_alignment"]

    assert not policy[
        "orientation_policy"
    ]["left_right_mirroring"]

    assert not policy[
        "missing_value_policy"
    ]["anchor_fallback_enabled"]

    assert not policy[
        "missing_value_policy"
    ]["imputation_during_normalization"]

    assert not policy[
        "missing_value_policy"
    ]["coordinate_clipping_enabled"]

    assert policy[
        "missing_value_policy"
    ]["unreliable_coordinate_value"] == "NaN"

    assert policy[
        "missing_value_policy"
    ]["preserve_visibility"]

    assert policy[
        "missing_value_policy"
    ]["preserve_presence"]

    assert not policy[
        "data_leakage_prevention"
    ]["test_feature_values_used"]

    assert not policy[
        "data_leakage_prevention"
    ]["validation_feature_values_used"]

    availability = policy[
        "source_availability"
    ]

    assert (

        availability["both_sources_eligible"]

        + availability["image_only_eligible"]

        + availability["world_only_eligible"]

        + availability["neither_source_eligible"]

    ) == policy[
        "primary_dataset"
    ]["split_distribution"]["train"]

    assert (

        availability["both_sources_eligible"]

        + availability["image_only_eligible"]

        + availability["world_only_eligible"]

    ) == availability[
        "at_least_one_source_eligible"
    ]

    print(
        "\nFinal policy verification: PASSED"
    )


# ============================================================
# 7. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 7.3B: FREEZE NORMALIZATION POLICY"
    )

    print("=" * 70)

    (
        draft_policy,
        analysis,
        dataset_policy,
        candidates,
        class_report
    ) = load_prerequisites()

    verify_prerequisites(
        draft_policy,
        analysis,
        dataset_policy,
        candidates,
        class_report
    )

    selected_results = (
        verify_selected_thresholds(
            analysis,
            candidates,
            class_report
        )
    )

    policy = create_final_policy(
        draft_policy,
        analysis,
        dataset_policy,
        selected_results
    )

    verify_final_policy(policy)

    write_json(
        FINAL_NORMALIZATION_POLICY_PATH,
        policy
    )

    summary = {

        "phase": "7.3B",

        "policy_version": "1.0",

        "policy_status": "frozen",

        "primary_dataset_images":
            policy[
                "primary_dataset"
            ]["total_images"],

        "training_images_analyzed":
            analysis["training_images"],

        "visibility_threshold":
            NORMALIZATION_VISIBILITY_THRESHOLD,

        "presence_threshold":
            NORMALIZATION_PRESENCE_THRESHOLD,

        "image_minimum_torso_scale":
            IMAGE_MIN_TORSO_SCALE,

        "world_minimum_torso_scale":
            WORLD_MIN_TORSO_SCALE,

        "image_eligible_training_images":
            selected_results[
                "image"
            ]["eligible_images"],

        "world_eligible_training_images":
            selected_results[
                "world"
            ]["eligible_images"],

        "image_coverage_percentage":
            selected_results[
                "image"
            ]["coverage_percentage"],

        "world_coverage_percentage":
            selected_results[
                "world"
            ]["coverage_percentage"],

        "both_sources_eligible":
            analysis["both_sources_eligible"],

        "at_least_one_source_eligible":
            analysis[
                "at_least_one_source_eligible"
            ],

        "neither_source_eligible":
            analysis["neither_source_eligible"],

        "asana_classes_retained":
            analysis["asana_classes_analyzed"],

        "all_asana_classes_retained":
            True,

        "preserve_body_orientation":
            True,

        "preserve_confidence_attributes":
            True,

        "preserve_original_split_assignments":
            True,

        "rotation_alignment_enabled":
            False,

        "anchor_fallback_enabled":
            False,

        "coordinate_clipping_enabled":
            False,

        "normalization_imputation_enabled":
            False,

        "recovered_landmarks_merged":
            False,

        "validation_feature_values_analyzed":
            0,

        "test_feature_values_analyzed":
            0,

        "raw_images_modified":
            0,

        "raw_images_deleted":
            0,

        "baseline_landmarks_modified":
            0,

        "images_removed_from_primary_dataset":
            0,

        "final_policy_sha256":
            calculate_sha256(
                FINAL_NORMALIZATION_POLICY_PATH
            ),

        "anatomical_accuracy_established":
            False,

        "normalization_configuration_frozen":
            True,

        "ready_for_hip_centered_translation":
            True
    }

    write_json(
        NORMALIZATION_POLICY_FREEZE_SUMMARY_PATH,
        summary
    )

    print("\nFINAL NORMALIZATION POLICY SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nREPORTS SAVED")

    print(
        FINAL_NORMALIZATION_POLICY_PATH
    )

    print(
        NORMALIZATION_POLICY_FREEZE_SUMMARY_PATH
    )

    print(
        "\nPHASE 7.3B COMPLETED SUCCESSFULLY"
    )

    print(
        "READY FOR PHASE 7.4: "
        "HIP-CENTRED TRANSLATION"
    )


if __name__ == "__main__":

    main()