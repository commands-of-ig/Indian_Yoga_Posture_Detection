"""
Phase 7.12: Normalization Phase Completion

Consolidates normalization results and creates:
1. Final completion summary
2. Markdown documentation report
3. Feature engineering handover policy

Does not modify landmark datasets.
Does not fit preprocessing parameters.
Does not train models.
"""

import json
import hashlib

from datetime import datetime, timezone

import pandas as pd

from config import (
    REPORTS_DIR,
    BASELINE_IMAGE_LANDMARK_PATH,
    BASELINE_WORLD_LANDMARK_PATH,
    NORMALIZED_IMAGE_LANDMARK_PATH,
    NORMALIZED_WORLD_LANDMARK_PATH,
    NORMALIZATION_METADATA_PATH,
    FINAL_NORMALIZATION_POLICY_PATH,
    NORMALIZATION_NUMERICAL_SUMMARY_PATH,
    NORMALIZED_VISUALIZATION_SUMMARY_PATH,
    FINAL_NORMALIZATION_VALIDATION_SUMMARY_PATH,
    NORMALIZED_TASK_COVERAGE_PATH,
    NORMALIZATION_COMPLETION_SUMMARY_PATH,
    NORMALIZATION_COMPLETION_REPORT_PATH,
    FEATURE_ENGINEERING_HANDOVER_PATH,
    NORMALIZATION_PHASE_VERSION
)


# ============================================================
# 1. UTILITY FUNCTIONS
# ============================================================

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):

    require(
        path.is_file(),
        f"Required report missing: {path}"
    )

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def write_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def percentage(numerator, denominator):

    if denominator == 0:
        return 0.0

    return float(
        100 * numerator / denominator
    )


# ============================================================
# 2. LOAD PREVIOUS PHASE REPORTS
# ============================================================

def load_reports():

    report_paths = {

        "landmark_policy":
            REPORTS_DIR /
            "final_landmark_dataset_policy.json",

        "schema":
            REPORTS_DIR /
            "landmark_schema_summary.json",

        "reliability":
            REPORTS_DIR /
            "landmark_reliability_summary.json",

        "policy_freeze":
            REPORTS_DIR /
            "normalization_policy_freeze_summary.json",

        "translation":
            REPORTS_DIR /
            "hip_translation_summary.json",

        "image_normalization":
            REPORTS_DIR /
            "body_scale_normalization_summary.json",

        "world_normalization":
            REPORTS_DIR /
            "world_normalization_summary.json",

        "generation":
            REPORTS_DIR /
            "normalization_generation_summary.json",

        "numerical_validation":
            NORMALIZATION_NUMERICAL_SUMMARY_PATH,

        "visualization":
            NORMALIZED_VISUALIZATION_SUMMARY_PATH,

        "final_validation":
            FINAL_NORMALIZATION_VALIDATION_SUMMARY_PATH,

        "normalization_policy":
            FINAL_NORMALIZATION_POLICY_PATH
    }

    reports = {}

    for name, path in report_paths.items():

        reports[name] = read_json(path)

        print(
            f"{name:30s}: LOADED"
        )

    report_hashes = {

        name: file_hash(path)

        for name, path in report_paths.items()
    }

    return reports, report_paths, report_hashes


# ============================================================
# 3. VERIFY PHASE COMPLETION PREREQUISITES
# ============================================================

def verify_prerequisites(reports):

    checks = {

        "primary_landmark_policy_frozen":

            reports["landmark_policy"][
                "primary_dataset_policy_frozen"
            ],

        "normalization_policy_frozen":

            reports["policy_freeze"][
                "normalization_configuration_frozen"
            ],

        "hip_translation_validated":

            reports["translation"][
                "hip_translation_validation_passed"
            ],

        "image_normalization_validated":

            reports["image_normalization"][
                "ready_for_world_landmark_normalization"
            ],

        "world_normalization_validated":

            reports["world_normalization"][
                "world_normalization_validation_passed"
            ],

        "independent_numerical_validation_passed":

            reports["numerical_validation"][
                "numerical_validation_passed"
            ],

        "visualization_completed":

            reports["visualization"][
                "normalization_visualization_completed"
            ],

        "final_structural_validation_passed":

            reports["final_validation"][
                "structural_validation_passed"
            ],

        "final_task_validation_passed":

            reports["final_validation"][
                "final_normalization_validation_passed"
            ],

        "all_image_classes_retained":

            reports["final_validation"][
                "all_image_task_classes_retained"
            ],

        "all_world_classes_retained":

            reports["final_validation"][
                "all_world_task_classes_retained"
            ],

        "all_either_source_classes_retained":

            reports["final_validation"][
                "all_either_source_task_classes_retained"
            ],

        "no_exact_image_leakage":

            reports["final_validation"][
                "exact_image_leakage"
            ] == 0,

        "no_similarity_group_leakage":

            reports["final_validation"][
                "similarity_group_leakage"
            ] == 0,

        "original_splits_preserved":

            reports["final_validation"][
                "original_split_assignments_preserved"
            ],

        "no_validation_policy_selection":

            not reports["final_validation"][
                "validation_used_for_policy_selection"
            ],

        "no_test_policy_selection":

            not reports["final_validation"][
                "test_used_for_policy_selection"
            ],

        "no_imputation":

            not reports["final_validation"][
                "imputation_applied"
            ],

        "no_recovered_landmark_merge":

            not reports["final_validation"][
                "recovered_landmarks_merged"
            ],

        "no_primary_images_removed":

            reports["final_validation"][
                "images_removed_from_primary_dataset"
            ] == 0
    }

    print("\nPREREQUISITE CHECKS")

    for name, passed in checks.items():

        print(
            f"{name:48s}: "
            f"{'PASSED' if passed else 'FAILED'}"
        )

    require(
        all(checks.values()),
        "Normalization prerequisites failed."
    )

    return checks


# ============================================================
# 4. VERIFY PROTECTED FILES
# ============================================================

def verify_protected_files(reports):

    paths = {

        "baseline_image_landmarks":
            BASELINE_IMAGE_LANDMARK_PATH,

        "baseline_world_landmarks":
            BASELINE_WORLD_LANDMARK_PATH,

        "normalized_image_landmarks":
            NORMALIZED_IMAGE_LANDMARK_PATH,

        "normalized_world_landmarks":
            NORMALIZED_WORLD_LANDMARK_PATH,

        "normalization_metadata":
            NORMALIZATION_METADATA_PATH,

        "final_normalization_policy":
            FINAL_NORMALIZATION_POLICY_PATH
    }

    generation = reports["generation"]

    expected_hashes = {

        **generation["input_file_sha256"],

        **generation["output_file_sha256"]
    }

    actual_hashes = {}

    print("\nPROTECTED FILE INTEGRITY")

    for name, path in paths.items():

        require(
            path.is_file(),
            f"Missing protected file: {path}"
        )

        actual_hashes[name] = file_hash(path)

        require(
            actual_hashes[name]
            == expected_hashes[name],
            f"Protected file changed: {name}"
        )

        print(f"{name:35s}: PASSED")

    require(

        actual_hashes["final_normalization_policy"]

        == reports["policy_freeze"][
            "final_policy_sha256"
        ],

        "Frozen normalization policy changed."
    )

    return paths, actual_hashes


# ============================================================
# 5. VERIFY CONSOLIDATED DATASET COUNTS
# ============================================================

def verify_dataset_counts(reports):

    final = reports["final_validation"]

    numerical = reports["numerical_validation"]

    total = final["primary_dataset_images"]

    require(
        total == 6920,
        "Unexpected primary dataset size."
    )

    require(
        total == numerical["total_images_verified"],
        "Numerical and final dataset counts differ."
    )

    require(

        final["primary_split_distribution"]

        == numerical["split_distribution"],

        "Split distribution mismatch."
    )

    require(

        sum(
            final[
                "primary_split_distribution"
            ].values()
        ) == total,

        "Primary split accounting failed."
    )

    availability_keys = [

        "both_sources_eligible",

        "image_only_eligible",

        "world_only_eligible",

        "neither_source_eligible"
    ]

    availability = {

        key: final[key]

        for key in availability_keys
    }

    for key in availability_keys:

        require(
            final[key] == numerical[key],
            f"Source availability mismatch: {key}"
        )

    require(
        sum(availability.values()) == total,
        "Source availability accounting failed."
    )

    require(

        final["image_normalization_valid"]

        == availability["both_sources_eligible"]

        + availability["image_only_eligible"],

        "Image normalization count mismatch."
    )

    require(

        final["world_normalization_valid"]

        == availability["both_sources_eligible"]

        + availability["world_only_eligible"],

        "World normalization count mismatch."
    )

    require(
        final["tasks_validated"] == 6,
        "Expected six machine learning tasks."
    )

    require(
        final[
            "task_split_combinations_validated"
        ] == 18,
        "Expected eighteen task-split combinations."
    )

    task_report = pd.read_csv(
        NORMALIZED_TASK_COVERAGE_PATH
    )

    require(
        len(task_report) == 18,
        "Task coverage CSV is incomplete."
    )

    require(

        not task_report.duplicated(
            ["task", "split"]
        ).any(),

        "Duplicate task-split records."
    )

    expected_tasks = set(
        final["task_totals"]
    )

    expected_pairs = {

        (task, split)

        for task in expected_tasks

        for split in [
            "train",
            "validation",
            "test"
        ]
    }

    actual_pairs = set(

        zip(
            task_report["task"],
            task_report["split"]
        )
    )

    require(
        actual_pairs == expected_pairs,
        "Task-split coverage mismatch."
    )

    column_mapping = {

        "original_images":
            "original_task_images",

        "baseline_landmark_images":
            "baseline_landmark_images",

        "image_normalization_valid":
            "image_normalization_valid",

        "world_normalization_valid":
            "world_normalization_valid",

        "both_sources_available":
            "both_sources_available",

        "at_least_one_source_available":
            "at_least_one_source_available"
    }

    for task, totals in final[
        "task_totals"
    ].items():

        subset = task_report.loc[
            task_report["task"].eq(task)
        ]

        for key, column in column_mapping.items():

            require(

                int(subset[column].sum())

                == totals[key],

                f"Task total mismatch: {task}/{key}"
            )

        require(

            subset["original_classes"]
            .eq(totals["classes"]).all(),

            f"Task class count mismatch: {task}"
        )

        for column in [
            "baseline_classes",
            "image_classes",
            "world_classes",
            "either_source_classes"
        ]:

            require(

                subset[column]
                .eq(totals["classes"]).all(),

                f"Class coverage mismatch: "
                f"{task}/{column}"
            )

    print("\nConsolidated dataset counts: PASSED")
    print("Task coverage report consistency: PASSED")

    return availability


# ============================================================
# 6. CREATE FEATURE ENGINEERING HANDOVER
# ============================================================

def create_feature_handover(reports, hashes):

    final = reports["final_validation"]

    policy = reports["normalization_policy"]

    return {

        "handover_version": "1.0",

        "source_phase": "7",

        "destination_phase": "8",

        "destination_name":
            "Joint-angle Feature Engineering",

        "handover_status":
            "ready_for_feature_engineering",

        "primary_dataset": {

            "landmark_source":
                "baseline_mediapipe_full",

            "total_images":
                final["primary_dataset_images"],

            "split_distribution":
                final["primary_split_distribution"],

            "landmarks_per_image": 33,

            "recovered_landmarks_included": False,

            "preserve_all_primary_records": True
        },

        "input_files": {

            "baseline_image_landmarks":
                str(BASELINE_IMAGE_LANDMARK_PATH),

            "baseline_world_landmarks":
                str(BASELINE_WORLD_LANDMARK_PATH),

            "normalized_image_landmarks":
                str(NORMALIZED_IMAGE_LANDMARK_PATH),

            "normalized_world_landmarks":
                str(NORMALIZED_WORLD_LANDMARK_PATH),

            "normalization_metadata":
                str(NORMALIZATION_METADATA_PATH),

            "normalization_policy":
                str(FINAL_NORMALIZATION_POLICY_PATH)
        },

        "protected_input_sha256": hashes,

        "confidence_policy":
            policy["confidence_policy"],

        "feature_engineering_requirements": {

            "calculate_2d_joint_angles": True,

            "calculate_3d_joint_angles": True,

            "use_aspect_corrected_image_geometry": True,

            "treat_image_z_as_metric_depth": False,

            "require_reliable_angle_landmarks": True,

            "mask_degenerate_angle_vectors": True,

            "clip_cosine_for_numerical_safety": True,

            "preserve_angle_availability_masks": True,

            "allow_angles_from_reliable_raw_geometry":
                True,

            "require_torso_normalization_for_all_angles":
                False,

            "require_normalized_coordinates_for_"
            "normalized_distance_features":
                True,

            "preserve_camera_relative_orientation": True,

            "assume_calibrated_gravity_direction": False,

            "impute_during_feature_extraction": False,

            "drop_primary_records": False
        },

        "proposed_feature_families": [

            "bilateral_elbow_angles",

            "bilateral_shoulder_angles",

            "bilateral_hip_angles",

            "bilateral_knee_angles",

            "bilateral_ankle_angles",

            "torso_orientation",

            "body_symmetry",

            "normalized_skeletal_distances",

            "skeletal_distance_ratios",

            "feature_availability_masks"
        ],

        "task_policy": {

            "asana_recognition_classes": 10,

            "global_correctness_classes": 2,

            "conditioned_correctness_classes": 18,

            "supervised_correctness_classes": 16,

            "supervised_correctness_asanas": 8,

            "reference_only_asanas": [

                "Sarvangasana",

                "Viparita Karani"
            ],

            "reference_correctness_validated": False,

            "step_recognition_classes": 49,

            "task_totals":
                final["task_totals"]
        },

        "data_leakage_prevention": {

            "preserve_original_splits": True,

            "preserve_similarity_groups": True,

            "feature_definition_analysis_partition":
                "train",

            "fit_future_imputers_on_training_only":
                True,

            "fit_future_scalers_on_training_only":
                True,

            "use_test_for_feature_selection": False,

            "use_test_for_threshold_selection": False,

            "use_test_for_model_selection": False
        },

        "limitations": [

            "Landmarks are model estimates, not ground truth.",

            "Normalization coverage is not anatomical accuracy.",

            "Feature availability must be validated separately.",

            "Reference-only correctness assessment requires validation.",

            "Independent participant validation remains necessary.",

            "Clinical effectiveness has not been established."
        ],

        "feature_definitions_frozen": False,

        "feature_engineering_completed": False,

        "ready_for_phase_8": True
    }


# ============================================================
# 7. CREATE COMPLETION SUMMARY
# ============================================================

def create_completion_summary(
    reports,
    checks,
    availability,
    hashes,
    report_hashes
):

    final = reports["final_validation"]

    numerical = reports["numerical_validation"]

    visualization = reports["visualization"]

    landmark_policy = reports["landmark_policy"]

    policy = reports["normalization_policy"]

    total = final["primary_dataset_images"]

    image_valid = final[
        "image_normalization_valid"
    ]

    world_valid = final[
        "world_normalization_valid"
    ]

    return {

        "phase": "7.12",

        "phase_name": "Landmark Normalization",

        "phase_version":
            NORMALIZATION_PHASE_VERSION,

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "phase_status":
            "computationally_completed",

        "primary_dataset_images": total,

        "primary_split_distribution":
            final["primary_split_distribution"],

        "baseline_detection_rate_percentage":
            landmark_policy[
                "primary_detection_rate_percentage"
            ],

        "landmarks_per_image": 33,

        "total_representations_verified":
            numerical[
                "total_representations_verified"
            ],

        "landmark_instances_verified":
            numerical[
                "landmark_instances_verified"
            ],

        "image_normalization_valid":
            image_valid,

        "world_normalization_valid":
            world_valid,

        "image_normalization_invalid":
            total - image_valid,

        "world_normalization_invalid":
            total - world_valid,

        "image_normalization_coverage_percentage":
            percentage(image_valid, total),

        "world_normalization_coverage_percentage":
            percentage(world_valid, total),

        **availability,

        "at_least_one_source_eligible":

            total

            - availability[
                "neither_source_eligible"
            ],

        "normalization_parameters": {

            "visibility_threshold":
                policy["confidence_policy"][
                    "visibility_threshold"
                ],

            "presence_threshold":
                policy["confidence_policy"][
                    "presence_threshold"
                ],

            "image_minimum_torso_scale":
                policy["scale_normalization"][
                    "image_minimum_scale"
                ],

            "world_minimum_torso_scale":
                policy["scale_normalization"][
                    "world_minimum_scale"
                ],

            "numerical_tolerance":
                numerical["numerical_tolerance"],

            "translation_origin": "hip_center",

            "image_scale_geometry": "2D",

            "world_scale_geometry": "3D",

            "rotation_alignment": False,

            "coordinate_clipping": False,

            "anchor_fallback": False,

            "missing_coordinate_value": "NaN"
        },

        "numerical_validation": {

            "maximum_independent_coordinate_error":
                numerical[
                    "maximum_independent_coordinate_error"
                ],

            "maximum_hip_center_error":
                numerical[
                    "maximum_hip_center_error"
                ],

            "maximum_unit_torso_error":
                numerical[
                    "maximum_unit_torso_error"
                ],

            "maximum_reconstruction_error":
                numerical[
                    "maximum_reconstruction_error"
                ],

            "maximum_distance_error":
                numerical[
                    "maximum_distance_error"
                ],

            "maximum_direction_error":
                numerical[
                    "maximum_direction_error"
                ],

            "reliability_mask_mismatches":
                numerical[
                    "reliability_mask_mismatches"
                ],

            "coordinate_mask_mismatches":
                numerical[
                    "coordinate_mask_mismatches"
                ],

            "eligibility_mismatches":
                numerical[
                    "eligibility_mismatches"
                ],

            "passed":
                numerical[
                    "numerical_validation_passed"
                ]
        },

        "tasks_validated":
            final["tasks_validated"],

        "task_split_combinations_validated":
            final[
                "task_split_combinations_validated"
            ],

        "task_class_coverage_records":
            final["task_class_coverage_records"],

        "task_exception_records":
            final["task_exception_records"],

        "task_exception_records_may_overlap": True,

        "task_class_counts":
            final["task_class_counts"],

        "task_totals":
            final["task_totals"],

        "all_task_classes_retained": True,

        "visualization": {

            "training_images_analyzed":
                visualization[
                    "training_images_analyzed"
                ],

            "asana_classes_visualized":
                visualization[
                    "asana_classes_visualized"
                ],

            "phase_7_10_figures":
                visualization[
                    "total_figures_generated"
                ],

            "phase_7_11_figures":
                final[
                    "training_figures_generated"
                ],

            "visualization_partition": "train",

            "manual_visual_review_completed":
                visualization[
                    "manual_visual_review_completed"
                ]
        },

        "exact_image_leakage": 0,

        "similarity_group_leakage": 0,

        "original_split_assignments_preserved": True,

        "normalization_configuration_frozen": True,

        "normalization_configuration_changed": False,

        "protected_file_hashes_verified":
            len(hashes),

        "protected_file_sha256": hashes,

        "source_report_sha256": report_hashes,

        "source_reports_verified":
            len(report_hashes),

        "completion_checks": checks,

        "preprocessing_parameters_fitted": False,

        "validation_used_for_policy_selection": False,

        "test_used_for_policy_selection": False,

        "imputation_applied": False,

        "recovered_landmarks_merged": False,

        "images_removed_from_primary_dataset": 0,

        "anatomical_accuracy_established": False,

        "clinical_effectiveness_established": False,

        "independent_participant_validation_completed":
            False,

        "normalization_phase_completed": True,

        "ready_for_feature_engineering": True
    }


# ============================================================
# 8. GENERATE MARKDOWN DOCUMENTATION
# ============================================================

def create_markdown_report(summary):

    params = summary[
        "normalization_parameters"
    ]

    numerical = summary[
        "numerical_validation"
    ]

    lines = [

        "# Phase 7: Landmark Normalization",

        "",

        "## Indian Yoga Posture Detection to Improve "
        "Human Health Using Machine Learning "
        "and Data Science",

        "",

        f"Report version: {summary['phase_version']}",

        "",

        f"Generated: {summary['created_at_utc']}",

        "",

        "## 1. Objective",

        "",

        "The objective of this phase was to transform "
        "baseline MediaPipe pose landmarks into a "
        "position-centred and body-scale-normalized "
        "representation while preserving reliable "
        "skeletal geometry, confidence information "
        "and original dataset partitions.",

        "",

        "## 2. Methodology",

        "",

        "### 2.1 Image coordinate conversion",

        "",

        "Image coordinates were converted into "
        "consistent image-width units:",

        "",

        "$$P'_i=(x_i,y_iH/W,z_i)$$",

        "",

        "### 2.2 Hip-centred translation",

        "",

        "$$C_h=(P_{23}+P_{24})/2$$",

        "",

        "$$T_i=P_i-C_h$$",

        "",

        "### 2.3 Body-scale normalization",

        "",

        "The shoulder midpoint was calculated using "
        "landmarks 11 and 12. Torso scale was defined "
        "as the shoulder-to-hip midpoint distance.",

        "",

        "Image geometry used a two-dimensional "
        "distance, whereas world geometry used "
        "a three-dimensional distance.",

        "",

        "$$N_i=(P_i-C_h)/S$$",

        "",

        "### 2.4 Reliability masking",

        "",

        "Landmarks were accepted only when their "
        "attributes were finite and their visibility "
        "and presence satisfied the frozen confidence "
        "thresholds.",

        "",

        "Unreliable normalized coordinates were "
        "represented using NaN. Original confidence "
        "attributes and separate reliability and "
        "coordinate availability masks were preserved.",

        "",

        "## 3. Frozen normalization configuration",

        "",

        "| Parameter | Value |",

        "|---|---|"
    ]

    for key, value in params.items():

        lines.append(
            f"| {key.replace('_', ' ').title()} "
            f"| {value} |"
        )

    lines.extend([

        "",

        "## 4. Final dataset distribution",

        "",

        "| Partition | Images |",

        "|---|---:|"
    ])

    for split, count in summary[
        "primary_split_distribution"
    ].items():

        lines.append(
            f"| {split.title()} | {count:,} |"
        )

    lines.extend([

        f"| Total | "
        f"{summary['primary_dataset_images']:,} |",

        "",

        "## 5. Normalization results",

        "",

        "| Metric | Result |",

        "|---|---:|",

        f"| Valid image normalization | "
        f"{summary['image_normalization_valid']:,} |",

        f"| Valid world normalization | "
        f"{summary['world_normalization_valid']:,} |",

        f"| Image normalization coverage | "
        f"{summary['image_normalization_coverage_percentage']:.4f}% |",

        f"| World normalization coverage | "
        f"{summary['world_normalization_coverage_percentage']:.4f}% |",

        f"| Both sources available | "
        f"{summary['both_sources_eligible']:,} |",

        f"| Image only | "
        f"{summary['image_only_eligible']:,} |",

        f"| World only | "
        f"{summary['world_only_eligible']:,} |",

        f"| Neither source | "
        f"{summary['neither_source_eligible']:,} |",

        "",

        "These percentages are conditional on "
        "successful baseline pose detection and "
        "must not be interpreted as classification "
        "or anatomical accuracy.",

        "",

        "## 6. Independent numerical validation",

        "",

        "| Validation metric | Result |",

        "|---|---:|"
    ])

    for key, value in numerical.items():

        if isinstance(value, float):

            value = f"{value:.8e}"

        lines.append(
            f"| {key.replace('_', ' ').title()} "
            f"| {value} |"
        )

    lines.extend([

        "",

        "## 7. Machine learning task coverage",

        "",

        "| Task | Original | Baseline | Image | "
        "World | Classes |",

        "|---|---:|---:|---:|---:|---:|"
    ])

    for task, data in summary[
        "task_totals"
    ].items():

        lines.append(

            f"| {task.replace('_', ' ').title()} "

            f"| {data['original_images']:,} "

            f"| {data['baseline_landmark_images']:,} "

            f"| {data['image_normalization_valid']:,} "

            f"| {data['world_normalization_valid']:,} "

            f"| {data['classes']} |"
        )

    lines.extend([

        "",

        "Task datasets overlap and their image "
        "counts must not be added to calculate "
        "the unique primary dataset size.",

        "",

        "## 8. Data integrity and leakage prevention",

        "",

        "- Original dataset partitions were preserved.",

        "- No exact-image leakage was detected.",

        "- No similarity-group leakage was detected.",

        "- Normalization parameters were selected "
        "using training data.",

        "- Validation and test data were not used "
        "for normalization policy selection.",

        "- No imputation was performed.",

        "- No recovered landmarks were merged.",

        "- No primary baseline records were removed.",

        "",

        "## 9. Limitations",

        "",

        "- MediaPipe landmarks are estimated "
        "coordinates rather than anatomical ground truth.",

        "- Numerical correctness does not establish "
        "anatomical correctness.",

        "- The source dataset has limited "
        "participant diversity.",

        "- Missing landmarks can reduce joint-angle "
        "feature availability.",

        "- Similarity-group isolation does not "
        "establish participant independence.",

        "- Reference-based correctness assessment "
        "requires separate validation.",

        "- Independent participant testing is required.",

        "- Clinical effectiveness has not been established.",

        "",

        "Manual visual review completed: "
        f"{summary['visualization']['manual_visual_review_completed']}",

        "",

        "## 10. Conclusion",

        "",

        "The computational landmark normalization "
        "pipeline was completed successfully. "
        "Independent numerical validation and "
        "task-specific structural validation passed.",

        "",

        "All required task classes were retained, "
        "and the frozen normalization policy "
        "remained unchanged.",

        "",

        "The dataset is ready for reliability-aware "
        "joint-angle feature engineering, subject "
        "to the documented limitations.",

        "",

        "Next phase: Phase 8 — Joint-angle "
        "Feature Engineering."
    ])

    return "\n".join(lines) + "\n"


# ============================================================
# 9. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 7.12: NORMALIZATION "
        "PHASE COMPLETION REPORT"
    )

    print("=" * 70)

    (
        reports,
        report_paths,
        report_hashes
    ) = load_reports()

    checks = verify_prerequisites(
        reports
    )

    paths, hashes = verify_protected_files(
        reports
    )

    availability = verify_dataset_counts(
        reports
    )

    task_report_hash = file_hash(
        NORMALIZED_TASK_COVERAGE_PATH
    )

    handover = create_feature_handover(
        reports,
        hashes
    )

    summary = create_completion_summary(

        reports,

        checks,

        availability,

        hashes,

        report_hashes
    )

    markdown_report = create_markdown_report(
        summary
    )

    # Recheck all protected inputs.

    for name, path in paths.items():

        require(

            file_hash(path) == hashes[name],

            f"Protected file modified: {name}"
        )

    for name, path in report_paths.items():

        require(

            file_hash(path) == report_hashes[name],

            f"Source report modified: {name}"
        )

    require(

        file_hash(NORMALIZED_TASK_COVERAGE_PATH)

        == task_report_hash,

        "Task coverage report modified."
    )

    summary["protected_files_unchanged"] = True

    summary["source_reports_unchanged"] = True

    summary["task_coverage_report_sha256"] = (
        task_report_hash
    )

    write_json(

        NORMALIZATION_COMPLETION_SUMMARY_PATH,

        summary
    )

    write_json(

        FEATURE_ENGINEERING_HANDOVER_PATH,

        handover
    )

    NORMALIZATION_COMPLETION_REPORT_PATH.write_text(

        markdown_report,

        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("FINAL NORMALIZATION COMPLETION SUMMARY")

    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nREPORTS SAVED")

    for path in [

        NORMALIZATION_COMPLETION_SUMMARY_PATH,

        NORMALIZATION_COMPLETION_REPORT_PATH,

        FEATURE_ENGINEERING_HANDOVER_PATH
    ]:

        print(path)

    print(
        "\nPHASE 7.12 COMPLETED SUCCESSFULLY"
    )

    print(
        "PHASE 7: LANDMARK NORMALIZATION "
        "COMPUTATIONALLY COMPLETED"
    )

    print(
        "READY FOR PHASE 8: "
        "JOINT-ANGLE FEATURE ENGINEERING"
    )


if __name__ == "__main__":

    main()