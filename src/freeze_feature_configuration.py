
"""
Phase 8.11: Feature Configuration Freezing.

Freezes the feature extraction schema and engineering
configuration without performing model-specific selection.

Training-only analysis. No validation or test feature
extraction is performed.
"""

import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    PROJECT_ROOT,
    REPORTS_DIR,

    FEATURE_ENGINEERING_HANDOVER_PATH,
    FINAL_NORMALIZATION_POLICY_PATH,
    JOINT_ANGLE_DEFINITIONS_PATH,

    FEATURE_RELIABILITY_SUMMARY_PATH,
    FEATURE_ANALYSIS_SUMMARY_PATH,
    FEATURE_RECOMMENDATION_PATH,
    FEATURE_STATISTICS_PATH,
    FEATURE_THRESHOLD_ANALYSIS_PATH,
    FEATURE_REDUNDANCY_REPORT_PATH,
    UNIFIED_TRAIN_FEATURE_PATH,
    UNIFIED_FEATURE_SCHEMA_PATH,

    FINAL_FEATURE_CONFIGURATION_VERSION,
    FINAL_FEATURE_CONFIGURATION_PATH,
    FINAL_FEATURE_SCHEMA_PATH,
    FEATURE_CONFIGURATION_FREEZE_SUMMARY_PATH,
    FEATURE_GENERATION_HANDOVER_PATH,

    FINAL_FEATURE_EXPECTED_IMAGES,
    FINAL_FEATURE_EXPECTED_SPLITS,
    FINAL_GEOMETRIC_FEATURE_COUNT,
    FINAL_AVAILABILITY_MASK_COUNT,
    FINAL_CANDIDATE_PREDICTOR_COUNT,

    FINAL_FEATURE_VISIBILITY_THRESHOLD,
    FINAL_FEATURE_PRESENCE_THRESHOLD,
    FINAL_FEATURE_VECTOR_EPSILON,
    FINAL_FEATURE_ANGLE_UNIT,
    FINAL_FEATURE_FAMILY_COUNTS,
    FINAL_FEATURE_IDENTITY_COLUMNS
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
        f"Required file not found: {path}"
    )

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def file_hash(path):

    require(
        path.is_file(),
        f"Cannot hash missing file: {path}"
    )

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def write_json(path, content):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            content,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def relative_path(path):

    return Path(path).resolve().relative_to(
        PROJECT_ROOT.resolve()
    ).as_posix()


# ============================================================
# 2. VERIFY PREVIOUS PHASES
# ============================================================

def verify_prerequisites():

    reliability = read_json(
        FEATURE_RELIABILITY_SUMMARY_PATH
    )

    analysis = read_json(
        FEATURE_ANALYSIS_SUMMARY_PATH
    )

    recommendations = read_json(
        FEATURE_RECOMMENDATION_PATH
    )

    handover = read_json(
        FEATURE_ENGINEERING_HANDOVER_PATH
    )

    require(
        reliability[
            "feature_reliability_validation_passed"
        ],
        "Phase 8.9 validation failed."
    )

    require(
        reliability[
            "independent_integration_validation_passed"
        ],
        "Phase 8.9 integration validation failed."
    )

    require(
        analysis[
            "feature_availability_analysis_completed"
        ],
        "Phase 8.10 analysis is incomplete."
    )

    require(
        analysis[
            "independent_statistical_validation_passed"
        ],
        "Phase 8.10 statistical validation failed."
    )

    require(
        analysis[
            "ready_for_feature_configuration_freezing"
        ],
        "Phase 8.10 handover is incomplete."
    )

    require(
        recommendations[
            "ready_for_feature_configuration_review"
        ],
        "Feature recommendations are incomplete."
    )

    require(
        analysis["training_images_analyzed"]
        == FINAL_FEATURE_EXPECTED_SPLITS["train"],
        "Unexpected training image count."
    )

    require(
        analysis["geometric_features_analyzed"]
        == FINAL_GEOMETRIC_FEATURE_COUNT,
        "Unexpected geometric feature count."
    )

    require(
        analysis["availability_masks_analyzed"]
        == FINAL_AVAILABILITY_MASK_COUNT,
        "Unexpected availability mask count."
    )

    require(
        analysis["features_removed"] == 0
        and analysis["primary_records_removed"] == 0,
        "Unexpected feature or record removal."
    )

    require(
        analysis["validation_images_processed"] == 0
        and analysis["test_images_processed"] == 0,
        "Unexpected validation or test analysis."
    )

    require(
        not analysis["imputation_applied"]
        and not analysis["feature_scaling_applied"]
        and not analysis["feature_selection_applied"],
        "Unexpected preprocessing operation."
    )

    require(
        handover["ready_for_phase_8"],
        "Phase 7 handover is incomplete."
    )

    require(
        handover["primary_dataset"]["total_images"]
        == FINAL_FEATURE_EXPECTED_IMAGES,
        "Unexpected primary dataset size."
    )

    require(
        handover["primary_dataset"]["split_distribution"]
        == FINAL_FEATURE_EXPECTED_SPLITS,
        "Unexpected primary split distribution."
    )

    print("Phase 8.9 prerequisites: PASSED")
    print("Phase 8.10 prerequisites: PASSED")
    print("Phase 7 handover: PASSED")

    return reliability, analysis, recommendations, handover


# ============================================================
# 3. VERIFY PROTECTED INPUT FILES
# ============================================================

def verify_protected_inputs(
    reliability,
    analysis,
    handover
):

    protected = {}

    # Original Phase 7 inputs.

    for name, expected_hash in handover[
        "protected_input_sha256"
    ].items():

        lookup = (
            "normalization_policy"
            if name == "final_normalization_policy"
            else name
        )

        path = Path(
            handover["input_files"][lookup]
        )

        require(
            file_hash(path) == expected_hash,
            f"Phase 7 protected file changed: {name}"
        )

        protected[name] = path

    # Phase 8.9 outputs.

    reliability_outputs = {
        "unified_training_features":
            UNIFIED_TRAIN_FEATURE_PATH,

        "feature_schema":
            UNIFIED_FEATURE_SCHEMA_PATH
    }

    for name, path in reliability_outputs.items():

        require(
            file_hash(path)
            == reliability["output_file_sha256"][name],
            f"Phase 8.9 output changed: {name}"
        )

        require(
            file_hash(path)
            == analysis["protected_file_sha256"][name],
            f"Phase 8.10 input changed: {name}"
        )

        protected[name] = path

    # Phase 8.10 analysis outputs.

    analysis_outputs = {
        "feature_statistics":
            FEATURE_STATISTICS_PATH,

        "outlier_report":
            REPORTS_DIR / "training_feature_outliers.csv",

        "pearson_correlation":
            REPORTS_DIR / "training_pearson_correlation.csv",

        "spearman_correlation":
            REPORTS_DIR / "training_spearman_correlation.csv",

        "correlation_support":
            REPORTS_DIR / "feature_correlation_support.csv",

        "redundancy_candidates":
            FEATURE_REDUNDANCY_REPORT_PATH,

        "class_availability":
            REPORTS_DIR
            / "training_class_feature_availability.csv",

        "threshold_sensitivity":
            FEATURE_THRESHOLD_ANALYSIS_PATH,

        "feature_recommendations":
            FEATURE_RECOMMENDATION_PATH
    }

    for name, path in analysis_outputs.items():

        require(
            file_hash(path)
            == analysis["output_file_sha256"][name],
            f"Phase 8.10 output changed: {name}"
        )

        protected[name] = path

    protected["phase_8_9_summary"] = (
        FEATURE_RELIABILITY_SUMMARY_PATH
    )

    protected["phase_8_10_summary"] = (
        FEATURE_ANALYSIS_SUMMARY_PATH
    )

    protected["feature_engineering_handover"] = (
        FEATURE_ENGINEERING_HANDOVER_PATH
    )

    print(
        f"Protected input files verified: "
        f"{len(protected)}"
    )

    return protected


# ============================================================
# 4. VALIDATE NORMALIZATION AND ANGLE POLICIES
# ============================================================

def verify_geometry_policies():

    normalization = read_json(
        FINAL_NORMALIZATION_POLICY_PATH
    )

    joint_angles = read_json(
        JOINT_ANGLE_DEFINITIONS_PATH
    )

    require(
        normalization[
            "normalization_configuration_frozen"
        ],
        "Normalization policy is not frozen."
    )

    require(
        joint_angles[
            "ready_for_vector_angle_engine"
        ],
        "Joint-angle definitions are incomplete."
    )

    scale = normalization["scale_normalization"]

    require(
        np.isclose(
            scale["image_minimum_scale"],
            0.02
        ),
        "Unexpected image torso scale threshold."
    )

    require(
        np.isclose(
            scale["world_minimum_scale"],
            0.10
        ),
        "Unexpected world torso scale threshold."
    )

    from joint_angle_engine import JointAngleEngine

    # Initialization checks the existing angle definitions
    # against the engine configuration.

    JointAngleEngine()

    geometry = {
        "landmarks_per_image": 33,

        "landmark_attributes": [
            "x",
            "y",
            "z",
            "visibility",
            "presence"
        ],

        "image_coordinate_system":
            "aspect_corrected_xy",

        "image_geometry": [
            "x",
            "y * height / width"
        ],

        "world_coordinate_system":
            "estimated_world_xyz",

        "world_geometry": [
            "x",
            "y",
            "z"
        ],

        "image_z_used_for_2d_angles": False,

        "world_coordinates_are_estimated": True,

        "angle_unit":
            FINAL_FEATURE_ANGLE_UNIT,

        "visibility_threshold":
            FINAL_FEATURE_VISIBILITY_THRESHOLD,

        "presence_threshold":
            FINAL_FEATURE_PRESENCE_THRESHOLD,

        "vector_epsilon":
            FINAL_FEATURE_VECTOR_EPSILON,

        "require_finite_landmark_attributes": True,

        "require_confidence_in_unit_interval": True,

        "reject_degenerate_vectors": True,

        "clip_angle_cosine": True,

        "minimum_joint_angle_degrees": 0.0,

        "maximum_joint_angle_degrees": 180.0,

        "image_minimum_torso_scale":
            float(scale["image_minimum_scale"]),

        "world_minimum_torso_scale":
            float(scale["world_minimum_scale"]),

        "torso_normalization_required_for_all_angles":
            False,

        "preserve_camera_relative_orientation":
            True,

        "assume_calibrated_gravity_direction":
            False,

        "rotation_alignment": False,

        "left_right_mirroring": False,

        "clip_landmark_coordinates": False,

        "normalization_anchor_fallback": False
    }

    print("Geometry policy validation: PASSED")

    return geometry


# ============================================================
# 5. RECORD FEATURE IMPLEMENTATION FILES
# ============================================================

def collect_implementation_files():

    source_dir = PROJECT_ROOT / "src"

    required_files = [
        "config.py",
        "landmark_normalizer.py",
        "joint_angle_engine.py",
        "extract_2d_joint_angles.py",
        "feature_reliability_engine.py"
    ]

    for filename in required_files:

        require(
            (source_dir / filename).is_file(),
            f"Required implementation missing: {filename}"
        )

    # Discover the remaining feature implementations
    # without assuming their exact filenames.

    keywords = (
        "joint_angle",
        "orientation",
        "symmetry",
        "skeletal",
        "distance",
        "ratio",
        "landmark_normaliz",
        "feature_reliability"
    )

    selected = {}

    for path in sorted(source_dir.glob("*.py")):

        if (
            path.name in required_files
            or any(
                word in path.stem.lower()
                for word in keywords
            )
        ):

            selected[relative_path(path)] = {
                "sha256": file_hash(path)
            }

    # Preserve the existing mathematical definition files.

    definition_keywords = (
        "joint_angle",
        "orientation",
        "symmetry",
        "skeletal",
        "distance",
        "ratio"
    )

    definitions = {}

    for path in sorted(REPORTS_DIR.glob("*.json")):

        name = path.stem.lower()

        if (
            "definition" in name
            and "summary" not in name
            and any(
                word in name
                for word in definition_keywords
            )
        ):

            definitions[relative_path(path)] = {
                "sha256": file_hash(path)
            }

    require(
        relative_path(JOINT_ANGLE_DEFINITIONS_PATH)
        in definitions,
        "Joint-angle definition file was not recorded."
    )

    # Require implementation evidence for every family.

    family_keywords = {
        "joint_angles_2d": ("2d_joint_angle",),
        "joint_angles_3d": ("3d_joint_angle",),
        "body_orientation": ("orientation",),
        "bilateral_symmetry": ("symmetry",),
        "skeletal_distances": (
            "skeletal",
            "distance"
        )
    }

    family_implementations = {}

    for family, words in family_keywords.items():

        matches = [
            path
            for path in selected
            if any(
                word in Path(path).stem.lower()
                for word in words
            )
        ]

        require(
            len(matches) > 0,
            f"No implementation found for {family}"
        )

        family_implementations[family] = matches

    print(
        f"Implementation files recorded: "
        f"{len(selected)}"
    )

    print(
        f"Definition files recorded: "
        f"{len(definitions)}"
    )

    return (
        selected,
        definitions,
        family_implementations
    )


# ============================================================
# 6. LOAD AND VALIDATE FEATURE SCHEMA
# ============================================================

def load_feature_schema(analysis):

    schema = pd.read_csv(
        UNIFIED_FEATURE_SCHEMA_PATH
    )

    statistics = pd.read_csv(
        FEATURE_STATISTICS_PATH
    )

    frame = pd.read_csv(
        UNIFIED_TRAIN_FEATURE_PATH
    )

    require(
        len(schema) == FINAL_GEOMETRIC_FEATURE_COUNT,
        "Unexpected feature schema size."
    )

    require(
        len(statistics) == len(schema),
        "Unexpected statistics report size."
    )

    require(
        schema["feature_name"].is_unique,
        "Duplicate feature names."
    )

    require(
        schema["availability_mask_name"].is_unique,
        "Duplicate availability mask names."
    )

    features = schema[
        "feature_name"
    ].tolist()

    masks = schema[
        "availability_mask_name"
    ].tolist()

    require(
        masks == [
            name + "_available"
            for name in features
        ],
        "Feature-mask mapping mismatch."
    )

    require(
        schema["feature_index"].tolist()
        == list(range(len(schema))),
        "Invalid feature indices."
    )

    require(
        statistics["feature_name"].tolist()
        == features,
        "Statistics feature order mismatch."
    )

    family_counts = {
        name: int(count)
        for name, count in schema[
            "feature_family"
        ].value_counts().items()
    }

    require(
        family_counts == FINAL_FEATURE_FAMILY_COUNTS,
        "Unexpected feature family counts."
    )

    require(
        frame.shape == (
            FINAL_FEATURE_EXPECTED_SPLITS["train"],
            4 + FINAL_CANDIDATE_PREDICTOR_COUNT
        ),
        "Unexpected unified training dataset shape."
    )

    require(
        list(frame.columns)
        == FINAL_FEATURE_IDENTITY_COLUMNS
        + features
        + masks,
        "Training dataset column order mismatch."
    )

    require(
        frame["sha256"].is_unique,
        "Duplicate training identities."
    )

    require(
        set(frame["split"]) == {"train"},
        "Non-training feature records detected."
    )

    values = frame[features].to_numpy(
        dtype=float
    )

    mask_values = frame[masks].to_numpy()

    require(
        np.isin(mask_values, [0, 1]).all(),
        "Invalid availability masks."
    )

    available = mask_values.astype(bool)

    require(
        np.array_equal(
            np.isfinite(values),
            available
        ),
        "Feature-mask consistency failure."
    )

    require(
        np.isnan(values[~available]).all(),
        "Unavailable features must contain NaN."
    )

    require(
        int(available.sum())
        == analysis["available_measurements"],
        "Available measurement count mismatch."
    )

    require(
        np.array_equal(
            available.sum(axis=0),
            statistics[
                "available_measurements"
            ].to_numpy()
        ),
        "Feature statistics availability mismatch."
    )

    print("Feature schema validation: PASSED")
    print("Training feature consistency: PASSED")

    return schema, statistics, frame


# ============================================================
# 7. CREATE FINAL FEATURE SCHEMA
# ============================================================

def create_final_schema(
    schema,
    statistics
):

    final = schema.copy()

    final["definition_status"] = (
        "frozen_extraction_schema"
    )

    final["configuration_version"] = (
        FINAL_FEATURE_CONFIGURATION_VERSION
    )

    final["retained_for_extraction"] = True

    final["model_selection_status"] = (
        "pending_model_specific_evaluation"
    )

    columns = [
        "available_measurements",
        "availability_percentage",
        "availability_category",
        "constant_feature",
        "near_constant_feature",
        "all_missing_feature",
        "class_availability_gap",
        "large_class_availability_gap"
    ]

    for column in columns:

        final[column] = statistics[
            column
        ].to_numpy()

    final["predictor_position"] = (
        np.arange(len(final))
    )

    final["mask_predictor_position"] = (
        np.arange(len(final))
        + len(final)
    )

    final["requires_model_review"] = (
        final["constant_feature"]
        | final["near_constant_feature"]
        | final["all_missing_feature"]
        | final["large_class_availability_gap"]
        | (
            final["availability_percentage"]
            < 50.0
        )
    )

    require(
        final["retained_for_extraction"].all(),
        "Unexpected feature exclusion."
    )

    final.to_csv(
        FINAL_FEATURE_SCHEMA_PATH,
        index=False
    )

    reloaded = pd.read_csv(
        FINAL_FEATURE_SCHEMA_PATH
    )

    require(
        reloaded["feature_name"].tolist()
        == final["feature_name"].tolist(),
        "Final schema serialization mismatch."
    )

    require(
        reloaded["availability_mask_name"].tolist()
        == final["availability_mask_name"].tolist(),
        "Final mask serialization mismatch."
    )

    print("Final feature schema: GENERATED")

    return final


# ============================================================
# 8. BUILD FROZEN CONFIGURATION
# ============================================================

def build_configuration(
    schema,
    analysis,
    recommendations,
    geometry,
    implementation_files,
    definition_files,
    family_implementations,
    protected_hashes
):

    features = schema[
        "feature_name"
    ].tolist()

    masks = schema[
        "availability_mask_name"
    ].tolist()

    feature_families = {}

    for family, group in schema.groupby(
        "feature_family",
        sort=False
    ):

        feature_families[family] = {
            "feature_count": len(group),

            "features":
                group["feature_name"].tolist(),

            "availability_masks":
                group[
                    "availability_mask_name"
                ].tolist(),

            "implementation_files":
                family_implementations[family]
        }

    configuration = {
        "phase": "8.11",

        "configuration_version":
            FINAL_FEATURE_CONFIGURATION_VERSION,

        "configuration_status":
            "frozen_extraction_schema",

        "feature_schema_frozen": True,

        "feature_definitions_frozen": True,

        "engineering_thresholds_frozen": True,

        "model_feature_selection_frozen": False,

        "primary_dataset": {
            "landmark_source":
                "baseline_mediapipe_full",

            "total_images":
                FINAL_FEATURE_EXPECTED_IMAGES,

            "split_distribution":
                FINAL_FEATURE_EXPECTED_SPLITS,

            "landmarks_per_image": 33,

            "include_recovered_landmarks": False,

            "preserve_all_primary_records": True
        },

        "geometry_policy": geometry,

        "feature_counts": {
            "geometric_features": len(features),

            "availability_masks": len(masks),

            "candidate_predictors":
                len(features) + len(masks),

            "identity_columns":
                len(FINAL_FEATURE_IDENTITY_COLUMNS),

            "complete_dataset_columns":
                len(features)
                + len(masks)
                + len(FINAL_FEATURE_IDENTITY_COLUMNS)
        },

        "feature_families": feature_families,

        "identity_columns":
            FINAL_FEATURE_IDENTITY_COLUMNS,

        "ordered_geometric_features":
            features,

        "ordered_availability_masks":
            masks,

        "ordered_candidate_predictors":
            features + masks,

        "ordered_dataset_columns":
            FINAL_FEATURE_IDENTITY_COLUMNS
            + features
            + masks,

        "missing_feature_policy": {
            "missing_value": "NaN",

            "available_mask_value": 1,

            "unavailable_mask_value": 0,

            "available_values_must_be_finite": True,

            "unavailable_values_must_be_nan": True,

            "valid_zero_is_not_missing": True,

            "preserve_all_availability_masks": True,

            "impute_during_extraction": False,

            "scale_during_extraction": False,

            "drop_incomplete_records": False
        },

        "feature_selection_policy": {
            "retain_all_geometric_features": True,

            "automatic_availability_filtering": False,

            "automatic_correlation_filtering": False,

            "automatic_constant_feature_removal": False,

            "automatic_outlier_removal": False,

            "model_specific_selection_deferred": True,

            "evaluate_mask_predictors_separately": True
        },

        "training_analysis": {
            "analysis_partition": "train",

            "training_images":
                analysis["training_images_analyzed"],

            "overall_availability_percentage":
                analysis[
                    "overall_availability_percentage"
                ],

            "all_missing_features":
                recommendations["all_missing_features"],

            "constant_features":
                recommendations["constant_features"],

            "near_constant_features":
                recommendations[
                    "near_constant_features"
                ],

            "low_availability_features":
                recommendations[
                    "below_50_percent_availability_features"
                ],

            "class_sensitive_features":
                recommendations[
                    "class_sensitive_availability_features"
                ],

            "correlation_candidate_counts":
                recommendations[
                    "correlation_candidate_counts"
                ],

            "candidate_feature_counts_by_threshold":
                recommendations[
                    "candidate_feature_counts_by_threshold"
                ]
        },

        "task_policy": {
            "asana_recognition_classes": 10,

            "supervised_correctness_asanas": 8,

            "supervised_correctness_classes": 16,

            "reference_only_asanas": [
                "Sarvangasana",
                "Viparita Karani"
            ],

            "reference_correctness_validated": False
        },

        "data_leakage_prevention": {
            "preserve_original_splits": True,

            "preserve_similarity_groups": True,

            "metadata_used_as_predictors": False,

            "labels_used_as_predictors": False,

            "fit_future_imputers_on_training_only": True,

            "fit_future_scalers_on_training_only": True,

            "use_test_for_feature_selection": False,

            "use_test_for_model_selection": False
        },

        "implementation_file_sha256":
            implementation_files,

        "definition_file_sha256":
            definition_files,

        "protected_input_sha256":
            protected_hashes,

        "final_schema_path":
            relative_path(FINAL_FEATURE_SCHEMA_PATH),

        "final_schema_sha256":
            file_hash(FINAL_FEATURE_SCHEMA_PATH),

        "limitations": [
            "Thresholds are engineering defaults.",

            "Feature availability does not establish "
            "anatomical accuracy.",

            "World coordinates are estimated by MediaPipe.",

            "Implementation hashes identify file versions "
            "but do not prove formula correctness.",

            "Correlation does not establish feature "
            "interchangeability.",

            "Independent participant validation is required.",

            "Clinical effectiveness has not been established."
        ],

        "anatomical_accuracy_established": False,

        "ready_for_complete_feature_generation": True
    }

    return configuration


# ============================================================
# 9. INDEPENDENT CONFIGURATION VALIDATION
# ============================================================

def validate_configuration(
    configuration,
    schema
):

    features = configuration[
        "ordered_geometric_features"
    ]

    masks = configuration[
        "ordered_availability_masks"
    ]

    predictors = configuration[
        "ordered_candidate_predictors"
    ]

    columns = configuration[
        "ordered_dataset_columns"
    ]

    checks = {
        "geometric_feature_count":
            len(features) == 125,

        "availability_mask_count":
            len(masks) == 125,

        "candidate_predictor_count":
            len(predictors) == 250,

        "dataset_column_count":
            len(columns) == 254,

        "unique_feature_names":
            len(set(features)) == len(features),

        "unique_mask_names":
            len(set(masks)) == len(masks),

        "unique_predictor_names":
            len(set(predictors)) == len(predictors),

        "feature_order_preserved":
            features
            == schema["feature_name"].tolist(),

        "mask_order_preserved":
            masks
            == schema[
                "availability_mask_name"
            ].tolist(),

        "feature_mask_mapping":
            masks == [
                name + "_available"
                for name in features
            ],

        "predictor_order":
            predictors == features + masks,

        "dataset_column_order":
            columns
            == FINAL_FEATURE_IDENTITY_COLUMNS
            + predictors,

        "identity_metadata_excluded":
            not set(
                FINAL_FEATURE_IDENTITY_COLUMNS
            ).intersection(predictors),

        "label_columns_excluded":
            not {
                "asana_name",
                "correctness",
                "step_number",
                "stratification_label"
            }.intersection(predictors),

        "all_features_retained":
            bool(
                schema[
                    "retained_for_extraction"
                ].all()
            ),

        "split_distribution_preserved":
            configuration[
                "primary_dataset"
            ]["split_distribution"]
            == FINAL_FEATURE_EXPECTED_SPLITS,

        "missing_values_preserved":
            configuration[
                "missing_feature_policy"
            ]["missing_value"] == "NaN",

        "no_extraction_imputation":
            not configuration[
                "missing_feature_policy"
            ]["impute_during_extraction"],

        "no_extraction_scaling":
            not configuration[
                "missing_feature_policy"
            ]["scale_during_extraction"],

        "no_automatic_feature_removal":
            configuration[
                "feature_selection_policy"
            ]["retain_all_geometric_features"],

        "model_selection_not_frozen":
            not configuration[
                "model_feature_selection_frozen"
            ]
    }

    for name, passed in checks.items():

        require(
            bool(passed),
            f"Configuration validation failed: {name}"
        )

    print(
        f"Configuration checks: "
        f"{len(checks)}/{len(checks)} PASSED"
    )

    return {
        name: bool(value)
        for name, value in checks.items()
    }


# ============================================================
# 10. CREATE PHASE 8.12 HANDOVER
# ============================================================

def create_generation_handover(
    configuration
):

    handover = {
        "phase": "8.11",

        "handover_status":
            "ready_for_complete_feature_generation",

        "configuration_version":
            FINAL_FEATURE_CONFIGURATION_VERSION,

        "configuration_path":
            relative_path(
                FINAL_FEATURE_CONFIGURATION_PATH
            ),

        "configuration_sha256":
            file_hash(
                FINAL_FEATURE_CONFIGURATION_PATH
            ),

        "schema_path":
            relative_path(
                FINAL_FEATURE_SCHEMA_PATH
            ),

        "schema_sha256":
            file_hash(
                FINAL_FEATURE_SCHEMA_PATH
            ),

        "expected_primary_images":
            FINAL_FEATURE_EXPECTED_IMAGES,

        "expected_split_distribution":
            FINAL_FEATURE_EXPECTED_SPLITS,

        "expected_geometric_features":
            FINAL_GEOMETRIC_FEATURE_COUNT,

        "expected_availability_masks":
            FINAL_AVAILABILITY_MASK_COUNT,

        "expected_dataset_columns": 254,

        "expected_master_dataset_shape": [
            FINAL_FEATURE_EXPECTED_IMAGES,
            254
        ],

        "expected_partition_shapes": {
            split: [count, 254]
            for split, count
            in FINAL_FEATURE_EXPECTED_SPLITS.items()
        },

        "feature_configuration_frozen": True,

        "reuse_existing_feature_implementations": True,

        "verify_implementation_hashes": True,

        "verify_training_pilot_consistency": True,

        "preserve_original_split_assignments": True,

        "preserve_similarity_groups": True,

        "preserve_missing_values_as_nan": True,

        "preserve_availability_masks": True,

        "include_recovered_landmarks": False,

        "fit_preprocessing_parameters": False,

        "perform_feature_selection": False,

        "train_models": False,

        "use_validation_for_feature_selection": False,

        "use_test_for_feature_selection": False,

        "complete_feature_generation_completed": False,

        "ready_for_phase_8_12": True
    }

    write_json(
        FEATURE_GENERATION_HANDOVER_PATH,
        handover
    )

    return handover


# ============================================================
# 11. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 8.11: FEATURE CONFIGURATION FREEZING")
    print("=" * 70)

    (
        reliability,
        analysis,
        recommendations,
        handover
    ) = verify_prerequisites()

    protected = verify_protected_inputs(
        reliability,
        analysis,
        handover
    )

    protected["joint_angle_definitions"] = (
        JOINT_ANGLE_DEFINITIONS_PATH
    )

    initial_hashes = {
        name: file_hash(path)
        for name, path in protected.items()
    }

    geometry = verify_geometry_policies()

    (
        implementation_files,
        definition_files,
        family_implementations
    ) = collect_implementation_files()

    schema, statistics, frame = (
        load_feature_schema(analysis)
    )

    final_schema = create_final_schema(
        schema,
        statistics
    )

    configuration = build_configuration(
        final_schema,
        analysis,
        recommendations,
        geometry,
        implementation_files,
        definition_files,
        family_implementations,
        initial_hashes
    )

    checks = validate_configuration(
        configuration,
        final_schema
    )

    final_hashes = {
        name: file_hash(path)
        for name, path in protected.items()
    }

    require(
        initial_hashes == final_hashes,
        "Protected input files changed."
    )

    for path, record in {
        **implementation_files,
        **definition_files
    }.items():

        require(
            file_hash(PROJECT_ROOT / path)
            == record["sha256"],
            f"Implementation changed: {path}"
        )

    write_json(
        FINAL_FEATURE_CONFIGURATION_PATH,
        configuration
    )

    reloaded = read_json(
        FINAL_FEATURE_CONFIGURATION_PATH
    )

    require(
        reloaded == configuration,
        "Configuration serialization mismatch."
    )

    generation_handover = (
        create_generation_handover(configuration)
    )

    summary = {
        "phase": "8.11",

        "phase_name":
            "Feature Configuration Freezing",

        "configuration_version":
            FINAL_FEATURE_CONFIGURATION_VERSION,

        "analysis_partition": "train",

        "training_images_verified":
            len(frame),

        "primary_images_expected":
            FINAL_FEATURE_EXPECTED_IMAGES,

        "expected_split_distribution":
            FINAL_FEATURE_EXPECTED_SPLITS,

        "geometric_features_frozen":
            len(final_schema),

        "availability_masks_frozen":
            len(final_schema),

        "candidate_predictors": 250,

        "dataset_columns": 254,

        "feature_family_counts":
            FINAL_FEATURE_FAMILY_COUNTS,

        "image_features": int(
            (
                final_schema["coordinate_source"]
                == "image"
            ).sum()
        ),

        "world_features": int(
            (
                final_schema["coordinate_source"]
                == "world"
            ).sum()
        ),

        "features_flagged_for_model_review":
            int(
                final_schema[
                    "requires_model_review"
                ].sum()
            ),

        "features_removed": 0,

        "primary_records_removed": 0,

        "implementation_files_recorded":
            len(implementation_files),

        "definition_files_recorded":
            len(definition_files),

        "protected_files_verified":
            len(final_hashes),

        "protected_files_unchanged": True,

        "configuration_checks_total":
            len(checks),

        "configuration_checks_passed":
            sum(checks.values()),

        "configuration_checks_failed": 0,

        "configuration_validation_results":
            checks,

        "configuration_serialization_verified":
            True,

        "feature_schema_sha256":
            file_hash(FINAL_FEATURE_SCHEMA_PATH),

        "feature_configuration_sha256":
            file_hash(
                FINAL_FEATURE_CONFIGURATION_PATH
            ),

        "generation_handover_sha256":
            file_hash(
                FEATURE_GENERATION_HANDOVER_PATH
            ),

        "validation_images_processed": 0,

        "test_images_processed": 0,

        "imputation_applied": False,

        "feature_scaling_applied": False,

        "feature_selection_applied": False,

        "models_trained": 0,

        "feature_schema_frozen": True,

        "feature_definitions_frozen": True,

        "engineering_thresholds_frozen": True,

        "model_feature_selection_frozen": False,

        "anatomical_accuracy_established": False,

        "feature_configuration_freezing_completed":
            True,

        "ready_for_complete_feature_generation":
            generation_handover[
                "ready_for_phase_8_12"
            ]
    }

    write_json(
        FEATURE_CONFIGURATION_FREEZE_SUMMARY_PATH,
        summary
    )

    print("\nFINAL FEATURE FAMILY COUNTS")

    print(
        final_schema.groupby(
            "feature_family"
        ).size().to_string()
    )

    print("\nFEATURE CONFIGURATION SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nPHASE 8.11 COMPLETED SUCCESSFULLY")

    print(
        "READY FOR PHASE 8.12: "
        "COMPLETE FEATURE DATASET GENERATION"
    )


if __name__ == "__main__":

    main()
