"""
Phase 8.1: Feature Engineering Schema and Requirements

Objectives:
1. Verify Phase 7 completion.
2. Verify protected input hashes.
3. Inspect baseline and normalized dataset schemas.
4. Verify dataset identity and split preservation.
5. Inspect training landmark attributes.
6. Establish draft feature engineering requirements.

No feature extraction or model training is performed.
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
    NORMALIZATION_COMPLETION_SUMMARY_PATH,
    FEATURE_SCHEMA_SUMMARY_PATH,
    FEATURE_INPUT_SCHEMA_PATH,
    FEATURE_REQUIREMENTS_PATH,
    FEATURE_FAMILY_REPORT_PATH,
    FEATURE_SCHEMA_VERSION,
    FEATURE_EXPECTED_IMAGES,
    FEATURE_EXPECTED_LANDMARKS,
    FEATURE_EXPECTED_ATTRIBUTES,
    FEATURE_EXPECTED_SPLITS,
    FEATURE_VISIBILITY_THRESHOLD,
    FEATURE_PRESENCE_THRESHOLD,
    FEATURE_VECTOR_EPSILON,
    FEATURE_ANGLE_UNIT,
    POSE_LANDMARK_NAMES,
    POSE_LANDMARK_ATTRIBUTES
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
        f"Required file missing: {path}"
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


# ============================================================
# 2. VERIFY PHASE 7 COMPLETION
# ============================================================

def verify_prerequisites():

    completion = read_json(
        NORMALIZATION_COMPLETION_SUMMARY_PATH
    )

    handover = read_json(
        FEATURE_ENGINEERING_HANDOVER_PATH
    )

    require(
        completion["normalization_phase_completed"],
        "Phase 7 is not completed."
    )

    require(
        completion["ready_for_feature_engineering"],
        "Normalization completion is not ready."
    )

    require(
        handover["ready_for_phase_8"],
        "Feature engineering handover is not ready."
    )

    require(
        not handover["feature_definitions_frozen"],
        "Feature definitions are already frozen."
    )

    require(
        handover["primary_dataset"]["total_images"]
        == FEATURE_EXPECTED_IMAGES,
        "Unexpected primary dataset size."
    )

    require(
        handover["primary_dataset"]["split_distribution"]
        == FEATURE_EXPECTED_SPLITS,
        "Unexpected split distribution."
    )

    require(
        not handover["primary_dataset"][
            "recovered_landmarks_included"
        ],
        "Recovered landmarks must remain excluded."
    )

    confidence = handover["confidence_policy"]

    require(
        confidence["visibility_threshold"]
        == FEATURE_VISIBILITY_THRESHOLD,
        "Visibility threshold mismatch."
    )

    require(
        confidence["presence_threshold"]
        == FEATURE_PRESENCE_THRESHOLD,
        "Presence threshold mismatch."
    )

    require(
        len(POSE_LANDMARK_NAMES)
        == FEATURE_EXPECTED_LANDMARKS,
        "Landmark name count mismatch."
    )

    require(
        len(set(POSE_LANDMARK_NAMES))
        == FEATURE_EXPECTED_LANDMARKS,
        "Duplicate landmark names."
    )

    require(
        POSE_LANDMARK_ATTRIBUTES
        == ["x", "y", "z", "visibility", "presence"],
        "Unexpected landmark attribute order."
    )

    print("Phase 7 prerequisite verification: PASSED")

    return completion, handover


# ============================================================
# 3. RESOLVE PROTECTED INPUT FILES
# ============================================================

def resolve_input_files(handover):

    input_files = handover["input_files"]

    paths = {

        "baseline_image_landmarks":
            Path(input_files["baseline_image_landmarks"]),

        "baseline_world_landmarks":
            Path(input_files["baseline_world_landmarks"]),

        "normalized_image_landmarks":
            Path(input_files["normalized_image_landmarks"]),

        "normalized_world_landmarks":
            Path(input_files["normalized_world_landmarks"]),

        "normalization_metadata":
            Path(input_files["normalization_metadata"]),

        "final_normalization_policy":
            Path(input_files["normalization_policy"])
    }

    for name, path in paths.items():

        require(
            path.is_file(),
            f"Protected input missing: {name}: {path}"
        )

    return paths


# ============================================================
# 4. VERIFY PROTECTED INPUT HASHES
# ============================================================

def verify_protected_inputs(paths, handover):

    expected_hashes = handover[
        "protected_input_sha256"
    ]

    actual_hashes = {}

    print("\nPROTECTED INPUT INTEGRITY")

    for name, path in paths.items():

        actual_hashes[name] = file_hash(path)

        require(
            actual_hashes[name]
            == expected_hashes[name],
            f"Protected input hash mismatch: {name}"
        )

        print(
            f"{name:35s}: PASSED"
        )

    return actual_hashes


# ============================================================
# 5. INSPECT INPUT CSV SCHEMAS
# ============================================================

def inspect_csv_schemas(paths):

    records = []

    schemas = {}

    print("\nINPUT DATASET SCHEMAS")

    for name, path in paths.items():

        if path.suffix.lower() != ".csv":

            continue

        header = pd.read_csv(
            path,
            nrows=0
        )

        columns = header.columns.tolist()

        schemas[name] = columns

        required_columns = [
            "sha256",
            "split"
        ]

        for column in required_columns:

            require(
                column in columns,
                f"Missing column: {name}/{column}"
            )

        for index, column in enumerate(columns):

            if column in [

                "sha256",
                "image_id",
                "image_path",
                "file_name",
                "similarity_group_id",
                "split",
                "width",
                "height"

            ]:

                category = "metadata"

            elif column.endswith(
                ("_visibility", "_presence")
            ):

                category = "confidence"

            elif "mask" in column.lower():

                category = "mask_candidate"

            elif column.endswith(
                ("_x", "_y", "_z")
            ):

                category = "coordinate_candidate"

            else:

                category = "other"

            records.append({

                "input_dataset": name,

                "column_index": index,

                "column_name": column,

                "column_category": category
            })

        print(
            f"{name:35s}: "
            f"{len(columns)} columns"
        )

    schema_df = pd.DataFrame(records)

    return schemas, schema_df


# ============================================================
# 6. VERIFY BASELINE LANDMARK COLUMN DEFINITIONS
# ============================================================

def verify_baseline_columns(schemas):

    source_columns = {}

    for source, dataset, prefix in [

        (
            "image",
            "baseline_image_landmarks",
            "lm"
        ),

        (
            "world",
            "baseline_world_landmarks",
            "world"
        )
    ]:

        expected_columns = [

            f"{prefix}_{name}_{attribute}"

            for name in POSE_LANDMARK_NAMES

            for attribute in POSE_LANDMARK_ATTRIBUTES
        ]

        require(
            len(expected_columns) == 165,
            f"Unexpected attribute count: {source}"
        )

        missing = set(expected_columns) - set(
            schemas[dataset]
        )

        require(
            not missing,
            f"Missing {source} columns: {missing}"
        )

        source_columns[source] = expected_columns

    for dimension in ["width", "height"]:

        require(

            dimension in schemas[
                "baseline_image_landmarks"
            ],

            f"Missing image dimension: {dimension}"
        )

    print(
        "\nBaseline landmark schema verification: PASSED"
    )

    return source_columns


# ============================================================
# 7. VERIFY DATASET IDENTITY AND SPLITS
# ============================================================

def verify_dataset_alignment(paths, schemas):

    metadata_frames = {}

    for name, columns in schemas.items():

        selected_columns = [

            column

            for column in [

                "sha256",
                "split",
                "similarity_group_id",
                "image_path"

            ]

            if column in columns
        ]

        frame = pd.read_csv(

            paths[name],

            usecols=selected_columns,

            dtype=str
        )

        require(
            len(frame) == FEATURE_EXPECTED_IMAGES,
            f"Unexpected row count: {name}"
        )

        require(
            not frame["sha256"].isna().any(),
            f"Missing image identity: {name}"
        )

        require(
            frame["sha256"].is_unique,
            f"Duplicate image identity: {name}"
        )

        require(

            frame["split"].value_counts().to_dict()

            == FEATURE_EXPECTED_SPLITS,

            f"Split distribution mismatch: {name}"
        )

        metadata_frames[name] = (

            frame

            .sort_values("sha256")

            .reset_index(drop=True)
        )

    reference = metadata_frames[
        "baseline_image_landmarks"
    ]

    for name, frame in metadata_frames.items():

        require(
            reference["sha256"].equals(
                frame["sha256"]
            ),
            f"Image identity mismatch: {name}"
        )

        require(
            reference["split"].equals(
                frame["split"]
            ),
            f"Split assignment mismatch: {name}"
        )

        for column in [
            "similarity_group_id",
            "image_path"
        ]:

            if column in frame.columns:

                require(
                    reference[column].equals(
                        frame[column]
                    ),
                    f"Metadata mismatch: {name}/{column}"
                )

    require(
        "similarity_group_id" in reference.columns,
        "Similarity group identity is missing."
    )

    require(
        not reference["similarity_group_id"].isna().any(),
        "Missing similarity group identity."
    )

    group_split_counts = (

        reference

        .groupby("similarity_group_id")["split"]

        .nunique()
    )

    leakage = int(
        (group_split_counts > 1).sum()
    )

    require(
        leakage == 0,
        "Similarity group leakage detected."
    )

    print("\nDataset alignment: PASSED")
    print("Original split preservation: PASSED")
    print("Similarity group isolation: PASSED")

    return reference, leakage


# ============================================================
# 8. LOAD TRAINING LANDMARK ATTRIBUTES ONLY
# ============================================================

def load_training_attributes(
    path,
    feature_columns,
    include_dimensions=False
):

    selected_columns = [

        "sha256",
        "split",
        *feature_columns
    ]

    if include_dimensions:

        selected_columns.extend(
            ["width", "height"]
        )

    training_chunks = []

    for chunk in pd.read_csv(

        path,

        usecols=selected_columns,

        chunksize=1000
    ):

        training = chunk.loc[

            chunk["split"].eq("train")

        ].copy()

        if not training.empty:

            training_chunks.append(training)

    frame = (

        pd.concat(
            training_chunks,
            ignore_index=True
        )

        .sort_values("sha256")

        .reset_index(drop=True)
    )

    require(
        len(frame) == FEATURE_EXPECTED_SPLITS["train"],
        "Unexpected training landmark count."
    )

    require(
        frame["sha256"].is_unique,
        "Duplicate training image identity."
    )

    array = frame[feature_columns].to_numpy(
        dtype=np.float64
    )

    array = array.reshape(

        len(frame),

        FEATURE_EXPECTED_LANDMARKS,

        FEATURE_EXPECTED_ATTRIBUTES
    )

    return frame, array


# ============================================================
# 9. INSPECT TRAINING ATTRIBUTE VALIDITY
# ============================================================

def inspect_training_attributes(
    paths,
    source_columns,
    reference
):

    image_df, image_array = load_training_attributes(

        paths["baseline_image_landmarks"],

        source_columns["image"],

        include_dimensions=True
    )

    world_df, world_array = load_training_attributes(

        paths["baseline_world_landmarks"],

        source_columns["world"]
    )

    expected_hashes = (

        reference.loc[

            reference["split"].eq("train"),

            "sha256"
        ]

        .reset_index(drop=True)
    )

    require(
        image_df["sha256"].equals(expected_hashes),
        "Training image identity mismatch."
    )

    require(
        world_df["sha256"].equals(expected_hashes),
        "Training world identity mismatch."
    )

    dimensions = image_df[
        ["width", "height"]
    ].to_numpy(dtype=np.float64)

    require(
        np.isfinite(dimensions).all(),
        "Nonfinite image dimensions."
    )

    require(
        (dimensions > 0).all(),
        "Nonpositive image dimensions."
    )

    summaries = {}

    for source, array in [

        ("image", image_array),

        ("world", world_array)
    ]:

        coordinates = array[:, :, :3]

        confidence = array[:, :, 3:]

        require(
            np.isfinite(array).all(),
            f"Nonfinite baseline attributes: {source}"
        )

        require(
            ((confidence >= 0) & (confidence <= 1)).all(),
            f"Invalid confidence values: {source}"
        )

        reliable = (

            np.isfinite(array).all(axis=2)

            & (
                array[:, :, 3]
                >= FEATURE_VISIBILITY_THRESHOLD
            )

            & (
                array[:, :, 4]
                >= FEATURE_PRESENCE_THRESHOLD
            )
        )

        total_instances = int(
            reliable.size
        )

        reliable_instances = int(
            reliable.sum()
        )

        summaries[source] = {

            "training_images": int(len(array)),

            "array_shape": list(array.shape),

            "coordinate_attributes_per_image": 99,

            "confidence_attributes_per_image": 66,

            "total_landmark_instances":
                total_instances,

            "reliable_landmark_instances":
                reliable_instances,

            "unreliable_landmark_instances":
                total_instances - reliable_instances,

            "reliable_landmark_percentage":

                float(
                    100 * reliable_instances
                    / total_instances
                ),

            "mean_reliable_landmarks":

                float(
                    reliable.sum(axis=1).mean()
                ),

            "minimum_coordinate_value":

                float(coordinates.min()),

            "maximum_coordinate_value":

                float(coordinates.max()),

            "all_attributes_finite": True,

            "confidence_values_valid": True
        }

    confidence_match = bool(

        np.array_equal(

            image_array[:, :, 3:],

            world_array[:, :, 3:]
        )
    )

    require(
        confidence_match,
        "Image and world confidence attributes differ."
    )

    print("\nTRAINING LANDMARK ATTRIBUTES")

    for source, summary in summaries.items():

        print(f"\nSource: {source}")

        print(
            f"Array shape: "
            f"{summary['array_shape']}"
        )

        print(
            f"Reliable landmarks: "
            f"{summary['reliable_landmark_instances']}"
        )

        print(
            f"Reliability percentage: "
            f"{summary['reliable_landmark_percentage']:.4f}%"
        )

    print(
        "\nImage and world confidence agreement: PASSED"
    )

    return summaries, confidence_match


# ============================================================
# 10. DEFINE PROPOSED FEATURE FAMILIES
# ============================================================

def create_feature_family_report():

    families = [

        {

            "feature_family": "joint_angles_2d",

            "coordinate_source": "baseline_image",

            "geometry": "aspect_corrected_xy",

            "proposed_feature_count": 10,

            "unit": "degrees",

            "requires_torso_normalization": False,

            "definition_status": "proposed"
        },

        {

            "feature_family": "joint_angles_3d",

            "coordinate_source": "baseline_world",

            "geometry": "xyz",

            "proposed_feature_count": 10,

            "unit": "degrees",

            "requires_torso_normalization": False,

            "definition_status": "proposed"
        },

        {

            "feature_family": "torso_orientation",

            "coordinate_source": "image_and_world",

            "geometry": "camera_relative",

            "proposed_feature_count": None,

            "unit": "to_be_defined",

            "requires_torso_normalization": False,

            "definition_status": "proposed"
        },

        {

            "feature_family": "bilateral_symmetry",

            "coordinate_source": "derived_features",

            "geometry": "left_right_comparison",

            "proposed_feature_count": None,

            "unit": "to_be_defined",

            "requires_torso_normalization": None,

            "definition_status": "proposed"
        },

        {

            "feature_family": "normalized_distances",

            "coordinate_source": "normalized_landmarks",

            "geometry": "2d_and_3d",

            "proposed_feature_count": None,

            "unit": "torso_units",

            "requires_torso_normalization": True,

            "definition_status": "proposed"
        },

        {

            "feature_family": "distance_ratios",

            "coordinate_source": "reliable_geometry",

            "geometry": "distance_ratios",

            "proposed_feature_count": None,

            "unit": "dimensionless",

            "requires_torso_normalization": False,

            "definition_status": "proposed"
        },

        {

            "feature_family": "availability_masks",

            "coordinate_source": "derived_features",

            "geometry": "binary_availability",

            "proposed_feature_count": None,

            "unit": "binary",

            "requires_torso_normalization": None,

            "definition_status": "proposed"
        }
    ]

    return pd.DataFrame(families)


# ============================================================
# 11. CREATE FEATURE ENGINEERING REQUIREMENTS
# ============================================================

def create_requirements(
    handover,
    hashes,
    source_columns
):

    return {

        "phase": "8.1",

        "schema_version": FEATURE_SCHEMA_VERSION,

        "policy_status": "draft",

        "primary_dataset": {

            "total_images": FEATURE_EXPECTED_IMAGES,

            "split_distribution":
                FEATURE_EXPECTED_SPLITS,

            "landmarks_per_image":
                FEATURE_EXPECTED_LANDMARKS,

            "preserve_all_records": True,

            "recovered_landmarks_included": False
        },

        "input_integrity": {

            "protected_input_sha256": hashes,

            "protected_files_verified": len(hashes)
        },

        "baseline_feature_columns":
            source_columns,

        "confidence_policy":
            handover["confidence_policy"],

        "angle_geometry": {

            "image_coordinates": [

                "x",

                "y * height / width"
            ],

            "world_coordinates": [

                "x",

                "y",

                "z"
            ],

            "image_z_used_for_2d_angles": False,

            "world_coordinates_are_estimated": True,

            "angle_unit": FEATURE_ANGLE_UNIT,

            "minimum_angle_degrees": 0.0,

            "maximum_angle_degrees": 180.0,

            "proposed_vector_epsilon":
                FEATURE_VECTOR_EPSILON,

            "vector_epsilon_frozen": False,

            "require_all_three_landmarks_reliable":
                True,

            "reject_degenerate_vectors": True,

            "clip_cosine_to_unit_interval": True,

            "torso_normalization_required": False
        },

        "proposed_angle_features": {

            "image_angle_features": 10,

            "world_angle_features": 10,

            "total_candidate_angle_features": 20,

            "definitions_frozen": False
        },

        "feature_engineering_requirements":
            handover["feature_engineering_requirements"],

        "feature_output_contract": {

            "identity_column": "sha256",

            "preserve_split": True,

            "preserve_similarity_group": True,

            "one_row_per_primary_image": True,

            "feature_value_type": "float",

            "availability_mask_type": "boolean",

            "missing_feature_value": "NaN",

            "valid_zero_angle_is_not_missing": True,

            "separate_feature_values_and_masks": True,

            "metadata_used_as_model_predictors": False,

            "labels_used_as_geometric_predictors": False,

            "imputation_during_extraction": False
        },

        "task_policy":
            handover["task_policy"],

        "data_leakage_prevention":
            handover["data_leakage_prevention"],

        "limitations":
            handover["limitations"],

        "feature_definitions_frozen": False,

        "feature_extraction_completed": False,

        "ready_for_joint_angle_definitions": True
    }


# ============================================================
# 12. CREATE PHASE 8.1 SUMMARY
# ============================================================

def create_summary(
    schemas,
    training_summaries,
    confidence_match,
    leakage,
    hashes,
    families
):

    return {

        "phase": "8.1",

        "phase_name":
            "Feature Engineering Schema and Requirements",

        "schema_version":
            FEATURE_SCHEMA_VERSION,

        "primary_dataset_images":
            FEATURE_EXPECTED_IMAGES,

        "primary_split_distribution":
            FEATURE_EXPECTED_SPLITS,

        "protected_input_files_verified":
            len(hashes),

        "input_csv_datasets_inspected":
            len(schemas),

        "input_column_counts": {

            name: len(columns)

            for name, columns in schemas.items()
        },

        "landmarks_per_representation":
            FEATURE_EXPECTED_LANDMARKS,

        "attributes_per_landmark":
            FEATURE_EXPECTED_ATTRIBUTES,

        "baseline_attributes_per_representation":
            165,

        "training_images_analyzed":
            FEATURE_EXPECTED_SPLITS["train"],

        "training_attribute_summary":
            training_summaries,

        "image_world_confidence_match":
            confidence_match,

        "proposed_feature_families":
            len(families),

        "proposed_2d_angle_features":
            10,

        "proposed_3d_angle_features":
            10,

        "total_proposed_angle_features":
            20,

        "visibility_threshold":
            FEATURE_VISIBILITY_THRESHOLD,

        "presence_threshold":
            FEATURE_PRESENCE_THRESHOLD,

        "proposed_vector_epsilon":
            FEATURE_VECTOR_EPSILON,

        "angle_unit":
            FEATURE_ANGLE_UNIT,

        "primary_dataset_alignment_verified": True,

        "original_split_assignments_preserved": True,

        "similarity_group_leakage": leakage,

        "validation_feature_values_analyzed": 0,

        "test_feature_values_analyzed": 0,

        "feature_values_generated": 0,

        "preprocessing_parameters_fitted": False,

        "imputation_applied": False,

        "models_trained": 0,

        "recovered_landmarks_merged": False,

        "primary_records_removed": 0,

        "feature_definitions_frozen": False,

        "anatomical_accuracy_established": False,

        "feature_schema_validation_passed": True,

        "ready_for_joint_angle_definitions": True
    }


# ============================================================
# 13. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 8.1: FEATURE ENGINEERING "
        "SCHEMA AND REQUIREMENTS"
    )

    print("=" * 70)

    completion, handover = verify_prerequisites()

    paths = resolve_input_files(
        handover
    )

    hashes = verify_protected_inputs(

        paths,

        handover
    )

    schemas, schema_df = inspect_csv_schemas(
        paths
    )

    source_columns = verify_baseline_columns(
        schemas
    )

    reference, leakage = verify_dataset_alignment(

        paths,

        schemas
    )

    (
        training_summaries,
        confidence_match

    ) = inspect_training_attributes(

        paths,

        source_columns,

        reference
    )

    families = create_feature_family_report()

    requirements = create_requirements(

        handover,

        hashes,

        source_columns
    )

    summary = create_summary(

        schemas,

        training_summaries,

        confidence_match,

        leakage,

        hashes,

        families
    )

    # Verify that protected inputs remain unchanged.

    final_hashes = verify_protected_inputs(

        paths,

        handover
    )

    require(
        hashes == final_hashes,
        "Protected inputs changed during inspection."
    )

    summary["protected_input_files_unchanged"] = True

    schema_df.to_csv(

        FEATURE_INPUT_SCHEMA_PATH,

        index=False
    )

    families.to_csv(

        FEATURE_FAMILY_REPORT_PATH,

        index=False
    )

    write_json(

        FEATURE_REQUIREMENTS_PATH,

        requirements
    )

    write_json(

        FEATURE_SCHEMA_SUMMARY_PATH,

        summary
    )

    print("\n" + "=" * 70)

    print("FEATURE SCHEMA SUMMARY")

    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nREPORTS SAVED")

    for path in [

        FEATURE_SCHEMA_SUMMARY_PATH,

        FEATURE_INPUT_SCHEMA_PATH,

        FEATURE_REQUIREMENTS_PATH,

        FEATURE_FAMILY_REPORT_PATH
    ]:

        print(path)

    print(
        "\nPHASE 8.1 COMPLETED SUCCESSFULLY"
    )

    print(
        "READY FOR PHASE 8.2: "
        "JOINT-ANGLE DEFINITIONS AND CONFIGURATION"
    )


if __name__ == "__main__":

    main()