"""
Phase 8.2: Joint-angle Definitions and Configuration

Objectives:
1. Verify Phase 8.1 prerequisites.
2. Verify protected input integrity.
3. Define ten principal joint-angle triplets.
4. Validate anatomical landmark mappings.
5. Validate bilateral consistency.
6. Generate 2D and 3D feature definitions.
7. Establish availability mask conventions.
8. Generate definition reports and figures.

No dataset feature extraction or model training.
"""

import json
import hashlib

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Arc

from config import (
    FEATURE_ENGINEERING_HANDOVER_PATH,
    FEATURE_SCHEMA_SUMMARY_PATH,
    FEATURE_REQUIREMENTS_PATH,

    FEATURE_EXPECTED_IMAGES,
    FEATURE_EXPECTED_SPLITS,
    FEATURE_VISIBILITY_THRESHOLD,
    FEATURE_PRESENCE_THRESHOLD,
    FEATURE_VECTOR_EPSILON,
    FEATURE_ANGLE_UNIT,

    POSE_LANDMARK_NAMES,

    JOINT_ANGLE_DEFINITION_VERSION,
    JOINT_ANGLE_DEFINITIONS_PATH,
    JOINT_ANGLE_DEFINITION_REPORT_PATH,
    JOINT_ANGLE_DEFINITION_SUMMARY_PATH,
    JOINT_ANGLE_FIGURES_DIR,

    JOINT_ANGLE_NAMES,
    JOINT_ANGLE_TRIPLETS,
    JOINT_ANGLE_BILATERAL_PAIRS,
    JOINT_ANGLE_SOURCES,

    JOINT_ANGLE_EXPECTED_PER_SOURCE,
    JOINT_ANGLE_EXPECTED_TOTAL,

    JOINT_ANGLE_MINIMUM_DEGREES,
    JOINT_ANGLE_MAXIMUM_DEGREES,

    JOINT_ANGLE_REQUIRE_ALL_LANDMARKS,
    JOINT_ANGLE_REQUIRE_TORSO_NORMALIZATION,
    JOINT_ANGLE_CLIP_COSINE,
    JOINT_ANGLE_MASK_SUFFIX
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
# 2. VERIFY PHASE 8.1 PREREQUISITES
# ============================================================

def verify_prerequisites():

    summary = read_json(
        FEATURE_SCHEMA_SUMMARY_PATH
    )

    requirements = read_json(
        FEATURE_REQUIREMENTS_PATH
    )

    handover = read_json(
        FEATURE_ENGINEERING_HANDOVER_PATH
    )

    require(
        summary["feature_schema_validation_passed"],
        "Phase 8.1 schema validation failed."
    )

    require(
        summary["protected_input_files_unchanged"],
        "Protected inputs were modified."
    )

    require(
        requirements["ready_for_joint_angle_definitions"],
        "Joint-angle definition prerequisites failed."
    )

    require(
        requirements["policy_status"] == "draft",
        "Unexpected feature policy status."
    )

    require(
        not requirements["feature_definitions_frozen"],
        "Feature definitions are already frozen."
    )

    require(
        not requirements["feature_extraction_completed"],
        "Unexpected completed feature extraction."
    )

    require(
        requirements["primary_dataset"]["total_images"]
        == FEATURE_EXPECTED_IMAGES,
        "Primary dataset size mismatch."
    )

    require(
        requirements["primary_dataset"]["split_distribution"]
        == FEATURE_EXPECTED_SPLITS,
        "Dataset split distribution mismatch."
    )

    require(
        summary["similarity_group_leakage"] == 0,
        "Similarity group leakage detected."
    )

    require(
        summary["validation_feature_values_analyzed"] == 0,
        "Validation feature analysis detected."
    )

    require(
        summary["test_feature_values_analyzed"] == 0,
        "Test feature analysis detected."
    )

    print("Phase 8.1 prerequisites: PASSED")

    return requirements, handover


# ============================================================
# 3. VERIFY PROTECTED INPUT INTEGRITY
# ============================================================

def verify_protected_inputs(
    requirements,
    handover
):

    expected_hashes = requirements[
        "input_integrity"
    ]["protected_input_sha256"]

    require(
        expected_hashes
        == handover["protected_input_sha256"],
        "Handover and requirements hashes differ."
    )

    paths = handover["input_files"]

    actual_hashes = {}

    for name, expected_hash in expected_hashes.items():

        path_key = (
            "normalization_policy"
            if name == "final_normalization_policy"
            else name
        )

        path = Path(paths[path_key])

        require(
            path.is_file(),
            f"Protected input missing: {path}"
        )

        actual_hash = file_hash(path)

        require(
            actual_hash == expected_hash,
            f"Protected input modified: {name}"
        )

        actual_hashes[name] = actual_hash

    require(
        len(actual_hashes) == 6,
        "Unexpected protected file count."
    )

    print("Protected input integrity: PASSED")

    return actual_hashes


# ============================================================
# 4. VERIFY ANGLE CONFIGURATION
# ============================================================

def verify_angle_configuration(requirements):

    geometry = requirements["angle_geometry"]

    confidence = requirements["confidence_policy"]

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
        geometry["proposed_vector_epsilon"]
        == FEATURE_VECTOR_EPSILON,
        "Vector epsilon mismatch."
    )

    require(
        geometry["angle_unit"] == FEATURE_ANGLE_UNIT,
        "Angle unit mismatch."
    )

    require(
        geometry["minimum_angle_degrees"]
        == JOINT_ANGLE_MINIMUM_DEGREES,
        "Minimum angle mismatch."
    )

    require(
        geometry["maximum_angle_degrees"]
        == JOINT_ANGLE_MAXIMUM_DEGREES,
        "Maximum angle mismatch."
    )

    require(
        geometry["require_all_three_landmarks_reliable"]
        == JOINT_ANGLE_REQUIRE_ALL_LANDMARKS,
        "Landmark reliability policy mismatch."
    )

    require(
        geometry["torso_normalization_required"]
        == JOINT_ANGLE_REQUIRE_TORSO_NORMALIZATION,
        "Torso normalization policy mismatch."
    )

    require(
        geometry["clip_cosine_to_unit_interval"]
        == JOINT_ANGLE_CLIP_COSINE,
        "Cosine clipping policy mismatch."
    )

    require(
        geometry["image_coordinates"]
        == ["x", "y * height / width"],
        "Image geometry mismatch."
    )

    require(
        geometry["world_coordinates"]
        == ["x", "y", "z"],
        "World geometry mismatch."
    )

    require(
        set(JOINT_ANGLE_SOURCES)
        == {"image", "world"},
        "Unexpected coordinate sources."
    )

    require(
        JOINT_ANGLE_SOURCES["image"]["dimensions"] == 2,
        "Image angles must use 2D geometry."
    )

    require(
        JOINT_ANGLE_SOURCES["world"]["dimensions"] == 3,
        "World angles must use 3D geometry."
    )

    print("Angle configuration verification: PASSED")


# ============================================================
# 5. VERIFY LANDMARK TRIPLETS
# ============================================================

def verify_landmark_triplets():

    require(
        len(JOINT_ANGLE_TRIPLETS)
        == JOINT_ANGLE_EXPECTED_PER_SOURCE,
        "Unexpected joint-angle count."
    )

    require(
        len(JOINT_ANGLE_NAMES)
        == len(set(JOINT_ANGLE_NAMES)),
        "Duplicate joint-angle names."
    )

    require(
        set(JOINT_ANGLE_NAMES)
        == set(JOINT_ANGLE_TRIPLETS),
        "Angle names and triplets differ."
    )

    require(
        len(POSE_LANDMARK_NAMES) == 33,
        "Unexpected MediaPipe landmark count."
    )

    # Independent expected anatomical mappings.

    expected_landmark_names = {
        "left_elbow": (
            "left_shoulder",
            "left_elbow",
            "left_wrist"
        ),

        "right_elbow": (
            "right_shoulder",
            "right_elbow",
            "right_wrist"
        ),

        "left_shoulder": (
            "left_elbow",
            "left_shoulder",
            "left_hip"
        ),

        "right_shoulder": (
            "right_elbow",
            "right_shoulder",
            "right_hip"
        ),

        "left_hip": (
            "left_shoulder",
            "left_hip",
            "left_knee"
        ),

        "right_hip": (
            "right_shoulder",
            "right_hip",
            "right_knee"
        ),

        "left_knee": (
            "left_hip",
            "left_knee",
            "left_ankle"
        ),

        "right_knee": (
            "right_hip",
            "right_knee",
            "right_ankle"
        ),

        "left_ankle": (
            "left_knee",
            "left_ankle",
            "left_foot_index"
        ),

        "right_ankle": (
            "right_knee",
            "right_ankle",
            "right_foot_index"
        )
    }

    records = []

    for name in JOINT_ANGLE_NAMES:

        triplet = JOINT_ANGLE_TRIPLETS[name]

        require(
            len(triplet) == 3,
            f"Invalid triplet length: {name}"
        )

        require(
            len(set(triplet)) == 3,
            f"Repeated landmark indices: {name}"
        )

        require(
            all(
                isinstance(index, int)
                and 0 <= index < 33
                for index in triplet
            ),
            f"Invalid landmark index: {name}"
        )

        landmark_names = tuple(
            POSE_LANDMARK_NAMES[index]
            for index in triplet
        )

        require(
            landmark_names
            == expected_landmark_names[name],
            f"Anatomical mapping mismatch: {name}"
        )

        require(
            landmark_names[1] == name,
            f"Incorrect central joint: {name}"
        )

        records.append({
            "joint_name": name,
            "landmark_indices": list(triplet),
            "landmark_names": list(landmark_names),
            "vertex_index": triplet[1],
            "vertex_name": landmark_names[1]
        })

    print("Joint-angle triplet verification: PASSED")

    return records


# ============================================================
# 6. VERIFY BILATERAL CONSISTENCY
# ============================================================

def verify_bilateral_consistency():

    covered_names = []

    for left_name, right_name in (
        JOINT_ANGLE_BILATERAL_PAIRS
    ):

        require(
            left_name.replace("left_", "right_", 1)
            == right_name,
            "Invalid bilateral joint names."
        )

        left_triplet = JOINT_ANGLE_TRIPLETS[left_name]

        right_triplet = JOINT_ANGLE_TRIPLETS[right_name]

        for left_index, right_index in zip(
            left_triplet,
            right_triplet
        ):

            left_landmark = (
                POSE_LANDMARK_NAMES[left_index]
            )

            right_landmark = (
                POSE_LANDMARK_NAMES[right_index]
            )

            require(
                left_landmark.replace(
                    "left_", "right_", 1
                ) == right_landmark,
                f"Bilateral mapping mismatch: {left_name}"
            )

        covered_names.extend([
            left_name,
            right_name
        ])

    require(
        len(covered_names)
        == len(set(covered_names)),
        "Repeated bilateral angle definitions."
    )

    require(
        set(covered_names)
        == set(JOINT_ANGLE_NAMES),
        "Incomplete bilateral coverage."
    )

    print("Bilateral consistency: PASSED")

    return len(JOINT_ANGLE_BILATERAL_PAIRS)


# ============================================================
# 7. CREATE FEATURE DEFINITIONS
# ============================================================

def create_feature_definitions(
    joint_records,
    requirements
):

    definitions = []

    for source, source_config in (
        JOINT_ANGLE_SOURCES.items()
    ):

        for joint in joint_records:

            name = joint["joint_name"]

            feature_name = (
                f"{source}_{name}_angle"
            )

            mask_name = (
                feature_name
                + JOINT_ANGLE_MASK_SUFFIX
            )

            a, b, c = joint["landmark_indices"]

            landmark_a, landmark_b, landmark_c = (
                joint["landmark_names"]
            )

            prefix = source_config["input_prefix"]

            required_attributes = [
                f"{prefix}_{landmark}_{attribute}"

                for landmark in joint["landmark_names"]

                for attribute in [
                    "x", "y", "z",
                    "visibility", "presence"
                ]
            ]

            available_columns = requirements[
                "baseline_feature_columns"
            ][source]

            require(
                set(required_attributes).issubset(
                    available_columns
                ),
                f"Missing input attributes: {feature_name}"
            )

            definitions.append({

                "feature_name": feature_name,

                "availability_mask_name": mask_name,

                "feature_family": "joint_angle",

                "coordinate_source": source,

                "coordinate_dimensions":
                    source_config["dimensions"],

                "coordinate_system":
                    source_config["coordinate_system"],

                "joint_name": name,

                "landmark_a_index": a,

                "landmark_b_index": b,

                "landmark_c_index": c,

                "landmark_a_name": landmark_a,

                "landmark_b_name": landmark_b,

                "landmark_c_name": landmark_c,

                "unit": FEATURE_ANGLE_UNIT,

                "minimum_value":
                    JOINT_ANGLE_MINIMUM_DEGREES,

                "maximum_value":
                    JOINT_ANGLE_MAXIMUM_DEGREES,

                "visibility_threshold":
                    FEATURE_VISIBILITY_THRESHOLD,

                "presence_threshold":
                    FEATURE_PRESENCE_THRESHOLD,

                "proposed_vector_epsilon":
                    FEATURE_VECTOR_EPSILON,

                "requires_all_landmarks_reliable":
                    JOINT_ANGLE_REQUIRE_ALL_LANDMARKS,

                "requires_torso_normalization":
                    JOINT_ANGLE_REQUIRE_TORSO_NORMALIZATION,

                "clip_cosine":
                    JOINT_ANGLE_CLIP_COSINE,

                "missing_value": "NaN",

                "availability_mask_type": "boolean",

                "definition_status": "proposed"
            })

    frame = pd.DataFrame(definitions)

    require(
        len(frame) == JOINT_ANGLE_EXPECTED_TOTAL,
        "Unexpected total angle feature count."
    )

    require(
        frame["feature_name"].is_unique,
        "Duplicate feature names."
    )

    require(
        frame["availability_mask_name"].is_unique,
        "Duplicate availability mask names."
    )

    require(
        not set(frame["feature_name"]).intersection(
            frame["availability_mask_name"]
        ),
        "Feature and mask name collision."
    )

    source_counts = (
        frame["coordinate_source"]
        .value_counts()
        .to_dict()
    )

    require(
        source_counts == {
            "image": 10,
            "world": 10
        },
        "Incorrect source feature counts."
    )

    print("Feature definition validation: PASSED")

    return definitions, frame


# ============================================================
# 8. CREATE SCHEMATIC VISUALIZATION
# ============================================================

def create_joint_definition_figure():

    # Synthetic coordinates for illustration only.
    # These are not extracted dataset landmarks.

    points = {
        11: (1.0, 3.7),
        12: (-1.0, 3.7),

        13: (1.7, 2.9),
        14: (-1.7, 2.9),

        15: (2.2, 3.5),
        16: (-2.2, 3.5),

        23: (0.65, 2.0),
        24: (-0.65, 2.0),

        25: (0.95, 0.9),
        26: (-0.95, 0.9),

        27: (0.75, -0.2),
        28: (-0.75, -0.2),

        31: (1.15, -0.45),
        32: (-1.15, -0.45)
    }

    connections = [
        (11, 12),
        (11, 13),
        (13, 15),
        (12, 14),
        (14, 16),

        (11, 23),
        (12, 24),
        (23, 24),

        (23, 25),
        (25, 27),
        (27, 31),

        (24, 26),
        (26, 28),
        (28, 32)
    ]

    fig, axes = plt.subplots(
        2, 5,
        figsize=(18, 9)
    )

    for ax, name in zip(
        axes.flat,
        JOINT_ANGLE_NAMES
    ):

        for start, end in connections:

            x = [
                points[start][0],
                points[end][0]
            ]

            y = [
                points[start][1],
                points[end][1]
            ]

            ax.plot(
                x, y,
                color="lightgray",
                linewidth=2
            )

        a, b, c = JOINT_ANGLE_TRIPLETS[name]

        ax.plot(
            [
                points[a][0],
                points[b][0],
                points[c][0]
            ],
            [
                points[a][1],
                points[b][1],
                points[c][1]
            ],
            color="royalblue",
            linewidth=3
        )

        for index in [a, b, c]:

            x, y = points[index]

            ax.scatter(
                x, y,
                s=65,
                color=(
                    "darkorange"
                    if index == b
                    else "seagreen"
                ),
                zorder=5
            )

            ax.annotate(
                str(index),
                (x, y),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=10
            )

        ax.set_title(
            name.replace("_", " ").title()
        )

        ax.set_xlim(-2.7, 2.7)

        ax.set_ylim(-0.9, 4.3)

        ax.set_aspect("equal")

        ax.axis("off")

    fig.suptitle(
        "Principal Joint-angle Definitions\n"
        "Orange: central joint | Green: endpoints",
        fontsize=16
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.92]
    )

    output_path = (
        JOINT_ANGLE_FIGURES_DIR
        / "principal_joint_angle_definitions.png"
    )

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Definition figure saved: {output_path}")

    return output_path


# ============================================================
# 9. CREATE JOINT-ANGLE POLICY
# ============================================================

def create_definition_policy(
    definitions,
    joint_records,
    hashes,
    requirements
):

    return {

        "phase": "8.2",

        "definition_version":
            JOINT_ANGLE_DEFINITION_VERSION,

        "policy_status": "draft",

        "primary_dataset": {
            "total_images":
                FEATURE_EXPECTED_IMAGES,

            "split_distribution":
                FEATURE_EXPECTED_SPLITS,

            "preserve_all_records": True
        },

        "protected_input_sha256": hashes,

        "coordinate_sources":
            JOINT_ANGLE_SOURCES,

        "angle_geometry":
            requirements["angle_geometry"],

        "confidence_policy":
            requirements["confidence_policy"],

        "mathematical_definition": {

            "vector_u": "A - B",

            "vector_v": "C - B",

            "cosine": (
                "dot(u,v) / "
                "(norm(u) * norm(v))"
            ),

            "angle": (
                "degrees(arccos("
                "clip(cosine,-1,1)))"
            ),

            "vertex": "B",

            "degenerate_vector_policy": (
                "Reject if either vector norm "
                "is less than or equal to epsilon"
            ),

            "vector_epsilon_frozen": False
        },

        "joint_definitions": joint_records,

        "bilateral_pairs": [
            list(pair)
            for pair in JOINT_ANGLE_BILATERAL_PAIRS
        ],

        "feature_definitions": definitions,

        "feature_counts": {

            "image_angles": 10,

            "world_angles": 10,

            "total_angle_features": 20,

            "total_availability_masks": 20,

            "total_angle_and_mask_columns": 40
        },

        "missing_feature_policy": {

            "missing_value": "NaN",

            "unavailable_mask": False,

            "available_mask": True,

            "zero_angle_is_valid": True,

            "imputation_enabled": False
        },

        "data_leakage_prevention":
            requirements["data_leakage_prevention"],

        "limitations": [

            "Joint angles are geometric proxies.",

            "2D angles depend on camera projection.",

            "3D angles depend on estimated world geometry.",

            "Shoulder, hip and ankle angles do not "
            "capture all anatomical degrees of freedom.",

            "Confidence thresholds do not establish "
            "anatomical accuracy.",

            "No clinical correction thresholds "
            "are established."
        ],

        "feature_definitions_frozen": False,

        "feature_extraction_completed": False,

        "ready_for_vector_angle_engine": True
    }


# ============================================================
# 10. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 8.2: JOINT-ANGLE "
        "DEFINITIONS AND CONFIGURATION"
    )

    print("=" * 70)

    requirements, handover = (
        verify_prerequisites()
    )

    hashes = verify_protected_inputs(
        requirements,
        handover
    )

    verify_angle_configuration(
        requirements
    )

    joint_records = (
        verify_landmark_triplets()
    )

    bilateral_pairs = (
        verify_bilateral_consistency()
    )

    definitions, frame = (
        create_feature_definitions(
            joint_records,
            requirements
        )
    )

    print("\nJOINT-ANGLE DEFINITIONS")

    print(
        frame[[
            "feature_name",
            "landmark_a_index",
            "landmark_b_index",
            "landmark_c_index",
            "coordinate_dimensions"
        ]].to_string(index=False)
    )

    figure_path = (
        create_joint_definition_figure()
    )

    policy = create_definition_policy(
        definitions,
        joint_records,
        hashes,
        requirements
    )

    final_hashes = verify_protected_inputs(
        requirements,
        handover
    )

    require(
        hashes == final_hashes,
        "Protected inputs changed."
    )

    summary = {

        "phase": "8.2",

        "phase_name":
            "Joint-angle Definitions and Configuration",

        "definition_version":
            JOINT_ANGLE_DEFINITION_VERSION,

        "policy_status": "draft",

        "primary_dataset_images":
            FEATURE_EXPECTED_IMAGES,

        "primary_split_distribution":
            FEATURE_EXPECTED_SPLITS,

        "protected_input_files_verified":
            len(hashes),

        "protected_input_files_unchanged": True,

        "principal_joint_definitions":
            len(joint_records),

        "bilateral_pairs_verified":
            bilateral_pairs,

        "coordinate_sources": 2,

        "image_angle_features": 10,

        "world_angle_features": 10,

        "total_angle_features":
            len(definitions),

        "availability_mask_features":
            len(definitions),

        "total_angle_and_mask_columns":
            2 * len(definitions),

        "duplicate_feature_names": 0,

        "duplicate_mask_names": 0,

        "invalid_landmark_triplets": 0,

        "anatomical_mapping_verified": True,

        "bilateral_consistency_verified": True,

        "required_input_columns_verified": True,

        "visibility_threshold":
            FEATURE_VISIBILITY_THRESHOLD,

        "presence_threshold":
            FEATURE_PRESENCE_THRESHOLD,

        "proposed_vector_epsilon":
            FEATURE_VECTOR_EPSILON,

        "vector_epsilon_frozen": False,

        "angle_unit":
            FEATURE_ANGLE_UNIT,

        "minimum_angle_degrees":
            JOINT_ANGLE_MINIMUM_DEGREES,

        "maximum_angle_degrees":
            JOINT_ANGLE_MAXIMUM_DEGREES,

        "torso_normalization_required": False,

        "image_z_used_for_angles": False,

        "dataset_images_processed": 0,

        "feature_values_generated": 0,

        "validation_feature_values_analyzed": 0,

        "test_feature_values_analyzed": 0,

        "preprocessing_parameters_fitted": False,

        "imputation_applied": False,

        "models_trained": 0,

        "primary_records_removed": 0,

        "recovered_landmarks_merged": False,

        "definition_figure_generated": True,

        "definition_figure":
            str(figure_path),

        "feature_definitions_frozen": False,

        "anatomical_accuracy_established": False,

        "joint_angle_definition_validation_passed": True,

        "ready_for_vector_angle_engine": True
    }

    frame.to_csv(
        JOINT_ANGLE_DEFINITION_REPORT_PATH,
        index=False
    )

    write_json(
        JOINT_ANGLE_DEFINITIONS_PATH,
        policy
    )

    write_json(
        JOINT_ANGLE_DEFINITION_SUMMARY_PATH,
        summary
    )

    print("\n" + "=" * 70)

    print("JOINT-ANGLE DEFINITION SUMMARY")

    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nREPORTS SAVED")

    for path in [

        JOINT_ANGLE_DEFINITIONS_PATH,

        JOINT_ANGLE_DEFINITION_REPORT_PATH,

        JOINT_ANGLE_DEFINITION_SUMMARY_PATH

    ]:

        print(path)

    print(
        "\nPHASE 8.2 COMPLETED SUCCESSFULLY"
    )

    print(
        "READY FOR PHASE 8.3: "
        "REUSABLE VECTOR AND ANGLE CALCULATION ENGINE"
    )


if __name__ == "__main__":

    main()