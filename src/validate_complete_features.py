
"""
Phase 8.13 - Independent Numerical Feature Validation
Indian Yoga Posture Detection

Validates all geometric features without calling the
existing feature extraction engines.
"""

import json
import hashlib

import numpy as np
import pandas as pd

from config import (
    PROJECT_ROOT,
    DATA_DIR,
    REPORTS_DIR,
    POSE_LANDMARK_NAMES,
    POSE_LANDMARK_ATTRIBUTES,
    BASELINE_IMAGE_LANDMARK_PATH,
    BASELINE_WORLD_LANDMARK_PATH,
    NORMALIZATION_METADATA_PATH,
    UNIFIED_TRAIN_FEATURE_PATH,
    JOINT_ANGLE_TRIPLETS,
    SYMMETRY_LIMB_PAIRS,
    SKELETAL_DISTANCE_PAIRS,
    SKELETAL_RATIO_PAIRS
)

from frozen_feature_schema import FrozenFeatureSchema


# ============================================================
# 1. CONFIGURATION
# ============================================================

COMPLETE_DIR = DATA_DIR / "features" / "complete"

MASTER_PATH = COMPLETE_DIR / "complete_geometric_features.csv"

GENERATION_SUMMARY_PATH = (
    REPORTS_DIR / "complete_feature_generation_summary.json"
)

VALIDATION_SUMMARY_PATH = (
    REPORTS_DIR / "independent_feature_validation_summary.json"
)

FEATURE_REPORT_PATH = (
    REPORTS_DIR / "independent_feature_validation.csv"
)

SPLIT_REPORT_PATH = (
    REPORTS_DIR / "independent_feature_split_validation.csv"
)

FAILURE_REPORT_PATH = (
    REPORTS_DIR / "independent_feature_validation_failures.csv"
)

SYNTHETIC_REPORT_PATH = (
    REPORTS_DIR / "independent_feature_synthetic_tests.csv"
)

EXPECTED_SPLITS = {
    "train": 4846,
    "validation": 1058,
    "test": 1016
}

IDENTITY = [
    "sha256",
    "image_path",
    "similarity_group_id",
    "split"
]

EPSILON = 1e-8

VISIBILITY_THRESHOLD = 0.5
PRESENCE_THRESHOLD = 0.5

IMAGE_MINIMUM_SCALE = 0.02
WORLD_MINIMUM_SCALE = 0.10

ANGLE_TOLERANCE = 1e-5
NUMERICAL_TOLERANCE = 1e-8

JOINTS = [
    "elbow",
    "shoulder",
    "hip",
    "knee",
    "ankle"
]


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def file_hash(path):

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


def sort_frame(frame):

    return frame.sort_values(
        "sha256"
    ).reset_index(drop=True)


# ============================================================
# 3. PREREQUISITE AND FILE INTEGRITY VALIDATION
# ============================================================

def verify_prerequisites():

    summary = read_json(GENERATION_SUMMARY_PATH)

    require(
        summary["complete_feature_generation_completed"],
        "Phase 8.12 has not completed."
    )

    require(
        summary["ready_for_independent_feature_validation"],
        "Phase 8.13 handover unavailable."
    )

    require(
        summary["training_pilot_consistency_passed"],
        "Training pilot validation failed."
    )

    require(
        summary["primary_images_retained"] == 6920,
        "Unexpected primary dataset size."
    )

    require(
        summary["split_distribution"] == EXPECTED_SPLITS,
        "Unexpected split distribution."
    )

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    require(
        schema.feature_count == 125,
        "Unexpected geometric feature count."
    )

    require(
        schema.predictor_count == 250,
        "Unexpected candidate predictor count."
    )

    input_paths = {
        "baseline_image_landmarks":
            BASELINE_IMAGE_LANDMARK_PATH,

        "baseline_world_landmarks":
            BASELINE_WORLD_LANDMARK_PATH,

        "normalization_metadata":
            NORMALIZATION_METADATA_PATH,

        "unified_training_features":
            UNIFIED_TRAIN_FEATURE_PATH
    }

    output_paths = {
        "complete_dataset": MASTER_PATH,

        **{
            split: COMPLETE_DIR / "splits" / f"{split}.csv"
            for split in EXPECTED_SPLITS
        }
    }

    protected = {}

    for name, path in input_paths.items():

        actual_hash = file_hash(path)

        require(
            actual_hash
            == summary["protected_input_sha256"][name],
            f"Protected input changed: {name}"
        )

        protected[path] = actual_hash

    for name, path in output_paths.items():

        actual_hash = file_hash(path)

        require(
            actual_hash
            == summary["output_file_sha256"][name],
            f"Generated dataset changed: {name}"
        )

        protected[path] = actual_hash

    adapter_path = (
        PROJECT_ROOT
        / "src"
        / "feature_extraction_adapter.py"
    )

    require(
        file_hash(adapter_path)
        == summary["feature_adapter_sha256"],
        "Feature adapter changed."
    )

    protected[adapter_path] = file_hash(adapter_path)

    policy_path = (
        REPORTS_DIR / "final_normalization_policy.json"
    )

    policy = read_json(policy_path)

    scale_policy = policy["scale_normalization"]

    require(
        scale_policy["image_minimum_scale"]
        == IMAGE_MINIMUM_SCALE,
        "Image normalization scale mismatch."
    )

    require(
        scale_policy["world_minimum_scale"]
        == WORLD_MINIMUM_SCALE,
        "World normalization scale mismatch."
    )

    require(
        scale_policy["numerical_epsilon"] == EPSILON,
        "Numerical epsilon mismatch."
    )

    protected[policy_path] = file_hash(policy_path)

    print("Phase 8.12 prerequisites: PASSED")
    print("Frozen feature configuration: PASSED")
    print("Protected file integrity: PASSED")

    return summary, schema, protected


# ============================================================
# 4. DATASET LOADING AND ALIGNMENT
# ============================================================

def load_datasets(schema):

    complete = sort_frame(
        pd.read_csv(MASTER_PATH)
    )

    image = sort_frame(
        pd.read_csv(BASELINE_IMAGE_LANDMARK_PATH)
    )

    world = sort_frame(
        pd.read_csv(BASELINE_WORLD_LANDMARK_PATH)
    )

    metadata = sort_frame(
        pd.read_csv(NORMALIZATION_METADATA_PATH)
    )

    for name, frame in {
        "complete": complete,
        "image": image,
        "world": world,
        "metadata": metadata
    }.items():

        require(
            len(frame) == 6920,
            f"Invalid record count: {name}"
        )

        require(
            frame["sha256"].is_unique,
            f"Duplicate identity: {name}"
        )

        require(
            not frame[IDENTITY].isna().any().any(),
            f"Missing identity: {name}"
        )

        require(
            complete[IDENTITY].equals(frame[IDENTITY]),
            f"Identity alignment failed: {name}"
        )

    schema.validate_dataset(complete)

    require(
        complete.shape == (6920, 254),
        "Complete dataset shape mismatch."
    )

    require(
        complete["split"].value_counts().to_dict()
        == EXPECTED_SPLITS,
        "Dataset split mismatch."
    )

    require(
        complete.groupby(
            "similarity_group_id"
        )["split"].nunique().max() == 1,
        "Similarity group leakage detected."
    )

    image_columns = [
        f"lm_{name}_{attribute}"
        for name in POSE_LANDMARK_NAMES
        for attribute in POSE_LANDMARK_ATTRIBUTES
    ]

    world_columns = [
        f"world_{name}_{attribute}"
        for name in POSE_LANDMARK_NAMES
        for attribute in POSE_LANDMARK_ATTRIBUTES
    ]

    image_array = image[
        image_columns
    ].to_numpy(dtype=float).reshape(-1, 33, 5)

    world_array = world[
        world_columns
    ].to_numpy(dtype=float).reshape(-1, 33, 5)

    widths = image["width"].to_numpy(dtype=float)

    heights = image["height"].to_numpy(dtype=float)

    require(
        np.isfinite(widths).all()
        and np.isfinite(heights).all()
        and (widths > 0).all()
        and (heights > 0).all(),
        "Invalid image dimensions."
    )

    require(
        np.isfinite(image_array).all()
        and np.isfinite(world_array).all(),
        "Invalid baseline landmarks."
    )

    print("Complete dataset:", complete.shape)
    print("Image landmarks:", image_array.shape)
    print("World landmarks:", world_array.shape)
    print("Identity alignment: PASSED")

    return (
        complete,
        image_array,
        world_array,
        widths,
        heights
    )


# ============================================================
# 5. INDEPENDENT GEOMETRY UTILITIES
# ============================================================

def reliability_mask(landmarks):

    visibility = landmarks[:, :, 3]
    presence = landmarks[:, :, 4]

    return (
        np.isfinite(landmarks).all(axis=2)
        & (visibility >= VISIBILITY_THRESHOLD)
        & (visibility <= 1.0)
        & (presence >= PRESENCE_THRESHOLD)
        & (presence <= 1.0)
    )


def magnitude(vector):

    return np.sqrt(
        np.sum(vector * vector, axis=1)
    )


def masked(values, valid):

    values = np.asarray(values, dtype=float)

    return np.where(
        valid & np.isfinite(values),
        values,
        np.nan
    )


def independent_angle(u, v, valid):

    u_norm = magnitude(u)
    v_norm = magnitude(v)

    valid = (
        valid
        & np.isfinite(u_norm)
        & np.isfinite(v_norm)
        & (u_norm > EPSILON)
        & (v_norm > EPSILON)
    )

    dot = np.sum(u * v, axis=1)

    if u.shape[1] == 2:

        cross = np.abs(
            u[:, 0] * v[:, 1]
            - u[:, 1] * v[:, 0]
        )

    else:

        cross = magnitude(
            np.cross(u, v)
        )

    angles = np.degrees(
        np.arctan2(cross, dot)
    )

    return masked(angles, valid)


def distance(coordinates, pair):

    a, b = pair

    return magnitude(
        coordinates[:, a] - coordinates[:, b]
    )


def reliable_pair(reliable, pair):

    a, b = pair

    return reliable[:, a] & reliable[:, b]


def safe_divide(numerator, denominator, valid):

    result = np.full(
        numerator.shape,
        np.nan,
        dtype=float
    )

    valid = (
        valid
        & np.isfinite(numerator)
        & np.isfinite(denominator)
        & (denominator > EPSILON)
    )

    np.divide(
        numerator,
        denominator,
        out=result,
        where=valid
    )

    return masked(result, valid)


# ============================================================
# 6. INDEPENDENT LANDMARK NORMALIZATION
# ============================================================

def normalize_geometry(
    coordinates,
    reliable,
    minimum_scale
):

    hip_center = (
        coordinates[:, 23]
        + coordinates[:, 24]
    ) / 2.0

    shoulder_center = (
        coordinates[:, 11]
        + coordinates[:, 12]
    ) / 2.0

    torso = shoulder_center - hip_center

    scale = magnitude(torso)

    valid = (
        reliable[:, [11, 12, 23, 24]].all(axis=1)
        & np.isfinite(scale)
        & (scale > EPSILON)
        & (scale >= minimum_scale)
    )

    coordinate_mask = (
        reliable & valid[:, None]
    )

    normalized = np.full_like(
        coordinates,
        np.nan,
        dtype=float
    )

    np.divide(
        coordinates - hip_center[:, None, :],
        scale[:, None, None],
        out=normalized,
        where=coordinate_mask[:, :, None]
    )

    return normalized, coordinate_mask


# ============================================================
# 7. JOINT ANGLE RECONSTRUCTION
# ============================================================

def reconstruct_joint_angles(
    coordinates,
    reliable,
    source
):

    features = {}

    for joint, indices in JOINT_ANGLE_TRIPLETS.items():

        a, b, c = indices

        u = coordinates[:, a] - coordinates[:, b]

        v = coordinates[:, c] - coordinates[:, b]

        valid = reliable[:, [a, b, c]].all(axis=1)

        features[
            f"{source}_{joint}_angle"
        ] = independent_angle(u, v, valid)

    return features


# ============================================================
# 8. BODY ORIENTATION RECONSTRUCTION
# ============================================================

def reconstruct_orientation(
    coordinates,
    reliable,
    source
):

    features = {}

    shoulders = (
        coordinates[:, 11]
        + coordinates[:, 12]
    ) / 2.0

    hips = (
        coordinates[:, 23]
        + coordinates[:, 24]
    ) / 2.0

    torso = shoulders - hips

    torso_norm = magnitude(torso)

    torso_valid = (
        reliable[:, [11, 12, 23, 24]].all(axis=1)
        & (torso_norm > EPSILON)
    )

    up = np.zeros_like(torso)

    up[:, 1] = -1.0

    features[
        f"{source}_torso_inclination"
    ] = independent_angle(
        torso,
        up,
        torso_valid
    )

    axes = (
        ["x", "y"]
        if source == "image"
        else ["x", "y", "z"]
    )

    for index, axis in enumerate(axes):

        features[
            f"{source}_torso_direction_{axis}"
        ] = safe_divide(
            torso[:, index],
            torso_norm,
            torso_valid
        )

    shoulder_vector = (
        coordinates[:, 12]
        - coordinates[:, 11]
    )

    hip_vector = (
        coordinates[:, 24]
        - coordinates[:, 23]
    )

    shoulder_valid = reliable[
        :, [11, 12]
    ].all(axis=1)

    hip_valid = reliable[
        :, [23, 24]
    ].all(axis=1)

    for name, vector, valid in [
        ("shoulder", shoulder_vector, shoulder_valid),
        ("hip", hip_vector, hip_valid)
    ]:

        horizontal = vector.copy()

        horizontal[:, 1] = 0.0

        tilt = np.degrees(
            np.arctan2(
                np.abs(vector[:, 1]),
                magnitude(horizontal)
            )
        )

        features[
            f"{source}_{name}_tilt"
        ] = masked(
            tilt,
            valid & (magnitude(vector) > EPSILON)
        )

    features[
        f"{source}_shoulder_hip_alignment"
    ] = independent_angle(
        shoulder_vector,
        hip_vector,
        shoulder_valid & hip_valid
    )

    return features


# ============================================================
# 9. BILATERAL SYMMETRY RECONSTRUCTION
# ============================================================

def reconstruct_symmetry(
    coordinates,
    reliable,
    angles,
    source
):

    features = {}

    for joint in JOINTS:

        left = angles[
            f"{source}_left_{joint}_angle"
        ]

        right = angles[
            f"{source}_right_{joint}_angle"
        ]

        difference = left - right

        features[
            f"{source}_{joint}_angle_signed_difference"
        ] = difference

        features[
            f"{source}_{joint}_angle_abs_difference"
        ] = np.abs(difference)

    for segment, pairs in SYMMETRY_LIMB_PAIRS.items():

        left_pair, right_pair = pairs

        left = distance(
            coordinates,
            left_pair
        )

        right = distance(
            coordinates,
            right_pair
        )

        valid = (
            reliable_pair(reliable, left_pair)
            & reliable_pair(reliable, right_pair)
            & (left > EPSILON)
            & (right > EPSILON)
        )

        asymmetry = safe_divide(
            left - right,
            left + right,
            valid
        )

        features[
            f"{source}_{segment}_length_signed_asymmetry"
        ] = asymmetry

        features[
            f"{source}_{segment}_length_abs_asymmetry"
        ] = np.abs(asymmetry)

    return features


# ============================================================
# 10. SKELETAL DISTANCES AND RATIOS
# ============================================================

def reconstruct_distances(
    coordinates,
    reliable,
    normalized,
    coordinate_mask,
    source
):

    features = {}

    for name, pair in SKELETAL_DISTANCE_PAIRS.items():

        values = distance(
            normalized,
            pair
        )

        valid = (
            reliable_pair(reliable, pair)
            & reliable_pair(coordinate_mask, pair)
        )

        features[
            f"{source}_{name}_normalized_distance"
        ] = masked(values, valid)

    for name, pairs in SKELETAL_RATIO_PAIRS.items():

        numerator_pair, denominator_pair = pairs

        numerator = distance(
            coordinates,
            numerator_pair
        )

        denominator = distance(
            coordinates,
            denominator_pair
        )

        valid = (
            reliable_pair(reliable, numerator_pair)
            & reliable_pair(reliable, denominator_pair)
        )

        features[
            f"{source}_{name}_ratio"
        ] = safe_divide(
            numerator,
            denominator,
            valid
        )

    return features


# ============================================================
# 11. SYNTHETIC MATHEMATICAL TESTS
# ============================================================

def run_synthetic_tests():

    records = []

    def check(name, condition):

        records.append({
            "test_name": name,
            "passed": bool(condition)
        })

    valid = np.array([True])

    for dimensions in [2, 3]:

        u = np.zeros((1, dimensions))
        u[0, 0] = 1.0

        perpendicular = np.zeros_like(u)
        perpendicular[0, 1] = 1.0

        check(
            f"{dimensions}D_zero_degree_angle",
            np.isclose(
                independent_angle(u, u, valid)[0],
                0.0
            )
        )

        check(
            f"{dimensions}D_right_angle",
            np.isclose(
                independent_angle(
                    u,
                    perpendicular,
                    valid
                )[0],
                90.0
            )
        )

        check(
            f"{dimensions}D_straight_angle",
            np.isclose(
                independent_angle(u, -u, valid)[0],
                180.0
            )
        )

        check(
            f"{dimensions}D_degenerate_vector",
            np.isnan(
                independent_angle(
                    u,
                    np.zeros_like(u),
                    valid
                )[0]
            )
        )

        check(
            f"{dimensions}D_unreliable_joint",
            np.isnan(
                independent_angle(
                    u,
                    perpendicular,
                    np.array([False])
                )[0]
            )
        )

    check(
        "valid_distance_ratio",
        np.isclose(
            safe_divide(
                np.array([6.0]),
                np.array([3.0]),
                valid
            )[0],
            2.0
        )
    )

    check(
        "zero_numerator_ratio",
        np.isclose(
            safe_divide(
                np.array([0.0]),
                np.array([3.0]),
                valid
            )[0],
            0.0
        )
    )

    check(
        "zero_denominator_rejected",
        np.isnan(
            safe_divide(
                np.array([1.0]),
                np.array([0.0]),
                valid
            )[0]
        )
    )

    check(
        "equal_limb_symmetry",
        np.isclose(
            safe_divide(
                np.array([0.0]),
                np.array([4.0]),
                valid
            )[0],
            0.0
        )
    )

    check(
        "signed_limb_asymmetry",
        np.isclose(
            safe_divide(
                np.array([2.0]),
                np.array([6.0]),
                valid
            )[0],
            1.0 / 3.0
        )
    )

    landmarks = np.zeros((1, 33, 5))

    landmarks[:, :, 3:] = 1.0

    check(
        "all_reliable_landmarks",
        reliability_mask(landmarks).all()
    )

    landmarks[0, 15, 3] = 0.49

    check(
        "low_visibility_rejected",
        not reliability_mask(landmarks)[0, 15]
    )

    landmarks[0, 16, 4] = 0.49

    check(
        "low_presence_rejected",
        not reliability_mask(landmarks)[0, 16]
    )

    landmarks[0, 17, 3:] = 0.5

    check(
        "confidence_threshold_boundary",
        reliability_mask(landmarks)[0, 17]
    )

    landmarks[0, 18, 0] = np.nan

    check(
        "nonfinite_landmark_rejected",
        not reliability_mask(landmarks)[0, 18]
    )

    coordinates = np.zeros((1, 33, 2))

    coordinates[0, 23] = [-0.5, 0.0]
    coordinates[0, 24] = [0.5, 0.0]
    coordinates[0, 11] = [-0.5, -2.0]
    coordinates[0, 12] = [0.5, -2.0]

    reliable = np.ones((1, 33), dtype=bool)

    normalized, mask = normalize_geometry(
        coordinates,
        reliable,
        IMAGE_MINIMUM_SCALE
    )

    check(
        "valid_normalization",
        mask.all()
    )

    hip_center = (
        normalized[0, 23]
        + normalized[0, 24]
    ) / 2.0

    check(
        "normalized_hip_center",
        np.allclose(hip_center, 0.0)
    )

    shoulder_center = (
        normalized[0, 11]
        + normalized[0, 12]
    ) / 2.0

    check(
        "normalized_torso_unit_length",
        np.isclose(
            np.linalg.norm(
                shoulder_center - hip_center
            ),
            1.0
        )
    )

    orientation = reconstruct_orientation(
        coordinates,
        reliable,
        "image"
    )

    check(
        "upright_torso_inclination",
        np.isclose(
            orientation["image_torso_inclination"][0],
            0.0
        )
    )

    check(
        "horizontal_shoulder_tilt",
        np.isclose(
            orientation["image_shoulder_tilt"][0],
            0.0
        )
    )

    reliable[0, 23] = False

    normalized, mask = normalize_geometry(
        coordinates,
        reliable,
        IMAGE_MINIMUM_SCALE
    )

    check(
        "unreliable_anchor_rejects_normalization",
        not mask.any()
        and np.isnan(normalized).all()
    )

    report = pd.DataFrame(records)

    report.to_csv(
        SYNTHETIC_REPORT_PATH,
        index=False
    )

    passed = int(report["passed"].sum())

    print(
        f"Synthetic mathematical tests: "
        f"{passed}/{len(report)} passed"
    )

    require(
        report["passed"].all(),
        "Synthetic mathematical tests failed."
    )

    return report


# ============================================================
# 12. COMPLETE INDEPENDENT FEATURE RECONSTRUCTION
# ============================================================

def reconstruct_all_features(
    image_array,
    world_array,
    widths,
    heights,
    schema
):

    features = {}

    for source, landmarks in [
        ("image", image_array),
        ("world", world_array)
    ]:

        reliable = reliability_mask(landmarks)

        if source == "image":

            coordinates = landmarks[:, :, :2].copy()

            coordinates[:, :, 1] *= (
                heights / widths
            )[:, None]

            minimum_scale = IMAGE_MINIMUM_SCALE

        else:

            coordinates = landmarks[:, :, :3].copy()

            minimum_scale = WORLD_MINIMUM_SCALE

        normalized, coordinate_mask = normalize_geometry(
            coordinates,
            reliable,
            minimum_scale
        )

        angles = reconstruct_joint_angles(
            coordinates,
            reliable,
            source
        )

        orientation = reconstruct_orientation(
            coordinates,
            reliable,
            source
        )

        symmetry = reconstruct_symmetry(
            coordinates,
            reliable,
            angles,
            source
        )

        distances = reconstruct_distances(
            coordinates,
            reliable,
            normalized,
            coordinate_mask,
            source
        )

        for family in [
            angles,
            orientation,
            symmetry,
            distances
        ]:

            require(
                not set(features).intersection(family),
                "Duplicate reconstructed feature."
            )

            features.update(family)

        print(
            f"{source.capitalize()} feature reconstruction: "
            "COMPLETED"
        )

    require(
        set(features) == set(schema.feature_names),
        "Independent feature schema mismatch.\n"
        f"Missing: {set(schema.feature_names) - set(features)}\n"
        f"Unexpected: {set(features) - set(schema.feature_names)}"
    )

    matrix = np.column_stack([
        features[name]
        for name in schema.feature_names
    ])

    require(
        matrix.shape == (6920, 125),
        "Independent feature matrix shape mismatch."
    )

    require(
        not np.isinf(matrix).any(),
        "Infinite reconstructed features."
    )

    masks = np.isfinite(matrix)

    return matrix, masks


# ============================================================
# 13. FEATURE FAMILY AND TOLERANCE
# ============================================================

def feature_family(name):

    if name.endswith("_angle"):

        return (
            "2d_joint_angles"
            if name.startswith("image_")
            else "3d_joint_angles"
        )

    if (
        "_angle_abs_difference" in name
        or "_angle_signed_difference" in name
        or "_length_abs_asymmetry" in name
        or "_length_signed_asymmetry" in name
    ):

        return "bilateral_symmetry"

    if name.endswith("_normalized_distance"):

        return "normalized_skeletal_distances"

    if name.endswith("_ratio"):

        return "skeletal_distance_ratios"

    return "body_orientation"


def feature_tolerance(name):

    angular = (
        name.endswith("_angle")
        or "_angle_abs_difference" in name
        or "_angle_signed_difference" in name
        or name.endswith("_inclination")
        or name.endswith("_tilt")
        or name.endswith("_alignment")
    )

    if angular:

        if "_difference" in name:

            return 2 * ANGLE_TOLERANCE

        return ANGLE_TOLERANCE

    return NUMERICAL_TOLERANCE


# ============================================================
# 14. NUMERICAL COMPARISON
# ============================================================

def compare_features(
    complete,
    schema,
    reconstructed,
    reconstructed_masks
):

    generated = complete[
        schema.feature_names
    ].to_numpy(dtype=float)

    raw_masks = complete[
        schema.mask_names
    ].to_numpy()

    require(
        np.isin(raw_masks, [0, 1]).all(),
        "Non-binary availability masks."
    )

    generated_masks = raw_masks.astype(bool)

    require(
        np.array_equal(
            np.isfinite(generated),
            generated_masks
        ),
        "Generated feature-mask mismatch."
    )

    require(
        np.isnan(generated[~generated_masks]).all(),
        "Unavailable features must be NaN."
    )

    require(
        not np.isinf(generated).any(),
        "Infinite generated features."
    )

    feature_records = []

    failure_frames = []

    total_mask_mismatches = 0

    total_value_mismatches = 0

    for index, name in enumerate(schema.feature_names):

        old = generated[:, index]
        new = reconstructed[:, index]

        old_mask = generated_masks[:, index]
        new_mask = reconstructed_masks[:, index]

        mask_mismatch = old_mask != new_mask

        common = old_mask & new_mask

        errors = np.full(
            len(complete),
            np.nan
        )

        errors[common] = np.abs(
            old[common] - new[common]
        )

        tolerance = feature_tolerance(name)

        value_mismatch = common & (
            errors > tolerance
        )

        mask_count = int(mask_mismatch.sum())

        value_count = int(value_mismatch.sum())

        total_mask_mismatches += mask_count

        total_value_mismatches += value_count

        maximum_error = (
            float(errors[common].max())
            if common.any()
            else None
        )

        mean_error = (
            float(errors[common].mean())
            if common.any()
            else None
        )

        feature_records.append({
            "feature_name": name,
            "feature_family": feature_family(name),
            "coordinate_source": name.split("_")[0],
            "records_verified": len(complete),
            "generated_available": int(old_mask.sum()),
            "reconstructed_available": int(new_mask.sum()),
            "comparable_measurements": int(common.sum()),
            "mask_mismatches": mask_count,
            "numerical_mismatches": value_count,
            "maximum_absolute_error": maximum_error,
            "mean_absolute_error": mean_error,
            "numerical_tolerance": tolerance,
            "validation_passed": (
                mask_count == 0
                and value_count == 0
            )
        })

        failed = mask_mismatch | value_mismatch

        if failed.any():

            failure_frames.append(
                pd.DataFrame({
                    "sha256":
                        complete.loc[failed, "sha256"].to_numpy(),

                    "split":
                        complete.loc[failed, "split"].to_numpy(),

                    "feature_name": name,

                    "generated_value": old[failed],

                    "reconstructed_value": new[failed],

                    "generated_mask":
                        old_mask[failed].astype(int),

                    "reconstructed_mask":
                        new_mask[failed].astype(int),

                    "absolute_error": errors[failed],

                    "tolerance": tolerance,

                    "failure_type": np.where(
                        mask_mismatch[failed],
                        "mask_mismatch",
                        "numerical_mismatch"
                    )
                })
            )

    feature_report = pd.DataFrame(feature_records)

    failure_columns = [
        "sha256",
        "split",
        "feature_name",
        "generated_value",
        "reconstructed_value",
        "generated_mask",
        "reconstructed_mask",
        "absolute_error",
        "tolerance",
        "failure_type"
    ]

    failure_report = (
        pd.concat(
            failure_frames,
            ignore_index=True
        )
        if failure_frames
        else pd.DataFrame(columns=failure_columns)
    )

    feature_report.to_csv(
        FEATURE_REPORT_PATH,
        index=False
    )

    failure_report.to_csv(
        FAILURE_REPORT_PATH,
        index=False
    )

    print(
        "Availability mask mismatches:",
        total_mask_mismatches
    )

    print(
        "Numerical feature mismatches:",
        total_value_mismatches
    )

    return (
        feature_report,
        generated_masks,
        total_mask_mismatches,
        total_value_mismatches
    )


# ============================================================
# 15. DATASET PARTITION VALIDATION
# ============================================================

def validate_partitions(complete, schema):

    records = []

    for split, expected_count in EXPECTED_SPLITS.items():

        path = (
            COMPLETE_DIR / "splits" / f"{split}.csv"
        )

        partition = sort_frame(
            pd.read_csv(path)
        )

        expected = sort_frame(
            complete[complete["split"] == split]
        )

        schema.validate_dataset(partition)

        require(
            partition.shape == (expected_count, 254),
            f"Partition shape mismatch: {split}"
        )

        require(
            partition[IDENTITY].equals(expected[IDENTITY]),
            f"Partition identity mismatch: {split}"
        )

        require(
            np.array_equal(
                partition[schema.mask_names].to_numpy(),
                expected[schema.mask_names].to_numpy()
            ),
            f"Partition mask mismatch: {split}"
        )

        require(
            np.allclose(
                partition[
                    schema.feature_names
                ].to_numpy(dtype=float),

                expected[
                    schema.feature_names
                ].to_numpy(dtype=float),

                rtol=0,
                atol=1e-10,
                equal_nan=True
            ),
            f"Partition numerical mismatch: {split}"
        )

        records.append({
            "split": split,
            "expected_records": expected_count,
            "actual_records": len(partition),
            "columns": partition.shape[1],
            "identity_alignment_passed": True,
            "mask_validation_passed": True,
            "feature_validation_passed": True
        })

        print(f"{split.capitalize()} partition: PASSED")

        del partition, expected

    report = pd.DataFrame(records)

    report.to_csv(
        SPLIT_REPORT_PATH,
        index=False
    )

    return report


# ============================================================
# 16. MAIN VALIDATION PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print("PHASE 8.13: INDEPENDENT FEATURE VALIDATION")

    print("=" * 70)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    generation, schema, protected = (
        verify_prerequisites()
    )

    synthetic_report = run_synthetic_tests()

    (
        complete,
        image_array,
        world_array,
        widths,
        heights
    ) = load_datasets(schema)

    reconstructed, reconstructed_masks = (
        reconstruct_all_features(
            image_array,
            world_array,
            widths,
            heights,
            schema
        )
    )

    (
        feature_report,
        generated_masks,
        mask_mismatches,
        value_mismatches
    ) = compare_features(
        complete,
        schema,
        reconstructed,
        reconstructed_masks
    )

    split_report = validate_partitions(
        complete,
        schema
    )

    available = int(generated_masks.sum())

    missing = int(
        generated_masks.size - available
    )

    require(
        available == generation["available_measurements"],
        "Available measurement count mismatch."
    )

    require(
        missing == generation["missing_measurements"],
        "Missing measurement count mismatch."
    )

    for path, expected_hash in protected.items():

        require(
            file_hash(path) == expected_hash,
            f"Protected file modified: {path}"
        )

    schema.verify_implementation_files()

    passed = (
        mask_mismatches == 0
        and value_mismatches == 0
        and synthetic_report["passed"].all()
    )

    maximum_errors = {}

    for family, frame in feature_report.groupby(
        "feature_family"
    ):

        maximum = frame[
            "maximum_absolute_error"
        ].max()

        maximum_errors[family] = (
            float(maximum)
            if pd.notna(maximum)
            else None
        )

    summary = {
        "phase": "8.13",

        "phase_name":
            "Independent Numerical Feature Validation",

        "primary_records_verified":
            len(complete),

        "dataset_shape":
            list(complete.shape),

        "split_distribution":
            EXPECTED_SPLITS,

        "geometric_features_verified":
            len(schema.feature_names),

        "availability_masks_verified":
            len(schema.mask_names),

        "candidate_feature_measurements":
            int(generated_masks.size),

        "candidate_availability_masks":
            int(generated_masks.size),

        "available_measurements":
            available,

        "unavailable_measurements":
            missing,

        "feature_availability_percentage":
            100.0 * available / generated_masks.size,

        "independently_comparable_measurements":
            int(
                feature_report[
                    "comparable_measurements"
                ].sum()
            ),

        "availability_mask_mismatches":
            mask_mismatches,

        "numerical_feature_mismatches":
            value_mismatches,

        "features_passed":
            int(
                feature_report[
                    "validation_passed"
                ].sum()
            ),

        "features_failed":
            int(
                (~feature_report[
                    "validation_passed"
                ]).sum()
            ),

        "features_without_comparable_measurements":
            int(
                (
                    feature_report[
                        "comparable_measurements"
                    ] == 0
                ).sum()
            ),

        "maximum_absolute_errors_by_family":
            maximum_errors,

        "angle_tolerance_degrees":
            ANGLE_TOLERANCE,

        "angle_difference_tolerance_degrees":
            2 * ANGLE_TOLERANCE,

        "dimensionless_numerical_tolerance":
            NUMERICAL_TOLERANCE,

        "synthetic_tests_total":
            len(synthetic_report),

        "synthetic_tests_passed":
            int(synthetic_report["passed"].sum()),

        "serialized_partitions_verified":
            len(split_report),

        "duplicate_output_hashes": 0,

        "similarity_group_leakage": 0,

        "original_split_assignments_preserved": True,

        "original_similarity_groups_preserved": True,

        "protected_files_verified":
            len(protected),

        "protected_files_unchanged": True,

        "frozen_implementations_unchanged": True,

        "missing_values_preserved_as_nan": True,

        "availability_masks_binary": True,

        "existing_feature_engines_used_for_reconstruction":
            False,

        "validation_used_for_feature_selection": False,

        "test_used_for_feature_selection": False,

        "imputation_applied": False,

        "feature_scaling_applied": False,

        "feature_selection_applied": False,

        "preprocessing_parameters_fitted": False,

        "primary_records_removed": 0,

        "models_trained": 0,

        "anatomical_accuracy_established": False,

        "independent_numerical_validation_passed":
            bool(passed),

        "ready_for_feature_visualization":
            bool(passed)
    }

    write_json(
        VALIDATION_SUMMARY_PATH,
        summary
    )

    print("\n" + "=" * 70)

    print("INDEPENDENT VALIDATION SUMMARY")

    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nREPORTS SAVED")

    for path in [
        VALIDATION_SUMMARY_PATH,
        FEATURE_REPORT_PATH,
        SPLIT_REPORT_PATH,
        FAILURE_REPORT_PATH,
        SYNTHETIC_REPORT_PATH
    ]:

        print(path)

    require(
        passed,
        "Independent numerical validation failed. "
        "Inspect the failure report."
    )

    print("\nPHASE 8.13 COMPLETED SUCCESSFULLY")

    print(
        "READY FOR PHASE 8.14: "
        "FEATURE VISUALIZATION AND EDA"
    )


if __name__ == "__main__":

    main()
