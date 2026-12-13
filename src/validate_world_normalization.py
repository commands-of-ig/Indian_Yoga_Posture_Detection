"""
Phase 7.6: World Landmark Normalization

Objectives:
1. Verify frozen normalization policy.
2. Validate 3D torso-scale calculation.
3. Verify mathematical transformation properties.
4. Normalize all baseline training world landmarks.
5. Compare image and world normalization coverage.
6. Generate numerical reports and 3D visualizations.

No validation or test feature analysis.
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm

from landmark_normalizer import LandmarkNormalizer

from validate_hip_translation import (
    verify_policy,
    load_training_landmarks,
    create_synthetic_landmarks,
    POSE_CONNECTIONS
)

from config import (
    HIP_TRANSLATION_SUMMARY_PATH,
    BODY_SCALE_SUMMARY_PATH,
    BODY_SCALE_VALIDATION_PATH,
    WORLD_NORMALIZATION_SUMMARY_PATH,
    WORLD_NORMALIZATION_VALIDATION_PATH,
    NORMALIZATION_SOURCE_COMPARISON_PATH,
    WORLD_NORMALIZATION_FIGURES_DIR,
    WORLD_NORMALIZATION_TOLERANCE
)


# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================

def read_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def assert_close(actual, expected):

    np.testing.assert_allclose(
        actual,
        expected,
        atol=WORLD_NORMALIZATION_TOLERANCE,
        rtol=0,
        equal_nan=True
    )


# ============================================================
# 2. VERIFY PREREQUISITES
# ============================================================

def verify_prerequisites():

    policy_summary = verify_policy()

    hip_summary = read_json(
        HIP_TRANSLATION_SUMMARY_PATH
    )

    image_summary = read_json(
        BODY_SCALE_SUMMARY_PATH
    )

    assert hip_summary[
        "hip_translation_validation_passed"
    ]

    assert image_summary[
        "body_scale_normalization_validation_passed"
    ]

    assert image_summary[
        "ready_for_world_landmark_normalization"
    ]

    assert image_summary[
        "coverage_matches_frozen_policy"
    ]

    assert policy_summary[
        "normalization_configuration_frozen"
    ]

    assert image_summary[
        "training_images"
    ] == policy_summary[
        "training_images_analyzed"
    ]

    assert image_summary[
        "validation_feature_values_analyzed"
    ] == 0

    assert image_summary[
        "test_feature_values_analyzed"
    ] == 0

    print("Prerequisite verification: PASSED")

    return (
        policy_summary,
        hip_summary,
        image_summary
    )


# ============================================================
# 3. CREATE SYNTHETIC WORLD LANDMARKS
# ============================================================

def create_synthetic_world_landmarks():

    landmarks = create_synthetic_landmarks()

    # Hip midpoint = (0, 0, 0).

    landmarks[23, :3] = [
        -0.10, 0.0, -0.05
    ]

    landmarks[24, :3] = [
        0.10, 0.0, 0.05
    ]

    # Shoulder midpoint = (0, -0.40, 0.15).

    landmarks[11, :3] = [
        -0.15, -0.40, 0.10
    ]

    landmarks[12, :3] = [
        0.15, -0.40, 0.20
    ]

    return landmarks


# ============================================================
# 4. SYNTHETIC MATHEMATICAL TESTS
# ============================================================

def run_synthetic_tests(normalizer):

    landmarks = create_synthetic_world_landmarks()

    original = landmarks.copy()

    results = {}

    baseline = normalizer.normalize_world(
        landmarks
    )

    assert baseline["normalization_valid"]

    normalized = baseline["landmarks"]

    # Test 1: True 3D torso-scale calculation.

    expected_scale = np.sqrt(
        0.40 ** 2 + 0.15 ** 2
    )

    assert_close(
        baseline["torso_scale"],
        expected_scale
    )

    results["three_dimensional_torso_scale"] = True

    # Test 2: Hip midpoint at origin.

    assert_close(
        normalized[[23, 24], :3].mean(axis=0),
        np.zeros(3)
    )

    results["hip_center_at_origin"] = True

    # Test 3: Unit 3D torso length.

    hip_center = normalized[
        [23, 24], :3
    ].mean(axis=0)

    shoulder_center = normalized[
        [11, 12], :3
    ].mean(axis=0)

    assert_close(
        np.linalg.norm(
            shoulder_center - hip_center
        ),
        1.0
    )

    results["unit_three_dimensional_torso"] = True

    # Test 4: Uniform scale invariance.

    for factor in [0.5, 0.75, 1.5, 2.0]:

        scaled = landmarks.copy()

        scaled[:, :3] *= factor

        result = normalizer.normalize_world(
            scaled
        )

        assert result["normalization_valid"]

        assert_close(
            result["landmarks"],
            normalized
        )

    results["uniform_scale_invariance"] = True

    # Test 5: Translation invariance.

    shifted = landmarks.copy()

    shifted[:, :3] += [
        0.5, -0.3, 0.2
    ]

    result = normalizer.normalize_world(
        shifted
    )

    assert result["normalization_valid"]

    assert_close(
        result["landmarks"],
        normalized
    )

    results["translation_invariance"] = True

    # Test 6: Combined scale and translation.

    transformed = landmarks.copy()

    transformed[:, :3] = (
        transformed[:, :3] * 1.5
        + [0.2, -0.3, 0.4]
    )

    result = normalizer.normalize_world(
        transformed
    )

    assert result["normalization_valid"]

    assert_close(
        result["landmarks"],
        normalized
    )

    results[
        "combined_translation_scale_invariance"
    ] = True

    # Test 7: Confidence preservation.

    assert np.array_equal(
        normalized[:, 3:],
        landmarks[:, 3:]
    )

    results["confidence_preservation"] = True

    # Test 8: Unreliable hip anchor.

    invalid_hip = landmarks.copy()

    invalid_hip[23, 3] = 0.1

    result = normalizer.normalize_world(
        invalid_hip
    )

    assert not result["normalization_valid"]

    assert not result["coordinate_mask"].any()

    assert np.isnan(
        result["landmarks"][:, :3]
    ).all()

    results["unreliable_hip_handling"] = True

    # Test 9: Unreliable shoulder anchor.

    invalid_shoulder = landmarks.copy()

    invalid_shoulder[11, 4] = 0.1

    result = normalizer.normalize_world(
        invalid_shoulder
    )

    assert result["translation_valid"]

    assert not result["normalization_valid"]

    assert result["reason"] == (
        "unreliable_torso_anchors"
    )

    results["unreliable_shoulder_handling"] = True

    # Test 10: Small torso-scale rejection.

    small = landmarks.copy()

    small[:, :3] *= 0.01

    result = normalizer.normalize_world(
        small
    )

    assert not result["normalization_valid"]

    assert result["reason"] == (
        "torso_scale_below_threshold"
    )

    results["small_scale_rejection"] = True

    # Test 11: Zero torso-scale rejection.

    zero_scale = landmarks.copy()

    zero_scale[[11, 12], :3] = (
        zero_scale[[23, 24], :3]
    )

    result = normalizer.normalize_world(
        zero_scale
    )

    assert not result["normalization_valid"]

    assert result["reason"] == (
        "invalid_numerical_scale"
    )

    results["zero_scale_rejection"] = True

    # Test 12: Unreliable non-anchor joint.

    unreliable_joint = landmarks.copy()

    unreliable_joint[15, 3] = 0.1

    result = normalizer.normalize_world(
        unreliable_joint
    )

    assert result["normalization_valid"]

    assert not result["coordinate_mask"][15]

    assert np.isnan(
        result["landmarks"][15, :3]
    ).all()

    assert result["coordinate_mask"].sum() == 32

    results["unreliable_joint_masking"] = True

    # Test 13: Nonfinite coordinate handling.

    missing_joint = landmarks.copy()

    missing_joint[16, 2] = np.nan

    result = normalizer.normalize_world(
        missing_joint
    )

    assert result["normalization_valid"]

    assert not result["coordinate_mask"][16]

    results["nonfinite_coordinate_handling"] = True

    # Test 14: Reverse normalization.

    reconstructed = (
        normalized[:, :3]
        * baseline["torso_scale"]
        + baseline["hip_center"]
    )

    assert_close(
        reconstructed,
        landmarks[:, :3]
    )

    results["coordinate_reconstruction"] = True

    # Test 15: Orientation preservation.

    original_vectors = (
        landmarks[:, None, :3]
        - landmarks[None, :, :3]
    )

    normalized_vectors = (
        normalized[:, None, :3]
        - normalized[None, :, :3]
    )

    assert_close(
        normalized_vectors,
        original_vectors / baseline["torso_scale"]
    )

    results["orientation_preservation"] = True

    # Test 16: Depth information preservation.

    assert_close(
        normalized[:, 2],
        (
            landmarks[:, 2]
            - baseline["hip_center"][2]
        ) / baseline["torso_scale"]
    )

    results["depth_information_preservation"] = True

    # Test 17: Rotation equivariance.
    # Rotation must remain represented in the output.

    theta = np.deg2rad(45)

    rotation = np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta), np.cos(theta), 0],
        [0, 0, 1]
    ])

    rotated = landmarks.copy()

    rotated[:, :3] = (
        landmarks[:, :3] @ rotation.T
    )

    result = normalizer.normalize_world(
        rotated
    )

    assert result["normalization_valid"]

    assert_close(
        result["torso_scale"],
        baseline["torso_scale"]
    )

    assert_close(
        result["landmarks"][:, :3],
        normalized[:, :3] @ rotation.T
    )

    results["rotation_equivariance"] = True

    # Test 18: Original input preservation.

    assert np.array_equal(
        landmarks,
        original
    )

    results["original_input_preservation"] = True

    # Test 19: Minimum threshold boundary.

    boundary = landmarks.copy()

    boundary[[23, 24], :3] = [
        [-0.05, 0.0, 0.0],
        [0.05, 0.0, 0.0]
    ]

    boundary[[11, 12], :3] = [
        [-0.05, -0.10, 0.0],
        [0.05, -0.10, 0.0]
    ]

    result = normalizer.normalize_world(
        boundary
    )

    assert result["normalization_valid"]

    assert_close(
        result["torso_scale"],
        0.10
    )

    results["minimum_threshold_boundary"] = True

    return results


# ============================================================
# 5. VERIFY ONE WORLD REPRESENTATION
# ============================================================

def verify_world_representation(
    normalizer,
    original,
    result
):

    normalized = result["landmarks"]

    mask = result["coordinate_mask"]

    assert normalized.shape == (33, 5)

    assert mask.shape == (33,)

    assert np.array_equal(
        original[:, 3:],
        normalized[:, 3:]
    )

    assert np.isnan(
        normalized[~mask, :3]
    ).all()

    metrics = [
        "hip_center_error",
        "unit_torso_error",
        "maximum_distance_error",
        "maximum_direction_error",
        "maximum_reconstruction_error",
        "maximum_depth_error"
    ]

    if not result["normalization_valid"]:

        assert not mask.any()

        return {
            metric: np.nan
            for metric in metrics
        }

    assert result["translation_valid"]

    assert np.isfinite(
        normalized[mask, :3]
    ).all()

    assert np.array_equal(
        mask,
        result["reliability_mask"]
    )

    scale = result["torso_scale"]

    minimum_scale = normalizer.policy[
        "scale_normalization"
    ]["world_minimum_scale"]

    assert scale >= minimum_scale

    hip_center = normalized[
        [23, 24], :3
    ].mean(axis=0)

    shoulder_center = normalized[
        [11, 12], :3
    ].mean(axis=0)

    hip_error = float(
        np.linalg.norm(hip_center)
    )

    unit_torso_error = abs(
        float(
            np.linalg.norm(
                shoulder_center - hip_center
            )
        ) - 1.0
    )

    before = original[mask, :3]

    after = normalized[mask, :3]

    expected_vectors = (
        before[:, None, :]
        - before[None, :, :]
    ) / scale

    actual_vectors = (
        after[:, None, :]
        - after[None, :, :]
    )

    direction_error = float(
        np.max(
            np.abs(
                expected_vectors
                - actual_vectors
            )
        )
    )

    expected_distances = np.linalg.norm(
        expected_vectors,
        axis=2
    )

    actual_distances = np.linalg.norm(
        actual_vectors,
        axis=2
    )

    distance_error = float(
        np.max(
            np.abs(
                expected_distances
                - actual_distances
            )
        )
    )

    reconstructed = (
        after * scale
        + result["hip_center"]
    )

    reconstruction_error = float(
        np.max(
            np.abs(
                reconstructed - before
            )
        )
    )

    expected_depth = (
        before[:, 2]
        - result["hip_center"][2]
    ) / scale

    depth_error = float(
        np.max(
            np.abs(
                after[:, 2]
                - expected_depth
            )
        )
    )

    errors = {

        "hip_center_error":
            hip_error,

        "unit_torso_error":
            unit_torso_error,

        "maximum_distance_error":
            distance_error,

        "maximum_direction_error":
            direction_error,

        "maximum_reconstruction_error":
            reconstruction_error,

        "maximum_depth_error":
            depth_error
    }

    for name, value in errors.items():

        assert value <= WORLD_NORMALIZATION_TOLERANCE, (
            f"{name} exceeded tolerance: {value}"
        )

    return errors


# ============================================================
# 6. TRAINING WORLD NORMALIZATION
# ============================================================

def validate_training_world(
    normalizer,
    image_df,
    world_array
):

    records = []

    for index in tqdm(
        range(len(image_df)),
        desc="Validating world normalization"
    ):

        row = image_df.iloc[index]

        original = world_array[index]

        result = normalizer.normalize_world(
            original
        )

        errors = verify_world_representation(
            normalizer,
            original,
            result
        )

        record = {

            "sha256": row["sha256"],

            "image_path": row["image_path"],

            "similarity_group_id":
                row["similarity_group_id"],

            "split": row["split"],

            "translation_valid":
                result["translation_valid"],

            "normalization_valid":
                result["normalization_valid"],

            "normalization_reason":
                result["reason"],

            "torso_scale":
                result["torso_scale"],

            "reliable_landmarks":
                int(
                    result["reliability_mask"].sum()
                ),

            "normalized_landmarks":
                int(
                    result["coordinate_mask"].sum()
                )
        }

        record.update(errors)

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# 7. COMPARE IMAGE AND WORLD AVAILABILITY
# ============================================================

def compare_sources(world_validation):

    image_validation = pd.read_csv(
        BODY_SCALE_VALIDATION_PATH,
        dtype={"sha256": "string"}
    )

    assert image_validation["sha256"].is_unique

    assert world_validation["sha256"].is_unique

    assert image_validation["split"].eq("train").all()

    assert world_validation["split"].eq("train").all()

    assert set(image_validation["sha256"]) == set(
        world_validation["sha256"]
    )

    image = image_validation[[
        "sha256",
        "normalization_valid",
        "normalization_reason",
        "torso_scale",
        "normalized_landmarks"
    ]].rename(columns={

        "normalization_valid":
            "image_normalization_valid",

        "normalization_reason":
            "image_normalization_reason",

        "torso_scale":
            "image_torso_scale",

        "normalized_landmarks":
            "image_normalized_landmarks"
    })

    world = world_validation[[
        "sha256",
        "split",
        "normalization_valid",
        "normalization_reason",
        "torso_scale",
        "normalized_landmarks"
    ]].rename(columns={

        "normalization_valid":
            "world_normalization_valid",

        "normalization_reason":
            "world_normalization_reason",

        "torso_scale":
            "world_torso_scale",

        "normalized_landmarks":
            "world_normalized_landmarks"
    })

    comparison = image.merge(
        world,
        on="sha256",
        how="inner",
        validate="one_to_one"
    )

    assert len(comparison) == len(world_validation)

    image_valid = comparison[
        "image_normalization_valid"
    ].to_numpy(dtype=bool)

    world_valid = comparison[
        "world_normalization_valid"
    ].to_numpy(dtype=bool)

    comparison["source_availability"] = np.select(

        [
            image_valid & world_valid,

            image_valid & ~world_valid,

            ~image_valid & world_valid
        ],

        [
            "both",
            "image_only",
            "world_only"
        ],

        default="neither"
    )

    comparison.to_csv(
        NORMALIZATION_SOURCE_COMPARISON_PATH,
        index=False
    )

    availability = {

        "both_sources_eligible":
            int((image_valid & world_valid).sum()),

        "image_only_eligible":
            int((image_valid & ~world_valid).sum()),

        "world_only_eligible":
            int((~image_valid & world_valid).sum()),

        "neither_source_eligible":
            int((~image_valid & ~world_valid).sum()),

        "at_least_one_source_eligible":
            int((image_valid | world_valid).sum())
    }

    return comparison, availability


# ============================================================
# 8. WORLD TORSO-SCALE DISTRIBUTION
# ============================================================

def generate_scale_distribution(validation):

    valid = validation.loc[
        validation["normalization_valid"],
        "torso_scale"
    ]

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.hist(
        valid,
        bins=40,
        edgecolor="black",
        alpha=0.8
    )

    ax.axvline(
        0.10,
        color="red",
        linestyle="--",
        label="Minimum world scale: 0.10"
    )

    ax.axvline(
        valid.median(),
        color="green",
        linestyle="--",
        label="Median torso scale"
    )

    ax.set_title(
        "Training World Torso-Scale Distribution"
    )

    ax.set_xlabel(
        "Estimated torso scale (metres)"
    )

    ax.set_ylabel(
        "Number of training images"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(

        WORLD_NORMALIZATION_FIGURES_DIR /
        "world_torso_scale_distribution.png",

        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 9. THREE-DIMENSIONAL SKELETON VISUALIZATION
# ============================================================

def draw_world_skeleton(
    ax,
    coordinates,
    mask,
    title,
    normalized=False
):

    # Display X, Z and negative Y so that the
    # vertical plot axis represents upward direction.

    display = coordinates[:, [0, 2, 1]].copy()

    display[:, 2] *= -1

    for start, end in POSE_CONNECTIONS:

        if mask[start] and mask[end]:

            points = display[[start, end]]

            ax.plot(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                color="steelblue",
                linewidth=2
            )

    ax.scatter(
        display[mask, 0],
        display[mask, 1],
        display[mask, 2],
        color="darkorange",
        s=18
    )

    hip = display[
        [23, 24]
    ].mean(axis=0)

    shoulder = display[
        [11, 12]
    ].mean(axis=0)

    ax.plot(
        [hip[0], shoulder[0]],
        [hip[1], shoulder[1]],
        [hip[2], shoulder[2]],
        color="green",
        linestyle="--",
        linewidth=2
    )

    ax.scatter(
        hip[0],
        hip[1],
        hip[2],
        color="red",
        marker="x",
        s=70
    )

    valid_points = display[mask]

    lower = valid_points.min(axis=0)

    upper = valid_points.max(axis=0)

    center = (lower + upper) / 2

    radius = max(
        float((upper - lower).max()) / 2,
        0.05
    ) * 1.15

    ax.set_xlim(
        center[0] - radius,
        center[0] + radius
    )

    ax.set_ylim(
        center[1] - radius,
        center[1] + radius
    )

    ax.set_zlim(
        center[2] - radius,
        center[2] + radius
    )

    ax.set_box_aspect([1, 1, 1])

    ax.view_init(
        elev=15,
        azim=-70
    )

    unit = (
        "torso units"
        if normalized
        else "m"
    )

    ax.set_xlabel(f"X ({unit})")

    ax.set_ylabel(f"Z ({unit})")

    ax.set_zlabel(f"-Y ({unit})")

    ax.set_title(title)


def generate_world_examples(
    normalizer,
    world_array,
    validation
):

    valid_indices = validation.index[
        validation["normalization_valid"]
    ].to_numpy()

    rng = np.random.default_rng(42)

    selected = rng.choice(
        valid_indices,
        size=min(6, len(valid_indices)),
        replace=False
    )

    fig = plt.figure(
        figsize=(15, 4 * len(selected))
    )

    for plot_index, index in enumerate(selected):

        original = world_array[index]

        translation = normalizer.translate_world(
            original
        )

        normalization = normalizer.normalize_world(
            original
        )

        mask = normalization["coordinate_mask"]

        representations = [

            (
                original,
                "Original world landmarks",
                False
            ),

            (
                translation["landmarks"],
                "Hip-centred world landmarks",
                False
            ),

            (
                normalization["landmarks"],
                "Normalized 3D torso = 1",
                True
            )
        ]

        for column, (
            coordinates,
            title,
            normalized
        ) in enumerate(representations):

            ax = fig.add_subplot(
                len(selected),
                3,
                plot_index * 3 + column + 1,
                projection="3d"
            )

            draw_world_skeleton(
                ax,
                coordinates,
                mask,
                title,
                normalized
            )

    fig.suptitle(
        "World Landmark Normalization: Training Examples",
        fontsize=16
    )

    fig.tight_layout()

    fig.savefig(

        WORLD_NORMALIZATION_FIGURES_DIR /
        "world_normalization_examples.png",

        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    return len(selected)


# ============================================================
# 10. SOURCE AVAILABILITY VISUALIZATION
# ============================================================

def generate_source_comparison(availability):

    labels = [
        "Both sources",
        "Image only",
        "World only",
        "Neither"
    ]

    values = [

        availability["both_sources_eligible"],

        availability["image_only_eligible"],

        availability["world_only_eligible"],

        availability["neither_source_eligible"]
    ]

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    bars = ax.bar(
        labels,
        values
    )

    ax.bar_label(
        bars,
        padding=4
    )

    ax.set_yscale("symlog", linthresh=1)

    ax.set_title(
        "Image and World Normalization Availability"
    )

    ax.set_ylabel(
        "Training images (symlog scale)"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    fig.tight_layout()

    fig.savefig(

        WORLD_NORMALIZATION_FIGURES_DIR /
        "normalization_source_availability.png",

        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 11. GENERATE FINAL SUMMARY
# ============================================================

def create_summary(
    validation,
    synthetic_tests,
    availability,
    policy_summary,
    hip_summary,
    image_summary,
    figure_examples
):

    valid_mask = validation[
        "normalization_valid"
    ]

    translation_mask = validation[
        "translation_valid"
    ]

    eligible = int(valid_mask.sum())

    total = len(validation)

    expected = policy_summary[
        "world_eligible_training_images"
    ]

    valid_scales = validation.loc[
        valid_mask,
        "torso_scale"
    ]

    failure_reasons = {

        str(reason): int(count)

        for reason, count in validation.loc[

            ~valid_mask,

            "normalization_reason"

        ].value_counts().items()
    }

    # Compare joint source availability against
    # the exact frozen policy.

    policy = LandmarkNormalizer().policy

    expected_availability = policy[
        "source_availability"
    ]

    availability_matches = all(

        value == expected_availability[key]

        for key, value in availability.items()
    )

    translation_matches = (

        int(translation_mask.sum())

        == hip_summary["world_translation_valid"]
    )

    image_count_matches = (

        availability["both_sources_eligible"]

        + availability["image_only_eligible"]

        == image_summary["image_normalization_valid"]
    )

    summary = {

        "phase": "7.6",

        "analysis_partition": "train",

        "training_images": total,

        "synthetic_tests_completed":
            len(synthetic_tests),

        "synthetic_tests_passed":
            sum(synthetic_tests.values()),

        "synthetic_test_results":
            synthetic_tests,

        "minimum_world_torso_scale":
            policy_summary["world_minimum_torso_scale"],

        "valid_hip_translations":
            int(translation_mask.sum()),

        "world_normalization_valid":
            eligible,

        "world_normalization_invalid":
            total - eligible,

        "additional_scale_related_exceptions":
            int(
                (translation_mask & ~valid_mask).sum()
            ),

        "world_normalization_coverage":
            round(
                100.0 * eligible / total,
                4
            ),

        "expected_eligible_training_images":
            expected,

        "coverage_matches_frozen_policy":
            eligible == expected,

        "translation_count_matches_phase_7_4":
            translation_matches,

        "image_count_matches_phase_7_5":
            image_count_matches,

        "source_availability_matches_frozen_policy":
            availability_matches,

        "normalization_failure_reasons":
            failure_reasons,

        "minimum_retained_torso_scale":
            float(valid_scales.min()),

        "maximum_retained_torso_scale":
            float(valid_scales.max()),

        "mean_retained_torso_scale":
            float(valid_scales.mean()),

        "median_retained_torso_scale":
            float(valid_scales.median()),

        "mean_normalized_landmarks":
            float(
                validation.loc[
                    valid_mask,
                    "normalized_landmarks"
                ].mean()
            ),

        "numerical_tolerance":
            WORLD_NORMALIZATION_TOLERANCE,

        "visualized_training_examples":
            figure_examples
    }

    summary.update(availability)

    for metric in [

        "hip_center_error",

        "unit_torso_error",

        "maximum_distance_error",

        "maximum_direction_error",

        "maximum_reconstruction_error",

        "maximum_depth_error"
    ]:

        value = validation[metric].max()

        summary[metric] = (

            float(value)

            if pd.notna(value)

            else None
        )

    passed = bool(

        eligible == expected

        and translation_matches

        and image_count_matches

        and availability_matches

        and all(synthetic_tests.values())
    )

    summary.update({

        "confidence_preservation_verified": True,

        "unit_three_dimensional_torso_verified": True,

        "scale_invariance_verified": True,

        "orientation_preservation_verified": True,

        "rotation_equivariance_verified": True,

        "depth_preservation_verified": True,

        "coordinate_reconstruction_verified": True,

        "unreliable_landmark_masking_verified": True,

        "image_body_scale_normalization_applied": True,

        "world_body_scale_normalization_applied": True,

        "normalization_configuration_changed": False,

        "validation_feature_values_analyzed": 0,

        "test_feature_values_analyzed": 0,

        "recovered_landmarks_merged": False,

        "raw_images_modified": 0,

        "baseline_landmarks_modified": 0,

        "images_removed_from_primary_dataset": 0,

        "anatomical_accuracy_established": False,

        "world_normalization_validation_passed":
            passed,

        "ready_for_reliability_masking":
            passed
    })

    return summary


# ============================================================
# 12. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 7.6: WORLD LANDMARK NORMALIZATION"
    )

    print("=" * 70)

    (
        policy_summary,
        hip_summary,
        image_summary
    ) = verify_prerequisites()

    WORLD_NORMALIZATION_FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    normalizer = LandmarkNormalizer()

    # Synthetic mathematical verification.

    synthetic_tests = run_synthetic_tests(
        normalizer
    )

    print("\nSYNTHETIC TEST RESULTS")

    for name, passed in synthetic_tests.items():

        print(
            f"{name:45s}"
            f"{'PASSED' if passed else 'FAILED'}"
        )

    assert all(
        synthetic_tests.values()
    )

    # Reuse verified training data loader.

    (
        image_df,
        image_array,
        world_array
    ) = load_training_landmarks()

    del image_array

    assert len(image_df) == policy_summary[
        "training_images_analyzed"
    ]

    print("\nTRAINING DATA")

    print(
        "Training images:",
        len(image_df)
    )

    print(
        "World landmark array:",
        world_array.shape
    )

    # Normalize all training world landmarks.

    validation = validate_training_world(
        normalizer,
        image_df,
        world_array
    )

    assert len(validation) == len(image_df)

    assert validation["sha256"].is_unique

    assert validation["split"].eq("train").all()

    validation.to_csv(
        WORLD_NORMALIZATION_VALIDATION_PATH,
        index=False
    )

    # Compare image and world availability.

    comparison, availability = compare_sources(
        validation
    )

    print("\nSOURCE AVAILABILITY")

    for name, count in availability.items():

        print(
            f"{name:40s}: {count}"
        )

    assert validation[
        "normalization_valid"
    ].any()

    # Generate figures.

    generate_scale_distribution(
        validation
    )

    figure_examples = generate_world_examples(
        normalizer,
        world_array,
        validation
    )

    generate_source_comparison(
        availability
    )

    # Verify policy integrity again.

    verify_policy()

    summary = create_summary(
        validation,
        synthetic_tests,
        availability,
        policy_summary,
        hip_summary,
        image_summary,
        figure_examples
    )

    WORLD_NORMALIZATION_SUMMARY_PATH.write_text(

        json.dumps(
            summary,
            indent=4,
            allow_nan=False
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("WORLD NORMALIZATION SUMMARY")

    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nREPORTS SAVED")

    print(
        WORLD_NORMALIZATION_SUMMARY_PATH
    )

    print(
        WORLD_NORMALIZATION_VALIDATION_PATH
    )

    print(
        NORMALIZATION_SOURCE_COMPARISON_PATH
    )

    print(
        WORLD_NORMALIZATION_FIGURES_DIR
    )

    if not summary[
        "world_normalization_validation_passed"
    ]:

        raise RuntimeError(

            "World normalization results differ "
            "from the frozen policy. Inspect the "
            "generated reports before proceeding."
        )

    print(
        "\nPHASE 7.6 COMPLETED SUCCESSFULLY"
    )

    print(
        "READY FOR PHASE 7.7: "
        "LANDMARK RELIABILITY MASKING"
    )


if __name__ == "__main__":

    main()