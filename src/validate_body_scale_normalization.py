"""
Phase 7.5: Image Body-Scale Normalization

Objectives:
1. Verify the frozen normalization policy.
2. Validate synthetic scale transformations.
3. Normalize all baseline training image landmarks.
4. Verify normalized torso length.
5. Verify scale and orientation invariance.
6. Verify confidence preservation.
7. Compare coverage with Phase 7.3.
8. Generate normalization reports and figures.

No validation or test landmark analysis.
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
    draw_skeleton
)

from config import (
    HIP_TRANSLATION_SUMMARY_PATH,
    NORMALIZATION_POLICY_FREEZE_SUMMARY_PATH,
    BODY_SCALE_SUMMARY_PATH,
    BODY_SCALE_VALIDATION_PATH,
    BODY_SCALE_FIGURES_DIR,
    BODY_SCALE_TOLERANCE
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

        atol=BODY_SCALE_TOLERANCE,

        rtol=0,

        equal_nan=True
    )


# ============================================================
# 2. VERIFY PREREQUISITES
# ============================================================

def verify_prerequisites():

    verify_policy()

    translation_summary = read_json(
        HIP_TRANSLATION_SUMMARY_PATH
    )

    policy_summary = read_json(
        NORMALIZATION_POLICY_FREEZE_SUMMARY_PATH
    )

    assert translation_summary[
        "hip_translation_validation_passed"
    ]

    assert translation_summary[
        "ready_for_body_scale_normalization"
    ]

    assert policy_summary[
        "normalization_configuration_frozen"
    ]

    assert translation_summary[
        "training_images"
    ] == policy_summary[
        "training_images_analyzed"
    ]

    assert translation_summary[
        "validation_feature_values_analyzed"
    ] == 0

    assert translation_summary[
        "test_feature_values_analyzed"
    ] == 0

    print("Prerequisite verification: PASSED")

    return translation_summary, policy_summary


# ============================================================
# 3. SYNTHETIC MATHEMATICAL TESTS
# ============================================================

def run_synthetic_tests(normalizer):

    landmarks = create_synthetic_landmarks()

    original = landmarks.copy()

    width = 640
    height = 480

    results = {}

    baseline = normalizer.normalize_image(

        landmarks,

        width,

        height
    )

    assert baseline["normalization_valid"]

    normalized = baseline["landmarks"]

    # Test 1: Expected torso scale.

    expected_scale = 0.30 * height / width

    assert_close(

        baseline["torso_scale"],

        expected_scale
    )

    results["torso_scale_calculation"] = True

    # Test 2: Hip midpoint at origin.

    assert_close(

        normalized[[23, 24], :3].mean(axis=0),

        np.zeros(3)
    )

    results["hip_center_at_origin"] = True

    # Test 3: Unit torso length.

    shoulder_center = normalized[
        [11, 12],
        :2
    ].mean(axis=0)

    hip_center = normalized[
        [23, 24],
        :2
    ].mean(axis=0)

    assert_close(

        np.linalg.norm(
            shoulder_center - hip_center
        ),

        1.0
    )

    results["unit_torso_length"] = True

    # Test 4: Uniform scale invariance.

    for factor in [0.5, 0.75, 1.5, 2.0]:

        scaled = landmarks.copy()

        scaled[:, :3] *= factor

        result = normalizer.normalize_image(

            scaled,

            width,

            height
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
        0.20,
        -0.10,
        0.30
    ]

    result = normalizer.normalize_image(

        shifted,

        width,

        height
    )

    assert_close(

        result["landmarks"],

        normalized
    )

    results["translation_invariance"] = True

    # Test 6: Combined scale and translation.

    transformed = landmarks.copy()

    transformed[:, :3] = (

        transformed[:, :3] * 1.5

        + [0.10, -0.15, 0.20]
    )

    result = normalizer.normalize_image(

        transformed,

        width,

        height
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

        landmarks[:, 3:],

        normalized[:, 3:]
    )

    results["confidence_preservation"] = True

    # Test 8: Unreliable hip.

    invalid_hip = landmarks.copy()

    invalid_hip[23, 3] = 0.1

    result = normalizer.normalize_image(

        invalid_hip,

        width,

        height
    )

    assert not result["normalization_valid"]

    assert np.isnan(
        result["landmarks"][:, :3]
    ).all()

    assert not result["coordinate_mask"].any()

    results["unreliable_hip_handling"] = True

    # Test 9: Unreliable shoulder.

    invalid_shoulder = landmarks.copy()

    invalid_shoulder[11, 4] = 0.1

    result = normalizer.normalize_image(

        invalid_shoulder,

        width,

        height
    )

    assert result["translation_valid"]

    assert not result["normalization_valid"]

    assert result["reason"] == (
        "unreliable_torso_anchors"
    )

    assert np.isnan(
        result["landmarks"][:, :3]
    ).all()

    results["unreliable_shoulder_handling"] = True

    # Test 10: Small torso scale.

    small = landmarks.copy()

    small[:, :3] *= 0.01

    result = normalizer.normalize_image(

        small,

        width,

        height
    )

    assert not result["normalization_valid"]

    assert result["reason"] == (
        "torso_scale_below_threshold"
    )

    results["small_scale_rejection"] = True

    # Test 11: Zero torso scale.

    zero_scale = landmarks.copy()

    zero_scale[[11, 12], :2] = (

        zero_scale[[23, 24], :2]
    )

    result = normalizer.normalize_image(

        zero_scale,

        width,

        height
    )

    assert not result["normalization_valid"]

    assert result["reason"] == (
        "invalid_numerical_scale"
    )

    results["zero_scale_rejection"] = True

    # Test 12: Unreliable non-anchor joint.

    unreliable_joint = landmarks.copy()

    unreliable_joint[15, 3] = 0.1

    result = normalizer.normalize_image(

        unreliable_joint,

        width,

        height
    )

    assert result["normalization_valid"]

    assert not result["coordinate_mask"][15]

    assert np.isnan(

        result["landmarks"][15, :3]

    ).all()

    assert result["coordinate_mask"].sum() == 32

    results["unreliable_joint_masking"] = True

    # Test 13: Reverse normalization.

    reconstructed = (

        normalized[:, :3]

        * baseline["torso_scale"]

        + baseline["hip_center"]
    )

    converted = normalizer.convert_image_coordinates(

        landmarks,

        width,

        height
    )

    assert_close(

        reconstructed,

        converted[:, :3]
    )

    results["coordinate_reconstruction"] = True

    # Test 14: Pairwise direction preservation.

    before_vector = (

        converted[11, :3]

        - converted[23, :3]
    )

    after_vector = (

        normalized[11, :3]

        - normalized[23, :3]
    )

    assert_close(

        before_vector,

        after_vector * baseline["torso_scale"]
    )

    results["orientation_preservation"] = True

    # Test 15: Original input unchanged.

    assert np.array_equal(

        landmarks,

        original
    )

    results["original_input_preservation"] = True

    return results


# ============================================================
# 4. VERIFY ONE NORMALIZED REPRESENTATION
# ============================================================

def verify_normalized_representation(
    normalizer,
    original,
    result,
    width,
    height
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

    if not result["normalization_valid"]:

        assert not mask.any()

        return {

            "hip_center_error": np.nan,

            "unit_torso_error": np.nan,

            "maximum_distance_error": np.nan,

            "maximum_direction_error": np.nan,

            "maximum_reconstruction_error": np.nan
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
    ]["image_minimum_scale"]

    assert scale >= minimum_scale

    converted = normalizer.convert_image_coordinates(

        original,

        width,

        height
    )

    # Hip midpoint.

    hip_center = normalized[
        [23, 24],
        :3
    ].mean(axis=0)

    hip_error = float(

        np.linalg.norm(hip_center)
    )

    # Normalized torso length.

    shoulder_center = normalized[
        [11, 12],
        :2
    ].mean(axis=0)

    unit_torso = float(

        np.linalg.norm(

            shoulder_center

            - hip_center[:2]
        )
    )

    unit_torso_error = abs(

        unit_torso - 1.0
    )

    # Pairwise skeletal vectors.

    before = converted[mask, :3]

    after = normalized[mask, :3]

    before_vectors = (

        before[:, None, :]

        - before[None, :, :]
    )

    after_vectors = (

        after[:, None, :]

        - after[None, :, :]
    )

    expected_vectors = before_vectors / scale

    direction_error = float(

        np.max(

            np.abs(

                after_vectors

                - expected_vectors
            )
        )
    )

    before_distances = np.linalg.norm(

        expected_vectors,

        axis=2
    )

    after_distances = np.linalg.norm(

        after_vectors,

        axis=2
    )

    distance_error = float(

        np.max(

            np.abs(

                before_distances

                - after_distances
            )
        )
    )

    # Reverse the complete transformation.

    reconstructed = (

        after * scale

        + result["hip_center"]
    )

    reconstruction_error = float(

        np.max(

            np.abs(

                reconstructed

                - before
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
            reconstruction_error
    }

    for name, value in errors.items():

        assert value <= BODY_SCALE_TOLERANCE, (

            f"{name} exceeded tolerance: {value}"
        )

    return errors


# ============================================================
# 5. TRAINING DATA NORMALIZATION
# ============================================================

def validate_training_normalization(
    normalizer,
    image_df,
    image_array
):

    records = []

    for index in tqdm(

        range(len(image_df)),

        desc="Validating body-scale normalization"
    ):

        row = image_df.iloc[index]

        landmarks = image_array[index]

        width = float(row["width"])

        height = float(row["height"])

        result = normalizer.normalize_image(

            landmarks,

            width,

            height
        )

        errors = verify_normalized_representation(

            normalizer,

            landmarks,

            result,

            width,

            height
        )

        record = {

            "sha256":
                row["sha256"],

            "image_path":
                row["image_path"],

            "similarity_group_id":
                row["similarity_group_id"],

            "split":
                row["split"],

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

                    result[
                        "reliability_mask"
                    ].sum()
                ),

            "normalized_landmarks":
                int(

                    result[
                        "coordinate_mask"
                    ].sum()
                )
        }

        record.update(errors)

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# 6. VISUALIZATION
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

        0.02,

        color="red",

        linestyle="--",

        label="Minimum scale: 0.02"
    )

    ax.axvline(

        valid.median(),

        color="green",

        linestyle="--",

        label="Median torso scale"
    )

    ax.set_title(
        "Training Image Torso-Scale Distribution"
    )

    ax.set_xlabel(
        "Torso scale in image-width units"
    )

    ax.set_ylabel(
        "Number of training images"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(

        BODY_SCALE_FIGURES_DIR /

        "image_torso_scale_distribution.png",

        dpi=160,

        bbox_inches="tight"
    )

    plt.close(fig)


def generate_normalization_examples(
    normalizer,
    image_df,
    image_array,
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

    fig, axes = plt.subplots(

        len(selected),

        3,

        figsize=(15, 4 * len(selected)),

        squeeze=False
    )

    for plot_index, index in enumerate(selected):

        row = image_df.iloc[index]

        original = image_array[index]

        width = row["width"]

        height = row["height"]

        converted = normalizer.convert_image_coordinates(

            original,

            width,

            height
        )

        translation = normalizer.translate_image(

            original,

            width,

            height
        )

        normalization = normalizer.normalize_image(

            original,

            width,

            height
        )

        mask = normalization[
            "coordinate_mask"
        ]

        representations = [

            (
                converted,

                "Original image geometry"
            ),

            (
                translation["landmarks"],

                "Hip-centred geometry"
            ),

            (
                normalization["landmarks"],

                "Body-scale normalized"
            )
        ]

        combined = np.vstack([

            coordinates[mask, :2]

            for coordinates, _ in representations
        ])

        combined = np.vstack([

            combined,

            np.zeros((1, 2))
        ])

        margin = 0.1

        limits = [

            combined[:, 0].min() - margin,

            combined[:, 0].max() + margin,

            combined[:, 1].min() - margin,

            combined[:, 1].max() + margin
        ]

        for column, (
            coordinates,
            title
        ) in enumerate(representations):

            ax = axes[
                plot_index,
                column
            ]

            draw_skeleton(

                ax,

                coordinates,

                mask,

                title,

                limits
            )

            if column == 0:

                center = normalization[
                    "hip_center"
                ]

                ax.scatter(

                    center[0],

                    center[1],

                    color="red",

                    marker="x",

                    s=60
                )

            else:

                ax.axhline(

                    0,

                    linestyle="--",

                    color="gray"
                )

                ax.axvline(

                    0,

                    linestyle="--",

                    color="gray"
                )

                ax.scatter(

                    0,

                    0,

                    color="red",

                    marker="x",

                    s=60
                )

            if column == 2:

                shoulder_center = coordinates[
                    [11, 12],
                    :2
                ].mean(axis=0)

                ax.plot(

                    [0, shoulder_center[0]],

                    [0, shoulder_center[1]],

                    color="green",

                    linestyle="--",

                    linewidth=2
                )

                ax.set_title(

                    "Normalized torso length = 1"
                )

    fig.suptitle(

        "Image Body-Scale Normalization",

        fontsize=16
    )

    fig.tight_layout()

    fig.savefig(

        BODY_SCALE_FIGURES_DIR /

        "body_scale_normalization_examples.png",

        dpi=160,

        bbox_inches="tight"
    )

    plt.close(fig)

    return len(selected)


# ============================================================
# 7. GENERATE SUMMARY
# ============================================================

def create_summary(
    validation,
    synthetic_tests,
    translation_summary,
    policy_summary,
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

    expected_eligible = policy_summary[
        "image_eligible_training_images"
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

    summary = {

        "phase": "7.5",

        "analysis_partition": "train",

        "training_images": total,

        "synthetic_tests_completed":
            len(synthetic_tests),

        "synthetic_tests_passed":
            sum(synthetic_tests.values()),

        "synthetic_test_results":
            synthetic_tests,

        "minimum_image_torso_scale":
            policy_summary[
                "image_minimum_torso_scale"
            ],

        "valid_hip_translations":
            int(translation_mask.sum()),

        "image_normalization_valid":
            eligible,

        "image_normalization_invalid":
            total - eligible,

        "additional_scale_related_exceptions":
            int(

                (
                    translation_mask

                    & ~valid_mask
                ).sum()
            ),

        "image_normalization_coverage":
            round(
                100.0 * eligible / total,
                4
            ),

        "expected_eligible_training_images":
            expected_eligible,

        "coverage_matches_frozen_policy":
            eligible == expected_eligible,

        "translation_count_matches_phase_7_4":

            int(translation_mask.sum())

            == translation_summary[
                "image_translation_valid"
            ],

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
            BODY_SCALE_TOLERANCE,

        "visualized_training_examples":
            figure_examples
    }

    for metric in [

        "hip_center_error",

        "unit_torso_error",

        "maximum_distance_error",

        "maximum_direction_error",

        "maximum_reconstruction_error"
    ]:

        value = validation[metric].max()

        summary[metric] = (

            float(value)

            if pd.notna(value)

            else None
        )

    summary.update({

        "confidence_preservation_verified":
            True,

        "unit_torso_length_verified":
            True,

        "scale_invariance_verified":
            True,

        "orientation_preservation_verified":
            True,

        "coordinate_reconstruction_verified":
            True,

        "unreliable_landmark_masking_verified":
            True,

        "image_body_scale_normalization_applied":
            True,

        "world_body_scale_normalization_applied":
            False,

        "normalization_configuration_changed":
            False,

        "validation_feature_values_analyzed":
            0,

        "test_feature_values_analyzed":
            0,

        "recovered_landmarks_merged":
            False,

        "raw_images_modified":
            0,

        "baseline_landmarks_modified":
            0,

        "images_removed_from_primary_dataset":
            0,

        "anatomical_accuracy_established":
            False,

        "body_scale_normalization_validation_passed":

            bool(

                eligible == expected_eligible

                and summary[
                    "translation_count_matches_phase_7_4"
                ]

                and all(
                    synthetic_tests.values()
                )
            )
    })

    summary[
        "ready_for_world_landmark_normalization"
    ] = summary[
        "body_scale_normalization_validation_passed"
    ]

    return summary


# ============================================================
# 8. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 7.5: IMAGE BODY-SCALE NORMALIZATION"
    )

    print("=" * 70)

    (
        translation_summary,
        policy_summary
    ) = verify_prerequisites()

    BODY_SCALE_FIGURES_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    normalizer = LandmarkNormalizer()

    # Synthetic verification.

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

    # Reuse verified training-data loader.

    image_df, image_array, world_array = (

        load_training_landmarks()
    )

    # World normalization belongs to Phase 7.6.

    del world_array

    assert len(image_df) == policy_summary[
        "training_images_analyzed"
    ]

    print("\nTRAINING DATA")

    print(
        "Training images:",
        len(image_df)
    )

    print(
        "Image landmark array:",
        image_array.shape
    )

    # Normalize and verify training landmarks.

    validation = validate_training_normalization(

        normalizer,

        image_df,

        image_array
    )

    assert len(validation) == len(image_df)

    assert validation["sha256"].is_unique

    assert validation["split"].eq("train").all()

    validation.to_csv(

        BODY_SCALE_VALIDATION_PATH,

        index=False
    )

    # Generate figures.

    assert validation[
        "normalization_valid"
    ].any()

    generate_scale_distribution(
        validation
    )

    figure_examples = generate_normalization_examples(

        normalizer,

        image_df,

        image_array,

        validation
    )

    # Confirm policy integrity again.

    verify_policy()

    summary = create_summary(

        validation,

        synthetic_tests,

        translation_summary,

        policy_summary,

        figure_examples
    )

    BODY_SCALE_SUMMARY_PATH.write_text(

        json.dumps(

            summary,

            indent=4,

            allow_nan=False
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("BODY-SCALE NORMALIZATION SUMMARY")

    print("=" * 70)

    print(

        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nREPORTS SAVED")

    print(BODY_SCALE_SUMMARY_PATH)

    print(BODY_SCALE_VALIDATION_PATH)

    print(BODY_SCALE_FIGURES_DIR)

    # Stop if implementation disagrees with the
    # previously frozen training coverage.

    if not summary[
        "body_scale_normalization_validation_passed"
    ]:

        raise RuntimeError(

            "Normalization results differ from the "
            "frozen policy. Inspect the generated "
            "reports before proceeding."
        )

    print(

        "\nPHASE 7.5 COMPLETED SUCCESSFULLY"
    )

    print(

        "READY FOR PHASE 7.6: "
        "WORLD LANDMARK NORMALIZATION"
    )


if __name__ == "__main__":

    main()