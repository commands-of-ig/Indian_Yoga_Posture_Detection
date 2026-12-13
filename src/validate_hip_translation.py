"""
Phase 7.4: Hip-Centred Translation Verification

Verification:
1. Image aspect-ratio correction.
2. Hip-centre positioning.
3. Translation invariance.
4. Pairwise skeletal distance preservation.
5. Orientation preservation.
6. Confidence preservation.
7. Unreliable landmark handling.
8. Training dataset compatibility.
9. Frozen policy integrity.

No validation or test feature analysis.
"""

import json
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm

from landmark_normalizer import LandmarkNormalizer

from config import (
    PROJECT_ROOT,
    REPORTS_DIR,
    POSE_LANDMARK_NAMES,
    FINAL_NORMALIZATION_POLICY_PATH,
    NORMALIZATION_POLICY_FREEZE_SUMMARY_PATH,
    HIP_TRANSLATION_SUMMARY_PATH,
    HIP_TRANSLATION_VALIDATION_PATH,
    HIP_TRANSLATION_TOLERANCE,
    HIP_TRANSLATION_FIGURES_DIR
)


IMAGE_LANDMARK_PATH = (

    PROJECT_ROOT /
    "data" /
    "landmarks" /
    "pose_landmarks.csv"
)

WORLD_LANDMARK_PATH = (

    PROJECT_ROOT /
    "data" /
    "landmarks" /
    "pose_world_landmarks.csv"
)

ATTRIBUTES = [

    "x",

    "y",

    "z",

    "visibility",

    "presence"
]


# ============================================================
# 1. VERIFY FROZEN POLICY
# ============================================================

def verify_policy():

    summary = json.loads(

        NORMALIZATION_POLICY_FREEZE_SUMMARY_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    assert summary[
        "normalization_configuration_frozen"
    ]

    assert summary[
        "ready_for_hip_centered_translation"
    ]

    actual_hash = hashlib.sha256(

        FINAL_NORMALIZATION_POLICY_PATH.read_bytes()

    ).hexdigest()

    assert actual_hash == summary[
        "final_policy_sha256"
    ], "Frozen normalization policy has changed."

    return summary


# ============================================================
# 2. SYNTHETIC LANDMARK GENERATION
# ============================================================

def create_synthetic_landmarks():

    rng = np.random.default_rng(42)

    landmarks = rng.uniform(

        0.1,

        0.9,

        size=(33, 5)
    )

    landmarks[:, 2] = rng.uniform(

        -0.2,

        0.2,

        size=33
    )

    landmarks[:, 3:] = 0.95

    landmarks[23, :3] = [

        0.40,

        0.60,

        -0.05
    ]

    landmarks[24, :3] = [

        0.60,

        0.60,

        0.05
    ]

    landmarks[11, :3] = [

        0.35,

        0.30,

        -0.03
    ]

    landmarks[12, :3] = [

        0.65,

        0.30,

        0.03
    ]

    return landmarks


# ============================================================
# 3. SYNTHETIC MATHEMATICAL TESTS
# ============================================================

def run_synthetic_tests(normalizer):

    landmarks = create_synthetic_landmarks()

    tolerance = HIP_TRANSLATION_TOLERANCE

    results = {}

    # Test 1: Aspect-ratio conversion.

    converted = normalizer.convert_image_coordinates(

        landmarks,

        width=640,

        height=480
    )

    assert np.allclose(

        converted[:, 1],

        landmarks[:, 1] * 0.75,

        atol=tolerance,

        rtol=0
    )

    assert np.array_equal(

        converted[:, [0, 2, 3, 4]],

        landmarks[:, [0, 2, 3, 4]]
    )

    results["aspect_ratio_correction"] = True

    # Test 2: Image hip midpoint.

    image_result = normalizer.translate_image(

        landmarks,

        width=640,

        height=480
    )

    assert image_result[
        "translation_valid"
    ]

    translated = image_result[
        "landmarks"
    ]

    assert np.allclose(

        translated[[23, 24], :3].mean(
            axis=0
        ),

        np.zeros(3),

        atol=tolerance,

        rtol=0
    )

    results["image_hip_center_at_origin"] = True

    # Test 3: World hip midpoint.

    world_result = normalizer.translate_world(
        landmarks
    )

    assert world_result[
        "translation_valid"
    ]

    assert np.allclose(

        world_result["landmarks"][
            [23, 24],
            :3
        ].mean(axis=0),

        np.zeros(3),

        atol=tolerance,

        rtol=0
    )

    results["world_hip_center_at_origin"] = True

    # Test 4: Translation invariance.

    shifted = landmarks.copy()

    shifted[:, :3] += [

        0.20,

        -0.10,

        0.30
    ]

    shifted_result = normalizer.translate_image(

        shifted,

        width=640,

        height=480
    )

    assert np.allclose(

        image_result["landmarks"],

        shifted_result["landmarks"],

        atol=tolerance,

        rtol=0
    )

    results["translation_invariance"] = True

    # Test 5: Pairwise distance preservation.

    before = converted[:, :3]

    after = translated[:, :3]

    before_distances = np.linalg.norm(

        before[:, None, :]

        - before[None, :, :],

        axis=2
    )

    after_distances = np.linalg.norm(

        after[:, None, :]

        - after[None, :, :],

        axis=2
    )

    assert np.allclose(

        before_distances,

        after_distances,

        atol=tolerance,

        rtol=0
    )

    results["pairwise_distance_preservation"] = True

    # Test 6: Direction vector preservation.

    assert np.allclose(

        before[11] - before[23],

        after[11] - after[23],

        atol=tolerance,

        rtol=0
    )

    results["orientation_preservation"] = True

    # Test 7: Confidence preservation.

    assert np.array_equal(

        landmarks[:, 3:],

        translated[:, 3:]
    )

    results["confidence_preservation"] = True

    # Test 8: Unreliable hip anchor.

    unreliable_hip = landmarks.copy()

    unreliable_hip[23, 3] = 0.1

    invalid_result = normalizer.translate_world(
        unreliable_hip
    )

    assert not invalid_result[
        "translation_valid"
    ]

    assert np.isnan(

        invalid_result["landmarks"][:, :3]

    ).all()

    assert not invalid_result[
        "coordinate_mask"
    ].any()

    results["unreliable_hip_handling"] = True

    # Test 9: Unreliable non-anchor landmark.

    unreliable_joint = landmarks.copy()

    unreliable_joint[15, 4] = 0.1

    partial_result = normalizer.translate_world(
        unreliable_joint
    )

    assert partial_result[
        "translation_valid"
    ]

    assert not partial_result[
        "coordinate_mask"
    ][15]

    assert np.isnan(

        partial_result["landmarks"][15, :3]

    ).all()

    assert partial_result[
        "coordinate_mask"
    ].sum() == 32

    results["unreliable_joint_masking"] = True

    # Test 10: Missing coordinates.

    missing_joint = landmarks.copy()

    missing_joint[16, 0] = np.nan

    missing_result = normalizer.translate_world(
        missing_joint
    )

    assert not missing_result[
        "coordinate_mask"
    ][16]

    assert missing_result[
        "translation_valid"
    ]

    results["nonfinite_coordinate_handling"] = True

    # Test 11: Invalid confidence range.

    invalid_confidence = landmarks.copy()

    invalid_confidence[15, 3] = 1.2

    confidence_result = normalizer.translate_world(
        invalid_confidence
    )

    assert not confidence_result[
        "coordinate_mask"
    ][15]

    results["invalid_confidence_handling"] = True

    # Test 12: Invalid image dimensions.

    try:

        normalizer.translate_image(

            landmarks,

            width=0,

            height=480
        )

    except ValueError:

        results["invalid_image_dimension_handling"] = True

    else:

        raise AssertionError(
            "Invalid image dimensions were accepted."
        )

    return results


# ============================================================
# 4. LOAD TRAINING LANDMARKS
# ============================================================

def load_training_csv(path):

    # Read in chunks and retain training records only.

    chunks = []

    for chunk in pd.read_csv(

        path,

        chunksize=1000,

        dtype={"sha256": "string"}
    ):

        training = chunk.loc[

            chunk["split"].eq("train")

        ].copy()

        if not training.empty:

            chunks.append(training)

    if not chunks:

        raise ValueError(
            f"No training records found in {path}"
        )

    return pd.concat(

        chunks,

        ignore_index=True
    )


def load_training_landmarks():

    image_df = load_training_csv(
        IMAGE_LANDMARK_PATH
    )

    world_df = load_training_csv(
        WORLD_LANDMARK_PATH
    )

    assert image_df["sha256"].is_unique

    assert world_df["sha256"].is_unique

    assert image_df["sha256"].notna().all()

    assert world_df["sha256"].notna().all()

    assert set(image_df["sha256"]) == set(
        world_df["sha256"]
    )

    # Align world rows with image rows by SHA-256.

    world_df = (

        world_df

        .set_index("sha256")

        .loc[image_df["sha256"].tolist()]

        .reset_index()
    )

    for column in [

        "sha256",

        "image_path",

        "similarity_group_id",

        "split"
    ]:

        assert np.array_equal(

            image_df[column].to_numpy(),

            world_df[column].to_numpy()
        ), f"Metadata mismatch: {column}"

    assert len(image_df) == 4846

    assert len(world_df) == 4846

    assert image_df["split"].eq("train").all()

    assert world_df["split"].eq("train").all()

    # Explicit feature ordering.

    image_columns = [

        f"lm_{name}_{attribute}"

        for name in POSE_LANDMARK_NAMES

        for attribute in ATTRIBUTES
    ]

    world_columns = [

        f"world_{name}_{attribute}"

        for name in POSE_LANDMARK_NAMES

        for attribute in ATTRIBUTES
    ]

    missing_image = sorted(

        set(image_columns)

        - set(image_df.columns)
    )

    missing_world = sorted(

        set(world_columns)

        - set(world_df.columns)
    )

    assert not missing_image, missing_image

    assert not missing_world, missing_world

    image_array = image_df[

        image_columns

    ].to_numpy(

        dtype=np.float64

    ).reshape(-1, 33, 5)

    world_array = world_df[

        world_columns

    ].to_numpy(

        dtype=np.float64

    ).reshape(-1, 33, 5)

    assert np.isfinite(image_array).all()

    assert np.isfinite(world_array).all()

    return image_df, image_array, world_array


# ============================================================
# 5. VERIFY ONE TRANSLATED REPRESENTATION
# ============================================================

def verify_translation(
    original,
    converted,
    result
):

    translated = result[
        "landmarks"
    ]

    mask = result[
        "coordinate_mask"
    ]

    tolerance = HIP_TRANSLATION_TOLERANCE

    assert translated.shape == (33, 5)

    assert mask.shape == (33,)

    # Confidence values must be unchanged.

    assert np.array_equal(

        original[:, 3:],

        translated[:, 3:]
    )

    # Masked coordinates must contain NaN.

    assert np.isnan(

        translated[~mask, :3]

    ).all()

    if not result["translation_valid"]:

        assert not mask.any()

        return {

            "hip_center_error": np.nan,

            "maximum_distance_error": np.nan,

            "maximum_direction_error": np.nan,

            "maximum_reconstruction_error": np.nan
        }

    assert np.isfinite(

        translated[mask, :3]

    ).all()

    assert np.array_equal(

        mask,

        result["reliability_mask"]
    )

    # Hip midpoint verification.

    midpoint = translated[

        [23, 24],

        :3

    ].mean(axis=0)

    hip_error = float(

        np.linalg.norm(midpoint)
    )

    # Pairwise distances and directions.

    before = converted[mask, :3]

    after = translated[mask, :3]

    before_vectors = (

        before[:, None, :]

        - before[None, :, :]
    )

    after_vectors = (

        after[:, None, :]

        - after[None, :, :]
    )

    before_distances = np.linalg.norm(

        before_vectors,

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

    direction_error = float(

        np.max(

            np.abs(

                before_vectors

                - after_vectors
            )
        )
    )

    # Reverse the translation.

    reconstructed = (

        after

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

    assert hip_error <= tolerance

    assert distance_error <= tolerance

    assert direction_error <= tolerance

    assert reconstruction_error <= tolerance

    return {

        "hip_center_error":
            hip_error,

        "maximum_distance_error":
            distance_error,

        "maximum_direction_error":
            direction_error,

        "maximum_reconstruction_error":
            reconstruction_error
    }


# ============================================================
# 6. TRAINING DATA VERIFICATION
# ============================================================

def validate_training_data(
    normalizer,
    image_df,
    image_array,
    world_array
):

    records = []

    for index in tqdm(

        range(len(image_df)),

        desc="Validating training translations"
    ):

        row = image_df.iloc[index]

        width = float(row["width"])

        height = float(row["height"])

        image = image_array[index]

        world = world_array[index]

        converted_image = (

            normalizer.convert_image_coordinates(

                image,

                width,

                height
            )
        )

        image_result = normalizer.translate_image(

            image,

            width,

            height
        )

        world_result = normalizer.translate_world(
            world
        )

        image_errors = verify_translation(

            image,

            converted_image,

            image_result
        )

        world_errors = verify_translation(

            world,

            world,

            world_result
        )

        record = {

            "sha256": row["sha256"],

            "image_path": row["image_path"],

            "similarity_group_id":
                row["similarity_group_id"],

            "split": row["split"],

            "width": width,

            "height": height
        }

        for source, result, errors in [

            ("image", image_result, image_errors),

            ("world", world_result, world_errors)
        ]:

            record.update({

                f"{source}_translation_valid":

                    result["translation_valid"],

                f"{source}_translation_reason":

                    result["reason"],

                f"{source}_reliable_landmarks":

                    int(

                        result[
                            "reliability_mask"
                        ].sum()
                    ),

                f"{source}_translated_landmarks":

                    int(

                        result[
                            "coordinate_mask"
                        ].sum()
                    )
            })

            for name, value in errors.items():

                record[
                    f"{source}_{name}"
                ] = value

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# 7. VISUALIZATION
# ============================================================

POSE_CONNECTIONS = [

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

    (27, 29),

    (29, 31),

    (24, 26),

    (26, 28),

    (28, 30),

    (30, 32)
]


def draw_skeleton(
    ax,
    coordinates,
    mask,
    title,
    limits
):

    for start, end in POSE_CONNECTIONS:

        if mask[start] and mask[end]:

            ax.plot(

                coordinates[[start, end], 0],

                coordinates[[start, end], 1],

                color="steelblue",

                linewidth=2
            )

    ax.scatter(

        coordinates[mask, 0],

        coordinates[mask, 1],

        color="darkorange",

        s=18
    )

    ax.set_title(title)

    ax.set_aspect("equal")

    ax.set_xlim(
        limits[0],
        limits[1]
    )

    ax.set_ylim(
        limits[3],
        limits[2]
    )

    ax.grid(alpha=0.25)

    ax.set_xlabel("X")

    ax.set_ylabel("Y")


def generate_translation_figure(
    normalizer,
    image_df,
    image_array,
    validation
):

    valid_indices = validation.index[

        validation[
            "image_translation_valid"
        ]
    ].to_numpy()

    if len(valid_indices) == 0:

        return 0

    # Reproducible training-only examples.

    rng = np.random.default_rng(42)

    selected = rng.choice(

        valid_indices,

        size=min(6, len(valid_indices)),

        replace=False
    )

    fig, axes = plt.subplots(

        len(selected),

        2,

        figsize=(10, 4 * len(selected)),

        squeeze=False
    )

    for plot_index, index in enumerate(selected):

        row = image_df.iloc[index]

        landmarks = image_array[index]

        converted = (

            normalizer.convert_image_coordinates(

                landmarks,

                row["width"],

                row["height"]
            )
        )

        result = normalizer.translate_image(

            landmarks,

            row["width"],

            row["height"]
        )

        translated = result[
            "landmarks"
        ]

        mask = result[
            "coordinate_mask"
        ]

        # Shared axis limits preserve the
        # visual scale before and after translation.

        combined = np.vstack([

            converted[mask, :2],

            translated[mask, :2],

            np.zeros((1, 2))
        ])

        margin = 0.05

        limits = [

            combined[:, 0].min() - margin,

            combined[:, 0].max() + margin,

            combined[:, 1].min() - margin,

            combined[:, 1].max() + margin
        ]

        draw_skeleton(

            axes[plot_index, 0],

            converted,

            mask,

            "Before hip translation",

            limits
        )

        draw_skeleton(

            axes[plot_index, 1],

            translated,

            mask,

            "After hip translation",

            limits
        )

        center = result["hip_center"]

        axes[plot_index, 0].scatter(

            center[0],

            center[1],

            color="red",

            marker="x",

            s=80
        )

        axes[plot_index, 1].axhline(

            0,

            color="gray",

            linestyle="--"
        )

        axes[plot_index, 1].axvline(

            0,

            color="gray",

            linestyle="--"
        )

        axes[plot_index, 1].scatter(

            0,

            0,

            color="red",

            marker="x",

            s=80
        )

    fig.suptitle(

        "Hip-Centred Translation: Training Examples",

        fontsize=15
    )

    plt.tight_layout()

    output = (

        HIP_TRANSLATION_FIGURES_DIR /

        "hip_translation_examples.png"
    )

    plt.savefig(

        output,

        dpi=160,

        bbox_inches="tight"
    )

    plt.close(fig)

    return len(selected)


# ============================================================
# 8. CREATE SUMMARY
# ============================================================

def create_summary(
    validation,
    synthetic_tests,
    figure_examples
):

    image_valid = validation[
        "image_translation_valid"
    ]

    world_valid = validation[
        "world_translation_valid"
    ]

    summary = {

        "phase": "7.4",

        "analysis_partition": "train",

        "training_images":
            len(validation),

        "synthetic_tests_completed":
            len(synthetic_tests),

        "synthetic_tests_passed":
            sum(synthetic_tests.values()),

        "synthetic_test_results":
            synthetic_tests,

        "image_translation_valid":
            int(image_valid.sum()),

        "world_translation_valid":
            int(world_valid.sum()),

        "image_translation_invalid":
            int((~image_valid).sum()),

        "world_translation_invalid":
            int((~world_valid).sum()),

        "both_sources_translation_valid":
            int((image_valid & world_valid).sum()),

        "neither_source_translation_valid":
            int((~image_valid & ~world_valid).sum()),

        "image_translation_coverage":
            round(
                100.0 * image_valid.mean(),
                4
            ),

        "world_translation_coverage":
            round(
                100.0 * world_valid.mean(),
                4
            ),

        "image_world_translation_disagreements":
            int((image_valid != world_valid).sum()),

        "numerical_tolerance":
            HIP_TRANSLATION_TOLERANCE,

        "visualized_training_examples":
            figure_examples
    }

    for source in ["image", "world"]:

        for metric in [

            "hip_center_error",

            "maximum_distance_error",

            "maximum_direction_error",

            "maximum_reconstruction_error"
        ]:

            column = f"{source}_{metric}"

            value = validation[column].max()

            summary[column] = (

                float(value)

                if pd.notna(value)

                else None
            )

    summary.update({

        "confidence_preservation_verified":
            True,

        "skeletal_distance_preservation_verified":
            True,

        "orientation_preservation_verified":
            True,

        "unreliable_landmark_masking_verified":
            True,

        "hip_center_at_origin_verified":
            True,

        "body_scale_normalization_applied":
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

        "hip_translation_validation_passed":
            True,

        "ready_for_body_scale_normalization":
            True
    })

    return summary


# ============================================================
# 9. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 7.4: HIP-CENTRED TRANSLATION"
    )

    print("=" * 70)

    policy_summary = verify_policy()

    print(
        "\nFrozen policy integrity: PASSED"
    )

    HIP_TRANSLATION_FIGURES_DIR.mkdir(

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

            f"{name:40s}"

            f"{'PASSED' if passed else 'FAILED'}"
        )

    assert all(
        synthetic_tests.values()
    )

    # Load training data.

    image_df, image_array, world_array = (

        load_training_landmarks()
    )

    assert len(image_df) == policy_summary[
        "training_images_analyzed"
    ]

    print("\nTRAINING DATA")

    print(
        "Training images:",
        len(image_df)
    )

    print(
        "Image array:",
        image_array.shape
    )

    print(
        "World array:",
        world_array.shape
    )

    # Verify every training representation.

    validation = validate_training_data(

        normalizer,

        image_df,

        image_array,

        world_array
    )

    assert len(validation) == len(image_df)

    assert validation["sha256"].is_unique

    validation.to_csv(

        HIP_TRANSLATION_VALIDATION_PATH,

        index=False
    )

    # Generate visualization.

    figure_examples = generate_translation_figure(

        normalizer,

        image_df,

        image_array,

        validation
    )

    # Confirm that the policy remains unchanged.

    verify_policy()

    summary = create_summary(

        validation,

        synthetic_tests,

        figure_examples
    )

    HIP_TRANSLATION_SUMMARY_PATH.write_text(

        json.dumps(

            summary,

            indent=4,

            allow_nan=False
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("HIP TRANSLATION SUMMARY")

    print("=" * 70)

    print(
        json.dumps(summary, indent=4)
    )

    print("\nREPORTS SAVED")

    print(HIP_TRANSLATION_SUMMARY_PATH)

    print(HIP_TRANSLATION_VALIDATION_PATH)

    print(HIP_TRANSLATION_FIGURES_DIR)

    print(
        "\nPHASE 7.4 COMPLETED SUCCESSFULLY"
    )

    print(
        "READY FOR PHASE 7.5: "
        "BODY-SCALE NORMALIZATION"
    )


if __name__ == "__main__":

    main()