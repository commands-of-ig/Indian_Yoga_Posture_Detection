"""
Phase 7.7: Landmark Reliability Masking

Objectives:
1. Independently verify landmark reliability masks.
2. Verify normalized coordinate availability masks.
3. Verify source-level normalization eligibility.
4. Verify confidence preservation and NaN handling.
5. Audit every baseline training image.
6. Analyze landmark-level and asana-level availability.
7. Compare results against the frozen normalization policy.

No validation or test feature analysis.
No modification of baseline landmark files.
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm

from landmark_normalizer import LandmarkNormalizer

from validate_hip_translation import (
    verify_policy,
    load_training_landmarks
)

from validate_world_normalization import (
    create_synthetic_world_landmarks
)

from config import (
    POSE_LANDMARK_NAMES,
    ASANA_MANIFEST_PATH,
    BODY_SCALE_SUMMARY_PATH,
    WORLD_NORMALIZATION_SUMMARY_PATH,
    NORMALIZATION_POLICY_FREEZE_SUMMARY_PATH,
    NORMALIZATION_CORE_JOINTS,
    RELIABILITY_MASK_SUMMARY_PATH,
    RELIABILITY_MASK_VALIDATION_PATH,
    RELIABILITY_MASK_LANDMARK_REPORT_PATH,
    RELIABILITY_MASK_CLASS_REPORT_PATH,
    RELIABILITY_MASK_FIGURES_DIR,
    RELIABILITY_MASK_TOLERANCE
)


# ============================================================
# 1. CONSTANTS
# ============================================================

VISIBILITY_THRESHOLD = 0.5
PRESENCE_THRESHOLD = 0.5

IMAGE_MINIMUM_SCALE = 0.02
WORLD_MINIMUM_SCALE = 0.10

EPSILON = 1e-8

HIP_INDICES = [23, 24]
SHOULDER_INDICES = [11, 12]

ANCHOR_INDICES = [11, 12, 23, 24]


# ============================================================
# 2. HELPER FUNCTIONS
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
        atol=RELIABILITY_MASK_TOLERANCE,
        rtol=0,
        equal_nan=True
    )


# ============================================================
# 3. VERIFY PREREQUISITES
# ============================================================

def verify_prerequisites():

    verify_policy()

    policy_summary = read_json(
        NORMALIZATION_POLICY_FREEZE_SUMMARY_PATH
    )

    image_summary = read_json(
        BODY_SCALE_SUMMARY_PATH
    )

    world_summary = read_json(
        WORLD_NORMALIZATION_SUMMARY_PATH
    )

    assert policy_summary[
        "normalization_configuration_frozen"
    ]

    assert image_summary[
        "body_scale_normalization_validation_passed"
    ]

    assert world_summary[
        "world_normalization_validation_passed"
    ]

    assert world_summary[
        "ready_for_reliability_masking"
    ]

    assert world_summary[
        "source_availability_matches_frozen_policy"
    ]

    assert policy_summary[
        "visibility_threshold"
    ] == VISIBILITY_THRESHOLD

    assert policy_summary[
        "presence_threshold"
    ] == PRESENCE_THRESHOLD

    assert policy_summary[
        "image_minimum_torso_scale"
    ] == IMAGE_MINIMUM_SCALE

    assert policy_summary[
        "world_minimum_torso_scale"
    ] == WORLD_MINIMUM_SCALE

    for summary in [
        image_summary,
        world_summary
    ]:

        assert summary[
            "validation_feature_values_analyzed"
        ] == 0

        assert summary[
            "test_feature_values_analyzed"
        ] == 0

    print("Prerequisite verification: PASSED")

    return policy_summary


# ============================================================
# 4. INDEPENDENT RELIABILITY MASK
# ============================================================

def calculate_expected_reliability(landmarks):

    landmarks = np.asarray(
        landmarks,
        dtype=np.float64
    )

    assert landmarks.shape == (33, 5)

    finite = np.isfinite(
        landmarks
    ).all(axis=1)

    visibility = landmarks[:, 3]

    presence = landmarks[:, 4]

    valid_confidence = (

        (visibility >= 0.0)

        & (visibility <= 1.0)

        & (presence >= 0.0)

        & (presence <= 1.0)
    )

    return (

        finite

        & valid_confidence

        & (visibility >= VISIBILITY_THRESHOLD)

        & (presence >= PRESENCE_THRESHOLD)
    )


# ============================================================
# 5. INDEPENDENT EXPECTED NORMALIZATION
# ============================================================

def calculate_expected_geometry(
    landmarks,
    source,
    width=None,
    height=None
):

    reliability = calculate_expected_reliability(
        landmarks
    )

    coordinates = np.asarray(
        landmarks[:, :3],
        dtype=np.float64
    ).copy()

    expected = np.full(
        (33, 3),
        np.nan,
        dtype=np.float64
    )

    empty_mask = np.zeros(
        33,
        dtype=bool
    )

    if source == "image":

        assert np.isfinite(width)

        assert np.isfinite(height)

        assert width > 0

        assert height > 0

        coordinates[:, 1] *= height / width

        dimensions = 2

        minimum_scale = IMAGE_MINIMUM_SCALE

    elif source == "world":

        dimensions = 3

        minimum_scale = WORLD_MINIMUM_SCALE

    else:

        raise ValueError(
            f"Unknown source: {source}"
        )

    if not reliability[ANCHOR_INDICES].all():

        return {
            "reliability_mask": reliability,
            "coordinate_mask": empty_mask,
            "normalization_valid": False,
            "coordinates": expected
        }

    hip_center = coordinates[
        HIP_INDICES
    ].mean(axis=0)

    shoulder_center = coordinates[
        SHOULDER_INDICES
    ].mean(axis=0)

    scale = np.linalg.norm(

        shoulder_center[:dimensions]

        - hip_center[:dimensions]
    )

    if (

        not np.isfinite(scale)

        or scale <= EPSILON

        or scale < minimum_scale
    ):

        return {
            "reliability_mask": reliability,
            "coordinate_mask": empty_mask,
            "normalization_valid": False,
            "coordinates": expected
        }

    with np.errstate(
        over="ignore",
        invalid="ignore"
    ):

        expected[reliability] = (

            coordinates[reliability]

            - hip_center

        ) / scale

    coordinate_mask = (

        reliability

        & np.isfinite(
            expected
        ).all(axis=1)
    )

    eligible = bool(
        coordinate_mask[ANCHOR_INDICES].all()
    )

    if not eligible:

        coordinate_mask[:] = False

    expected[~coordinate_mask] = np.nan

    return {

        "reliability_mask": reliability,

        "coordinate_mask": coordinate_mask,

        "normalization_valid": eligible,

        "coordinates": expected
    }


# ============================================================
# 6. VERIFY A SINGLE REPRESENTATION
# ============================================================

def verify_masks(
    original,
    result,
    source,
    width=None,
    height=None
):

    expected = calculate_expected_geometry(

        original,

        source,

        width,

        height
    )

    reliability = result["reliability_mask"]

    coordinate_mask = result["coordinate_mask"]

    normalized = result["landmarks"]

    assert normalized.shape == (33, 5)

    assert reliability.shape == (33,)

    assert coordinate_mask.shape == (33,)

    assert reliability.dtype == np.dtype(bool)

    assert coordinate_mask.dtype == np.dtype(bool)

    # Compare against independently calculated masks.

    assert np.array_equal(

        reliability,

        expected["reliability_mask"]
    ), "Reliability mask mismatch"

    assert np.array_equal(

        coordinate_mask,

        expected["coordinate_mask"]
    ), "Coordinate mask mismatch"

    assert bool(
        result["normalization_valid"]
    ) == expected[
        "normalization_valid"
    ], "Source eligibility mismatch"

    # Normalized availability cannot exceed
    # original landmark reliability.

    assert not (

        coordinate_mask & ~reliability

    ).any()

    # Every available coordinate must be finite.

    assert np.isfinite(

        normalized[coordinate_mask, :3]

    ).all()

    # Every unavailable coordinate must be NaN.

    assert np.isnan(

        normalized[~coordinate_mask, :3]

    ).all()

    # Preserve visibility and presence.

    assert np.array_equal(

        normalized[:, 3:],

        original[:, 3:],

        equal_nan=True
    )

    # Independently verify coordinate values.

    assert_close(

        normalized[:, :3],

        expected["coordinates"]
    )

    if not result["normalization_valid"]:

        assert not coordinate_mask.any()

    else:

        assert coordinate_mask[
            ANCHOR_INDICES
        ].all()

    return True


# ============================================================
# 7. SYNTHETIC TESTS
# ============================================================

def run_synthetic_tests(normalizer):

    base = create_synthetic_world_landmarks()

    base[:, 3:] = 0.9

    results = {}

    def check(name, landmarks, source):

        original = landmarks.copy()

        if source == "image":

            result = normalizer.normalize_image(

                landmarks,

                640,

                480
            )

            verify_masks(

                original,

                result,

                "image",

                640,

                480
            )

        else:

            result = normalizer.normalize_world(
                landmarks
            )

            verify_masks(

                original,

                result,

                "world"
            )

        assert np.array_equal(

            original,

            landmarks,

            equal_nan=True
        )

        results[
            f"{source}_{name}"
        ] = True

        return result

    for source in ["image", "world"]:

        # 1. All landmarks reliable.

        result = check(
            "all_landmarks_reliable",
            base.copy(),
            source
        )

        assert result[
            "coordinate_mask"
        ].sum() == 33

        # 2. Visibility below threshold.

        sample = base.copy()

        sample[15, 3] = 0.49

        result = check(
            "low_visibility",
            sample,
            source
        )

        assert not result[
            "reliability_mask"
        ][15]

        # 3. Presence below threshold.

        sample = base.copy()

        sample[16, 4] = 0.49

        check(
            "low_presence",
            sample,
            source
        )

        # 4. Exact confidence threshold.

        sample = base.copy()

        sample[15, 3:] = 0.5

        result = check(
            "confidence_threshold_boundary",
            sample,
            source
        )

        assert result[
            "reliability_mask"
        ][15]

        # 5. Invalid negative confidence.

        sample = base.copy()

        sample[15, 3] = -0.1

        check(
            "negative_confidence",
            sample,
            source
        )

        # 6. Confidence greater than one.

        sample = base.copy()

        sample[15, 4] = 1.1

        check(
            "confidence_above_one",
            sample,
            source
        )

        # 7. NaN coordinate.

        sample = base.copy()

        sample[15, 0] = np.nan

        check(
            "nan_coordinate",
            sample,
            source
        )

        # 8. Infinite coordinate.

        sample = base.copy()

        sample[15, 2] = np.inf

        check(
            "infinite_coordinate",
            sample,
            source
        )

        # 9. NaN confidence.

        sample = base.copy()

        sample[15, 3] = np.nan

        check(
            "nan_confidence",
            sample,
            source
        )

        # 10. Unreliable hip anchor.

        sample = base.copy()

        sample[23, 3] = 0.1

        result = check(
            "unreliable_hip",
            sample,
            source
        )

        assert not result[
            "normalization_valid"
        ]

        assert result[
            "reliability_mask"
        ].sum() == 32

        assert result[
            "coordinate_mask"
        ].sum() == 0

        # 11. Unreliable shoulder anchor.

        sample = base.copy()

        sample[11, 4] = 0.1

        check(
            "unreliable_shoulder",
            sample,
            source
        )

        # 12. Small torso scale.

        sample = base.copy()

        sample[:, :3] *= 0.001

        result = check(
            "small_torso_scale",
            sample,
            source
        )

        assert result[
            "reliability_mask"
        ].sum() == 33

        assert result[
            "coordinate_mask"
        ].sum() == 0

        # 13. All landmarks unreliable.

        sample = base.copy()

        sample[:, 3:] = 0.1

        result = check(
            "all_landmarks_unreliable",
            sample,
            source
        )

        assert not result[
            "reliability_mask"
        ].any()

        # 14. Reliable zero-valued coordinate.

        sample = base.copy()

        sample[15, :3] = [0.0, 0.0, 0.0]

        result = check(
            "valid_zero_coordinate",
            sample,
            source
        )

        assert result[
            "coordinate_mask"
        ][15]

        # 15. Multiple unreliable joints.

        sample = base.copy()

        sample[[13, 15, 27], 3] = 0.1

        result = check(
            "multiple_unreliable_joints",
            sample,
            source
        )

        assert result[
            "coordinate_mask"
        ].sum() == 30

    return results


# ============================================================
# 8. TRAINING DATA MASK VALIDATION
# ============================================================

def validate_training_masks(
    normalizer,
    image_df,
    image_array,
    world_array
):

    total = len(image_df)

    records = []

    mask_arrays = {

        "image_reliability":
            np.zeros((total, 33), dtype=bool),

        "image_coordinates":
            np.zeros((total, 33), dtype=bool),

        "world_reliability":
            np.zeros((total, 33), dtype=bool),

        "world_coordinates":
            np.zeros((total, 33), dtype=bool)
    }

    for index in tqdm(

        range(total),

        desc="Validating reliability masks"
    ):

        row = image_df.iloc[index]

        width = float(row["width"])

        height = float(row["height"])

        image_original = image_array[index]

        world_original = world_array[index]

        image_result = normalizer.normalize_image(

            image_original,

            width,

            height
        )

        world_result = normalizer.normalize_world(
            world_original
        )

        verify_masks(

            image_original,

            image_result,

            "image",

            width,

            height
        )

        verify_masks(

            world_original,

            world_result,

            "world"
        )

        ir = image_result[
            "reliability_mask"
        ]

        ic = image_result[
            "coordinate_mask"
        ]

        wr = world_result[
            "reliability_mask"
        ]

        wc = world_result[
            "coordinate_mask"
        ]

        mask_arrays[
            "image_reliability"
        ][index] = ir

        mask_arrays[
            "image_coordinates"
        ][index] = ic

        mask_arrays[
            "world_reliability"
        ][index] = wr

        mask_arrays[
            "world_coordinates"
        ][index] = wc

        record = {

            "sha256": row["sha256"],

            "image_path": row["image_path"],

            "similarity_group_id":
                row["similarity_group_id"],

            "split": row["split"],

            "image_normalization_valid":
                image_result[
                    "normalization_valid"
                ],

            "world_normalization_valid":
                world_result[
                    "normalization_valid"
                ],

            "image_reliable_landmarks":
                int(ir.sum()),

            "world_reliable_landmarks":
                int(wr.sum()),

            "image_available_landmarks":
                int(ic.sum()),

            "world_available_landmarks":
                int(wc.sum()),

            "image_missing_landmarks":
                int((~ic).sum()),

            "world_missing_landmarks":
                int((~wc).sum()),

            "image_available_core_joints":
                int(
                    ic[NORMALIZATION_CORE_JOINTS].sum()
                ),

            "world_available_core_joints":
                int(
                    wc[NORMALIZATION_CORE_JOINTS].sum()
                ),

            "image_world_reliability_agreement":
                bool(np.array_equal(ir, wr)),

            "image_world_coordinate_agreement":
                bool(np.array_equal(ic, wc)),

            "image_normalization_reason":
                image_result["reason"],

            "world_normalization_reason":
                world_result["reason"],

            "independent_mask_verification_passed":
                True
        }

        records.append(record)

    return pd.DataFrame(records), mask_arrays


# ============================================================
# 9. LANDMARK-LEVEL STATISTICS
# ============================================================

def create_landmark_statistics(mask_arrays):

    records = []

    for index, name in enumerate(
        POSE_LANDMARK_NAMES
    ):

        record = {

            "landmark_index": index,

            "landmark_name": name,

            "is_core_joint":
                index in NORMALIZATION_CORE_JOINTS,

            "is_normalization_anchor":
                index in ANCHOR_INDICES
        }

        for key, array in mask_arrays.items():

            count = int(
                array[:, index].sum()
            )

            record[f"{key}_count"] = count

            record[f"{key}_percentage"] = (

                100.0 * count / len(array)
            )

        records.append(record)

    report = pd.DataFrame(records)

    report.to_csv(

        RELIABILITY_MASK_LANDMARK_REPORT_PATH,

        index=False
    )

    return report


# ============================================================
# 10. ASANA-LEVEL STATISTICS
# ============================================================

def create_class_statistics(validation):

    asana_manifest = pd.read_csv(

        ASANA_MANIFEST_PATH,

        usecols=[
            "sha256",
            "asana_name"
        ]
    )

    assert asana_manifest[
        "sha256"
    ].is_unique

    merged = validation.merge(

        asana_manifest,

        on="sha256",

        how="left",

        validate="one_to_one"
    )

    assert len(merged) == len(validation)

    # Unlabelled records remain in the audit.

    merged["asana_name"] = merged[
        "asana_name"
    ].fillna("Unlabelled")

    records = []

    for asana, group in merged.groupby(
        "asana_name"
    ):

        total = len(group)

        image_valid = group[
            "image_normalization_valid"
        ]

        world_valid = group[
            "world_normalization_valid"
        ]

        records.append({

            "asana_name": asana,

            "training_images": total,

            "image_eligible_images":
                int(image_valid.sum()),

            "world_eligible_images":
                int(world_valid.sum()),

            "image_coverage_percentage":
                100.0 * image_valid.mean(),

            "world_coverage_percentage":
                100.0 * world_valid.mean(),

            "mean_image_reliable_landmarks":
                group[
                    "image_reliable_landmarks"
                ].mean(),

            "mean_world_reliable_landmarks":
                group[
                    "world_reliable_landmarks"
                ].mean(),

            "mean_image_available_landmarks":
                group[
                    "image_available_landmarks"
                ].mean(),

            "mean_world_available_landmarks":
                group[
                    "world_available_landmarks"
                ].mean(),

            "mean_image_available_core_joints":
                group[
                    "image_available_core_joints"
                ].mean(),

            "mean_world_available_core_joints":
                group[
                    "world_available_core_joints"
                ].mean(),

            "neither_source_available":
                int(
                    (~image_valid & ~world_valid).sum()
                )
        })

    report = pd.DataFrame(records)

    report.to_csv(

        RELIABILITY_MASK_CLASS_REPORT_PATH,

        index=False
    )

    return report


# ============================================================
# 11. LANDMARK AVAILABILITY VISUALIZATION
# ============================================================

def plot_landmark_availability(report):

    positions = np.arange(len(report))

    fig, ax = plt.subplots(
        figsize=(12, 12)
    )

    ax.barh(

        positions - 0.18,

        report[
            "image_coordinates_percentage"
        ],

        height=0.35,

        label="Image coordinates"
    )

    ax.barh(

        positions + 0.18,

        report[
            "world_coordinates_percentage"
        ],

        height=0.35,

        label="World coordinates"
    )

    ax.set_yticks(positions)

    ax.set_yticklabels(
        report["landmark_name"]
    )

    ax.invert_yaxis()

    ax.set_xlim(0, 100)

    ax.set_xlabel(
        "Available normalized coordinates (%)"
    )

    ax.set_title(
        "Training Landmark Availability"
    )

    ax.legend()

    ax.grid(
        axis="x",
        alpha=0.2
    )

    fig.tight_layout()

    fig.savefig(

        RELIABILITY_MASK_FIGURES_DIR /

        "landmark_coordinate_availability.png",

        dpi=160,

        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 12. RELIABLE LANDMARK COUNT DISTRIBUTION
# ============================================================

def plot_landmark_count_distribution(validation):

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    bins = np.arange(-0.5, 34.5, 1)

    ax.hist(

        validation[
            "image_available_landmarks"
        ],

        bins=bins,

        histtype="step",

        linewidth=2,

        label="Image coordinates"
    )

    ax.hist(

        validation[
            "world_available_landmarks"
        ],

        bins=bins,

        histtype="step",

        linewidth=2,

        label="World coordinates"
    )

    ax.set_xlabel(
        "Available landmarks per image"
    )

    ax.set_ylabel(
        "Training images"
    )

    ax.set_title(
        "Normalized Landmark Count Distribution"
    )

    ax.set_xticks(
        np.arange(0, 34, 3)
    )

    ax.legend()

    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(

        RELIABILITY_MASK_FIGURES_DIR /

        "available_landmark_count_distribution.png",

        dpi=160,

        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 13. CLASS-LEVEL VISUALIZATION
# ============================================================

def plot_class_availability(report):

    positions = np.arange(len(report))

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    ax.barh(

        positions - 0.18,

        report[
            "mean_image_available_landmarks"
        ],

        height=0.35,

        label="Image coordinates"
    )

    ax.barh(

        positions + 0.18,

        report[
            "mean_world_available_landmarks"
        ],

        height=0.35,

        label="World coordinates"
    )

    ax.set_yticks(positions)

    ax.set_yticklabels(
        report["asana_name"]
    )

    ax.invert_yaxis()

    ax.set_xlim(0, 33)

    ax.set_xlabel(
        "Mean available landmarks"
    )

    ax.set_title(
        "Landmark Availability by Asana"
    )

    ax.legend()

    ax.grid(
        axis="x",
        alpha=0.2
    )

    fig.tight_layout()

    fig.savefig(

        RELIABILITY_MASK_FIGURES_DIR /

        "asana_landmark_availability.png",

        dpi=160,

        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 14. MASK HEATMAP
# ============================================================

def plot_mask_heatmap(mask_arrays):

    rng = np.random.default_rng(42)

    total = len(
        mask_arrays["image_reliability"]
    )

    selected = rng.choice(

        total,

        size=min(100, total),

        replace=False
    )

    keys = [

        "image_reliability",

        "image_coordinates",

        "world_reliability",

        "world_coordinates"
    ]

    titles = [

        "Image reliability",

        "Image coordinate availability",

        "World reliability",

        "World coordinate availability"
    ]

    fig, axes = plt.subplots(

        2,

        2,

        figsize=(16, 10)
    )

    for ax, key, title in zip(

        axes.ravel(),

        keys,

        titles
    ):

        ax.imshow(

            mask_arrays[key][selected],

            aspect="auto",

            interpolation="nearest",

            cmap="RdYlGn",

            vmin=0,

            vmax=1
        )

        ax.set_title(title)

        ax.set_xlabel(
            "MediaPipe landmark index"
        )

        ax.set_ylabel(
            "Sampled training images"
        )

    fig.suptitle(

        "Reliability Mask Comparison: "
        "Green = Available, Red = Unavailable"
    )

    fig.tight_layout()

    fig.savefig(

        RELIABILITY_MASK_FIGURES_DIR /

        "reliability_mask_heatmap.png",

        dpi=160,

        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

def create_summary(
    validation,
    mask_arrays,
    synthetic_tests,
    class_report,
    policy_summary
):

    total = len(validation)

    image_valid = validation[
        "image_normalization_valid"
    ].to_numpy(dtype=bool)

    world_valid = validation[
        "world_normalization_valid"
    ].to_numpy(dtype=bool)

    ir = mask_arrays["image_reliability"]

    wr = mask_arrays["world_reliability"]

    ic = mask_arrays["image_coordinates"]

    wc = mask_arrays["world_coordinates"]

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

    expected_availability = {

        "both_sources_eligible":
            policy_summary["both_sources_eligible"],

        "image_only_eligible":
            policy_summary["image_eligible_training_images"]
            - policy_summary["both_sources_eligible"],

        "world_only_eligible":
            policy_summary["world_eligible_training_images"]
            - policy_summary["both_sources_eligible"],

        "neither_source_eligible":
            policy_summary["neither_source_eligible"],

        "at_least_one_source_eligible":
            policy_summary["at_least_one_source_eligible"]
    }

    availability_matches = (

        availability == expected_availability
    )

    labelled_classes = class_report.loc[

        class_report["asana_name"].ne(
            "Unlabelled"
        )
    ]

    all_classes_retained = bool(

        len(labelled_classes) == 10

        and (
            labelled_classes[
                "image_eligible_images"
            ] > 0
        ).all()

        and (
            labelled_classes[
                "world_eligible_images"
            ] > 0
        ).all()
    )

    passed = bool(

        all(synthetic_tests.values())

        and availability_matches

        and all_classes_retained

        and validation[
            "independent_mask_verification_passed"
        ].all()

        and np.array_equal(ir, wr)

        and int(image_valid.sum()) == policy_summary[
            "image_eligible_training_images"
        ]

        and int(world_valid.sum()) == policy_summary[
            "world_eligible_training_images"
        ]
    )

    summary = {

        "phase": "7.7",

        "analysis_partition": "train",

        "training_images": total,

        "representations_verified":
            total * 2,

        "landmarks_per_representation": 33,

        "landmark_instances_per_source":
            total * 33,

        "synthetic_tests_completed":
            len(synthetic_tests),

        "synthetic_tests_passed":
            sum(synthetic_tests.values()),

        "synthetic_test_results":
            synthetic_tests,

        "visibility_threshold":
            VISIBILITY_THRESHOLD,

        "presence_threshold":
            PRESENCE_THRESHOLD,

        "image_reliable_landmark_instances":
            int(ir.sum()),

        "world_reliable_landmark_instances":
            int(wr.sum()),

        "image_available_landmark_instances":
            int(ic.sum()),

        "world_available_landmark_instances":
            int(wc.sum()),

        "image_missing_landmark_instances":
            int((~ic).sum()),

        "world_missing_landmark_instances":
            int((~wc).sum()),

        "image_available_coordinate_percentage":
            float(100.0 * ic.mean()),

        "world_available_coordinate_percentage":
            float(100.0 * wc.mean()),

        "image_reliable_but_unavailable_landmarks":
            int((ir & ~ic).sum()),

        "world_reliable_but_unavailable_landmarks":
            int((wr & ~wc).sum()),

        "image_world_reliability_mask_disagreements":
            int((ir != wr).sum()),

        "image_world_coordinate_mask_disagreements":
            int((ic != wc).sum()),

        "image_all_33_landmarks_available":
            int(ic.all(axis=1).sum()),

        "world_all_33_landmarks_available":
            int(wc.all(axis=1).sum()),

        "image_all_12_core_joints_available":
            int(
                ic[
                    :,
                    NORMALIZATION_CORE_JOINTS
                ].all(axis=1).sum()
            ),

        "world_all_12_core_joints_available":
            int(
                wc[
                    :,
                    NORMALIZATION_CORE_JOINTS
                ].all(axis=1).sum()
            ),

        "image_normalization_valid":
            int(image_valid.sum()),

        "world_normalization_valid":
            int(world_valid.sum()),

        "source_availability_matches_frozen_policy":
            availability_matches,

        "asana_classes_retained":
            len(labelled_classes),

        "all_asana_classes_retained":
            all_classes_retained,

        "independent_mask_verification_passed":
            bool(
                validation[
                    "independent_mask_verification_passed"
                ].all()
            ),

        "confidence_preservation_verified": True,

        "unavailable_coordinates_are_nan": True,

        "available_coordinates_are_finite": True,

        "coordinate_mask_subset_of_reliability_mask":
            True,

        "normalization_configuration_changed":
            False,

        "imputation_applied": False,

        "validation_feature_values_analyzed": 0,

        "test_feature_values_analyzed": 0,

        "raw_images_modified": 0,

        "baseline_landmarks_modified": 0,

        "recovered_landmarks_merged": False,

        "images_removed_from_primary_dataset": 0,

        "anatomical_accuracy_established": False,

        "reliability_mask_validation_passed":
            passed,

        "ready_for_normalized_dataset_generation":
            passed
    }

    summary.update(availability)

    return summary


# ============================================================
# 16. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 7.7: LANDMARK RELIABILITY MASKING"
    )

    print("=" * 70)

    policy_summary = verify_prerequisites()

    RELIABILITY_MASK_FIGURES_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    normalizer = LandmarkNormalizer()

    # Synthetic tests.

    synthetic_tests = run_synthetic_tests(
        normalizer
    )

    print("\nSYNTHETIC TEST RESULTS")

    for name, passed in synthetic_tests.items():

        print(

            f"{name:50s}"

            f"{'PASSED' if passed else 'FAILED'}"
        )

    assert all(
        synthetic_tests.values()
    )

    # Training data only.

    (
        image_df,
        image_array,
        world_array
    ) = load_training_landmarks()

    assert len(image_df) == policy_summary[
        "training_images_analyzed"
    ]

    assert image_df["split"].eq("train").all()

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

    validation, mask_arrays = (

        validate_training_masks(

            normalizer,

            image_df,

            image_array,

            world_array
        )
    )

    assert len(validation) == len(image_df)

    assert validation["sha256"].is_unique

    validation.to_csv(

        RELIABILITY_MASK_VALIDATION_PATH,

        index=False
    )

    landmark_report = create_landmark_statistics(
        mask_arrays
    )

    class_report = create_class_statistics(
        validation
    )

    plot_landmark_availability(
        landmark_report
    )

    plot_landmark_count_distribution(
        validation
    )

    plot_class_availability(
        class_report
    )

    plot_mask_heatmap(
        mask_arrays
    )

    # Confirm frozen policy integrity.

    verify_policy()

    summary = create_summary(

        validation,

        mask_arrays,

        synthetic_tests,

        class_report,

        policy_summary
    )

    RELIABILITY_MASK_SUMMARY_PATH.write_text(

        json.dumps(

            summary,

            indent=4,

            allow_nan=False
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("RELIABILITY MASK SUMMARY")

    print("=" * 70)

    print(

        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nREPORTS SAVED")

    print(RELIABILITY_MASK_SUMMARY_PATH)

    print(RELIABILITY_MASK_VALIDATION_PATH)

    print(RELIABILITY_MASK_LANDMARK_REPORT_PATH)

    print(RELIABILITY_MASK_CLASS_REPORT_PATH)

    print(RELIABILITY_MASK_FIGURES_DIR)

    if not summary[
        "reliability_mask_validation_passed"
    ]:

        raise RuntimeError(

            "Reliability masking validation failed. "
            "Inspect the reports before proceeding."
        )

    print(
        "\nPHASE 7.7 COMPLETED SUCCESSFULLY"
    )

    print(
        "READY FOR PHASE 7.8: "
        "NORMALIZED DATASET GENERATION"
    )


if __name__ == "__main__":

    main()