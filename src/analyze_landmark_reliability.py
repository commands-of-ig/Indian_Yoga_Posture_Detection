"""
Phase 7.2: Landmark Reliability Analysis

Objectives:
1. Verify explicit landmark feature names.
2. Analyze image and world landmark attributes.
3. Evaluate confidence threshold sensitivity.
4. Assess normalization anchor availability.
5. Analyze torso-scale distributions.
6. Examine class-dependent landmark reliability.
7. Preserve original datasets and split assignments.

All feature-value analysis is restricted to training.
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    BASELINE_IMAGE_LANDMARK_PATH,
    BASELINE_WORLD_LANDMARK_PATH,
    FINAL_LANDMARK_POLICY_PATH,
    LANDMARK_SCHEMA_REPORT_PATH,
    ASANA_MANIFEST_PATH,
    POSE_LANDMARK_NAMES,
    POSE_LANDMARK_ATTRIBUTES,
    NORMALIZATION_CORE_JOINTS,
    NORMALIZATION_ANCHOR_INDICES,
    NORMALIZATION_VISIBILITY_THRESHOLD,
    NORMALIZATION_PRESENCE_THRESHOLD,
    NORMALIZATION_EPSILON,
    RELIABILITY_ANALYSIS_THRESHOLDS,
    NORMALIZATION_FIGURES_DIR,
    LANDMARK_RELIABILITY_REPORT_PATH,
    LANDMARK_RELIABILITY_SUMMARY_PATH,
    LANDMARK_THRESHOLD_REPORT_PATH,
    LANDMARK_ATTRIBUTE_REPORT_PATH,
    LANDMARK_IMAGE_RELIABILITY_PATH,
    LANDMARK_ANCHOR_REPORT_PATH,
    LANDMARK_CLASS_RELIABILITY_PATH
)


# ============================================================
# CONFIGURATION
# ============================================================

sns.set_theme(style="whitegrid")

CORE_INDICES = np.array(
    NORMALIZATION_CORE_JOINTS,
    dtype=int
)

ANCHOR_INDICES = np.array(
    NORMALIZATION_ANCHOR_INDICES,
    dtype=int
)


# ============================================================
# VERIFY PHASE PREREQUISITES
# ============================================================

def verify_prerequisites():

    policy = json.loads(
        FINAL_LANDMARK_POLICY_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    schema = json.loads(
        LANDMARK_SCHEMA_REPORT_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    assert policy[
        "primary_dataset_policy_frozen"
    ]

    assert policy[
        "ready_for_landmark_normalization"
    ]

    assert not policy[
        "selection_rules"
    ]["merge_recovered_landmarks"]

    assert schema[
        "schema_inspection_completed"
    ]

    assert len(POSE_LANDMARK_NAMES) == 33

    assert len(POSE_LANDMARK_ATTRIBUTES) == 5

    return policy


# ============================================================
# EXPLICIT FEATURE SCHEMA
# ============================================================

def expected_feature_columns(prefix):

    return [

        f"{prefix}_{landmark}_{attribute}"

        for landmark in POSE_LANDMARK_NAMES

        for attribute in POSE_LANDMARK_ATTRIBUTES
    ]


def verify_feature_schema(df, prefix):

    expected = expected_feature_columns(
        prefix
    )

    actual = [

        column

        for column in df.columns

        if column.startswith(
            f"{prefix}_"
        )
    ]

    missing = sorted(
        set(expected) - set(actual)
    )

    unexpected = sorted(
        set(actual) - set(expected)
    )

    assert not missing, (
        f"Missing columns: {missing}"
    )

    assert not unexpected, (
        f"Unexpected columns: {unexpected}"
    )

    assert len(actual) == 165

    assert len(set(actual)) == 165

    return expected


# ============================================================
# LOAD TRAINING DATA
# ============================================================

def load_training_data(policy):

    image_df = pd.read_csv(

        BASELINE_IMAGE_LANDMARK_PATH,

        dtype={"sha256": "string"}
    )

    world_df = pd.read_csv(

        BASELINE_WORLD_LANDMARK_PATH,

        dtype={"sha256": "string"}
    )

    assert image_df["sha256"].is_unique

    assert world_df["sha256"].is_unique

    image_features = verify_feature_schema(
        image_df,
        "lm"
    )

    world_features = verify_feature_schema(
        world_df,
        "world"
    )

    # Restrict all feature analysis to training.

    image_train = (

        image_df.loc[
            image_df["split"].eq("train")
        ]

        .sort_values("sha256")

        .reset_index(drop=True)
    )

    world_train = (

        world_df.loc[
            world_df["split"].eq("train")
        ]

        .sort_values("sha256")

        .reset_index(drop=True)
    )

    expected_count = policy[
        "primary_split_distribution"
    ]["train"]

    assert len(image_train) == expected_count

    assert len(world_train) == expected_count

    assert image_train["sha256"].equals(
        world_train["sha256"]
    )

    assert image_train[
        "similarity_group_id"
    ].equals(

        world_train[
            "similarity_group_id"
        ]
    )

    assert image_train["width"].gt(0).all()

    assert image_train["height"].gt(0).all()

    image_array = (

        image_train[image_features]

        .to_numpy(dtype=np.float64)

        .reshape(-1, 33, 5)
    )

    world_array = (

        world_train[world_features]

        .to_numpy(dtype=np.float64)

        .reshape(-1, 33, 5)
    )

    return (
        image_train,
        world_train,
        image_array,
        world_array
    )


# ============================================================
# LANDMARK RELIABILITY MASK
# ============================================================

def reliability_mask(

    landmarks,

    visibility_threshold=0.5,

    presence_threshold=0.5
):

    finite = np.isfinite(
        landmarks
    ).all(axis=2)

    visibility = landmarks[:, :, 3]

    presence = landmarks[:, :, 4]

    valid_confidence = (

        (visibility >= 0.0)

        & (visibility <= 1.0)

        & (presence >= 0.0)

        & (presence <= 1.0)
    )

    return (

        finite

        & valid_confidence

        & (
            visibility >=
            visibility_threshold
        )

        & (
            presence >=
            presence_threshold
        )
    )


# ============================================================
# ATTRIBUTE STATISTICS
# ============================================================

def analyze_attributes(
    landmarks,
    source
):

    records = []

    for index, attribute in enumerate(
        POSE_LANDMARK_ATTRIBUTES
    ):

        values = landmarks[
            :, :, index
        ].ravel()

        finite = values[
            np.isfinite(values)
        ]

        assert len(finite) > 0

        records.append({

            "source": source,

            "attribute": attribute,

            "total_values": len(values),

            "nonfinite_values": int(
                (~np.isfinite(values)).sum()
            ),

            "minimum": float(
                finite.min()
            ),

            "maximum": float(
                finite.max()
            ),

            "mean": float(
                finite.mean()
            ),

            "median": float(
                np.median(finite)
            ),

            "standard_deviation": float(
                finite.std()
            ),

            "percentile_01": float(
                np.percentile(finite, 1)
            ),

            "percentile_99": float(
                np.percentile(finite, 99)
            ),

            "values_below_zero": int(
                (finite < 0).sum()
            ),

            "values_above_one": int(
                (finite > 1).sum()
            )
        })

    return pd.DataFrame(records)


# ============================================================
# INDIVIDUAL LANDMARK RELIABILITY
# ============================================================

def analyze_landmark_reliability(

    landmarks,

    mask,

    source
):

    records = []

    total_images = len(landmarks)

    for index, name in enumerate(
        POSE_LANDMARK_NAMES
    ):

        reliable_count = int(
            mask[:, index].sum()
        )

        records.append({

            "source": source,

            "landmark_index": index,

            "landmark_name": name,

            "is_core_joint": (
                index in CORE_INDICES
            ),

            "is_normalization_anchor": (
                index in ANCHOR_INDICES
            ),

            "total_images": total_images,

            "reliable_images": reliable_count,

            "unreliable_images": (
                total_images - reliable_count
            ),

            "reliable_percentage": round(

                100.0 * reliable_count /
                total_images,

                4
            ),

            "mean_visibility": float(
                landmarks[:, index, 3].mean()
            ),

            "mean_presence": float(
                landmarks[:, index, 4].mean()
            )
        })

    return pd.DataFrame(records)


# ============================================================
# CONFIDENCE THRESHOLD SENSITIVITY
# ============================================================

def analyze_thresholds(
    landmarks,
    source
):

    records = []

    for threshold in (
        RELIABILITY_ANALYSIS_THRESHOLDS
    ):

        mask = reliability_mask(

            landmarks,

            visibility_threshold=threshold,

            presence_threshold=threshold
        )

        core_mask = mask[
            :, CORE_INDICES
        ]

        anchor_mask = mask[
            :, ANCHOR_INDICES
        ]

        records.append({

            "source": source,

            "threshold": threshold,

            "training_images": len(mask),

            "reliable_landmarks": int(
                mask.sum()
            ),

            "overall_reliability_percentage":
                round(
                    100.0 * mask.mean(),
                    4
                ),

            "core_reliability_percentage":
                round(
                    100.0 * core_mask.mean(),
                    4
                ),

            "mean_reliable_landmarks":
                float(
                    mask.sum(axis=1).mean()
                ),

            "all_33_landmarks_reliable":
                int(
                    mask.all(axis=1).sum()
                ),

            "all_12_core_joints_reliable":
                int(
                    core_mask.all(axis=1).sum()
                ),

            "all_4_anchors_reliable":
                int(
                    anchor_mask.all(axis=1).sum()
                ),

            "anchor_availability_percentage":
                round(

                    100.0 *
                    anchor_mask.all(axis=1).mean(),

                    4
                )
        })

    return pd.DataFrame(records)


# ============================================================
# ASPECT-RATIO-AWARE IMAGE COORDINATES
# ============================================================

def image_geometry(
    landmarks,
    image_df
):

    coordinates = landmarks[
        :, :, :3
    ].copy()

    width = image_df[
        "width"
    ].to_numpy(dtype=np.float64)

    height = image_df[
        "height"
    ].to_numpy(dtype=np.float64)

    # x and z use the image-width scale.
    # y uses the image-height scale.
    #
    # Express all three in image-width units.

    coordinates[:, :, 1] *= (

        height / width

    )[:, None]

    return coordinates


# ============================================================
# NORMALIZATION ANCHOR ANALYSIS
# ============================================================

def analyze_anchors(

    coordinates,

    mask,

    source,

    use_3d
):

    left_shoulder = coordinates[:, 11]

    right_shoulder = coordinates[:, 12]

    left_hip = coordinates[:, 23]

    right_hip = coordinates[:, 24]

    hip_center = (

        left_hip + right_hip

    ) / 2.0

    shoulder_center = (

        left_shoulder + right_shoulder

    ) / 2.0

    torso_vector = (

        shoulder_center - hip_center
    )

    if not use_3d:

        torso_vector = torso_vector[:, :2]

    torso_scale = np.linalg.norm(

        torso_vector,

        axis=1
    )

    hips_reliable = mask[
        :, [23, 24]
    ].all(axis=1)

    shoulders_reliable = mask[
        :, [11, 12]
    ].all(axis=1)

    anchors_reliable = (

        hips_reliable

        & shoulders_reliable
    )

    scale_valid = (

        np.isfinite(torso_scale)

        & (
            torso_scale >
            NORMALIZATION_EPSILON
        )
    )

    usable = (

        anchors_reliable

        & scale_valid
    )

    valid_scales = torso_scale[
        usable
    ]

    report = {

        "source": source,

        "geometry": (
            "3D" if use_3d else "2D"
        ),

        "training_images": len(mask),

        "both_hips_reliable": int(
            hips_reliable.sum()
        ),

        "both_shoulders_reliable": int(
            shoulders_reliable.sum()
        ),

        "all_four_anchors_reliable": int(
            anchors_reliable.sum()
        ),

        "numerically_valid_scales": int(
            scale_valid.sum()
        ),

        "usable_normalization_anchors": int(
            usable.sum()
        ),

        "usable_anchor_percentage": round(

            100.0 * usable.mean(),

            4
        ),

        "unusable_normalization_anchors": int(
            (~usable).sum()
        )
    }

    for name, percentile in [

        ("scale_minimum", 0),

        ("scale_percentile_01", 1),

        ("scale_percentile_05", 5),

        ("scale_median", 50),

        ("scale_percentile_95", 95),

        ("scale_percentile_99", 99),

        ("scale_maximum", 100)
    ]:

        report[name] = (

            float(
                np.percentile(
                    valid_scales,
                    percentile
                )
            )

            if len(valid_scales)

            else None
        )

    return (
        report,
        torso_scale,
        usable
    )


# ============================================================
# PER-IMAGE RELIABILITY
# ============================================================

def create_image_report(

    image_df,

    image_mask,

    world_mask,

    image_scale,

    world_scale,

    image_usable,

    world_usable
):

    report = image_df[

        [
            "sha256",
            "image_path",
            "similarity_group_id",
            "split",
            "width",
            "height"
        ]

    ].copy()

    report[
        "image_reliable_landmark_count"
    ] = image_mask.sum(axis=1)

    report[
        "world_reliable_landmark_count"
    ] = world_mask.sum(axis=1)

    report[
        "image_reliable_core_count"
    ] = image_mask[
        :, CORE_INDICES
    ].sum(axis=1)

    report[
        "world_reliable_core_count"
    ] = world_mask[
        :, CORE_INDICES
    ].sum(axis=1)

    report[
        "image_anchor_usable"
    ] = image_usable

    report[
        "world_anchor_usable"
    ] = world_usable

    report[
        "image_torso_scale_2d"
    ] = np.where(

        image_usable,

        image_scale,

        np.nan
    )

    report[
        "world_torso_scale_3d"
    ] = np.where(

        world_usable,

        world_scale,

        np.nan
    )

    report[
        "confidence_masks_agree"
    ] = (

        image_mask == world_mask

    ).all(axis=1)

    return report


# ============================================================
# CLASS-DEPENDENT RELIABILITY
# ============================================================

def analyze_class_reliability(
    image_report
):

    labels = pd.read_csv(

        ASANA_MANIFEST_PATH,

        usecols=[
            "sha256",
            "asana_name"
        ],

        dtype={"sha256": "string"}
    )

    assert labels["sha256"].is_unique

    merged = image_report.merge(

        labels,

        on="sha256",

        how="left",

        validate="one_to_one"
    )

    labeled = merged.dropna(
        subset=["asana_name"]
    )

    records = []

    for asana, group in labeled.groupby(
        "asana_name"
    ):

        records.append({

            "asana_name": asana,

            "training_images": len(group),

            "mean_reliable_image_landmarks":
                float(
                    group[
                        "image_reliable_landmark_count"
                    ].mean()
                ),

            "mean_reliable_world_landmarks":
                float(
                    group[
                        "world_reliable_landmark_count"
                    ].mean()
                ),

            "mean_reliable_image_core_joints":
                float(
                    group[
                        "image_reliable_core_count"
                    ].mean()
                ),

            "mean_reliable_world_core_joints":
                float(
                    group[
                        "world_reliable_core_count"
                    ].mean()
                ),

            "image_anchor_usable_percentage":
                round(

                    100.0 * group[
                        "image_anchor_usable"
                    ].mean(),

                    4
                ),

            "world_anchor_usable_percentage":
                round(

                    100.0 * group[
                        "world_anchor_usable"
                    ].mean(),

                    4
                )
        })

    return (

        pd.DataFrame(records),

        len(labeled),

        len(merged) - len(labeled)
    )


# ============================================================
# VISUALIZATION
# ============================================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(

        NORMALIZATION_FIGURES_DIR / filename,

        dpi=160,

        bbox_inches="tight"
    )

    plt.close()


def generate_figures(

    reliability_df,

    threshold_df,

    image_report,

    class_df
):

    # Figure 1: Individual landmark reliability

    plt.figure(figsize=(12, 13))

    sns.barplot(

        data=reliability_df,

        x="reliable_percentage",

        y="landmark_name",

        hue="source"
    )

    plt.xlim(0, 100)

    plt.title(
        "Training Landmark Reliability"
    )

    plt.xlabel("Reliable landmarks (%)")

    plt.ylabel("Anatomical landmark")

    save_figure(
        "landmark_reliability_distribution.png"
    )

    # Figure 2: Core joint reliability

    core_df = reliability_df[
        reliability_df["is_core_joint"]
    ]

    plt.figure(figsize=(12, 7))

    sns.barplot(

        data=core_df,

        x="reliable_percentage",

        y="landmark_name",

        hue="source"
    )

    plt.xlim(0, 100)

    plt.title(
        "Core Anatomical Joint Reliability"
    )

    save_figure(
        "core_joint_reliability.png"
    )

    # Figure 3: Threshold sensitivity

    plt.figure(figsize=(10, 6))

    sns.lineplot(

        data=threshold_df,

        x="threshold",

        y="overall_reliability_percentage",

        hue="source",

        marker="o"
    )

    plt.ylim(0, 100)

    plt.title(
        "Confidence Threshold Sensitivity"
    )

    save_figure(
        "confidence_threshold_sensitivity.png"
    )

    # Figure 4: Anchor availability

    plt.figure(figsize=(10, 6))

    sns.lineplot(

        data=threshold_df,

        x="threshold",

        y="anchor_availability_percentage",

        hue="source",

        marker="o"
    )

    plt.ylim(0, 100)

    plt.title(
        "Normalization Anchor Availability"
    )

    save_figure(
        "anchor_threshold_sensitivity.png"
    )

    # Figure 5: Reliable landmarks per image

    plt.figure(figsize=(11, 6))

    plt.hist(

        image_report[
            "image_reliable_landmark_count"
        ],

        bins=np.arange(-0.5, 34.5, 1),

        alpha=0.6,

        label="Image landmarks"
    )

    plt.hist(

        image_report[
            "world_reliable_landmark_count"
        ],

        bins=np.arange(-0.5, 34.5, 1),

        alpha=0.6,

        label="World landmarks"
    )

    plt.xlabel(
        "Reliable landmarks per image"
    )

    plt.ylabel("Training images")

    plt.title(
        "Per-image Landmark Reliability"
    )

    plt.legend()

    save_figure(
        "reliable_landmarks_per_image.png"
    )

    # Figure 6: Image torso scale

    plt.figure(figsize=(10, 6))

    sns.histplot(

        image_report[
            "image_torso_scale_2d"
        ].dropna(),

        bins=40
    )

    plt.xlabel(
        "Torso length in image-width units"
    )

    plt.title(
        "Image-space Torso Scale Distribution"
    )

    save_figure(
        "image_torso_scale_distribution.png"
    )

    # Figure 7: World torso scale

    plt.figure(figsize=(10, 6))

    sns.histplot(

        image_report[
            "world_torso_scale_3d"
        ].dropna(),

        bins=40
    )

    plt.xlabel(
        "Estimated world torso length"
    )

    plt.title(
        "World-space Torso Scale Distribution"
    )

    save_figure(
        "world_torso_scale_distribution.png"
    )

    # Figure 8: Class-dependent anchor availability

    if not class_df.empty:

        heatmap_df = class_df.set_index(
            "asana_name"
        )[

            [
                "image_anchor_usable_percentage",

                "world_anchor_usable_percentage"
            ]
        ]

        heatmap_df.columns = [

            "Image anchors (%)",

            "World anchors (%)"
        ]

        plt.figure(figsize=(9, 8))

        sns.heatmap(

            heatmap_df,

            annot=True,

            fmt=".1f",

            cmap="YlGnBu",

            vmin=0,

            vmax=100
        )

        plt.title(
            "Anchor Availability by Asana"
        )

        save_figure(
            "asana_anchor_reliability_heatmap.png"
        )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 7.2: LANDMARK RELIABILITY ANALYSIS"
    )

    print("=" * 70)

    policy = verify_prerequisites()

    (
        image_train,
        world_train,
        image_array,
        world_array

    ) = load_training_data(policy)

    print(
        "\nTraining images:",
        len(image_train)
    )

    print(
        "Image landmark array:",
        image_array.shape
    )

    print(
        "World landmark array:",
        world_array.shape
    )

    # --------------------------------------------------------
    # Attribute statistics
    # --------------------------------------------------------

    attribute_df = pd.concat(

        [
            analyze_attributes(
                image_array,
                "image"
            ),

            analyze_attributes(
                world_array,
                "world"
            )
        ],

        ignore_index=True
    )

    attribute_df.to_csv(

        LANDMARK_ATTRIBUTE_REPORT_PATH,

        index=False
    )

    confidence_stats = attribute_df[

        attribute_df["attribute"].isin(

            [
                "visibility",
                "presence"
            ]
        )
    ]

    assert confidence_stats[
        "nonfinite_values"
    ].eq(0).all()

    assert confidence_stats[
        "values_below_zero"
    ].eq(0).all()

    assert confidence_stats[
        "values_above_one"
    ].eq(0).all()

    # --------------------------------------------------------
    # Reliability masks
    # --------------------------------------------------------

    image_mask = reliability_mask(

        image_array,

        NORMALIZATION_VISIBILITY_THRESHOLD,

        NORMALIZATION_PRESENCE_THRESHOLD
    )

    world_mask = reliability_mask(

        world_array,

        NORMALIZATION_VISIBILITY_THRESHOLD,

        NORMALIZATION_PRESENCE_THRESHOLD
    )

    reliability_df = pd.concat(

        [
            analyze_landmark_reliability(

                image_array,

                image_mask,

                "image"
            ),

            analyze_landmark_reliability(

                world_array,

                world_mask,

                "world"
            )
        ],

        ignore_index=True
    )

    reliability_df.to_csv(

        LANDMARK_RELIABILITY_REPORT_PATH,

        index=False
    )

    # --------------------------------------------------------
    # Threshold sensitivity
    # --------------------------------------------------------

    threshold_df = pd.concat(

        [
            analyze_thresholds(

                image_array,

                "image"
            ),

            analyze_thresholds(

                world_array,

                "world"
            )
        ],

        ignore_index=True
    )

    threshold_df.to_csv(

        LANDMARK_THRESHOLD_REPORT_PATH,

        index=False
    )

    # --------------------------------------------------------
    # Coordinate geometry
    # --------------------------------------------------------

    image_coordinates = image_geometry(

        image_array,

        image_train
    )

    world_coordinates = world_array[
        :, :, :3
    ].copy()

    # --------------------------------------------------------
    # Anchor and scale analysis
    # --------------------------------------------------------

    (
        image_anchor_report,
        image_scale,
        image_usable

    ) = analyze_anchors(

        image_coordinates,

        image_mask,

        "image",

        use_3d=False
    )

    (
        world_anchor_report,
        world_scale,
        world_usable

    ) = analyze_anchors(

        world_coordinates,

        world_mask,

        "world",

        use_3d=True
    )

    anchor_df = pd.DataFrame(

        [
            image_anchor_report,

            world_anchor_report
        ]
    )

    anchor_df.to_csv(

        LANDMARK_ANCHOR_REPORT_PATH,

        index=False
    )

    # --------------------------------------------------------
    # Per-image reliability report
    # --------------------------------------------------------

    image_report = create_image_report(

        image_train,

        image_mask,

        world_mask,

        image_scale,

        world_scale,

        image_usable,

        world_usable
    )

    image_report.to_csv(

        LANDMARK_IMAGE_RELIABILITY_PATH,

        index=False
    )

    # --------------------------------------------------------
    # Class-dependent reliability
    # --------------------------------------------------------

    (
        class_df,

        labeled_images,

        unlabeled_images

    ) = analyze_class_reliability(

        image_report
    )

    class_df.to_csv(

        LANDMARK_CLASS_RELIABILITY_PATH,

        index=False
    )

    # --------------------------------------------------------
    # Compare image and world confidence
    # --------------------------------------------------------

    visibility_difference = np.abs(

        image_array[:, :, 3]

        - world_array[:, :, 3]
    )

    presence_difference = np.abs(

        image_array[:, :, 4]

        - world_array[:, :, 4]
    )

    mask_disagreements = int(

        (image_mask != world_mask).sum()
    )

    # --------------------------------------------------------
    # Compare baseline reliability metadata
    # --------------------------------------------------------

    baseline_count = image_train[

        "reliable_landmark_count"

    ].to_numpy()

    recalculated_count = image_mask.sum(
        axis=1
    )

    metadata_count_matches = int(

        (
            baseline_count ==
            recalculated_count
        ).sum()
    )

    # --------------------------------------------------------
    # Image-boundary analysis
    # --------------------------------------------------------

    image_xy = image_array[:, :, :2]

    outside_image = (

        (image_xy < 0)

        | (image_xy > 1)

    ).any(axis=2)

    # --------------------------------------------------------
    # Generate visualizations
    # --------------------------------------------------------

    generate_figures(

        reliability_df,

        threshold_df,

        image_report,

        class_df
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    summary = {

        "analysis_partition": "train",

        "training_images": len(image_train),

        "landmarks_per_image": 33,

        "landmark_instances_per_source":
            int(len(image_train) * 33),

        "image_feature_names_verified": True,

        "world_feature_names_verified": True,

        "confidence_ranges_verified": True,

        "visibility_threshold":
            NORMALIZATION_VISIBILITY_THRESHOLD,

        "presence_threshold":
            NORMALIZATION_PRESENCE_THRESHOLD,

        "image_reliability_percentage":
            round(
                100.0 * image_mask.mean(),
                4
            ),

        "world_reliability_percentage":
            round(
                100.0 * world_mask.mean(),
                4
            ),

        "image_core_reliability_percentage":
            round(

                100.0 * image_mask[
                    :, CORE_INDICES
                ].mean(),

                4
            ),

        "world_core_reliability_percentage":
            round(

                100.0 * world_mask[
                    :, CORE_INDICES
                ].mean(),

                4
            ),

        "image_landmarks_outside_image":
            int(outside_image.sum()),

        "reliable_landmarks_outside_image":
            int(
                (outside_image & image_mask).sum()
            ),

        "images_with_outside_landmarks":
            int(
                outside_image.any(axis=1).sum()
            ),

        "maximum_visibility_difference":
            float(visibility_difference.max()),

        "maximum_presence_difference":
            float(presence_difference.max()),

        "image_world_mask_disagreements":
            mask_disagreements,

        "baseline_reliability_count_matches":
            metadata_count_matches,

        "baseline_reliability_count_mismatches":
            int(
                len(image_train)
                - metadata_count_matches
            ),

        "image_anchor_analysis":
            image_anchor_report,

        "world_anchor_analysis":
            world_anchor_report,

        "both_sources_usable_anchors":
            int(
                (
                    image_usable
                    & world_usable
                ).sum()
            ),

        "neither_source_usable_anchors":
            int(
                (
                    ~image_usable
                    & ~world_usable
                ).sum()
            ),

        "asana_labeled_training_images":
            labeled_images,

        "training_images_without_asana_label":
            unlabeled_images,

        "asana_classes_analyzed":
            int(len(class_df)),

        "thresholds_analyzed":
            RELIABILITY_ANALYSIS_THRESHOLDS,

        "threshold_selection_finalized": False,

        "normalization_configuration_frozen":
            False,

        "anatomical_accuracy_established":
            False,

        "validation_feature_values_analyzed":
            0,

        "test_feature_values_analyzed":
            0,

        "recovered_landmarks_merged":
            False,

        "baseline_landmarks_modified":
            0,

        "raw_images_modified":
            0,

        "raw_images_deleted":
            0,

        "reliability_analysis_completed":
            True
    }

    LANDMARK_RELIABILITY_SUMMARY_PATH.write_text(

        json.dumps(

            summary,

            indent=4,

            allow_nan=False
        ),

        encoding="utf-8"
    )

    print("\nATTRIBUTE STATISTICS")

    print(
        attribute_df.to_string(index=False)
    )

    print("\nTHRESHOLD SENSITIVITY")

    print(
        threshold_df.to_string(index=False)
    )

    print("\nNORMALIZATION ANCHOR ANALYSIS")

    print(
        anchor_df.to_string(index=False)
    )

    print("\nCLASS-DEPENDENT RELIABILITY")

    print(
        class_df.to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("LANDMARK RELIABILITY SUMMARY")

    print("=" * 70)

    print(
        json.dumps(summary, indent=4)
    )

    print("\nReport saved:")

    print(
        LANDMARK_RELIABILITY_SUMMARY_PATH
    )

    print(
        "\nPHASE 7.2 COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":

    main()