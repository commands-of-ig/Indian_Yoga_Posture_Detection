"""
Phase 7.3: Normalization Configuration Analysis

Objectives:
1. Verify Phase 7.2 prerequisites.
2. Evaluate candidate minimum torso scales.
3. Measure class-dependent normalization coverage.
4. Identify training normalization exceptions.
5. Generate a proposed normalization policy.
6. Preserve original data and partition assignments.

All configuration analysis is restricted to training.
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    ASANA_MANIFEST_PATH,
    LANDMARK_RELIABILITY_SUMMARY_PATH,
    LANDMARK_IMAGE_RELIABILITY_PATH,
    NORMALIZATION_FIGURES_DIR,
    NORMALIZATION_POLICY_PATH,
    NORMALIZATION_SCALE_CANDIDATES_PATH,
    NORMALIZATION_SCALE_CLASS_REPORT_PATH,
    NORMALIZATION_EXCEPTION_REPORT_PATH,
    NORMALIZATION_CONFIG_SUMMARY_PATH,
    NORMALIZATION_VISIBILITY_THRESHOLD,
    NORMALIZATION_PRESENCE_THRESHOLD,
    NORMALIZATION_EPSILON,
    NORMALIZATION_HIP_INDICES,
    NORMALIZATION_SHOULDER_INDICES,
    NORMALIZATION_CORE_JOINTS,
    POSE_LANDMARK_NAMES,
    IMAGE_TORSO_SCALE_CANDIDATES,
    WORLD_TORSO_SCALE_CANDIDATES,
    PROPOSED_IMAGE_MIN_TORSO_SCALE,
    PROPOSED_WORLD_MIN_TORSO_SCALE
)


sns.set_theme(style="whitegrid")


# ============================================================
# 1. VERIFY PREREQUISITES
# ============================================================

def verify_prerequisites():

    summary = json.loads(
        LANDMARK_RELIABILITY_SUMMARY_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    assert summary[
        "reliability_analysis_completed"
    ]

    assert summary[
        "analysis_partition"
    ] == "train"

    assert summary[
        "confidence_ranges_verified"
    ]

    assert summary[
        "image_feature_names_verified"
    ]

    assert summary[
        "world_feature_names_verified"
    ]

    assert summary[
        "validation_feature_values_analyzed"
    ] == 0

    assert summary[
        "test_feature_values_analyzed"
    ] == 0

    assert not summary[
        "recovered_landmarks_merged"
    ]

    assert summary[
        "baseline_reliability_count_mismatches"
    ] == 0

    assert summary[
        "visibility_threshold"
    ] == NORMALIZATION_VISIBILITY_THRESHOLD

    assert summary[
        "presence_threshold"
    ] == NORMALIZATION_PRESENCE_THRESHOLD

    return summary


# ============================================================
# 2. LOAD TRAINING RELIABILITY DATA
# ============================================================

def load_training_data(summary):

    df = pd.read_csv(

        LANDMARK_IMAGE_RELIABILITY_PATH,

        dtype={"sha256": "string"}
    )

    required_columns = [

        "sha256",
        "image_path",
        "similarity_group_id",
        "split",
        "image_anchor_usable",
        "world_anchor_usable",
        "image_torso_scale_2d",
        "world_torso_scale_3d",
        "image_reliable_landmark_count",
        "world_reliable_landmark_count",
        "image_reliable_core_count",
        "world_reliable_core_count"
    ]

    missing = sorted(

        set(required_columns)

        - set(df.columns)
    )

    assert not missing, (
        f"Missing columns: {missing}"
    )

    assert df["sha256"].is_unique

    assert df["sha256"].notna().all()

    assert df[
        "similarity_group_id"
    ].notna().all()

    assert df["split"].eq("train").all()

    assert len(df) == summary[
        "training_images"
    ]

    # Safely parse boolean columns.

    for column in [

        "image_anchor_usable",

        "world_anchor_usable"
    ]:

        parsed = (

            df[column]

            .astype(str)

            .str.strip()

            .str.lower()

            .map({
                "true": True,
                "false": False
            })
        )

        assert parsed.notna().all(), (
            f"Invalid boolean values: {column}"
        )

        df[column] = parsed.astype(bool)

    # Verify usable anchor counts.

    assert int(

        df["image_anchor_usable"].sum()

    ) == summary[
        "image_anchor_analysis"
    ]["usable_normalization_anchors"]

    assert int(

        df["world_anchor_usable"].sum()

    ) == summary[
        "world_anchor_analysis"
    ]["usable_normalization_anchors"]

    # Attach asana labels without removing
    # images that lack unambiguous labels.

    labels = pd.read_csv(

        ASANA_MANIFEST_PATH,

        usecols=[
            "sha256",
            "asana_name"
        ],

        dtype={"sha256": "string"}
    )

    assert labels["sha256"].is_unique

    df = df.merge(

        labels,

        on="sha256",

        how="left",

        validate="one_to_one"
    )

    assert len(df) == summary[
        "training_images"
    ]

    assert int(

        df["asana_name"].notna().sum()

    ) == summary[
        "asana_labeled_training_images"
    ]

    return df


# ============================================================
# 3. SOURCE-SPECIFIC CONFIGURATION
# ============================================================

def get_source_configuration(source):

    if source == "image":

        return {

            "anchor_column":
                "image_anchor_usable",

            "scale_column":
                "image_torso_scale_2d",

            "candidates":
                IMAGE_TORSO_SCALE_CANDIDATES,

            "proposed_threshold":
                PROPOSED_IMAGE_MIN_TORSO_SCALE
        }

    if source == "world":

        return {

            "anchor_column":
                "world_anchor_usable",

            "scale_column":
                "world_torso_scale_3d",

            "candidates":
                WORLD_TORSO_SCALE_CANDIDATES,

            "proposed_threshold":
                PROPOSED_WORLD_MIN_TORSO_SCALE
        }

    raise ValueError(
        f"Unknown source: {source}"
    )


# ============================================================
# 4. NORMALIZATION ELIGIBILITY
# ============================================================

def evaluate_eligibility(
    df,
    source,
    threshold
):

    configuration = get_source_configuration(
        source
    )

    anchors = df[
        configuration["anchor_column"]
    ].to_numpy(dtype=bool)

    scales = df[
        configuration["scale_column"]
    ].to_numpy(dtype=np.float64)

    finite_scale = np.isfinite(scales)

    numerical_scale_valid = (

        finite_scale

        & (
            scales >
            NORMALIZATION_EPSILON
        )
    )

    valid_scale = (

        numerical_scale_valid

        & (scales >= threshold)
    )

    eligible = anchors & valid_scale

    return {

        "anchors": anchors,

        "scales": scales,

        "numerical_scale_valid":
            numerical_scale_valid,

        "valid_scale": valid_scale,

        "eligible": eligible
    }


# ============================================================
# 5. CANDIDATE THRESHOLD ANALYSIS
# ============================================================

def analyze_scale_candidates(df):

    records = []

    for source in ["image", "world"]:

        configuration = (
            get_source_configuration(source)
        )

        for threshold in configuration[
            "candidates"
        ]:

            result = evaluate_eligibility(

                df,

                source,

                threshold
            )

            anchors = result["anchors"]

            eligible = result["eligible"]

            scales = result["scales"]

            invalid_numerical_scale = (

                anchors

                & ~result[
                    "numerical_scale_valid"
                ]
            )

            below_threshold = (

                anchors

                & result[
                    "numerical_scale_valid"
                ]

                & (scales < threshold)
            )

            valid_scales = scales[eligible]

            records.append({

                "source": source,

                "minimum_torso_scale":
                    threshold,

                "training_images":
                    len(df),

                "unavailable_anchors":
                    int((~anchors).sum()),

                "invalid_numerical_scales":
                    int(
                        invalid_numerical_scale.sum()
                    ),

                "scales_below_threshold":
                    int(below_threshold.sum()),

                "eligible_images":
                    int(eligible.sum()),

                "ineligible_images":
                    int((~eligible).sum()),

                "coverage_percentage":
                    round(
                        100.0 * eligible.mean(),
                        4
                    ),

                "minimum_retained_scale": (

                    float(valid_scales.min())

                    if len(valid_scales)

                    else None
                ),

                "median_retained_scale": (

                    float(
                        np.median(valid_scales)
                    )

                    if len(valid_scales)

                    else None
                ),

                "is_proposed_threshold":
                    bool(

                        np.isclose(

                            threshold,

                            configuration[
                                "proposed_threshold"
                            ]
                        )
                    )
            })

    return pd.DataFrame(records)


# ============================================================
# 6. CLASS-DEPENDENT COVERAGE
# ============================================================

def analyze_class_coverage(df):

    records = []

    labeled_df = df.dropna(
        subset=["asana_name"]
    )

    for asana, group in labeled_df.groupby(
        "asana_name"
    ):

        for source in ["image", "world"]:

            configuration = (
                get_source_configuration(
                    source
                )
            )

            for threshold in configuration[
                "candidates"
            ]:

                result = evaluate_eligibility(

                    group,

                    source,

                    threshold
                )

                eligible = result["eligible"]

                records.append({

                    "asana_name": asana,

                    "source": source,

                    "minimum_torso_scale":
                        threshold,

                    "training_images":
                        len(group),

                    "eligible_images":
                        int(eligible.sum()),

                    "ineligible_images":
                        int((~eligible).sum()),

                    "coverage_percentage":
                        round(

                            100.0 *
                            eligible.mean(),

                            4
                        ),

                    "is_proposed_threshold":
                        bool(

                            np.isclose(

                                threshold,

                                configuration[
                                    "proposed_threshold"
                                ]
                            )
                        )
                })

    return pd.DataFrame(records)


# ============================================================
# 7. IDENTIFY NORMALIZATION EXCEPTIONS
# ============================================================

def create_exception_report(df):

    report = df[

        [
            "sha256",
            "image_path",
            "similarity_group_id",
            "split",
            "asana_name",
            "image_anchor_usable",
            "world_anchor_usable",
            "image_torso_scale_2d",
            "world_torso_scale_3d",
            "image_reliable_core_count",
            "world_reliable_core_count"
        ]

    ].copy()

    for source in ["image", "world"]:

        configuration = (
            get_source_configuration(source)
        )

        threshold = configuration[
            "proposed_threshold"
        ]

        result = evaluate_eligibility(

            df,

            source,

            threshold
        )

        anchors = result["anchors"]

        eligible = result["eligible"]

        reasons = np.select(

            [

                ~anchors,

                ~result[
                    "numerical_scale_valid"
                ],

                result["scales"] < threshold
            ],

            [

                "unreliable_primary_anchors",

                "invalid_numerical_scale",

                "torso_scale_below_minimum"
            ],

            default="eligible"
        )

        report[
            f"{source}_normalization_eligible"
        ] = eligible

        report[
            f"{source}_exception_reason"
        ] = reasons

    image_eligible = report[
        "image_normalization_eligible"
    ]

    world_eligible = report[
        "world_normalization_eligible"
    ]

    report[
        "both_sources_eligible"
    ] = (

        image_eligible

        & world_eligible
    )

    report[
        "at_least_one_source_eligible"
    ] = (

        image_eligible

        | world_eligible
    )

    exceptions = report.loc[

        ~report[
            "both_sources_eligible"
        ]

    ].copy()

    return report, exceptions


# ============================================================
# 8. GENERATE PROPOSED NORMALIZATION POLICY
# ============================================================

def create_normalization_policy():

    policy = {

        "policy_version": "1.0-draft",

        "phase": "7.3",

        "policy_status":
            "pending_training_coverage_review",

        "normalization_configuration_frozen":
            False,

        "primary_dataset": {

            "source":
                "baseline_landmarks_only",

            "merge_recovered_landmarks":
                False,

            "preserve_original_split_assignments":
                True,

            "drop_images_during_normalization":
                False
        },

        "landmark_schema": {

            "landmark_count": 33,

            "landmark_names":
                POSE_LANDMARK_NAMES,

            "coordinate_attributes":
                ["x", "y", "z"],

            "confidence_attributes":
                ["visibility", "presence"],

            "core_joint_indices": [

                int(index)

                for index in
                NORMALIZATION_CORE_JOINTS
            ]
        },

        "confidence_policy": {

            "visibility_threshold":
                NORMALIZATION_VISIBILITY_THRESHOLD,

            "presence_threshold":
                NORMALIZATION_PRESENCE_THRESHOLD,

            "require_finite_attributes":
                True,

            "require_confidence_in_unit_interval":
                True,

            "confidence_thresholds_are":
                "engineering_baseline",

            "anatomical_accuracy_guaranteed":
                False
        },

        "translation": {

            "method": "hip_center",

            "hip_indices":
                NORMALIZATION_HIP_INDICES,

            "require_both_hips_reliable":
                True
        },

        "scale_normalization": {

            "method":
                "shoulder_to_hip_center_distance",

            "shoulder_indices":
                NORMALIZATION_SHOULDER_INDICES,

            "require_all_four_anchors_reliable":
                True,

            "numerical_epsilon":
                NORMALIZATION_EPSILON,

            "image_geometry": "2D",

            "world_geometry": "3D",

            "proposed_image_minimum_scale":
                PROPOSED_IMAGE_MIN_TORSO_SCALE,

            "proposed_world_minimum_scale":
                PROPOSED_WORLD_MIN_TORSO_SCALE,

            "clamp_small_scale_to_threshold":
                False
        },

        "image_coordinate_conversion": {

            "x": "x",

            "y": "y * height / width",

            "z": "z",

            "coordinate_units":
                "image_width_units",

            "image_z_is_calibrated_metric_depth":
                False
        },

        "world_coordinate_conversion": {

            "use_original_estimated_coordinates":
                True,

            "coordinates_are_estimated":
                True
        },

        "orientation_policy": {

            "preserve_body_orientation":
                True,

            "rotation_alignment":
                False,

            "left_right_mirroring":
                False
        },

        "missing_value_policy": {

            "unreliable_coordinate_value":
                "NaN",

            "preserve_visibility":
                True,

            "preserve_presence":
                True,

            "generate_landmark_reliability_masks":
                True,

            "generate_normalized_coordinate_masks":
                True,

            "generate_source_eligibility_flags":
                True,

            "unreliable_anchor_action":
                "mark_source_geometry_unavailable",

            "anchor_fallback_enabled":
                False,

            "coordinate_clipping_enabled":
                False,

            "imputation_during_normalization":
                False
        },

        "data_leakage_prevention": {

            "configuration_analysis_partition":
                "train",

            "validation_feature_values_used":
                False,

            "test_feature_values_used":
                False,

            "fit_future_imputers_on_training_only":
                True,

            "fit_future_scalers_on_training_only":
                True
        }
    }

    return policy


# ============================================================
# 9. VISUALIZATIONS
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
    candidate_df,
    class_df,
    report
):

    # Figure 1:
    # Candidate threshold coverage.

    for source in ["image", "world"]:

        subset = candidate_df.loc[

            candidate_df["source"].eq(source)
        ]

        plt.figure(figsize=(9, 6))

        sns.lineplot(

            data=subset,

            x="minimum_torso_scale",

            y="coverage_percentage",

            marker="o"
        )

        plt.title(

            f"{source.title()} Minimum Scale "
            "Threshold Sensitivity"
        )

        plt.ylabel(
            "Normalization coverage (%)"
        )

        plt.xlabel(
            "Minimum torso scale"
        )

        plt.ylim(0, 101)

        save_figure(

            f"{source}_scale_threshold_coverage.png"
        )

    # Figure 2:
    # Class-dependent coverage at proposed
    # thresholds.

    proposed = class_df.loc[

        class_df["is_proposed_threshold"]
    ]

    heatmap = proposed.pivot(

        index="asana_name",

        columns="source",

        values="coverage_percentage"
    )

    plt.figure(figsize=(9, 8))

    sns.heatmap(

        heatmap,

        annot=True,

        fmt=".2f",

        cmap="YlGnBu",

        vmin=0,

        vmax=100
    )

    plt.title(
        "Proposed Normalization Coverage by Asana"
    )

    save_figure(
        "proposed_normalization_class_coverage.png"
    )

    # Figure 3:
    # Distribution of normalization availability.

    image = report[
        "image_normalization_eligible"
    ]

    world = report[
        "world_normalization_eligible"
    ]

    counts = {

        "Both available":
            int((image & world).sum()),

        "Image only":
            int((image & ~world).sum()),

        "World only":
            int((~image & world).sum()),

        "Neither available":
            int((~image & ~world).sum())
    }

    plt.figure(figsize=(10, 6))

    ax = sns.barplot(

        x=list(counts.keys()),

        y=list(counts.values())
    )

    for container in ax.containers:

        ax.bar_label(container)

    plt.title(
        "Training Normalization Availability"
    )

    plt.ylabel("Training images")

    plt.xticks(rotation=15)

    save_figure(
        "normalization_source_availability.png"
    )


# ============================================================
# 10. CREATE CONFIGURATION SUMMARY
# ============================================================

def create_summary(
    df,
    candidate_df,
    class_df,
    report,
    exceptions
):

    image = report[
        "image_normalization_eligible"
    ]

    world = report[
        "world_normalization_eligible"
    ]

    proposed_classes = class_df.loc[

        class_df["is_proposed_threshold"]
    ]

    proposed_candidates = candidate_df.loc[

        candidate_df["is_proposed_threshold"]
    ]

    # Convert missing report values into
    # JSON-compatible null values.

    proposed_records = json.loads(

        proposed_candidates.to_json(
            orient="records"
        )
    )

    summary = {

        "analysis_partition": "train",

        "training_images": len(df),

        "asana_labeled_training_images":
            int(df["asana_name"].notna().sum()),

        "training_images_without_asana_label":
            int(df["asana_name"].isna().sum()),

        "asana_classes_analyzed":
            int(df["asana_name"].nunique()),

        "visibility_threshold":
            NORMALIZATION_VISIBILITY_THRESHOLD,

        "presence_threshold":
            NORMALIZATION_PRESENCE_THRESHOLD,

        "proposed_image_minimum_scale":
            PROPOSED_IMAGE_MIN_TORSO_SCALE,

        "proposed_world_minimum_scale":
            PROPOSED_WORLD_MIN_TORSO_SCALE,

        "image_normalization_eligible":
            int(image.sum()),

        "world_normalization_eligible":
            int(world.sum()),

        "both_sources_eligible":
            int((image & world).sum()),

        "image_only_eligible":
            int((image & ~world).sum()),

        "world_only_eligible":
            int((~image & world).sum()),

        "neither_source_eligible":
            int((~image & ~world).sum()),

        "at_least_one_source_eligible":
            int((image | world).sum()),

        "images_with_normalization_exceptions":
            len(exceptions),

        "image_coverage_percentage":
            round(100.0 * image.mean(), 4),

        "world_coverage_percentage":
            round(100.0 * world.mean(), 4),

        "minimum_asana_image_coverage":
            float(

                proposed_classes.loc[

                    proposed_classes[
                        "source"
                    ].eq("image"),

                    "coverage_percentage"

                ].min()
            ),

        "minimum_asana_world_coverage":
            float(

                proposed_classes.loc[

                    proposed_classes[
                        "source"
                    ].eq("world"),

                    "coverage_percentage"

                ].min()
            ),

        "all_asana_classes_retain_image_geometry":
            bool(

                proposed_classes.loc[

                    proposed_classes[
                        "source"
                    ].eq("image"),

                    "eligible_images"

                ].gt(0).all()
            ),

        "all_asana_classes_retain_world_geometry":
            bool(

                proposed_classes.loc[

                    proposed_classes[
                        "source"
                    ].eq("world"),

                    "eligible_images"

                ].gt(0).all()
            ),

        "proposed_threshold_results":
            proposed_records,

        "rotation_alignment_enabled":
            False,

        "coordinate_clipping_enabled":
            False,

        "anchor_fallback_enabled":
            False,

        "images_removed_from_primary_dataset":
            0,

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

        "configuration_analysis_completed":
            True,

        "normalization_configuration_frozen":
            False,

        "ready_for_normalization_implementation":
            False
    }

    # Verify availability categories are
    # mutually exclusive and exhaustive.

    assert (

        summary["both_sources_eligible"]

        + summary["image_only_eligible"]

        + summary["world_only_eligible"]

        + summary["neither_source_eligible"]

    ) == len(df)

    assert (

        summary["both_sources_eligible"]

        + summary[
            "images_with_normalization_exceptions"
        ]

    ) == len(df)

    return summary


# ============================================================
# 11. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 7.3: NORMALIZATION CONFIGURATION"
    )

    print("=" * 70)

    reliability_summary = (
        verify_prerequisites()
    )

    df = load_training_data(
        reliability_summary
    )

    print(
        "\nTraining images:",
        len(df)
    )

    print(
        "Asana classes:",
        df["asana_name"].nunique()
    )

    # --------------------------------------------------------
    # Candidate threshold analysis
    # --------------------------------------------------------

    candidate_df = analyze_scale_candidates(
        df
    )

    candidate_df.to_csv(

        NORMALIZATION_SCALE_CANDIDATES_PATH,

        index=False
    )

    # --------------------------------------------------------
    # Class-dependent analysis
    # --------------------------------------------------------

    class_df = analyze_class_coverage(
        df
    )

    class_df.to_csv(

        NORMALIZATION_SCALE_CLASS_REPORT_PATH,

        index=False
    )

    # --------------------------------------------------------
    # Normalization exceptions
    # --------------------------------------------------------

    report, exceptions = (
        create_exception_report(df)
    )

    exceptions.to_csv(

        NORMALIZATION_EXCEPTION_REPORT_PATH,

        index=False
    )

    # --------------------------------------------------------
    # Proposed policy
    # --------------------------------------------------------

    policy = create_normalization_policy()

    NORMALIZATION_POLICY_PATH.write_text(

        json.dumps(

            policy,

            indent=4,

            allow_nan=False
        ),

        encoding="utf-8"
    )

    # --------------------------------------------------------
    # Visualizations
    # --------------------------------------------------------

    generate_figures(

        candidate_df,

        class_df,

        report
    )

    # --------------------------------------------------------
    # Configuration summary
    # --------------------------------------------------------

    summary = create_summary(

        df,

        candidate_df,

        class_df,

        report,

        exceptions
    )

    NORMALIZATION_CONFIG_SUMMARY_PATH.write_text(

        json.dumps(

            summary,

            indent=4,

            allow_nan=False
        ),

        encoding="utf-8"
    )

    # --------------------------------------------------------
    # Terminal output
    # --------------------------------------------------------

    print("\nCANDIDATE SCALE THRESHOLDS")

    print(
        candidate_df.to_string(index=False)
    )

    print("\nPROPOSED CLASS COVERAGE")

    print(

        class_df.loc[

            class_df["is_proposed_threshold"]

        ].to_string(index=False)
    )

    print("\nNORMALIZATION EXCEPTION COUNTS")

    for source in ["image", "world"]:

        print(f"\n{source.upper()}")

        print(

            report[
                f"{source}_exception_reason"
            ].value_counts().to_string()
        )

    print("\n" + "=" * 70)

    print("NORMALIZATION CONFIGURATION SUMMARY")

    print("=" * 70)

    print(
        json.dumps(summary, indent=4)
    )

    print("\nREPORTS SAVED")

    print(NORMALIZATION_POLICY_PATH)

    print(NORMALIZATION_CONFIG_SUMMARY_PATH)

    print(NORMALIZATION_SCALE_CANDIDATES_PATH)

    print(NORMALIZATION_SCALE_CLASS_REPORT_PATH)

    print(NORMALIZATION_EXCEPTION_REPORT_PATH)

    print(
        "\nPHASE 7.3 CONFIGURATION ANALYSIS COMPLETED"
    )

    print(
        "Final policy freezing requires "
        "training coverage review."
    )


if __name__ == "__main__":

    main()