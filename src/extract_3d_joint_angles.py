
"""
Phase 8.5: Training-only 3D Joint-angle Extraction.

Extracts 3D geometric angles from MediaPipe world landmarks.
Preserves original records, split assignments and missing masks.
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm
from joint_angle_engine import JointAngleEngine

from extract_2d_joint_angles import (
    require,
    read_json,
    file_hash,
    write_json,
    read_training_csv,
    verify_protected_files
)

from config import (
    JOINT_ANGLE_ENGINE_SUMMARY_PATH,
    BASELINE_WORLD_LANDMARK_PATH,
    NORMALIZATION_METADATA_PATH,
    ASANA_MANIFEST_PATH,
    POSE_LANDMARK_NAMES,
    POSE_LANDMARK_ATTRIBUTES,
    JOINT_ANGLE_NAMES,
    ANGLE_2D_TRAIN_PATH,
    ANGLE_2D_SUMMARY_PATH,
    ANGLE_3D_TRAIN_PATH,
    ANGLE_3D_FAILURE_PATH,
    ANGLE_3D_SUMMARY_PATH,
    ANGLE_3D_AVAILABILITY_PATH,
    ANGLE_3D_STATISTICS_PATH,
    ANGLE_3D_CLASS_REPORT_PATH,
    ANGLE_2D_3D_COMPARISON_PATH,
    ANGLE_3D_FIGURES_DIR,
    ANGLE_3D_EXPECTED_TRAIN_IMAGES,
    ANGLE_3D_EXPECTED_FEATURES,
    ANGLE_3D_EXTRACTION_PARTITION
)


# ============================================================
# 1. VERIFY PREREQUISITES
# ============================================================

def verify_prerequisites():

    engine_summary = read_json(
        JOINT_ANGLE_ENGINE_SUMMARY_PATH
    )

    summary_2d = read_json(
        ANGLE_2D_SUMMARY_PATH
    )

    require(
        engine_summary["joint_angle_engine_validation_passed"],
        "Phase 8.3 validation failed."
    )

    require(
        summary_2d["angle_2d_extraction_completed"],
        "Phase 8.4 has not completed."
    )

    require(
        summary_2d["ready_for_3d_angle_extraction"],
        "Phase 8.4 prerequisites failed."
    )

    require(
        summary_2d["independent_numerical_validation_passed"],
        "2D numerical validation failed."
    )

    require(
        summary_2d["independent_mask_mismatches"] == 0,
        "2D mask mismatches detected."
    )

    require(
        summary_2d["training_images_retained"] == 4846,
        "Unexpected 2D training record count."
    )

    require(
        summary_2d["validation_images_processed"] == 0
        and summary_2d["test_images_processed"] == 0,
        "Unexpected validation or test processing."
    )

    require(
        file_hash(ANGLE_2D_TRAIN_PATH)
        == summary_2d["output_dataset_sha256"],
        "2D feature dataset has changed."
    )

    require(
        ANGLE_3D_EXTRACTION_PARTITION == "train",
        "Only training extraction is permitted."
    )

    print("Phase 8.3 prerequisites: PASSED")
    print("Phase 8.4 prerequisites: PASSED")

    return engine_summary, summary_2d


# ============================================================
# 2. FEATURE DEFINITIONS
# ============================================================

def get_feature_columns():

    features = [
        f"world_{name}_angle"
        for name in JOINT_ANGLE_NAMES
    ]

    masks = [
        f"{name}_available"
        for name in features
    ]

    require(
        len(features) == ANGLE_3D_EXPECTED_FEATURES,
        "Unexpected 3D feature count."
    )

    return features, masks


# ============================================================
# 3. LOAD TRAINING DATA
# ============================================================

def load_training_data():

    world = read_training_csv(
        BASELINE_WORLD_LANDMARK_PATH
    )

    metadata = read_training_csv(
        NORMALIZATION_METADATA_PATH,
        usecols=[
            "sha256",
            "image_path",
            "similarity_group_id",
            "split",
            "world_normalization_valid"
        ]
    )

    angles_2d = pd.read_csv(
        ANGLE_2D_TRAIN_PATH
    )

    for name, frame in [
        ("world", world),
        ("metadata", metadata),
        ("2D features", angles_2d)
    ]:

        require(
            len(frame) == ANGLE_3D_EXPECTED_TRAIN_IMAGES,
            f"Unexpected record count: {name}"
        )

        require(
            frame["sha256"].is_unique,
            f"Duplicate hashes: {name}"
        )

        require(
            set(frame["split"]) == {"train"},
            f"Unexpected partition: {name}"
        )

    world = world.sort_values(
        "sha256"
    ).reset_index(drop=True)

    metadata = metadata.sort_values(
        "sha256"
    ).reset_index(drop=True)

    angles_2d = angles_2d.sort_values(
        "sha256"
    ).reset_index(drop=True)

    for column in [
        "sha256",
        "image_path",
        "similarity_group_id",
        "split"
    ]:

        require(
            world[column].equals(metadata[column]),
            f"World/metadata mismatch: {column}"
        )

        require(
            world[column].equals(angles_2d[column]),
            f"World/2D mismatch: {column}"
        )

    landmark_columns = [
        f"world_{name}_{attribute}"
        for name in POSE_LANDMARK_NAMES
        for attribute in POSE_LANDMARK_ATTRIBUTES
    ]

    require(
        len(landmark_columns) == 165,
        "Unexpected landmark feature count."
    )

    require(
        set(landmark_columns).issubset(world.columns),
        "Missing world landmark columns."
    )

    landmarks = world[
        landmark_columns
    ].to_numpy(
        dtype=np.float64
    ).reshape(-1, 33, 5)

    print(f"Training images loaded: {len(world)}")
    print(f"World landmark array: {landmarks.shape}")

    return world, metadata, angles_2d, landmarks


# ============================================================
# 4. EXTRACT 3D JOINT ANGLES
# ============================================================

def extract_angles(world, metadata, landmarks):

    engine = JointAngleEngine()

    features, masks = get_feature_columns()

    require(
        hasattr(engine, "extract_world_angles"),
        "JointAngleEngine.extract_world_angles is missing."
    )

    records = []
    failures = []

    normalization_valid = metadata[
        "world_normalization_valid"
    ].map(
        lambda value: str(value).lower() in ["true", "1"]
    ).to_numpy()

    for index in tqdm(
        range(len(world)),
        desc="Extracting 3D joint angles",
        unit="image"
    ):

        result = engine.extract_world_angles(
            landmarks[index]
        )

        require(
            list(result["angle_values"]) == features,
            "Unexpected world angle feature names or ordering."
        )

        require(
            list(result["availability_masks"]) == masks,
            "Unexpected world availability masks."
        )

        row = world.iloc[index]

        record = {
            "sha256": row["sha256"],
            "image_path": row["image_path"],
            "similarity_group_id": row["similarity_group_id"],
            "split": "train",

            "world_normalization_valid":
                bool(normalization_valid[index]),

            "available_angle_count":
                result["available_angles"],

            "unavailable_angle_count":
                result["unavailable_angles"]
        }

        record.update(result["angle_values"])

        record.update({
            name: int(value)
            for name, value
            in result["availability_masks"].items()
        })

        records.append(record)

        for feature in features:

            if not result["availability_masks"][
                feature + "_available"
            ]:

                failures.append({
                    "sha256": row["sha256"],
                    "split": "train",
                    "feature_name": feature,
                    "reason": result["failure_reasons"][feature]
                })

    return (
        pd.DataFrame(records),
        pd.DataFrame(
            failures,
            columns=[
                "sha256",
                "split",
                "feature_name",
                "reason"
            ]
        )
    )


# ============================================================
# 5. INDEPENDENT NUMERICAL VERIFICATION
# ============================================================

def independently_verify_angles(
    frame,
    landmarks,
    engine_summary
):

    features, masks = get_feature_columns()

    # Independent anatomical triplets.
    triplets = {
        "left_elbow": (11, 13, 15),
        "right_elbow": (12, 14, 16),
        "left_shoulder": (13, 11, 23),
        "right_shoulder": (14, 12, 24),
        "left_hip": (11, 23, 25),
        "right_hip": (12, 24, 26),
        "left_knee": (23, 25, 27),
        "right_knee": (24, 26, 28),
        "left_ankle": (25, 27, 31),
        "right_ankle": (26, 28, 32)
    }

    epsilon = engine_summary["proposed_vector_epsilon"]

    tolerance = engine_summary[
        "numerical_tolerance_degrees"
    ]

    visibility_threshold = engine_summary[
        "visibility_threshold"
    ]

    presence_threshold = engine_summary[
        "presence_threshold"
    ]

    coordinates = landmarks[:, :, :3]

    visibility = landmarks[:, :, 3]
    presence = landmarks[:, :, 4]

    reliable = (
        np.isfinite(landmarks).all(axis=2)
        & (visibility >= visibility_threshold)
        & (visibility <= 1.0)
        & (presence >= presence_threshold)
        & (presence <= 1.0)
    )

    maximum_error = 0.0
    mask_mismatches = 0
    verified_angles = 0

    for joint, feature, mask in zip(
        JOINT_ANGLE_NAMES,
        features,
        masks
    ):

        a, b, c = triplets[joint]

        u = coordinates[:, a] - coordinates[:, b]
        v = coordinates[:, c] - coordinates[:, b]

        norm_u = np.linalg.norm(u, axis=1)
        norm_v = np.linalg.norm(v, axis=1)

        expected_available = (
            reliable[:, [a, b, c]].all(axis=1)
            & np.isfinite(norm_u)
            & np.isfinite(norm_v)
            & (norm_u > epsilon)
            & (norm_v > epsilon)
        )

        actual_available = frame[
            mask
        ].to_numpy(dtype=bool)

        mask_mismatches += int(
            np.count_nonzero(
                expected_available != actual_available
            )
        )

        valid = expected_available & actual_available

        u_valid = u[valid]
        v_valid = v[valid]

        # Independent cross-product formula.
        cross_norm = np.linalg.norm(
            np.cross(u_valid, v_valid),
            axis=1
        )

        dot_product = np.sum(
            u_valid * v_valid,
            axis=1
        )

        expected_angles = np.degrees(
            np.arctan2(
                cross_norm,
                dot_product
            )
        )

        actual_angles = frame[
            feature
        ].to_numpy(dtype=float)[valid]

        errors = np.abs(
            expected_angles - actual_angles
        )

        require(
            np.isfinite(errors).all(),
            "Non-finite numerical verification error."
        )

        if errors.size:

            maximum_error = max(
                maximum_error,
                float(errors.max())
            )

        verified_angles += len(errors)

    require(
        mask_mismatches == 0,
        "Independent 3D mask verification failed."
    )

    require(
        maximum_error <= tolerance,
        "Independent 3D numerical verification failed."
    )

    print("Independent cross-product verification: PASSED")
    print(f"Maximum numerical error: {maximum_error:.12e}")

    return {
        "independently_verified_available_angles":
            int(verified_angles),

        "independent_mask_mismatches":
            mask_mismatches,

        "maximum_independent_angle_error_degrees":
            maximum_error,

        "independent_numerical_validation_passed":
            True
    }


# ============================================================
# 6. DATASET INTEGRITY VALIDATION
# ============================================================

def validate_dataset(frame, failures, world):

    features, masks = get_feature_columns()

    require(
        len(frame) == ANGLE_3D_EXPECTED_TRAIN_IMAGES,
        "Training records were removed."
    )

    require(
        frame["sha256"].is_unique,
        "Duplicate output hashes."
    )

    for column in [
        "sha256",
        "image_path",
        "similarity_group_id",
        "split"
    ]:

        require(
            frame[column].equals(world[column]),
            f"Original metadata changed: {column}"
        )

    values = frame[features].to_numpy(dtype=float)
    mask_values = frame[masks].to_numpy()

    require(
        np.isin(mask_values, [0, 1]).all(),
        "Non-binary availability masks."
    )

    available = mask_values.astype(bool)

    require(
        np.isfinite(values[available]).all(),
        "Available angles contain invalid values."
    )

    require(
        np.isnan(values[~available]).all(),
        "Unavailable angles must be NaN."
    )

    require(
        (
            (values[available] >= 0)
            & (values[available] <= 180)
        ).all(),
        "Angle outside valid range."
    )

    require(
        np.array_equal(
            available.sum(axis=1),
            frame["available_angle_count"].to_numpy()
        ),
        "Available angle count mismatch."
    )

    require(
        np.array_equal(
            (~available).sum(axis=1),
            frame["unavailable_angle_count"].to_numpy()
        ),
        "Unavailable angle count mismatch."
    )

    require(
        len(failures) == int((~available).sum()),
        "Failure record count mismatch."
    )

    require(
        not failures.duplicated(
            ["sha256", "feature_name"]
        ).any(),
        "Duplicate failure records."
    )

    rows, columns = np.where(~available)

    hashes = frame["sha256"].to_numpy()

    expected_failures = {
        (hashes[row], features[column])
        for row, column in zip(rows, columns)
    }

    actual_failures = set(zip(
        failures["sha256"],
        failures["feature_name"]
    ))

    require(
        expected_failures == actual_failures,
        "Failure records do not match missing angles."
    )

    print("3D feature dataset integrity: PASSED")


# ============================================================
# 7. FEATURE AVAILABILITY AND STATISTICS
# ============================================================

def analyze_features(frame, failures):

    features, masks = get_feature_columns()

    availability_records = []
    statistics_records = []

    for joint, feature, mask in zip(
        JOINT_ANGLE_NAMES,
        features,
        masks
    ):

        available = int(frame[mask].sum())

        values = frame[feature].dropna()

        feature_failures = failures[
            failures["feature_name"] == feature
        ]

        availability_records.append({
            "joint_name": joint,
            "feature_name": feature,
            "training_images": len(frame),
            "available_angles": available,
            "unavailable_angles": len(frame) - available,
            "availability_percentage":
                100.0 * available / len(frame),

            "unreliable_landmark_failures": int(
                (
                    feature_failures["reason"]
                    == "unreliable_angle_landmark"
                ).sum()
            ),

            "degenerate_vector_failures": int(
                (
                    feature_failures["reason"]
                    == "degenerate_vector"
                ).sum()
            )
        })

        statistics_records.append({
            "feature_name": feature,
            "available_samples": len(values),
            "minimum": values.min(),
            "maximum": values.max(),
            "mean": values.mean(),
            "median": values.median(),
            "standard_deviation": values.std(ddof=0),
            "percentile_5": values.quantile(0.05),
            "percentile_25": values.quantile(0.25),
            "percentile_75": values.quantile(0.75),
            "percentile_95": values.quantile(0.95)
        })

    return (
        pd.DataFrame(availability_records),
        pd.DataFrame(statistics_records)
    )


# ============================================================
# 8. ASANA-WISE FEATURE ANALYSIS
# ============================================================

def analyze_classes(frame):

    features, masks = get_feature_columns()

    labels = pd.read_csv(
        ASANA_MANIFEST_PATH,
        usecols=["sha256", "asana_name"]
    )

    require(
        labels["sha256"].is_unique,
        "Duplicate resolved asana labels."
    )

    labeled = frame.merge(
        labels,
        on="sha256",
        how="left",
        validate="one_to_one"
    )

    labeled_count = int(
        labeled["asana_name"].notna().sum()
    )

    records = []

    for asana, group in labeled.groupby("asana_name"):

        for feature, mask in zip(features, masks):

            available = int(group[mask].sum())

            records.append({
                "asana_name": asana,
                "feature_name": feature,
                "training_images": len(group),
                "available_angles": available,
                "unavailable_angles": len(group) - available,
                "availability_percentage":
                    100.0 * available / len(group),
                "mean_angle": group[feature].mean(),
                "median_angle": group[feature].median()
            })

    return (
        pd.DataFrame(records),
        labeled_count,
        len(frame) - labeled_count
    )


# ============================================================
# 9. COMPARE 2D AND 3D JOINT ANGLES
# ============================================================

def compare_2d_3d(angles_2d, angles_3d):

    require(
        angles_2d["sha256"].equals(angles_3d["sha256"]),
        "2D and 3D records are not aligned."
    )

    records = []
    difference_records = []

    for joint in JOINT_ANGLE_NAMES:

        feature_2d = f"image_{joint}_angle"
        feature_3d = f"world_{joint}_angle"

        mask_2d = angles_2d[
            feature_2d + "_available"
        ].to_numpy(dtype=bool)

        mask_3d = angles_3d[
            feature_3d + "_available"
        ].to_numpy(dtype=bool)

        both = mask_2d & mask_3d
        only_2d = mask_2d & ~mask_3d
        only_3d = ~mask_2d & mask_3d
        neither = ~mask_2d & ~mask_3d

        values_2d = angles_2d.loc[
            both, feature_2d
        ].to_numpy(dtype=float)

        values_3d = angles_3d.loc[
            both, feature_3d
        ].to_numpy(dtype=float)

        differences = np.abs(
            values_2d - values_3d
        )

        correlation = np.nan

        if (
            len(differences) > 1
            and np.std(values_2d) > 0
            and np.std(values_3d) > 0
        ):

            correlation = float(
                np.corrcoef(
                    values_2d,
                    values_3d
                )[0, 1]
            )

        records.append({
            "joint_name": joint,
            "training_images": len(angles_3d),
            "available_2d": int(mask_2d.sum()),
            "available_3d": int(mask_3d.sum()),
            "both_available": int(both.sum()),
            "only_2d_available": int(only_2d.sum()),
            "only_3d_available": int(only_3d.sum()),
            "neither_available": int(neither.sum()),
            "availability_2d_percentage":
                100.0 * mask_2d.mean(),
            "availability_3d_percentage":
                100.0 * mask_3d.mean(),
            "mean_absolute_difference_degrees":
                differences.mean() if differences.size else np.nan,
            "median_absolute_difference_degrees":
                np.median(differences) if differences.size else np.nan,
            "maximum_absolute_difference_degrees":
                differences.max() if differences.size else np.nan,
            "percentile_95_absolute_difference":
                np.percentile(differences, 95)
                if differences.size else np.nan,
            "pearson_correlation": correlation
        })

        difference_records.extend({
            "joint_name": joint,
            "absolute_difference": float(value)
        } for value in differences)

    return (
        pd.DataFrame(records),
        pd.DataFrame(
            difference_records,
            columns=["joint_name", "absolute_difference"]
        )
    )


# ============================================================
# 10. GENERATE VISUALIZATIONS
# ============================================================

def create_figures(
    frame,
    availability,
    class_analysis,
    comparison,
    differences,
    failures
):

    features, _ = get_feature_columns()

    def save_figure(fig, name):

        fig.tight_layout()

        fig.savefig(
            ANGLE_3D_FIGURES_DIR / name,
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

    # Figure 1: 3D angle availability.
    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.barh(
        availability["joint_name"],
        availability["availability_percentage"]
    )

    ax.bar_label(bars, fmt="%.1f%%")
    ax.set_xlim(0, 105)
    ax.set_xlabel("Available angles (%)")
    ax.set_title("Training 3D Joint-angle Availability")

    save_figure(fig, "joint_angle_3d_availability.png")

    # Figure 2: 3D angle distributions.
    fig, axes = plt.subplots(
        2, 5, figsize=(19, 8)
    )

    for ax, feature in zip(axes.flat, features):

        ax.hist(
            frame[feature].dropna(),
            bins=np.linspace(0, 180, 37)
        )

        ax.set_title(
            feature.removeprefix("world_")
            .removesuffix("_angle")
            .replace("_", " ").title()
        )

        ax.set_xlim(0, 180)
        ax.set_xlabel("Degrees")
        ax.set_ylabel("Frequency")

    fig.suptitle("Training 3D Joint-angle Distributions")

    save_figure(fig, "joint_angle_3d_distributions.png")

    # Figure 3: Available angles per image.
    counts = frame[
        "available_angle_count"
    ].value_counts().reindex(
        range(11), fill_value=0
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(counts.index, counts.values)

    ax.bar_label(bars)
    ax.set_xticks(range(11))
    ax.set_xlabel("Available 3D angles")
    ax.set_ylabel("Training images")
    ax.set_title("3D Angle Availability per Image")

    save_figure(fig, "available_3d_angles_per_image.png")

    # Figure 4: Asana-wise availability.
    heatmap = class_analysis.pivot(
        index="asana_name",
        columns="feature_name",
        values="availability_percentage"
    ).reindex(columns=features)

    heatmap.columns = JOINT_ANGLE_NAMES

    fig, ax = plt.subplots(figsize=(15, 8))

    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".1f",
        vmin=0,
        vmax=100,
        cmap="viridis",
        ax=ax
    )

    ax.set_title("Asana-wise 3D Angle Availability (%)")
    ax.set_xlabel("Joint angle")
    ax.set_ylabel("Asana")

    save_figure(fig, "asana_3d_angle_availability_heatmap.png")

    # Figure 5: 2D versus 3D availability.
    positions = np.arange(len(comparison))

    fig, ax = plt.subplots(figsize=(14, 7))

    ax.bar(
        positions - 0.2,
        comparison["availability_2d_percentage"],
        width=0.4,
        label="2D"
    )

    ax.bar(
        positions + 0.2,
        comparison["availability_3d_percentage"],
        width=0.4,
        label="3D"
    )

    ax.set_xticks(
        positions,
        comparison["joint_name"],
        rotation=45,
        ha="right"
    )

    ax.set_ylim(0, 105)
    ax.set_ylabel("Availability (%)")
    ax.set_title("2D versus 3D Joint-angle Availability")
    ax.legend()

    save_figure(fig, "joint_angle_2d_3d_availability.png")

    # Figure 6: Paired angle differences.
    fig, ax = plt.subplots(figsize=(14, 7))

    if not differences.empty:

        sns.boxplot(
            data=differences,
            x="joint_name",
            y="absolute_difference",
            order=JOINT_ANGLE_NAMES,
            ax=ax
        )

        ax.tick_params(axis="x", rotation=45)

    else:

        ax.text(
            0.5, 0.5,
            "No paired measurements available",
            ha="center",
            va="center"
        )

    ax.set_xlabel("Joint")
    ax.set_ylabel("Absolute difference (degrees)")
    ax.set_title("Paired 2D and 3D Angle Differences")

    save_figure(fig, "joint_angle_2d_3d_differences.png")

    # Figure 7: Failure reasons.
    reason_counts = failures["reason"].value_counts()

    fig, ax = plt.subplots(figsize=(10, 5))

    if not reason_counts.empty:

        bars = ax.barh(
            reason_counts.index,
            reason_counts.values
        )

        ax.bar_label(bars)

    else:

        ax.text(
            0.5, 0.5,
            "No unavailable angles",
            ha="center",
            va="center"
        )

    ax.set_xlabel("Unavailable measurements")
    ax.set_title("3D Joint-angle Failure Reasons")

    save_figure(fig, "joint_angle_3d_failure_reasons.png")

    print("Seven visualization figures generated.")


# ============================================================
# 11. SAVE AND VERIFY FEATURE DATASET
# ============================================================

def save_feature_dataset(frame):

    features, masks = get_feature_columns()

    temporary_path = ANGLE_3D_TRAIN_PATH.with_suffix(".tmp")

    frame.to_csv(temporary_path, index=False)

    reloaded = pd.read_csv(temporary_path)

    require(
        reloaded.shape == frame.shape,
        "Serialized dataset shape mismatch."
    )

    require(
        list(reloaded.columns) == list(frame.columns),
        "Serialized column ordering changed."
    )

    require(
        reloaded["sha256"].equals(frame["sha256"]),
        "Serialized record ordering changed."
    )

    require(
        np.array_equal(
            reloaded[masks].to_numpy(),
            frame[masks].to_numpy()
        ),
        "Serialized availability masks changed."
    )

    require(
        np.allclose(
            reloaded[features].to_numpy(),
            frame[features].to_numpy(),
            atol=1e-10,
            rtol=0,
            equal_nan=True
        ),
        "Serialized angle values changed."
    )

    temporary_path.replace(ANGLE_3D_TRAIN_PATH)

    print("Serialized 3D feature dataset: VERIFIED")


# ============================================================
# 12. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 8.5: 3D JOINT-ANGLE EXTRACTION")
    print("=" * 70)

    engine_summary, summary_2d = verify_prerequisites()

    initial_hashes = verify_protected_files(
        engine_summary
    )

    initial_2d_hash = file_hash(
        ANGLE_2D_TRAIN_PATH
    )

    world, metadata, angles_2d, landmarks = (
        load_training_data()
    )

    frame, failures = extract_angles(
        world,
        metadata,
        landmarks
    )

    validate_dataset(frame, failures, world)

    independent_results = independently_verify_angles(
        frame,
        landmarks,
        engine_summary
    )

    availability, statistics = analyze_features(
        frame,
        failures
    )

    class_analysis, labeled_count, unlabeled_count = (
        analyze_classes(frame)
    )

    require(
        class_analysis["asana_name"].nunique() == 10,
        "Not all ten asana classes retained."
    )

    require(
        labeled_count == 4515,
        "Unexpected labeled training count."
    )

    comparison, differences = compare_2d_3d(
        angles_2d,
        frame
    )

    create_figures(
        frame,
        availability,
        class_analysis,
        comparison,
        differences,
        failures
    )

    save_feature_dataset(frame)

    failures.to_csv(
        ANGLE_3D_FAILURE_PATH, index=False
    )

    availability.to_csv(
        ANGLE_3D_AVAILABILITY_PATH, index=False
    )

    statistics.to_csv(
        ANGLE_3D_STATISTICS_PATH, index=False
    )

    class_analysis.to_csv(
        ANGLE_3D_CLASS_REPORT_PATH, index=False
    )

    comparison.to_csv(
        ANGLE_2D_3D_COMPARISON_PATH, index=False
    )

    final_hashes = verify_protected_files(
        engine_summary
    )

    require(
        initial_hashes == final_hashes,
        "Protected input files changed."
    )

    require(
        file_hash(ANGLE_2D_TRAIN_PATH) == initial_2d_hash,
        "2D feature dataset changed."
    )

    total_candidates = len(frame) * ANGLE_3D_EXPECTED_FEATURES

    total_available = int(
        frame["available_angle_count"].sum()
    )

    invalid_normalization = frame[
        ~frame["world_normalization_valid"]
    ]

    paired_count = int(
        comparison["both_available"].sum()
    )

    require(
        paired_count == len(differences),
        "Paired comparison count mismatch."
    )

    summary = {
        "phase": "8.5",
        "phase_name": "3D Joint-angle Extraction",
        "extraction_partition": "train",
        "training_images_processed": len(frame),
        "training_images_retained": len(frame),
        "asana_labeled_training_images": labeled_count,
        "training_images_without_asana_label": unlabeled_count,
        "asana_classes_retained": 10,

        "joint_angle_features": 10,
        "availability_masks": 10,

        "total_candidate_angle_measurements":
            total_candidates,

        "available_angle_measurements":
            total_available,

        "unavailable_angle_measurements":
            total_candidates - total_available,

        "angle_availability_percentage":
            100.0 * total_available / total_candidates,

        "mean_available_angles_per_image":
            float(frame["available_angle_count"].mean()),

        "median_available_angles_per_image":
            float(frame["available_angle_count"].median()),

        "images_with_all_ten_angles": int(
            (frame["available_angle_count"] == 10).sum()
        ),

        "images_with_at_least_one_angle": int(
            (frame["available_angle_count"] > 0).sum()
        ),

        "images_without_available_angles": int(
            (frame["available_angle_count"] == 0).sum()
        ),

        "images_without_valid_torso_normalization":
            len(invalid_normalization),

        "angles_available_without_torso_normalization":
            int(
                invalid_normalization[
                    "available_angle_count"
                ].sum()
            ),

        "images_with_angles_without_torso_normalization":
            int(
                (
                    invalid_normalization[
                        "available_angle_count"
                    ] > 0
                ).sum()
            ),

        "failure_reason_distribution": {
            str(name): int(count)
            for name, count
            in failures["reason"].value_counts().items()
        },

        "feature_dataset_shape": list(frame.shape),

        "availability_report_records": len(availability),
        "statistics_report_records": len(statistics),
        "class_analysis_records": len(class_analysis),
        "comparison_report_records": len(comparison),

        "comparison_2d_3d": {

            "available_2d_angles":
                summary_2d["available_angle_measurements"],

            "available_3d_angles":
                total_available,

            "both_available":
                paired_count,

            "only_2d_available":
                int(comparison["only_2d_available"].sum()),

            "only_3d_available":
                int(comparison["only_3d_available"].sum()),

            "neither_available":
                int(comparison["neither_available"].sum()),

            "mean_absolute_difference_degrees":
                float(differences["absolute_difference"].mean())
                if paired_count else None,

            "median_absolute_difference_degrees":
                float(differences["absolute_difference"].median())
                if paired_count else None,

            "comparison_establishes_anatomical_accuracy":
                False
        },

        "duplicate_output_hashes": 0,
        "protected_files_verified": len(final_hashes) + 1,
        "protected_files_unchanged": True,
        "feature_2d_dataset_unchanged": True,

        "original_split_assignments_preserved": True,
        "original_similarity_groups_preserved": True,

        "world_xyz_coordinates_used": True,
        "aspect_ratio_correction_applied": False,
        "torso_normalization_required": False,
        "reliability_masking_applied": True,

        "missing_values_preserved_as_nan": True,
        "availability_masks_binary": True,
        "angle_range_validation_passed": True,
        "serialized_dataset_verified": True,

        "visualization_figures_generated": 7,

        "validation_images_processed": 0,
        "test_images_processed": 0,
        "preprocessing_parameters_fitted": False,
        "imputation_applied": False,
        "models_trained": 0,
        "primary_records_removed": 0,
        "recovered_landmarks_merged": False,

        "feature_definitions_frozen": False,
        "vector_epsilon_frozen": False,
        "anatomical_accuracy_established": False,

        "output_dataset_sha256":
            file_hash(ANGLE_3D_TRAIN_PATH),

        "input_2d_dataset_sha256":
            initial_2d_hash,

        **independent_results,

        "angle_3d_extraction_completed": True,
        "ready_for_torso_orientation_features": True
    }

    write_json(
        ANGLE_3D_SUMMARY_PATH,
        summary
    )

    print("\n3D JOINT-ANGLE AVAILABILITY")

    print(
        availability[
            [
                "joint_name",
                "available_angles",
                "unavailable_angles",
                "availability_percentage"
            ]
        ].to_string(index=False)
    )

    print("\n2D AND 3D COMPARISON")

    print(
        comparison[
            [
                "joint_name",
                "both_available",
                "only_2d_available",
                "only_3d_available",
                "mean_absolute_difference_degrees"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("3D JOINT-ANGLE EXTRACTION SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nPHASE 8.5 COMPLETED SUCCESSFULLY")

    print(
        "READY FOR PHASE 8.6: "
        "TORSO AND BODY ORIENTATION FEATURES"
    )


if __name__ == "__main__":
    main()
