"""
Phase 8.4: Training-only 2D Joint-angle Extraction.

Extracts ten principal image-based joint angles
using the validated JointAngleEngine.

Preserves:
- Original training records.
- Original similarity groups.
- Missing feature masks.
- Protected baseline datasets.

No imputation, model training or test-set analysis.
"""

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm

from joint_angle_engine import JointAngleEngine

from config import (
    FEATURE_ENGINEERING_HANDOVER_PATH,
    JOINT_ANGLE_ENGINE_SUMMARY_PATH,
    JOINT_ANGLE_DEFINITIONS_PATH,
    BASELINE_IMAGE_LANDMARK_PATH,
    NORMALIZATION_METADATA_PATH,
    ASANA_MANIFEST_PATH,

    POSE_LANDMARK_NAMES,
    POSE_LANDMARK_ATTRIBUTES,
    JOINT_ANGLE_NAMES,

    ANGLE_2D_TRAIN_PATH,
    ANGLE_2D_FAILURE_PATH,
    ANGLE_2D_SUMMARY_PATH,
    ANGLE_2D_AVAILABILITY_PATH,
    ANGLE_2D_STATISTICS_PATH,
    ANGLE_2D_CLASS_REPORT_PATH,
    ANGLE_2D_FIGURES_DIR,

    ANGLE_2D_EXPECTED_TRAIN_IMAGES,
    ANGLE_2D_EXPECTED_FEATURES,
    ANGLE_2D_EXTRACTION_PARTITION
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


def file_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def write_json(path, data):
    path.write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )


# ============================================================
# 2. VERIFY PREREQUISITES
# ============================================================

def verify_prerequisites():
    summary = read_json(
        JOINT_ANGLE_ENGINE_SUMMARY_PATH
    )

    require(
        summary["joint_angle_engine_validation_passed"],
        "Phase 8.3 numerical validation failed."
    )

    require(
        summary["ready_for_2d_angle_extraction"],
        "Phase 8.4 prerequisites failed."
    )

    require(
        summary["failed_tests"] == 0,
        "Failed synthetic tests detected."
    )

    require(
        summary["protected_files_unchanged"],
        "Protected files were modified."
    )

    require(
        not summary["feature_definitions_frozen"],
        "Unexpected frozen feature definitions."
    )

    require(
        ANGLE_2D_EXTRACTION_PARTITION == "train",
        "Only training extraction is permitted."
    )

    print("Phase 8.3 prerequisites: PASSED")

    return summary


# ============================================================
# 3. VERIFY PROTECTED INPUTS
# ============================================================

def verify_protected_files(engine_summary):
    handover = read_json(
        FEATURE_ENGINEERING_HANDOVER_PATH
    )

    hashes = {}

    for name, expected in handover[
        "protected_input_sha256"
    ].items():

        key = (
            "normalization_policy"
            if name == "final_normalization_policy"
            else name
        )

        path = Path(
            handover["input_files"][key]
        )

        actual = file_hash(path)

        require(
            actual == expected,
            f"Protected input changed: {name}"
        )

        hashes[name] = actual

    hashes["joint_angle_definitions"] = file_hash(
        JOINT_ANGLE_DEFINITIONS_PATH
    )

    require(
        hashes == engine_summary[
            "protected_file_sha256"
        ],
        "Protected hashes differ from Phase 8.3."
    )

    print("Protected file integrity: PASSED")

    return hashes


# ============================================================
# 4. LOAD TRAINING DATA ONLY
# ============================================================

def read_training_csv(path, usecols=None):
    chunks = []

    for chunk in pd.read_csv(
        path,
        chunksize=1000,
        usecols=usecols
    ):

        training = chunk[
            chunk["split"]
            == ANGLE_2D_EXTRACTION_PARTITION
        ]

        if not training.empty:
            chunks.append(training.copy())

    require(
        bool(chunks),
        f"No training records found: {path}"
    )

    return pd.concat(
        chunks,
        ignore_index=True
    )


def load_training_data():
    image = read_training_csv(
        BASELINE_IMAGE_LANDMARK_PATH
    )

    metadata = read_training_csv(
        NORMALIZATION_METADATA_PATH,
        usecols=[
            "sha256",
            "image_path",
            "similarity_group_id",
            "split",
            "width",
            "height",
            "image_normalization_valid"
        ]
    )

    require(
        len(image) == ANGLE_2D_EXPECTED_TRAIN_IMAGES,
        "Unexpected training image count."
    )

    require(
        image["sha256"].is_unique,
        "Duplicate baseline hashes detected."
    )

    require(
        metadata["sha256"].is_unique,
        "Duplicate normalization metadata hashes."
    )

    require(
        set(image["sha256"])
        == set(metadata["sha256"]),
        "Baseline and metadata records differ."
    )

    image = image.sort_values(
        "sha256"
    ).reset_index(drop=True)

    metadata = metadata.sort_values(
        "sha256"
    ).reset_index(drop=True)

    for column in [
        "sha256",
        "image_path",
        "similarity_group_id",
        "split",
        "width",
        "height"
    ]:

        require(
            image[column].equals(metadata[column]),
            f"Metadata mismatch: {column}"
        )

    require(
        np.isfinite(
            image[["width", "height"]]
            .to_numpy(dtype=float)
        ).all(),
        "Non-finite image dimensions."
    )

    require(
        (image[["width", "height"]] > 0)
        .all().all(),
        "Invalid image dimensions."
    )

    landmark_columns = [
        f"lm_{name}_{attribute}"
        for name in POSE_LANDMARK_NAMES
        for attribute in POSE_LANDMARK_ATTRIBUTES
    ]

    require(
        len(landmark_columns) == 165,
        "Unexpected landmark feature count."
    )

    require(
        set(landmark_columns).issubset(image.columns),
        "Required landmark columns are missing."
    )

    landmarks = image[
        landmark_columns
    ].to_numpy(
        dtype=np.float64
    ).reshape(-1, 33, 5)

    print(
        f"Training images loaded: {len(image)}"
    )

    print(
        f"Landmark array shape: {landmarks.shape}"
    )

    return image, metadata, landmarks


# ============================================================
# 5. FEATURE COLUMN DEFINITIONS
# ============================================================

def get_feature_columns():
    features = [
        f"image_{name}_angle"
        for name in JOINT_ANGLE_NAMES
    ]

    masks = [
        f"{name}_available"
        for name in features
    ]

    require(
        len(features) == ANGLE_2D_EXPECTED_FEATURES,
        "Unexpected 2D angle feature count."
    )

    return features, masks


# ============================================================
# 6. EXTRACT 2D JOINT ANGLES
# ============================================================

def extract_angles(image, metadata, landmarks):
    engine = JointAngleEngine()

    features, masks = get_feature_columns()

    records = []
    failures = []

    widths = image["width"].to_numpy()
    heights = image["height"].to_numpy()

    hashes = image["sha256"].to_numpy()

    normalization_valid = metadata[
        "image_normalization_valid"
    ].map(
        lambda value: str(value).lower() in [
            "true", "1"
        ]
    ).to_numpy()

    for index in tqdm(
        range(len(image)),
        desc="Extracting 2D joint angles",
        unit="image"
    ):

        result = engine.extract_image_angles(
            landmarks[index],
            width=widths[index],
            height=heights[index]
        )

        require(
            list(result["angle_values"]) == features,
            "Unexpected angle feature ordering."
        )

        require(
            list(result["availability_masks"]) == masks,
            "Unexpected availability mask ordering."
        )

        record = {
            "sha256": hashes[index],

            "image_path":
                image.iloc[index]["image_path"],

            "similarity_group_id":
                image.iloc[index]["similarity_group_id"],

            "split":
                ANGLE_2D_EXTRACTION_PARTITION,

            "width": int(widths[index]),

            "height": int(heights[index]),

            "image_normalization_valid":
                bool(normalization_valid[index]),

            "available_angle_count":
                result["available_angles"],

            "unavailable_angle_count":
                result["unavailable_angles"]
        }

        record.update(
            result["angle_values"]
        )

        record.update({
            name: int(value)
            for name, value in
            result["availability_masks"].items()
        })

        records.append(record)

        for feature, reason in result[
            "failure_reasons"
        ].items():

            if not result["availability_masks"][
                feature + "_available"
            ]:

                failures.append({
                    "sha256": hashes[index],
                    "split": "train",
                    "feature_name": feature,
                    "reason": reason
                })

    frame = pd.DataFrame(records)

    failure_frame = pd.DataFrame(
        failures,
        columns=[
            "sha256",
            "split",
            "feature_name",
            "reason"
        ]
    )

    return frame, failure_frame


# ============================================================
# 7. INDEPENDENT FEATURE VALIDATION
# ============================================================

def independently_verify_angles(
    frame,
    landmarks,
    engine_summary
):
    """
    Uses an independent atan2-based angle formula.

    Does not call JointAngleEngine for verification.
    """

    features, masks = get_feature_columns()

    # Independent anatomical triplet definitions.
    triplets = [
        (11, 13, 15),
        (12, 14, 16),
        (13, 11, 23),
        (14, 12, 24),
        (11, 23, 25),
        (12, 24, 26),
        (23, 25, 27),
        (24, 26, 28),
        (25, 27, 31),
        (26, 28, 32)
    ]

    epsilon = engine_summary[
        "proposed_vector_epsilon"
    ]

    visibility_threshold = engine_summary[
        "visibility_threshold"
    ]

    presence_threshold = engine_summary[
        "presence_threshold"
    ]

    tolerance = engine_summary[
        "numerical_tolerance_degrees"
    ]

    coordinates = landmarks[:, :, :2].copy()

    aspect_ratio = (
        frame["height"].to_numpy(dtype=float)
        / frame["width"].to_numpy(dtype=float)
    )

    coordinates[:, :, 1] *= aspect_ratio[:, None]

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

    for feature, mask_name, triplet in zip(
        features,
        masks,
        triplets
    ):

        a, b, c = triplet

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
            mask_name
        ].to_numpy(dtype=bool)

        mask_mismatches += int(
            np.count_nonzero(
                expected_available != actual_available
            )
        )

        valid = expected_available & actual_available

        u_valid = u[valid]
        v_valid = v[valid]

        # Independent 2D determinant and dot product.
        determinant = (
            u_valid[:, 0] * v_valid[:, 1]
            - u_valid[:, 1] * v_valid[:, 0]
        )

        dot = np.sum(
            u_valid * v_valid,
            axis=1
        )

        expected_angles = np.degrees(
            np.arctan2(
                np.abs(determinant),
                dot
            )
        )

        actual_angles = frame[
            feature
        ].to_numpy(dtype=float)[valid]

        errors = np.abs(
            expected_angles - actual_angles
        )

        if len(errors):
            maximum_error = max(
                maximum_error,
                float(errors.max())
            )

        verified_angles += len(errors)

    require(
        mask_mismatches == 0,
        "Independent availability mask mismatch."
    )

    require(
        maximum_error <= tolerance,
        "Independent numerical verification failed."
    )

    print(
        "Independent atan2 verification: PASSED"
    )

    print(
        f"Maximum angle error: {maximum_error:.12e}"
    )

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
# 8. VERIFY DATASET INTEGRITY
# ============================================================

def validate_dataset(frame, failures, image):
    features, masks = get_feature_columns()

    require(
        len(frame) == ANGLE_2D_EXPECTED_TRAIN_IMAGES,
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
        "split",
        "width",
        "height"
    ]:

        require(
            frame[column].equals(image[column]),
            f"Original metadata changed: {column}"
        )

    values = frame[
        features
    ].to_numpy(dtype=float)

    mask_values = frame[
        masks
    ].to_numpy()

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
        "Angle outside permitted range."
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

    expected_failures = {
        (frame.iloc[row]["sha256"], features[column])
        for row, column in zip(
            *np.where(~available)
        )
    }

    actual_failures = set(
        zip(
            failures["sha256"],
            failures["feature_name"]
        )
    )

    require(
        expected_failures == actual_failures,
        "Failure records do not match unavailable angles."
    )

    print("Feature dataset integrity: PASSED")


# ============================================================
# 9. FEATURE AVAILABILITY ANALYSIS
# ============================================================

def analyze_availability(frame, failures):
    features, masks = get_feature_columns()

    records = []

    for feature, mask in zip(features, masks):
        available = int(frame[mask].sum())

        unavailable = len(frame) - available

        feature_failures = failures[
            failures["feature_name"] == feature
        ]

        records.append({
            "feature_name": feature,

            "joint_name": feature.removeprefix(
                "image_"
            ).removesuffix("_angle"),

            "training_images": len(frame),

            "available_angles": available,

            "unavailable_angles": unavailable,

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

    return pd.DataFrame(records)


# ============================================================
# 10. ANGLE STATISTICS
# ============================================================

def analyze_statistics(frame):
    features, _ = get_feature_columns()

    records = []

    for feature in features:
        values = frame[feature].dropna()

        records.append({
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

    return pd.DataFrame(records)


# ============================================================
# 11. ASANA-WISE FEATURE ANALYSIS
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

    for asana, group in labeled.groupby(
        "asana_name"
    ):

        for feature, mask in zip(features, masks):
            available = int(group[mask].sum())

            records.append({
                "asana_name": asana,
                "feature_name": feature,
                "training_images": len(group),
                "available_angles": available,
                "unavailable_angles":
                    len(group) - available,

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
# 12. GENERATE VISUALIZATIONS
# ============================================================

def create_figures(
    frame,
    availability,
    class_analysis,
    failures
):
    features, _ = get_feature_columns()

    # Figure 1: Joint-angle availability.
    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(
        availability["joint_name"],
        availability["availability_percentage"]
    )

    ax.set_xlim(0, 105)
    ax.set_xlabel("Available angles (%)")
    ax.set_title("Training 2D Joint-angle Availability")

    ax.bar_label(
        ax.containers[0],
        fmt="%.1f%%"
    )

    fig.tight_layout()

    fig.savefig(
        ANGLE_2D_FIGURES_DIR
        / "joint_angle_availability.png",
        dpi=160
    )

    plt.close(fig)

    # Figure 2: Angle distributions.
    fig, axes = plt.subplots(
        2, 5,
        figsize=(19, 8)
    )

    for ax, feature in zip(
        axes.flat,
        features
    ):

        ax.hist(
            frame[feature].dropna(),
            bins=np.linspace(0, 180, 37)
        )

        ax.set_title(
            feature.removeprefix(
                "image_"
            ).removesuffix(
                "_angle"
            ).replace("_", " ").title()
        )

        ax.set_xlim(0, 180)
        ax.set_xlabel("Angle (degrees)")
        ax.set_ylabel("Frequency")

    fig.suptitle(
        "Training 2D Joint-angle Distributions"
    )

    fig.tight_layout()

    fig.savefig(
        ANGLE_2D_FIGURES_DIR
        / "joint_angle_distributions.png",
        dpi=160
    )

    plt.close(fig)

    # Figure 3: Available angles per image.
    counts = frame[
        "available_angle_count"
    ].value_counts().reindex(
        range(11),
        fill_value=0
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        counts.index,
        counts.values
    )

    ax.bar_label(bars)
    ax.set_xticks(range(11))
    ax.set_xlabel("Available angles per image")
    ax.set_ylabel("Training images")
    ax.set_title("Per-image 2D Feature Availability")

    fig.tight_layout()

    fig.savefig(
        ANGLE_2D_FIGURES_DIR
        / "available_angles_per_image.png",
        dpi=160
    )

    plt.close(fig)

    # Figure 4: Class-wise availability.
    heatmap = class_analysis.pivot(
        index="asana_name",
        columns="feature_name",
        values="availability_percentage"
    ).reindex(columns=features)

    heatmap.columns = [
        name.removeprefix(
            "image_"
        ).removesuffix("_angle")
        for name in heatmap.columns
    ]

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

    ax.set_title(
        "Asana-wise 2D Angle Availability (%)"
    )

    ax.set_xlabel("Joint angle")
    ax.set_ylabel("Asana")

    fig.tight_layout()

    fig.savefig(
        ANGLE_2D_FIGURES_DIR
        / "asana_angle_availability_heatmap.png",
        dpi=160
    )

    plt.close(fig)

    # Figure 5: Unavailable angle reasons.
    reason_counts = failures[
        "reason"
    ].value_counts()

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

    ax.set_xlabel("Unavailable angle measurements")
    ax.set_title("2D Joint-angle Failure Reasons")

    fig.tight_layout()

    fig.savefig(
        ANGLE_2D_FIGURES_DIR
        / "angle_failure_reasons.png",
        dpi=160
    )

    plt.close(fig)

    print("Five visualization figures generated.")


# ============================================================
# 13. SAVE AND VERIFY FEATURE DATASET
# ============================================================

def save_feature_dataset(frame):
    features, masks = get_feature_columns()

    temporary_path = ANGLE_2D_TRAIN_PATH.with_suffix(
        ".tmp"
    )

    frame.to_csv(
        temporary_path,
        index=False
    )

    reloaded = pd.read_csv(
        temporary_path
    )

    require(
        reloaded.shape == frame.shape,
        "Serialized dataset shape mismatch."
    )

    require(
        list(reloaded.columns) == list(frame.columns),
        "Serialized column order mismatch."
    )

    require(
        reloaded["sha256"].equals(frame["sha256"]),
        "Serialized record ordering mismatch."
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

    temporary_path.replace(
        ANGLE_2D_TRAIN_PATH
    )

    print("Serialized feature dataset: VERIFIED")


# ============================================================
# 14. MAIN PIPELINE
# ============================================================

def main():
    print("=" * 70)
    print("PHASE 8.4: 2D JOINT-ANGLE EXTRACTION")
    print("=" * 70)

    engine_summary = verify_prerequisites()

    initial_hashes = verify_protected_files(
        engine_summary
    )

    image, metadata, landmarks = load_training_data()

    frame, failures = extract_angles(
        image,
        metadata,
        landmarks
    )

    validate_dataset(
        frame,
        failures,
        image
    )

    independent_results = independently_verify_angles(
        frame,
        landmarks,
        engine_summary
    )

    availability = analyze_availability(
        frame,
        failures
    )

    statistics = analyze_statistics(frame)

    class_analysis, labeled_count, unlabeled_count = (
        analyze_classes(frame)
    )

    require(
        class_analysis["asana_name"].nunique() == 10,
        "Not all ten asana classes retained."
    )

    require(
        labeled_count == 4515,
        "Unexpected labeled training record count."
    )

    create_figures(
        frame,
        availability,
        class_analysis,
        failures
    )

    save_feature_dataset(frame)

    failures.to_csv(
        ANGLE_2D_FAILURE_PATH,
        index=False
    )

    availability.to_csv(
        ANGLE_2D_AVAILABILITY_PATH,
        index=False
    )

    statistics.to_csv(
        ANGLE_2D_STATISTICS_PATH,
        index=False
    )

    class_analysis.to_csv(
        ANGLE_2D_CLASS_REPORT_PATH,
        index=False
    )

    final_hashes = verify_protected_files(
        engine_summary
    )

    require(
        initial_hashes == final_hashes,
        "Protected input files changed."
    )

    total_candidates = (
        len(frame) * ANGLE_2D_EXPECTED_FEATURES
    )

    total_available = int(
        frame["available_angle_count"].sum()
    )

    total_unavailable = (
        total_candidates - total_available
    )

    invalid_normalization = frame[
        ~frame["image_normalization_valid"]
    ]

    reason_counts = {
        str(name): int(count)
        for name, count in failures[
            "reason"
        ].value_counts().items()
    }

    summary = {
        "phase": "8.4",

        "phase_name":
            "2D Joint-angle Extraction",

        "extraction_partition": "train",

        "training_images_processed":
            len(frame),

        "training_images_retained":
            len(frame),

        "asana_labeled_training_images":
            labeled_count,

        "training_images_without_asana_label":
            unlabeled_count,

        "asana_classes_retained":
            int(class_analysis["asana_name"].nunique()),

        "joint_angle_features":
            ANGLE_2D_EXPECTED_FEATURES,

        "availability_masks":
            ANGLE_2D_EXPECTED_FEATURES,

        "total_candidate_angle_measurements":
            total_candidates,

        "available_angle_measurements":
            total_available,

        "unavailable_angle_measurements":
            total_unavailable,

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

        "failure_reason_distribution":
            reason_counts,

        "feature_dataset_shape":
            list(frame.shape),

        "availability_report_records":
            len(availability),

        "statistics_report_records":
            len(statistics),

        "class_analysis_records":
            len(class_analysis),

        "duplicate_output_hashes": 0,

        "protected_files_verified":
            len(final_hashes),

        "protected_files_unchanged": True,

        "original_split_assignments_preserved": True,

        "original_similarity_groups_preserved": True,

        "aspect_ratio_correction_applied": True,

        "image_z_used_for_angle_geometry": False,

        "torso_normalization_required": False,

        "reliability_masking_applied": True,

        "missing_values_preserved_as_nan": True,

        "availability_masks_binary": True,

        "angle_range_validation_passed": True,

        "serialized_dataset_verified": True,

        "visualization_figures_generated": 5,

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
            file_hash(ANGLE_2D_TRAIN_PATH),

        **independent_results,

        "angle_2d_extraction_completed": True,

        "ready_for_3d_angle_extraction": True
    }

    write_json(
        ANGLE_2D_SUMMARY_PATH,
        summary
    )

    print("\nJOINT-ANGLE AVAILABILITY")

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

    print("\n" + "=" * 70)
    print("2D JOINT-ANGLE EXTRACTION SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nPHASE 8.4 COMPLETED SUCCESSFULLY")

    print(
        "READY FOR PHASE 8.5: "
        "3D JOINT-ANGLE EXTRACTION"
    )


if __name__ == "__main__":
    main()