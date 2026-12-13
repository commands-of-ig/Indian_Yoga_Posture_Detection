
"""
Phase 8.8: Skeletal Distance and Ratio Feature Extraction.
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm

from skeletal_distance_engine import SkeletalDistanceEngine

from extract_bilateral_symmetry import (
    verify_prerequisites as verify_previous_prerequisites,
    protected_hashes as previous_protected_hashes
)

from extract_body_orientation import load_training_data

from extract_2d_joint_angles import (
    require,
    read_json,
    file_hash,
    write_json
)

from config import (
    POSE_LANDMARK_NAMES,
    POSE_LANDMARK_ATTRIBUTES,
    NORMALIZED_IMAGE_LANDMARK_PATH,
    NORMALIZED_WORLD_LANDMARK_PATH,
    NORMALIZATION_GENERATION_SUMMARY_PATH,
    ASANA_MANIFEST_PATH,
    SYMMETRY_TRAIN_PATH,
    SYMMETRY_SUMMARY_PATH,
    DISTANCE_TRAIN_PATH,
    DISTANCE_FAILURE_PATH,
    DISTANCE_SUMMARY_PATH,
    DISTANCE_AVAILABILITY_PATH,
    DISTANCE_STATISTICS_PATH,
    DISTANCE_CLASS_REPORT_PATH,
    DISTANCE_FIGURES_DIR,
    DISTANCE_EXPECTED_TRAIN_IMAGES,
    DISTANCE_EXPECTED_FEATURES,
    DISTANCE_VECTOR_EPSILON,
    DISTANCE_NUMERICAL_TOLERANCE,
    DISTANCE_VISIBILITY_THRESHOLD,
    DISTANCE_PRESENCE_THRESHOLD,
    SKELETAL_DISTANCE_PAIRS,
    SKELETAL_RATIO_PAIRS
)


# ============================================================
# 1. PREREQUISITE VERIFICATION
# ============================================================

def verify_prerequisites():

    engine_summary = verify_previous_prerequisites()

    summary = read_json(SYMMETRY_SUMMARY_PATH)

    require(
        summary["symmetry_feature_extraction_completed"],
        "Phase 8.7 is incomplete."
    )

    require(
        summary["ready_for_skeletal_distance_features"],
        "Phase 8.8 prerequisites failed."
    )

    require(
        summary["independent_numerical_validation_passed"],
        "Symmetry numerical validation failed."
    )

    require(
        summary["independent_mask_mismatches"] == 0,
        "Symmetry mask mismatches detected."
    )

    require(
        summary["training_images_retained"] == 4846,
        "Unexpected symmetry dataset size."
    )

    require(
        summary["validation_images_processed"] == 0
        and summary["test_images_processed"] == 0,
        "Unexpected validation or test processing."
    )

    require(
        file_hash(SYMMETRY_TRAIN_PATH)
        == summary["output_dataset_sha256"],
        "Symmetry dataset has changed."
    )

    normalization = read_json(
        NORMALIZATION_GENERATION_SUMMARY_PATH
    )

    expected = normalization["output_file_sha256"]

    for name, path in [
        (
            "normalized_image_landmarks",
            NORMALIZED_IMAGE_LANDMARK_PATH
        ),
        (
            "normalized_world_landmarks",
            NORMALIZED_WORLD_LANDMARK_PATH
        )
    ]:

        require(
            file_hash(path) == expected[name],
            f"Protected normalized file changed: {name}"
        )

    print("Phase 8.7 prerequisites: PASSED")

    return engine_summary


def protected_hashes(engine_summary):

    hashes = previous_protected_hashes(
        engine_summary
    )

    hashes["symmetry_dataset"] = file_hash(
        SYMMETRY_TRAIN_PATH
    )

    hashes["normalized_image_landmarks"] = file_hash(
        NORMALIZED_IMAGE_LANDMARK_PATH
    )

    hashes["normalized_world_landmarks"] = file_hash(
        NORMALIZED_WORLD_LANDMARK_PATH
    )

    hashes["resolved_asana_manifest"] = file_hash(
        ASANA_MANIFEST_PATH
    )

    return hashes


# ============================================================
# 2. SYNTHETIC ENGINE TESTS
# ============================================================

def run_synthetic_tests(engine):

    tests = []

    def check(name, condition):

        condition = bool(condition)

        tests.append({
            "test": name,
            "passed": condition
        })

        require(
            condition,
            f"Synthetic test failed: {name}"
        )

    def close(a, b):

        return np.allclose(
            a,
            b,
            atol=1e-8,
            rtol=0,
            equal_nan=True
        )

    # Known Euclidean distances.

    distance_cases = [
        ([0, 0], [3, 4], 5),
        ([0, 0], [0, 0], 0),
        ([-1, -1], [2, 3], 5),
        ([0, 0, 0], [1, 2, 2], 3),
        ([1, 2, 3], [1, 2, 3], 0),
        ([np.nan, 0], [1, 1], np.nan)
    ]

    for index, (a, b, expected) in enumerate(
        distance_cases
    ):

        check(
            f"known_distance_{index}",
            close(
                engine.euclidean_distance(a, b),
                expected
            )
        )

    # Known ratios and invalid denominators.

    ratio_cases = [
        (4, 2, 2),
        (1, 2, 0.5),
        (0, 2, 0),
        (10, 10, 1),
        (1, 0, np.nan),
        (1, -1, np.nan),
        (-1, 2, np.nan),
        (1, 1e-10, np.nan),
        (np.nan, 2, np.nan),
        (1, np.inf, np.nan)
    ]

    for index, (a, b, expected) in enumerate(
        ratio_cases
    ):

        check(
            f"known_ratio_{index}",
            close(
                engine.safe_ratio(a, b),
                expected
            )
        )

    # Synthetic skeleton with reliable landmarks.

    raw = np.zeros((33, 5), dtype=float)

    raw[:, 3:] = 1.0

    for index in range(33):

        raw[index, :3] = [
            index * 0.1,
            index * 0.2,
            index * 0.05
        ]

    normalized = raw.copy()
    mask = np.ones(33, dtype=int)

    for source in ["image", "world"]:

        def extract(r, n, m):

            return engine.extract(
                r,
                n,
                m,
                source,
                width=100,
                height=100
            )

        original = extract(
            raw, normalized, mask
        )

        check(
            f"{source}_feature_count",
            len(original["feature_values"]) == 26
        )

        check(
            f"{source}_all_available",
            original["available_features"] == 26
        )

        # Translation invariance.

        translated = raw.copy()

        translated[:, :3] += [3, 4, 5]

        result = extract(
            translated,
            translated,
            mask
        )

        check(
            f"{source}_translation_invariance",
            close(
                list(original["feature_values"].values()),
                list(result["feature_values"].values())
            )
        )

        # Raw scale invariance for distance ratios.

        scaled = raw.copy()
        scaled[:, :3] *= 5

        result = extract(
            scaled,
            normalized,
            mask
        )

        check(
            f"{source}_ratio_scale_invariance",
            close(
                list(original["feature_values"].values()),
                list(result["feature_values"].values())
            )
        )

        # Invalid normalized coordinates should not
        # automatically invalidate raw distance ratios.

        missing = normalized.copy()
        missing[:, :3] = np.nan

        result = extract(
            raw,
            missing,
            np.zeros(33, dtype=int)
        )

        check(
            f"{source}_torso_independence",
            result["available_features"] == 8
        )

        # Unreliable shoulder landmark.

        unreliable = raw.copy()
        unreliable[11, 3] = 0.2

        result = extract(
            unreliable,
            normalized,
            mask
        )

        check(
            f"{source}_unreliable_landmark",
            result["availability_masks"][
                f"{source}_shoulder_width_normalized_distance_available"
            ] == 0
        )

        check(
            f"{source}_unreliable_ratio",
            result["availability_masks"][
                f"{source}_shoulder_hip_width_ratio_available"
            ] == 0
        )

        check(
            f"{source}_independent_distance",
            result["availability_masks"][
                f"{source}_ankle_separation_normalized_distance_available"
            ] == 1
        )

        # A valid zero distance must remain available.

        coincident = normalized.copy()
        coincident[15, :3] = coincident[16, :3]

        result = extract(
            raw,
            coincident,
            mask
        )

        check(
            f"{source}_valid_zero_distance",
            result["feature_values"][
                f"{source}_wrist_separation_normalized_distance"
            ] == 0
            and result["availability_masks"][
                f"{source}_wrist_separation_normalized_distance_available"
            ] == 1
        )

        # Degenerate ratio denominator.

        degenerate = raw.copy()
        degenerate[23, :3] = degenerate[24, :3]

        result = extract(
            degenerate,
            normalized,
            mask
        )

        check(
            f"{source}_degenerate_denominator",
            result["availability_masks"][
                f"{source}_shoulder_hip_width_ratio_available"
            ] == 0
        )

    # Aspect-ratio correction.

    rectangular = raw.copy()
    rectangular[:, 1] *= 2

    square_result = engine.extract_image(
        raw,
        normalized,
        mask,
        width=100,
        height=100
    )

    rectangle_result = engine.extract_image(
        rectangular,
        normalized,
        mask,
        width=200,
        height=100
    )

    check(
        "image_aspect_ratio_correction",
        close(
            list(square_result["feature_values"].values()),
            list(rectangle_result["feature_values"].values())
        )
    )

    print(
        f"Synthetic tests: {len(tests)}/{len(tests)} PASSED"
    )

    return tests


# ============================================================
# 3. LOAD NORMALIZED TRAINING LANDMARKS
# ============================================================

def load_normalized_training(path, image):

    feature_columns = [
        f"norm_{name}_{attribute}"
        for name in POSE_LANDMARK_NAMES
        for attribute in POSE_LANDMARK_ATTRIBUTES
    ]

    mask_columns = [
        f"available_{name}"
        for name in POSE_LANDMARK_NAMES
    ]

    identity_columns = [
        "sha256",
        "image_path",
        "similarity_group_id",
        "split"
    ]

    columns = (
        identity_columns
        + ["normalization_valid"]
        + feature_columns
        + mask_columns
    )

    chunks = []

    for chunk in pd.read_csv(
        path,
        usecols=columns,
        chunksize=1000
    ):

        training = chunk[
            chunk["split"] == "train"
        ].copy()

        if not training.empty:
            chunks.append(training)

    frame = pd.concat(
        chunks,
        ignore_index=True
    )

    require(
        len(frame) == DISTANCE_EXPECTED_TRAIN_IMAGES,
        "Unexpected normalized training count."
    )

    require(
        frame["sha256"].is_unique,
        "Duplicate normalized landmark hashes."
    )

    require(
        set(frame["sha256"]) == set(image["sha256"]),
        "Normalized and baseline hashes differ."
    )

    frame = frame.set_index("sha256").loc[
        image["sha256"].tolist()
    ].reset_index()

    for column in identity_columns:

        require(
            frame[column].equals(
                image[column].reset_index(drop=True)
            ),
            f"Normalized metadata mismatch: {column}"
        )

    landmarks = frame[
        feature_columns
    ].to_numpy(dtype=float).reshape(-1, 33, 5)

    masks = frame[
        mask_columns
    ].to_numpy()

    require(
        np.isin(masks, [0, 1]).all(),
        "Invalid normalized coordinate masks."
    )

    masks = masks.astype(bool)

    coordinates = landmarks[:, :, :3]

    require(
        np.isfinite(coordinates[masks]).all(),
        "Available coordinates contain invalid values."
    )

    require(
        np.isnan(coordinates[~masks]).all(),
        "Unavailable coordinates must remain NaN."
    )

    return landmarks, masks


# ============================================================
# 4. FEATURE EXTRACTION
# ============================================================

def extract_features(
    engine,
    image,
    image_array,
    world_array,
    normalized_image,
    normalized_world,
    image_masks,
    world_masks
):

    records = []
    failures = []

    for index in tqdm(
        range(len(image)),
        desc="Extracting skeletal distances",
        unit="image"
    ):

        row = image.iloc[index]

        record = {
            "sha256": row["sha256"],
            "image_path": row["image_path"],
            "similarity_group_id":
                row["similarity_group_id"],
            "split": "train"
        }

        results = [
            engine.extract_image(
                image_array[index],
                normalized_image[index],
                image_masks[index],
                row["width"],
                row["height"]
            ),

            engine.extract_world(
                world_array[index],
                normalized_world[index],
                world_masks[index]
            )
        ]

        available_count = 0

        for result in results:

            record.update(
                result["feature_values"]
            )

            record.update(
                result["availability_masks"]
            )

            available_count += result[
                "available_features"
            ]

            for feature, reason in result[
                "failure_reasons"
            ].items():

                failures.append({
                    "sha256": row["sha256"],
                    "split": "train",
                    "feature_name": feature,
                    "reason": reason
                })

        record["available_distance_count"] = (
            available_count
        )

        record["unavailable_distance_count"] = (
            DISTANCE_EXPECTED_FEATURES - available_count
        )

        records.append(record)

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

def independently_verify(
    frame,
    image,
    image_array,
    world_array,
    normalized_image,
    normalized_world,
    image_masks,
    world_masks
):

    maximum_error = 0.0
    mask_mismatches = 0
    verified = 0

    def verify(feature, expected, valid):

        nonlocal maximum_error
        nonlocal mask_mismatches
        nonlocal verified

        actual = frame[
            feature
        ].to_numpy(dtype=float)

        actual_mask = frame[
            feature + "_available"
        ].to_numpy(dtype=bool)

        mask_mismatches += int(
            np.count_nonzero(
                actual_mask != valid
            )
        )

        require(
            np.isnan(actual[~valid]).all(),
            f"Missing-value mismatch: {feature}"
        )

        errors = np.abs(
            actual[valid] - expected[valid]
        )

        require(
            np.isfinite(errors).all(),
            f"Invalid numerical error: {feature}"
        )

        if errors.size:

            maximum_error = max(
                maximum_error,
                float(errors.max())
            )

        verified += int(valid.sum())

    sources = [
        (
            "image",
            image_array,
            normalized_image,
            image_masks
        ),
        (
            "world",
            world_array,
            normalized_world,
            world_masks
        )
    ]

    for source, raw, normalized, masks in sources:

        dimensions = 2 if source == "image" else 3

        raw_coordinates = raw[
            :, :, :dimensions
        ].copy()

        norm_coordinates = normalized[
            :, :, :dimensions
        ].copy()

        if source == "image":

            aspect_ratio = (
                image["height"].to_numpy(dtype=float)
                / image["width"].to_numpy(dtype=float)
            )

            raw_coordinates[:, :, 1] *= (
                aspect_ratio[:, None]
            )

        reliable = (
            np.isfinite(raw).all(axis=2)
            & (
                raw[:, :, 3]
                >= DISTANCE_VISIBILITY_THRESHOLD
            )
            & (raw[:, :, 3] <= 1.0)
            & (
                raw[:, :, 4]
                >= DISTANCE_PRESENCE_THRESHOLD
            )
            & (raw[:, :, 4] <= 1.0)
        )

        available = (
            masks
            & reliable
            & np.isfinite(
                norm_coordinates
            ).all(axis=2)
        )

        def calculate_distance(coordinates, a, b):

            difference = (
                coordinates[:, a]
                - coordinates[:, b]
            )

            return np.sqrt(
                np.sum(difference ** 2, axis=1)
            )

        # Independent normalized distance calculation.

        for name, (a, b) in (
            SKELETAL_DISTANCE_PAIRS.items()
        ):

            expected = calculate_distance(
                norm_coordinates, a, b
            )

            valid = (
                available[:, [a, b]].all(axis=1)
                & np.isfinite(expected)
            )

            verify(
                f"{source}_{name}_normalized_distance",
                expected,
                valid
            )

        # Independent ratio calculation.

        for name, pairs in (
            SKELETAL_RATIO_PAIRS.items()
        ):

            (a, b), (c, d) = pairs

            numerator = calculate_distance(
                raw_coordinates, a, b
            )

            denominator = calculate_distance(
                raw_coordinates, c, d
            )

            valid = (
                reliable[:, [a, b, c, d]].all(axis=1)
                & np.isfinite(numerator)
                & np.isfinite(denominator)
                & (
                    denominator
                    > DISTANCE_VECTOR_EPSILON
                )
            )

            expected = np.full(
                len(frame),
                np.nan
            )

            np.divide(
                numerator,
                denominator,
                out=expected,
                where=valid
            )

            valid &= np.isfinite(expected)

            verify(
                f"{source}_{name}_ratio",
                expected,
                valid
            )

    require(
        mask_mismatches == 0,
        "Independent mask verification failed."
    )

    require(
        maximum_error <= DISTANCE_NUMERICAL_TOLERANCE,
        "Independent numerical verification failed."
    )

    print("Independent numerical validation: PASSED")

    print(
        f"Maximum numerical error: "
        f"{maximum_error:.12e}"
    )

    return {
        "independently_verified_features": verified,
        "independent_mask_mismatches": mask_mismatches,
        "maximum_independent_numerical_error":
            maximum_error,
        "independent_numerical_validation_passed": True
    }


# ============================================================
# 6. DATASET VALIDATION
# ============================================================

def validate_dataset(frame, failures, image, features):

    masks = [
        feature + "_available"
        for feature in features
    ]

    require(
        len(frame) == DISTANCE_EXPECTED_TRAIN_IMAGES,
        "Unexpected output record count."
    )

    require(
        frame["sha256"].is_unique,
        "Duplicate output records."
    )

    for column in [
        "sha256",
        "image_path",
        "similarity_group_id",
        "split"
    ]:

        require(
            frame[column].equals(
                image[column].reset_index(drop=True)
            ),
            f"Output metadata changed: {column}"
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
        "Available feature values are invalid."
    )

    require(
        np.isnan(values[~available]).all(),
        "Unavailable features must remain NaN."
    )

    require(
        (values[available] >= 0).all(),
        "Negative distance or ratio detected."
    )

    require(
        np.array_equal(
            available.sum(axis=1),
            frame["available_distance_count"].to_numpy()
        ),
        "Available feature counts differ."
    )

    require(
        np.array_equal(
            (~available).sum(axis=1),
            frame["unavailable_distance_count"].to_numpy()
        ),
        "Unavailable feature counts differ."
    )

    require(
        len(failures) == int((~available).sum()),
        "Failure count mismatch."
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
        "Failure identities do not match missing features."
    )

    print("Dataset integrity validation: PASSED")


# ============================================================
# 7. FEATURE STATISTICS
# ============================================================

def analyze_features(frame, features):

    availability = []
    statistics = []

    for feature in features:

        values = frame[feature].dropna()

        count = len(values)

        family = (
            "distance"
            if feature.endswith("_normalized_distance")
            else "ratio"
        )

        availability.append({
            "feature_name": feature,
            "source": feature.split("_")[0],
            "feature_family": family,
            "training_images": len(frame),
            "available_features": count,
            "unavailable_features": len(frame) - count,
            "availability_percentage":
                100.0 * count / len(frame)
        })

        statistics.append({
            "feature_name": feature,
            "available_samples": count,
            "minimum": values.min(),
            "maximum": values.max(),
            "mean": values.mean(),
            "median": values.median(),
            "standard_deviation": values.std(ddof=0),
            "percentile_1": values.quantile(0.01),
            "percentile_5": values.quantile(0.05),
            "percentile_95": values.quantile(0.95),
            "percentile_99": values.quantile(0.99)
        })

    return (
        pd.DataFrame(availability),
        pd.DataFrame(statistics)
    )


# ============================================================
# 8. ASANA-WISE ANALYSIS
# ============================================================

def analyze_classes(frame, features):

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

    records = []

    for asana, group in labeled.groupby("asana_name"):

        for feature in features:

            values = group[feature].dropna()

            records.append({
                "asana_name": asana,
                "feature_name": feature,
                "training_images": len(group),
                "available_features": len(values),
                "availability_percentage":
                    100.0 * len(values) / len(group),
                "mean": values.mean(),
                "median": values.median(),
                "standard_deviation": values.std(ddof=0)
            })

    return (
        pd.DataFrame(records),
        int(labeled["asana_name"].notna().sum())
    )


# ============================================================
# 9. VISUALIZATION
# ============================================================

def create_figures(
    frame,
    availability,
    class_analysis,
    failures
):

    def save(fig, name):

        fig.tight_layout()

        fig.savefig(
            DISTANCE_FIGURES_DIR / name,
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

    # Figure 1: Feature availability.

    ordered = availability.sort_values(
        "availability_percentage"
    )

    fig, ax = plt.subplots(figsize=(14, 17))

    bars = ax.barh(
        ordered["feature_name"],
        ordered["availability_percentage"]
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        fontsize=7
    )

    ax.set_xlim(0, 110)
    ax.set_xlabel("Availability (%)")
    ax.set_title("Skeletal Feature Availability")

    save(fig, "skeletal_feature_availability.png")

    # Figure 2: Selected normalized distances.

    selected = [
        "wrist_separation",
        "ankle_separation",
        "left_wrist_ankle",
        "right_wrist_ankle",
        "left_hip_ankle",
        "right_hip_ankle"
    ]

    fig, axes = plt.subplots(
        2, 6,
        figsize=(21, 8)
    )

    for row, source in enumerate(["image", "world"]):

        for column, name in enumerate(selected):

            feature = (
                f"{source}_{name}_normalized_distance"
            )

            ax = axes[row, column]

            ax.hist(
                frame[feature].dropna(),
                bins=30
            )

            ax.set_title(
                f"{source}\n{name}",
                fontsize=9
            )

            ax.set_xlabel("Torso-normalized distance")

    save(fig, "normalized_distance_distributions.png")

    # Figure 3: Distance ratio distributions.

    fig, axes = plt.subplots(
        2, 8,
        figsize=(24, 8)
    )

    for row, source in enumerate(["image", "world"]):

        for column, name in enumerate(
            SKELETAL_RATIO_PAIRS
        ):

            feature = f"{source}_{name}_ratio"

            values = frame[feature].dropna()

            ax = axes[row, column]

            # Limit display to the 99th percentile.
            # Stored feature values remain unchanged.

            if not values.empty:

                upper = values.quantile(0.99)

                ax.hist(
                    values[values <= upper],
                    bins=30
                )

            ax.set_title(
                f"{source}\n{name}",
                fontsize=8
            )

    fig.suptitle(
        "Distance Ratios — Display up to 99th Percentile"
    )

    save(fig, "skeletal_ratio_distributions.png")

    # Figure 4: Asana-wise median world distances.

    subset = class_analysis[
        class_analysis["feature_name"].str.startswith(
            "world_"
        )
        & class_analysis["feature_name"].str.endswith(
            "_normalized_distance"
        )
    ]

    heatmap = subset.pivot(
        index="asana_name",
        columns="feature_name",
        values="median"
    )

    fig, ax = plt.subplots(figsize=(20, 8))

    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".2f",
        cmap="viridis",
        ax=ax
    )

    ax.set_title(
        "Median Normalized 3D Distances by Asana"
    )

    save(fig, "asana_world_distance_heatmap.png")

    # Figure 5: Asana-wise feature availability.

    heatmap = class_analysis.pivot(
        index="asana_name",
        columns="feature_name",
        values="availability_percentage"
    )

    fig, ax = plt.subplots(figsize=(28, 9))

    sns.heatmap(
        heatmap,
        vmin=0,
        vmax=100,
        cmap="viridis",
        ax=ax
    )

    ax.set_title(
        "Asana-wise Skeletal Feature Availability (%)"
    )

    save(fig, "asana_distance_availability.png")

    # Figure 6: Per-image feature availability.

    counts = frame[
        "available_distance_count"
    ].value_counts().reindex(
        range(53),
        fill_value=0
    )

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.bar(counts.index, counts.values)

    ax.set_xlabel("Available skeletal features")
    ax.set_ylabel("Training images")
    ax.set_title("Per-image Skeletal Feature Availability")

    save(fig, "skeletal_features_per_image.png")

    # Figure 7: Failure reasons.

    counts = failures["reason"].value_counts()

    fig, ax = plt.subplots(figsize=(12, 5))

    if not counts.empty:

        bars = ax.barh(
            counts.index,
            counts.values
        )

        ax.bar_label(bars)

    else:

        ax.text(
            0.5,
            0.5,
            "No unavailable features",
            ha="center"
        )

    ax.set_title("Skeletal Feature Failure Reasons")

    save(fig, "skeletal_distance_failure_reasons.png")

    print("Seven visualization figures generated.")


# ============================================================
# 10. SAVE AND VERIFY OUTPUT
# ============================================================

def save_dataset(frame, features):

    temporary = DISTANCE_TRAIN_PATH.with_suffix(".tmp")

    frame.to_csv(
        temporary,
        index=False
    )

    reloaded = pd.read_csv(temporary)

    masks = [
        feature + "_available"
        for feature in features
    ]

    require(
        reloaded.shape == frame.shape,
        "Serialized dataset shape changed."
    )

    require(
        list(reloaded.columns) == list(frame.columns),
        "Serialized feature schema changed."
    )

    for column in [
        "sha256",
        "image_path",
        "similarity_group_id",
        "split"
    ]:

        require(
            reloaded[column].equals(frame[column]),
            f"Serialized metadata changed: {column}"
        )

    require(
        np.array_equal(
            reloaded[masks].to_numpy(),
            frame[masks].to_numpy()
        ),
        "Serialized masks changed."
    )

    require(
        np.allclose(
            reloaded[features].to_numpy(dtype=float),
            frame[features].to_numpy(dtype=float),
            atol=1e-10,
            rtol=1e-12,
            equal_nan=True
        ),
        "Serialized feature values changed."
    )

    temporary.replace(DISTANCE_TRAIN_PATH)

    print("Serialized skeletal dataset: VERIFIED")


# ============================================================
# 11. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 8.8: SKELETAL DISTANCE AND RATIO FEATURES")
    print("=" * 70)

    engine_summary = verify_prerequisites()

    initial_hashes = protected_hashes(
        engine_summary
    )

    engine = SkeletalDistanceEngine()

    features = (
        engine.feature_names("image")
        + engine.feature_names("world")
    )

    require(
        len(features) == DISTANCE_EXPECTED_FEATURES,
        "Unexpected feature count."
    )

    tests = run_synthetic_tests(engine)

    image, image_array, world_array = (
        load_training_data()
    )

    image = image.reset_index(drop=True)

    require(
        len(image) == DISTANCE_EXPECTED_TRAIN_IMAGES,
        "Unexpected baseline training count."
    )

    require(
        set(image["split"]) == {"train"},
        "Non-training records detected."
    )

    normalized_image, image_masks = (
        load_normalized_training(
            NORMALIZED_IMAGE_LANDMARK_PATH,
            image
        )
    )

    normalized_world, world_masks = (
        load_normalized_training(
            NORMALIZED_WORLD_LANDMARK_PATH,
            image
        )
    )

    print("Normalized landmark alignment: PASSED")

    frame, failures = extract_features(
        engine,
        image,
        image_array,
        world_array,
        normalized_image,
        normalized_world,
        image_masks,
        world_masks
    )

    validate_dataset(
        frame,
        failures,
        image,
        features
    )

    independent_results = independently_verify(
        frame,
        image,
        image_array,
        world_array,
        normalized_image,
        normalized_world,
        image_masks,
        world_masks
    )

    availability, statistics = analyze_features(
        frame,
        features
    )

    class_analysis, labeled_count = analyze_classes(
        frame,
        features
    )

    require(
        labeled_count == 4515,
        "Unexpected labeled training count."
    )

    require(
        class_analysis["asana_name"].nunique() == 10,
        "Unexpected asana class count."
    )

    create_figures(
        frame,
        availability,
        class_analysis,
        failures
    )

    save_dataset(
        frame,
        features
    )

    failures.to_csv(
        DISTANCE_FAILURE_PATH,
        index=False
    )

    availability.to_csv(
        DISTANCE_AVAILABILITY_PATH,
        index=False
    )

    statistics.to_csv(
        DISTANCE_STATISTICS_PATH,
        index=False
    )

    class_analysis.to_csv(
        DISTANCE_CLASS_REPORT_PATH,
        index=False
    )

    final_hashes = protected_hashes(
        engine_summary
    )

    require(
        initial_hashes == final_hashes,
        "Protected input files changed."
    )

    total_candidates = len(frame) * len(features)

    total_available = int(
        frame["available_distance_count"].sum()
    )

    family_summary = {}

    for source in ["image", "world"]:

        for family in ["distance", "ratio"]:

            subset = availability[
                (availability["source"] == source)
                & (
                    availability["feature_family"]
                    == family
                )
            ]

            count = int(
                subset["available_features"].sum()
            )

            candidates = len(frame) * len(subset)

            family_summary[f"{source}_{family}"] = {
                "features": len(subset),
                "candidate_measurements": candidates,
                "available_measurements": count,
                "availability_percentage":
                    100.0 * count / candidates
            }

    summary = {
        "phase": "8.8",
        "phase_name": "Skeletal Distance and Ratio Features",
        "engine_version": "1.0",
        "extraction_partition": "train",

        "synthetic_tests_total": len(tests),
        "synthetic_tests_passed": len(tests),
        "synthetic_tests_failed": 0,
        "synthetic_test_results": tests,

        "training_images_processed": len(frame),
        "training_images_retained": len(frame),

        "asana_labeled_training_images": labeled_count,

        "training_images_without_asana_label":
            len(frame) - labeled_count,

        "asana_classes_retained": 10,

        "normalized_2d_distance_features": 18,
        "normalized_3d_distance_features": 18,
        "2d_distance_ratio_features": 8,
        "3d_distance_ratio_features": 8,

        "total_normalized_distance_features": 36,
        "total_ratio_features": 16,

        "total_skeletal_features": len(features),
        "availability_masks": len(features),

        "total_candidate_measurements": total_candidates,
        "available_measurements": total_available,

        "unavailable_measurements":
            total_candidates - total_available,

        "availability_percentage":
            100.0 * total_available / total_candidates,

        "mean_available_features_per_image":
            float(frame["available_distance_count"].mean()),

        "images_with_all_skeletal_features": int(
            (frame["available_distance_count"] == 52).sum()
        ),

        "images_without_skeletal_features": int(
            (frame["available_distance_count"] == 0).sum()
        ),

        "feature_family_summary": family_summary,

        "failure_reason_distribution": {
            str(name): int(count)
            for name, count in
            failures["reason"].value_counts().items()
        },

        "feature_dataset_shape": list(frame.shape),

        "availability_report_records": len(availability),
        "statistics_report_records": len(statistics),
        "class_analysis_records": len(class_analysis),

        "normalized_distances_require_valid_coordinates":
            True,

        "ratios_require_torso_normalization": False,

        "aspect_ratio_correction_applied_to_raw_image": True,

        "normalized_image_coordinates_corrected_twice":
            False,

        "valid_zero_distance_preserved": True,
        "degenerate_denominators_masked": True,
        "ratio_values_clipped": False,

        "visibility_threshold":
            DISTANCE_VISIBILITY_THRESHOLD,

        "presence_threshold":
            DISTANCE_PRESENCE_THRESHOLD,

        "proposed_vector_epsilon":
            DISTANCE_VECTOR_EPSILON,

        "protected_files_verified": len(final_hashes),
        "protected_files_unchanged": True,
        "protected_file_sha256": final_hashes,

        "original_split_assignments_preserved": True,
        "original_similarity_groups_preserved": True,

        "missing_values_preserved_as_nan": True,
        "availability_masks_binary": True,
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
        "anatomical_accuracy_established": False,

        "output_dataset_sha256":
            file_hash(DISTANCE_TRAIN_PATH),

        **independent_results,

        "skeletal_feature_extraction_completed": True,

        "ready_for_feature_reliability_masking": True
    }

    write_json(
        DISTANCE_SUMMARY_PATH,
        summary
    )

    print("\nSKELETAL FEATURE AVAILABILITY")

    print(
        availability[
            [
                "feature_name",
                "available_features",
                "availability_percentage"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("SKELETAL DISTANCE FEATURE SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nPHASE 8.8 COMPLETED SUCCESSFULLY")

    print(
        "READY FOR PHASE 8.9: "
        "FEATURE RELIABILITY AND AVAILABILITY MASKING"
    )


if __name__ == "__main__":
    main()
