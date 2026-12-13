
"""
Phase 8.7: Bilateral Symmetry Feature Extraction.
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm

from bilateral_symmetry_engine import (
    BilateralSymmetryEngine
)

from extract_body_orientation import (
    verify_prerequisites as verify_angle_prerequisites,
    protected_hashes as previous_protected_hashes,
    load_training_data
)

from extract_2d_joint_angles import (
    require,
    read_json,
    file_hash,
    write_json
)

from config import (
    ANGLE_2D_TRAIN_PATH,
    ANGLE_3D_TRAIN_PATH,
    ORIENTATION_TRAIN_PATH,
    ORIENTATION_SUMMARY_PATH,
    ASANA_MANIFEST_PATH,
    SYMMETRY_TRAIN_PATH,
    SYMMETRY_FAILURE_PATH,
    SYMMETRY_SUMMARY_PATH,
    SYMMETRY_AVAILABILITY_PATH,
    SYMMETRY_STATISTICS_PATH,
    SYMMETRY_CLASS_REPORT_PATH,
    SYMMETRY_FIGURES_DIR,
    SYMMETRY_EXPECTED_TRAIN_IMAGES,
    SYMMETRY_EXPECTED_FEATURES,
    SYMMETRY_JOINTS,
    SYMMETRY_LIMB_PAIRS,
    SYMMETRY_VECTOR_EPSILON,
    SYMMETRY_VISIBILITY_THRESHOLD,
    SYMMETRY_PRESENCE_THRESHOLD,
    SYMMETRY_NUMERICAL_TOLERANCE
)


# ============================================================
# 1. VERIFY PREREQUISITES
# ============================================================

def verify_prerequisites():

    engine_summary = verify_angle_prerequisites()

    orientation_summary = read_json(
        ORIENTATION_SUMMARY_PATH
    )

    require(
        orientation_summary[
            "orientation_feature_extraction_completed"
        ],
        "Phase 8.6 has not completed."
    )

    require(
        orientation_summary[
            "ready_for_bilateral_symmetry_features"
        ],
        "Phase 8.7 prerequisites failed."
    )

    require(
        orientation_summary[
            "independent_numerical_validation_passed"
        ],
        "Orientation numerical validation failed."
    )

    require(
        orientation_summary["independent_mask_mismatches"] == 0,
        "Orientation mask mismatches detected."
    )

    require(
        orientation_summary["training_images_retained"] == 4846,
        "Unexpected orientation record count."
    )

    require(
        orientation_summary["validation_images_processed"] == 0
        and orientation_summary["test_images_processed"] == 0,
        "Unexpected validation or test processing."
    )

    require(
        file_hash(ORIENTATION_TRAIN_PATH)
        == orientation_summary["output_dataset_sha256"],
        "Orientation dataset has changed."
    )

    print("Phase 8.6 prerequisites: PASSED")

    return engine_summary


def protected_hashes(engine_summary):

    hashes = previous_protected_hashes(
        engine_summary
    )

    hashes["orientation_dataset"] = file_hash(
        ORIENTATION_TRAIN_PATH
    )

    return hashes


# ============================================================
# 2. SYNTHETIC ENGINE TESTS
# ============================================================

def run_synthetic_tests(engine):

    tests = []

    def check(name, condition):

        tests.append({
            "test": name,
            "passed": bool(condition)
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

    angle_cases = [
        (90, 90, 0, 0),
        (150, 120, 30, 30),
        (120, 150, 30, -30),
        (180, 0, 180, 180),
        (0, 180, 180, -180),
        (0, 0, 0, 0),
        (np.nan, 90, np.nan, np.nan),
        (-10, 90, np.nan, np.nan),
        (190, 90, np.nan, np.nan)
    ]

    for index, case in enumerate(angle_cases):

        left, right, absolute, signed = case

        check(
            f"angle_difference_{index}",
            close(
                engine.angle_difference(left, right),
                [absolute, signed]
            )
        )

    length_cases = [
        (1, 1, 0, 0),
        (2, 1, 1 / 3, 1 / 3),
        (1, 2, 1 / 3, -1 / 3),
        (20, 10, 1 / 3, 1 / 3),
        (0, 1, np.nan, np.nan),
        (1, 0, np.nan, np.nan),
        (0, 0, np.nan, np.nan),
        (np.nan, 1, np.nan, np.nan),
        (-1, 1, np.nan, np.nan)
    ]

    for index, case in enumerate(length_cases):

        left, right, absolute, signed = case

        check(
            f"length_asymmetry_{index}",
            close(
                engine.length_asymmetry(left, right),
                [absolute, signed]
            )
        )

    landmarks = np.zeros((33, 5), dtype=float)
    landmarks[:, 3:] = 1.0

    pairs = [
        (11, 12),
        (13, 14),
        (15, 16),
        (23, 24),
        (25, 26),
        (27, 28),
        (31, 32)
    ]

    for index, (left, right) in enumerate(pairs):

        landmarks[left, :3] = [-1, index, 0]
        landmarks[right, :3] = [1, index, 0]

    for source in ["image", "world"]:

        angles = {}
        masks = {}

        for joint in SYMMETRY_JOINTS:

            for side in ["left", "right"]:

                name = f"{source}_{side}_{joint}_angle"

                angles[name] = 120.0
                masks[name + "_available"] = 1

        def extract(points, a=angles, m=masks):

            return engine.extract(
                points,
                source,
                a,
                m,
                width=100,
                height=100
            )

        result = extract(landmarks)

        check(
            f"{source}_feature_count",
            len(result["feature_values"]) == 20
        )

        check(
            f"{source}_all_available",
            result["available_features"] == 20
        )

        check(
            f"{source}_perfect_symmetry",
            close(
                list(result["feature_values"].values()),
                np.zeros(20)
            )
        )

        changed = angles.copy()

        changed[f"{source}_left_elbow_angle"] = 150

        result = extract(landmarks, changed)

        check(
            f"{source}_signed_elbow_difference",
            close(
                result["feature_values"][
                    f"{source}_elbow_angle_signed_difference"
                ],
                30
            )
        )

        missing_masks = masks.copy()

        missing_masks[
            f"{source}_left_elbow_angle_available"
        ] = 0

        result = extract(
            landmarks,
            angles,
            missing_masks
        )

        check(
            f"{source}_missing_angle_propagation",
            result["available_features"] == 18
        )

        unreliable = landmarks.copy()
        unreliable[11, 3] = 0.2

        result = extract(unreliable)

        check(
            f"{source}_unreliable_limb",
            result["availability_masks"][
                f"{source}_upper_arm_length_abs_asymmetry_available"
            ] == 0
        )

        check(
            f"{source}_independent_limb",
            result["availability_masks"][
                f"{source}_thigh_length_abs_asymmetry_available"
            ] == 1
        )

        degenerate = landmarks.copy()

        degenerate[13, :3] = degenerate[11, :3]

        result = extract(degenerate)

        check(
            f"{source}_degenerate_limb",
            np.isnan(
                result["feature_values"][
                    f"{source}_upper_arm_length_abs_asymmetry"
                ]
            )
        )

        scaled = landmarks.copy()
        scaled[:, :3] *= 5

        translated = landmarks.copy()
        translated[:, :3] += [4, 8, 3]

        original = extract(landmarks)

        for name, points in [
            ("scale", scaled),
            ("translation", translated)
        ]:

            result = extract(points)

            check(
                f"{source}_{name}_invariance",
                close(
                    list(result["feature_values"].values()),
                    list(original["feature_values"].values())
                )
            )

    # Non-zero image aspect-ratio test.
    asymmetric = landmarks.copy()

    asymmetric[13, :2] = [-0.5, 1.5]

    rectangular = asymmetric.copy()
    rectangular[:, 1] *= 2

    angles = {
        f"image_{side}_{joint}_angle": 120.0
        for joint in SYMMETRY_JOINTS
        for side in ["left", "right"]
    }

    masks = {
        name + "_available": 1
        for name in angles
    }

    original = engine.extract_image(
        asymmetric, angles, masks, 100, 100
    )

    corrected = engine.extract_image(
        rectangular, angles, masks, 200, 100
    )

    check(
        "image_aspect_ratio_correction",
        close(
            list(original["feature_values"].values()),
            list(corrected["feature_values"].values())
        )
    )

    print(
        f"Synthetic symmetry tests: "
        f"{len(tests)}/{len(tests)} PASSED"
    )

    return tests


# ============================================================
# 3. LOAD PREVIOUS ANGLE FEATURES
# ============================================================

def load_angle_features(image):

    datasets = {}

    for source, path in [
        ("image", ANGLE_2D_TRAIN_PATH),
        ("world", ANGLE_3D_TRAIN_PATH)
    ]:

        frame = pd.read_csv(path)

        frame = frame.sort_values(
            "sha256"
        ).reset_index(drop=True)

        require(
            len(frame) == SYMMETRY_EXPECTED_TRAIN_IMAGES,
            f"Unexpected angle record count: {source}"
        )

        require(
            frame["sha256"].is_unique,
            "Duplicate angle hashes."
        )

        for column in [
            "sha256",
            "image_path",
            "similarity_group_id",
            "split"
        ]:

            require(
                frame[column].equals(image[column]),
                f"Angle alignment mismatch: {column}"
            )

        for joint in SYMMETRY_JOINTS:

            for side in ["left", "right"]:

                feature = f"{source}_{side}_{joint}_angle"

                values = frame[
                    feature
                ].to_numpy(dtype=float)

                masks = frame[
                    feature + "_available"
                ].to_numpy()

                require(
                    np.isin(masks, [0, 1]).all(),
                    f"Invalid angle mask: {feature}"
                )

                valid = masks.astype(bool)

                require(
                    np.isfinite(values[valid]).all()
                    and np.isnan(values[~valid]).all(),
                    f"Angle mask/value mismatch: {feature}"
                )

                require(
                    (
                        (values[valid] >= 0)
                        & (values[valid] <= 180)
                    ).all(),
                    f"Invalid angle range: {feature}"
                )

        datasets[source] = frame

    print("Previous joint-angle datasets aligned: PASSED")

    return datasets


# ============================================================
# 4. EXTRACT SYMMETRY FEATURES
# ============================================================

def extract_features(
    engine,
    image,
    image_array,
    world_array,
    angle_datasets
):

    records = []
    failures = []

    for index in tqdm(
        range(len(image)),
        desc="Extracting bilateral symmetry",
        unit="image"
    ):

        row = image.iloc[index]

        record = {
            "sha256": row["sha256"],
            "image_path": row["image_path"],
            "similarity_group_id": row["similarity_group_id"],
            "split": "train"
        }

        available_count = 0

        for source, landmarks in [
            ("image", image_array[index]),
            ("world", world_array[index])
        ]:

            angle_row = angle_datasets[source].iloc[index]

            angle_values = {}
            angle_masks = {}

            for joint in SYMMETRY_JOINTS:

                for side in ["left", "right"]:

                    feature = (
                        f"{source}_{side}_{joint}_angle"
                    )

                    angle_values[feature] = angle_row[feature]

                    mask = feature + "_available"

                    angle_masks[mask] = angle_row[mask]

            result = engine.extract(
                landmarks,
                source,
                angle_values,
                angle_masks,
                width=row["width"],
                height=row["height"]
            )

            record.update(result["feature_values"])

            record.update(result["availability_masks"])

            available_count += result["available_features"]

            for feature, reason in result[
                "failure_reasons"
            ].items():

                failures.append({
                    "sha256": row["sha256"],
                    "split": "train",
                    "feature_name": feature,
                    "reason": reason
                })

        record["available_symmetry_count"] = available_count

        record["unavailable_symmetry_count"] = (
            SYMMETRY_EXPECTED_FEATURES - available_count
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
    angle_datasets
):

    maximum_error = 0.0
    mask_mismatches = 0
    verified = 0

    independent_pairs = {
        "upper_arm": (11, 13, 12, 14),
        "forearm": (13, 15, 14, 16),
        "thigh": (23, 25, 24, 26),
        "lower_leg": (25, 27, 26, 28),
        "foot": (27, 31, 28, 32)
    }

    def verify(feature, expected, valid):

        nonlocal maximum_error, mask_mismatches, verified

        actual = frame[
            feature
        ].to_numpy(dtype=float)

        actual_mask = frame[
            feature + "_available"
        ].to_numpy(dtype=bool)

        mask_mismatches += int(
            np.count_nonzero(actual_mask != valid)
        )

        errors = np.abs(
            actual[valid] - expected[valid]
        )

        require(
            np.isfinite(errors).all(),
            f"Non-finite verification error: {feature}"
        )

        if errors.size:

            maximum_error = max(
                maximum_error,
                float(errors.max())
            )

        verified += int(valid.sum())

    for source, landmarks in [
        ("image", image_array),
        ("world", world_array)
    ]:

        angles = angle_datasets[source]

        # Independent angle symmetry reconstruction.
        for joint in [
            "elbow",
            "shoulder",
            "hip",
            "knee",
            "ankle"
        ]:

            left = f"{source}_left_{joint}_angle"
            right = f"{source}_right_{joint}_angle"

            valid = (
                angles[left + "_available"].to_numpy(dtype=bool)
                & angles[right + "_available"].to_numpy(dtype=bool)
            )

            difference = (
                angles[left].to_numpy(dtype=float)
                - angles[right].to_numpy(dtype=float)
            )

            verify(
                f"{source}_{joint}_angle_abs_difference",
                np.abs(difference),
                valid
            )

            verify(
                f"{source}_{joint}_angle_signed_difference",
                difference,
                valid
            )

        # Independent limb symmetry reconstruction.
        dimensions = 2 if source == "image" else 3

        coordinates = landmarks[
            :, :, :dimensions
        ].copy()

        if source == "image":

            ratio = (
                image["height"].to_numpy(dtype=float)
                / image["width"].to_numpy(dtype=float)
            )

            coordinates[:, :, 1] *= ratio[:, None]

        reliable = (
            np.isfinite(landmarks).all(axis=2)
            & (
                landmarks[:, :, 3]
                >= SYMMETRY_VISIBILITY_THRESHOLD
            )
            & (landmarks[:, :, 3] <= 1)
            & (
                landmarks[:, :, 4]
                >= SYMMETRY_PRESENCE_THRESHOLD
            )
            & (landmarks[:, :, 4] <= 1)
        )

        for segment, indices in independent_pairs.items():

            a, b, c, d = indices

            left_vector = (
                coordinates[:, a] - coordinates[:, b]
            )

            right_vector = (
                coordinates[:, c] - coordinates[:, d]
            )

            left_length = np.sqrt(
                np.sum(left_vector ** 2, axis=1)
            )

            right_length = np.sqrt(
                np.sum(right_vector ** 2, axis=1)
            )

            denominator = left_length + right_length

            valid = (
                reliable[:, [a, b, c, d]].all(axis=1)
                & np.isfinite(left_length)
                & np.isfinite(right_length)
                & np.isfinite(denominator)
                & (left_length > SYMMETRY_VECTOR_EPSILON)
                & (right_length > SYMMETRY_VECTOR_EPSILON)
            )

            difference = np.full(
                len(frame),
                np.nan
            )

            np.divide(
                left_length - right_length,
                denominator,
                out=difference,
                where=valid
            )

            verify(
                f"{source}_{segment}_length_abs_asymmetry",
                np.abs(difference),
                valid
            )

            verify(
                f"{source}_{segment}_length_signed_asymmetry",
                difference,
                valid
            )

    require(
        mask_mismatches == 0,
        "Independent symmetry mask mismatch."
    )

    require(
        maximum_error <= SYMMETRY_NUMERICAL_TOLERANCE,
        "Independent symmetry numerical error."
    )

    print("Independent numerical verification: PASSED")

    print(
        f"Maximum numerical error: "
        f"{maximum_error:.12e}"
    )

    return {
        "independently_verified_features": verified,
        "independent_mask_mismatches": mask_mismatches,
        "maximum_independent_numerical_error": maximum_error,
        "independent_numerical_validation_passed": True
    }


# ============================================================
# 6. VALIDATE GENERATED DATASET
# ============================================================

def validate_dataset(frame, failures, image, features):

    masks = [
        feature + "_available"
        for feature in features
    ]

    require(
        len(frame) == SYMMETRY_EXPECTED_TRAIN_IMAGES,
        "Training records removed."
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
            frame[column].equals(image[column]),
            f"Metadata changed: {column}"
        )

    values = frame[features].to_numpy(dtype=float)

    mask_values = frame[masks].to_numpy()

    require(
        np.isin(mask_values, [0, 1]).all(),
        "Invalid availability masks."
    )

    available = mask_values.astype(bool)

    require(
        np.isfinite(values[available]).all(),
        "Available values contain invalid numbers."
    )

    require(
        np.isnan(values[~available]).all(),
        "Unavailable values must remain NaN."
    )

    for feature in features:

        valid = frame[feature].dropna().to_numpy()

        upper = (
            180.0
            if "_angle_" in feature
            else 1.0
        )

        lower = (
            -upper
            if "_signed_" in feature
            else 0.0
        )

        require(
            (
                (valid >= lower - 1e-8)
                & (valid <= upper + 1e-8)
            ).all(),
            f"Invalid feature range: {feature}"
        )

    require(
        np.array_equal(
            available.sum(axis=1),
            frame["available_symmetry_count"].to_numpy()
        ),
        "Availability count mismatch."
    )

    require(
        np.array_equal(
            (~available).sum(axis=1),
            frame["unavailable_symmetry_count"].to_numpy()
        ),
        "Unavailable count mismatch."
    )

    # Verify absolute and signed feature relationships.
    for feature in features:

        if "_abs_" not in feature:
            continue

        signed_feature = feature.replace(
            "_abs_", "_signed_"
        )

        require(
            np.array_equal(
                frame[feature + "_available"].to_numpy(),
                frame[signed_feature + "_available"].to_numpy()
            ),
            "Absolute/signed mask disagreement."
        )

        require(
            np.allclose(
                frame[feature].to_numpy(dtype=float),
                np.abs(
                    frame[signed_feature].to_numpy(dtype=float)
                ),
                atol=1e-10,
                rtol=0,
                equal_nan=True
            ),
            "Absolute/signed value disagreement."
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

    expected = {
        (hashes[row], features[column])
        for row, column in zip(rows, columns)
    }

    actual = set(zip(
        failures["sha256"],
        failures["feature_name"]
    ))

    require(
        expected == actual,
        "Failure records do not match missing features."
    )

    print("Symmetry dataset integrity: PASSED")


# ============================================================
# 7. FEATURE STATISTICS
# ============================================================

def analyze_features(frame, features):

    availability = []
    statistics = []

    for feature in features:

        count = int(
            frame[feature + "_available"].sum()
        )

        values = frame[feature].dropna()

        availability.append({
            "feature_name": feature,
            "source": feature.split("_")[0],
            "feature_family":
                "angle" if "_angle_" in feature else "limb",
            "training_images": len(frame),
            "available_features": count,
            "unavailable_features": len(frame) - count,
            "availability_percentage":
                100.0 * count / len(frame)
        })

        statistics.append({
            "feature_name": feature,
            "available_samples": len(values),
            "minimum": values.min(),
            "maximum": values.max(),
            "mean": values.mean(),
            "median": values.median(),
            "standard_deviation": values.std(ddof=0),
            "percentile_5": values.quantile(0.05),
            "percentile_95": values.quantile(0.95)
        })

    return (
        pd.DataFrame(availability),
        pd.DataFrame(statistics)
    )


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

            count = int(
                group[feature + "_available"].sum()
            )

            records.append({
                "asana_name": asana,
                "feature_name": feature,
                "training_images": len(group),
                "available_features": count,
                "availability_percentage":
                    100.0 * count / len(group),
                "mean": group[feature].mean(),
                "median": group[feature].median()
            })

    return (
        pd.DataFrame(records),
        labeled,
        int(labeled["asana_name"].notna().sum())
    )


# ============================================================
# 8. VISUALIZATION
# ============================================================

def create_figures(
    frame,
    availability,
    class_analysis,
    labeled,
    failures
):

    def save(fig, name):

        fig.tight_layout()

        fig.savefig(
            SYMMETRY_FIGURES_DIR / name,
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

    absolute = availability[
        availability["feature_name"].str.contains("_abs_")
    ]

    # Figure 1: Feature availability.
    fig, ax = plt.subplots(figsize=(13, 10))

    bars = ax.barh(
        absolute["feature_name"],
        absolute["availability_percentage"]
    )

    ax.bar_label(bars, fmt="%.1f%%")
    ax.set_xlim(0, 105)
    ax.set_xlabel("Availability (%)")
    ax.set_title("Bilateral Symmetry Feature Availability")

    save(fig, "symmetry_feature_availability.png")

    # Figure 2: Joint-angle differences.
    fig, axes = plt.subplots(2, 5, figsize=(19, 8))

    for row, source in enumerate(["image", "world"]):

        for column, joint in enumerate(SYMMETRY_JOINTS):

            feature = (
                f"{source}_{joint}_angle_abs_difference"
            )

            ax = axes[row, column]

            ax.hist(
                frame[feature].dropna(),
                bins=np.linspace(0, 180, 37)
            )

            ax.set_xlim(0, 180)
            ax.set_title(f"{source}: {joint}")
            ax.set_xlabel("Degrees")

    fig.suptitle("Absolute Bilateral Joint-angle Differences")

    save(fig, "bilateral_angle_distributions.png")

    # Figure 3: Limb-length asymmetry.
    fig, axes = plt.subplots(2, 5, figsize=(19, 8))

    for row, source in enumerate(["image", "world"]):

        for column, segment in enumerate(SYMMETRY_LIMB_PAIRS):

            feature = (
                f"{source}_{segment}_length_abs_asymmetry"
            )

            ax = axes[row, column]

            ax.hist(
                frame[feature].dropna(),
                bins=np.linspace(0, 1, 31)
            )

            ax.set_xlim(0, 1)
            ax.set_title(f"{source}: {segment}")

    fig.suptitle("Bilateral Limb-length Asymmetry")

    save(fig, "bilateral_limb_distributions.png")

    # Figure 4: Asana-wise joint-angle differences.
    world_angles = [
        f"world_{joint}_angle_abs_difference"
        for joint in SYMMETRY_JOINTS
    ]

    heatmap = class_analysis[
        class_analysis["feature_name"].isin(world_angles)
    ].pivot(
        index="asana_name",
        columns="feature_name",
        values="median"
    ).reindex(columns=world_angles)

    heatmap.columns = SYMMETRY_JOINTS

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".1f",
        vmin=0,
        vmax=180,
        cmap="viridis",
        ax=ax
    )

    ax.set_title(
        "Median 3D Joint-angle Difference by Asana"
    )

    save(fig, "asana_angle_symmetry_heatmap.png")

    # Figure 5: Class-wise availability.
    heatmap = class_analysis[
        class_analysis["feature_name"].str.contains("_abs_")
    ].pivot(
        index="asana_name",
        columns="feature_name",
        values="availability_percentage"
    )

    fig, ax = plt.subplots(figsize=(22, 9))

    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".1f",
        vmin=0,
        vmax=100,
        cmap="viridis",
        ax=ax
    )

    ax.set_title("Asana-wise Symmetry Availability (%)")

    save(fig, "asana_symmetry_availability.png")

    # Figure 6: Available features per image.
    counts = frame[
        "available_symmetry_count"
    ].value_counts().reindex(
        range(41),
        fill_value=0
    )

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.bar(counts.index, counts.values)

    ax.set_xticks(range(0, 41, 4))
    ax.set_xlabel("Available symmetry features")
    ax.set_ylabel("Training images")
    ax.set_title("Per-image Symmetry Feature Availability")

    save(fig, "symmetry_features_per_image.png")

    # Figure 7: Failure reasons.
    counts = failures["reason"].value_counts()

    fig, ax = plt.subplots(figsize=(11, 5))

    if not counts.empty:

        bars = ax.barh(counts.index, counts.values)
        ax.bar_label(bars)

    else:

        ax.text(
            0.5, 0.5,
            "No unavailable features",
            ha="center"
        )

    ax.set_title("Symmetry Feature Failure Reasons")

    save(fig, "symmetry_failure_reasons.png")

    print("Seven symmetry figures generated.")


# ============================================================
# 9. SAVE AND VERIFY DATASET
# ============================================================

def save_dataset(frame, features):

    temporary = SYMMETRY_TRAIN_PATH.with_suffix(".tmp")

    frame.to_csv(temporary, index=False)

    reloaded = pd.read_csv(temporary)

    masks = [
        feature + "_available"
        for feature in features
    ]

    require(
        reloaded.shape == frame.shape,
        "Serialized dataset shape mismatch."
    )

    require(
        list(reloaded.columns) == list(frame.columns),
        "Serialized columns changed."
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
            reloaded[features].to_numpy(),
            frame[features].to_numpy(),
            atol=1e-10,
            rtol=0,
            equal_nan=True
        ),
        "Serialized feature values changed."
    )

    temporary.replace(SYMMETRY_TRAIN_PATH)

    print("Serialized symmetry dataset: VERIFIED")


# ============================================================
# 10. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 8.7: BILATERAL SYMMETRY FEATURES")
    print("=" * 70)

    engine_summary = verify_prerequisites()

    initial_hashes = protected_hashes(
        engine_summary
    )

    engine = BilateralSymmetryEngine()

    features_2d = engine.feature_names("image")
    features_3d = engine.feature_names("world")

    features = features_2d + features_3d

    require(
        len(features) == SYMMETRY_EXPECTED_FEATURES,
        "Unexpected symmetry feature count."
    )

    tests = run_synthetic_tests(engine)

    image, image_array, world_array = load_training_data()

    angle_datasets = load_angle_features(image)

    frame, failures = extract_features(
        engine,
        image,
        image_array,
        world_array,
        angle_datasets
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
        angle_datasets
    )

    availability, statistics = analyze_features(
        frame,
        features
    )

    class_analysis, labeled, labeled_count = (
        analyze_classes(frame, features)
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
        labeled,
        failures
    )

    save_dataset(frame, features)

    failures.to_csv(
        SYMMETRY_FAILURE_PATH,
        index=False
    )

    availability.to_csv(
        SYMMETRY_AVAILABILITY_PATH,
        index=False
    )

    statistics.to_csv(
        SYMMETRY_STATISTICS_PATH,
        index=False
    )

    class_analysis.to_csv(
        SYMMETRY_CLASS_REPORT_PATH,
        index=False
    )

    final_hashes = protected_hashes(
        engine_summary
    )

    require(
        initial_hashes == final_hashes,
        "Protected files changed."
    )

    total_candidates = len(frame) * len(features)

    total_available = int(
        frame["available_symmetry_count"].sum()
    )

    family_summary = {}

    for source in ["image", "world"]:

        for family in ["angle", "limb"]:

            subset = availability[
                (availability["source"] == source)
                & (availability["feature_family"] == family)
            ]

            available = int(
                subset["available_features"].sum()
            )

            candidates = len(frame) * len(subset)

            family_summary[f"{source}_{family}"] = {
                "features": len(subset),
                "candidate_measurements": candidates,
                "available_measurements": available,
                "availability_percentage":
                    100.0 * available / candidates
            }

    summary = {
        "phase": "8.7",
        "phase_name": "Bilateral Symmetry Features",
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

        "symmetry_2d_features": len(features_2d),
        "symmetry_3d_features": len(features_3d),

        "joint_angle_symmetry_features": 20,
        "limb_length_symmetry_features": 20,

        "total_symmetry_features": len(features),
        "availability_masks": len(features),

        "total_candidate_measurements": total_candidates,
        "available_measurements": total_available,

        "unavailable_measurements":
            total_candidates - total_available,

        "availability_percentage":
            100.0 * total_available / total_candidates,

        "mean_available_features_per_image":
            float(frame["available_symmetry_count"].mean()),

        "images_with_all_symmetry_features": int(
            (frame["available_symmetry_count"] == 40).sum()
        ),

        "images_without_symmetry_features": int(
            (frame["available_symmetry_count"] == 0).sum()
        ),

        "feature_family_summary": family_summary,

        "failure_reason_distribution": {
            str(name): int(count)
            for name, count in failures["reason"].value_counts().items()
        },

        "feature_dataset_shape": list(frame.shape),
        "availability_report_records": len(availability),
        "statistics_report_records": len(statistics),
        "class_analysis_records": len(class_analysis),

        "absolute_signed_consistency_verified": True,
        "absolute_signed_features_are_redundant": True,

        "asymmetry_implies_incorrect_posture": False,

        "torso_normalization_required": False,
        "aspect_ratio_correction_applied_to_image": True,

        "visibility_threshold": SYMMETRY_VISIBILITY_THRESHOLD,
        "presence_threshold": SYMMETRY_PRESENCE_THRESHOLD,
        "proposed_vector_epsilon": SYMMETRY_VECTOR_EPSILON,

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
            file_hash(SYMMETRY_TRAIN_PATH),

        **independent_results,

        "symmetry_feature_extraction_completed": True,

        "ready_for_skeletal_distance_features": True
    }

    write_json(
        SYMMETRY_SUMMARY_PATH,
        summary
    )

    print("\nSYMMETRY FEATURE AVAILABILITY")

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
    print("BILATERAL SYMMETRY SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nPHASE 8.7 COMPLETED SUCCESSFULLY")

    print(
        "READY FOR PHASE 8.8: "
        "SKELETAL DISTANCE AND RATIO FEATURES"
    )


if __name__ == "__main__":
    main()
