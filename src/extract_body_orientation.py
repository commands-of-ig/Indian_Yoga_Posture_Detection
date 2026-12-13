
"""
Phase 8.6: Torso and Body Orientation Feature Extraction.
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm

from body_orientation_engine import BodyOrientationEngine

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
    ANGLE_2D_SUMMARY_PATH,
    ANGLE_3D_SUMMARY_PATH,
    ANGLE_2D_TRAIN_PATH,
    ANGLE_3D_TRAIN_PATH,
    BASELINE_IMAGE_LANDMARK_PATH,
    BASELINE_WORLD_LANDMARK_PATH,
    ASANA_MANIFEST_PATH,
    POSE_LANDMARK_NAMES,
    POSE_LANDMARK_ATTRIBUTES,
    ORIENTATION_TRAIN_PATH,
    ORIENTATION_FAILURE_PATH,
    ORIENTATION_SUMMARY_PATH,
    ORIENTATION_AVAILABILITY_PATH,
    ORIENTATION_STATISTICS_PATH,
    ORIENTATION_CLASS_REPORT_PATH,
    ORIENTATION_FIGURES_DIR,
    ORIENTATION_EXPECTED_TRAIN_IMAGES,
    ORIENTATION_VECTOR_EPSILON,
    ORIENTATION_VISIBILITY_THRESHOLD,
    ORIENTATION_PRESENCE_THRESHOLD,
    ORIENTATION_NUMERICAL_TOLERANCE
)


# ============================================================
# 1. PREREQUISITES
# ============================================================

def verify_prerequisites():

    engine_summary = read_json(
        JOINT_ANGLE_ENGINE_SUMMARY_PATH
    )

    summary_2d = read_json(ANGLE_2D_SUMMARY_PATH)
    summary_3d = read_json(ANGLE_3D_SUMMARY_PATH)

    require(
        engine_summary["joint_angle_engine_validation_passed"],
        "Phase 8.3 has not passed."
    )

    require(
        summary_2d["angle_2d_extraction_completed"],
        "Phase 8.4 has not completed."
    )

    require(
        summary_3d["angle_3d_extraction_completed"],
        "Phase 8.5 has not completed."
    )

    require(
        summary_3d["ready_for_torso_orientation_features"],
        "Phase 8.6 prerequisites failed."
    )

    for summary, path in [
        (summary_2d, ANGLE_2D_TRAIN_PATH),
        (summary_3d, ANGLE_3D_TRAIN_PATH)
    ]:

        require(
            summary["independent_numerical_validation_passed"],
            "Previous numerical validation failed."
        )

        require(
            summary["training_images_retained"] == 4846,
            "Unexpected previous training count."
        )

        require(
            summary["validation_images_processed"] == 0
            and summary["test_images_processed"] == 0,
            "Unexpected validation/test extraction."
        )

        require(
            file_hash(path) == summary["output_dataset_sha256"],
            f"Previous feature dataset changed: {path}"
        )

    print("Phase 8.3–8.5 prerequisites: PASSED")

    return engine_summary


def protected_hashes(engine_summary):

    hashes = verify_protected_files(engine_summary)

    hashes["2d_angle_dataset"] = file_hash(
        ANGLE_2D_TRAIN_PATH
    )

    hashes["3d_angle_dataset"] = file_hash(
        ANGLE_3D_TRAIN_PATH
    )

    return hashes


# ============================================================
# 2. SYNTHETIC ENGINE TESTING
# ============================================================

def run_synthetic_tests(engine):

    landmarks = np.zeros((33, 5), dtype=float)
    landmarks[:, 3:] = 1.0

    landmarks[11, :3] = [-0.5, -1.0, 0.0]
    landmarks[12, :3] = [0.5, -1.0, 0.0]
    landmarks[23, :3] = [-0.5, 0.0, 0.0]
    landmarks[24, :3] = [0.5, 0.0, 0.0]

    tests = []

    def check(name, condition):

        tests.append({
            "test": name,
            "passed": bool(condition)
        })

        require(condition, f"Synthetic test failed: {name}")

    def close(a, b):

        return np.isclose(
            a, b,
            atol=1e-6,
            rtol=0
        )

    for source in ["image", "world"]:

        def extract(points):

            return engine.extract(
                points,
                source=source,
                width=100,
                height=100
            )

        result = extract(landmarks)

        values = result["feature_values"]

        check(
            f"{source}_upright",
            close(values[f"{source}_torso_inclination"], 0)
        )

        check(
            f"{source}_direction_y",
            close(values[f"{source}_torso_direction_y"], -1)
        )

        check(
            f"{source}_shoulder_horizontal",
            close(values[f"{source}_shoulder_tilt"], 0)
        )

        check(
            f"{source}_hip_horizontal",
            close(values[f"{source}_hip_tilt"], 0)
        )

        check(
            f"{source}_parallel_alignment",
            close(values[f"{source}_shoulder_hip_alignment"], 0)
        )

        inverted = landmarks.copy()
        inverted[:, :2] *= -1

        check(
            f"{source}_inverted",
            close(
                extract(inverted)["feature_values"][
                    f"{source}_torso_inclination"
                ],
                180
            )
        )

        horizontal = landmarks.copy()

        horizontal[:, 0] = -landmarks[:, 1]
        horizontal[:, 1] = landmarks[:, 0]

        check(
            f"{source}_horizontal",
            close(
                extract(horizontal)["feature_values"][
                    f"{source}_torso_inclination"
                ],
                90
            )
        )

        translated = landmarks.copy()
        translated[:, :3] += [3, 5, 7]

        scaled = landmarks.copy()
        scaled[:, :3] *= 2.5

        for name, value in values.items():

            check(
                f"{name}_translation_invariance",
                close(
                    extract(translated)["feature_values"][name],
                    value
                )
            )

            check(
                f"{name}_scale_invariance",
                close(
                    extract(scaled)["feature_values"][name],
                    value
                )
            )

        unreliable = landmarks.copy()
        unreliable[11, 3] = 0.2

        result = extract(unreliable)

        check(
            f"{source}_unreliable_torso",
            result["availability_masks"][
                f"{source}_torso_inclination_available"
            ] == 0
        )

        check(
            f"{source}_independent_hip_feature",
            result["availability_masks"][
                f"{source}_hip_tilt_available"
            ] == 1
        )

        degenerate = landmarks.copy()

        degenerate[11, :3] = degenerate[23, :3]
        degenerate[12, :3] = degenerate[24, :3]

        result = extract(degenerate)

        check(
            f"{source}_degenerate_torso",
            np.isnan(
                result["feature_values"][
                    f"{source}_torso_inclination"
                ]
            )
        )

    # Verify aspect-ratio correction.
    rectangular = landmarks.copy()
    rectangular[:, 1] *= 2

    corrected = engine.extract_image(
        rectangular,
        width=200,
        height=100
    )

    original = engine.extract_image(
        landmarks,
        width=100,
        height=100
    )

    for name, value in original["feature_values"].items():

        check(
            f"{name}_aspect_correction",
            close(corrected["feature_values"][name], value)
        )

    # Verify genuine 3D depth direction.
    depth = landmarks.copy()

    depth[[11, 12], 1] = 0
    depth[[11, 12], 2] = 1

    result = engine.extract_world(depth)

    check(
        "world_depth_direction",
        close(
            result["feature_values"]["world_torso_direction_z"],
            1
        )
    )

    check(
        "world_depth_inclination",
        close(
            result["feature_values"]["world_torso_inclination"],
            90
        )
    )

    print(
        f"Synthetic orientation tests: "
        f"{len(tests)}/{len(tests)} PASSED"
    )

    return tests


# ============================================================
# 3. LOAD TRAINING DATA
# ============================================================

def load_training_data():

    image = read_training_csv(
        BASELINE_IMAGE_LANDMARK_PATH
    ).sort_values("sha256").reset_index(drop=True)

    world = read_training_csv(
        BASELINE_WORLD_LANDMARK_PATH
    ).sort_values("sha256").reset_index(drop=True)

    for frame in [image, world]:

        require(
            len(frame) == ORIENTATION_EXPECTED_TRAIN_IMAGES,
            "Unexpected training record count."
        )

        require(
            frame["sha256"].is_unique,
            "Duplicate training hashes."
        )

        require(
            set(frame["split"]) == {"train"},
            "Unexpected partition."
        )

    for column in [
        "sha256",
        "image_path",
        "similarity_group_id",
        "split"
    ]:

        require(
            image[column].equals(world[column]),
            f"Image/world metadata mismatch: {column}"
        )

    image_columns = [
        f"lm_{name}_{attribute}"
        for name in POSE_LANDMARK_NAMES
        for attribute in POSE_LANDMARK_ATTRIBUTES
    ]

    world_columns = [
        f"world_{name}_{attribute}"
        for name in POSE_LANDMARK_NAMES
        for attribute in POSE_LANDMARK_ATTRIBUTES
    ]

    image_array = image[image_columns].to_numpy(
        dtype=np.float64
    ).reshape(-1, 33, 5)

    world_array = world[world_columns].to_numpy(
        dtype=np.float64
    ).reshape(-1, 33, 5)

    dimensions = image[
        ["width", "height"]
    ].to_numpy(dtype=float)

    require(
        np.isfinite(dimensions).all()
        and (dimensions > 0).all(),
        "Invalid image dimensions."
    )

    print(f"Training images loaded: {len(image)}")

    return image, image_array, world_array


# ============================================================
# 4. FEATURE EXTRACTION
# ============================================================

def extract_features(
    engine,
    image,
    image_array,
    world_array
):

    records = []
    failures = []

    for index in tqdm(
        range(len(image)),
        desc="Extracting body orientation",
        unit="image"
    ):

        row = image.iloc[index]

        result_2d = engine.extract_image(
            image_array[index],
            row["width"],
            row["height"]
        )

        result_3d = engine.extract_world(
            world_array[index]
        )

        record = {
            "sha256": row["sha256"],
            "image_path": row["image_path"],
            "similarity_group_id": row["similarity_group_id"],
            "split": "train",

            "available_orientation_count":
                result_2d["available_features"]
                + result_3d["available_features"],

            "unavailable_orientation_count":
                result_2d["unavailable_features"]
                + result_3d["unavailable_features"]
        }

        for result in [result_2d, result_3d]:

            record.update(result["feature_values"])
            record.update(result["availability_masks"])

            for feature, reason in result[
                "failure_reasons"
            ].items():

                failures.append({
                    "sha256": row["sha256"],
                    "split": "train",
                    "feature_name": feature,
                    "reason": reason
                })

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
# 5. INDEPENDENT NUMERICAL RECONSTRUCTION
# ============================================================

def independent_verification(
    frame,
    image,
    image_array,
    world_array
):

    max_error = 0.0
    mask_mismatches = 0
    verified = 0

    epsilon = ORIENTATION_VECTOR_EPSILON

    for source, landmarks in [
        ("image", image_array),
        ("world", world_array)
    ]:

        dimensions = 2 if source == "image" else 3

        coordinates = landmarks[:, :, :dimensions].copy()

        if source == "image":

            ratio = (
                image["height"].to_numpy(dtype=float)
                / image["width"].to_numpy(dtype=float)
            )

            coordinates[:, :, 1] *= ratio[:, None]

        visibility = landmarks[:, :, 3]
        presence = landmarks[:, :, 4]

        reliable = (
            np.isfinite(landmarks).all(axis=2)
            & (visibility >= ORIENTATION_VISIBILITY_THRESHOLD)
            & (visibility <= 1)
            & (presence >= ORIENTATION_PRESENCE_THRESHOLD)
            & (presence <= 1)
        )

        shoulder = coordinates[:, 12] - coordinates[:, 11]

        hip = coordinates[:, 24] - coordinates[:, 23]

        torso = (
            coordinates[:, 11]
            + coordinates[:, 12]
            - coordinates[:, 23]
            - coordinates[:, 24]
        ) / 2.0

        shoulder_norm = np.linalg.norm(shoulder, axis=1)
        hip_norm = np.linalg.norm(hip, axis=1)
        torso_norm = np.linalg.norm(torso, axis=1)

        shoulder_valid = (
            reliable[:, [11, 12]].all(axis=1)
            & np.isfinite(shoulder_norm)
            & (shoulder_norm > epsilon)
        )

        hip_valid = (
            reliable[:, [23, 24]].all(axis=1)
            & np.isfinite(hip_norm)
            & (hip_norm > epsilon)
        )

        torso_valid = (
            reliable[:, [11, 12, 23, 24]].all(axis=1)
            & np.isfinite(torso_norm)
            & (torso_norm > epsilon)
        )

        def verify(name, expected, expected_mask):

            nonlocal max_error, mask_mismatches, verified

            feature = f"{source}_{name}"

            actual = frame[feature].to_numpy(dtype=float)

            actual_mask = frame[
                feature + "_available"
            ].to_numpy(dtype=bool)

            mask_mismatches += int(
                np.count_nonzero(
                    actual_mask != expected_mask
                )
            )

            errors = np.abs(
                actual[expected_mask]
                - expected[expected_mask]
            )

            require(
                np.isfinite(errors).all(),
                f"Non-finite error: {feature}"
            )

            if errors.size:
                max_error = max(max_error, float(errors.max()))

            verified += int(expected_mask.sum())

        # Independent atan2 inclination.
        horizontal_indices = [0] if dimensions == 2 else [0, 2]

        horizontal_norm = np.linalg.norm(
            torso[:, horizontal_indices],
            axis=1
        )

        inclination = np.degrees(
            np.arctan2(
                horizontal_norm,
                -torso[:, 1]
            )
        )

        verify(
            "torso_inclination",
            inclination,
            torso_valid
        )

        for axis, name in enumerate(["x", "y", "z"][:dimensions]):

            direction = np.full(len(frame), np.nan)

            np.divide(
                torso[:, axis],
                torso_norm,
                out=direction,
                where=torso_valid
            )

            verify(
                f"torso_direction_{name}",
                direction,
                torso_valid
            )

        # Independent tilt calculation.
        for name, vector, valid in [
            ("shoulder_tilt", shoulder, shoulder_valid),
            ("hip_tilt", hip, hip_valid)
        ]:

            horizontal = np.linalg.norm(
                vector[:, horizontal_indices],
                axis=1
            )

            tilt = np.degrees(
                np.arctan2(
                    np.abs(vector[:, 1]),
                    horizontal
                )
            )

            verify(name, tilt, valid)

        # Independent shoulder-hip alignment.
        dot = np.sum(shoulder * hip, axis=1)

        if dimensions == 2:

            cross_norm = np.abs(
                shoulder[:, 0] * hip[:, 1]
                - shoulder[:, 1] * hip[:, 0]
            )

        else:

            cross_norm = np.linalg.norm(
                np.cross(shoulder, hip),
                axis=1
            )

        alignment = np.degrees(
            np.arctan2(cross_norm, dot)
        )

        verify(
            "shoulder_hip_alignment",
            alignment,
            shoulder_valid & hip_valid
        )

    require(
        mask_mismatches == 0,
        "Independent orientation mask mismatch."
    )

    require(
        max_error <= ORIENTATION_NUMERICAL_TOLERANCE,
        "Independent orientation numerical error."
    )

    print("Independent numerical verification: PASSED")
    print(f"Maximum numerical error: {max_error:.12e}")

    return {
        "independent_features_verified": verified,
        "independent_mask_mismatches": mask_mismatches,
        "maximum_independent_numerical_error": max_error,
        "independent_numerical_validation_passed": True
    }


# ============================================================
# 6. DATASET VALIDATION
# ============================================================

def validate_dataset(frame, failures, image, features):

    masks = [
        name + "_available"
        for name in features
    ]

    require(len(frame) == 4846, "Training records removed.")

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
        "Invalid available values."
    )

    require(
        np.isnan(values[~available]).all(),
        "Missing values must remain NaN."
    )

    for feature in features:

        valid = frame[feature].dropna().to_numpy()

        if "_direction_" in feature:
            lower, upper = -1.0, 1.0

        elif feature.endswith("_tilt"):
            lower, upper = 0.0, 90.0

        else:
            lower, upper = 0.0, 180.0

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
            frame["available_orientation_count"].to_numpy()
        ),
        "Availability count mismatch."
    )

    require(
        np.array_equal(
            (~available).sum(axis=1),
            frame["unavailable_orientation_count"].to_numpy()
        ),
        "Unavailable count mismatch."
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

    print("Orientation dataset integrity: PASSED")


# ============================================================
# 7. STATISTICAL ANALYSIS
# ============================================================

def analyze_features(frame, features):

    availability = []
    statistics = []

    for feature in features:

        mask = feature + "_available"

        count = int(frame[mask].sum())

        values = frame[feature].dropna()

        availability.append({
            "feature_name": feature,
            "source": feature.split("_")[0],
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

    labeled = frame.merge(
        labels,
        on="sha256",
        how="left",
        validate="one_to_one"
    )

    records = []

    for asana, group in labeled.groupby("asana_name"):

        for feature in features:

            available = int(
                group[feature + "_available"].sum()
            )

            records.append({
                "asana_name": asana,
                "feature_name": feature,
                "training_images": len(group),
                "available_features": available,
                "availability_percentage":
                    100.0 * available / len(group),
                "mean": group[feature].mean(),
                "median": group[feature].median()
            })

    labeled_count = int(
        labeled["asana_name"].notna().sum()
    )

    return pd.DataFrame(records), labeled, labeled_count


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
            ORIENTATION_FIGURES_DIR / name,
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

    # Figure 1: Feature availability.
    fig, ax = plt.subplots(figsize=(12, 8))

    bars = ax.barh(
        availability["feature_name"],
        availability["availability_percentage"]
    )

    ax.bar_label(bars, fmt="%.1f%%")
    ax.set_xlim(0, 105)
    ax.set_xlabel("Availability (%)")
    ax.set_title("Body Orientation Feature Availability")

    save(fig, "orientation_feature_availability.png")

    # Figure 2: Torso inclination distributions.
    fig, ax = plt.subplots(figsize=(11, 6))

    for source in ["image", "world"]:

        ax.hist(
            frame[f"{source}_torso_inclination"].dropna(),
            bins=np.linspace(0, 180, 37),
            alpha=0.55,
            label=source
        )

    ax.set_xlim(0, 180)
    ax.set_xlabel("Torso inclination (degrees)")
    ax.set_ylabel("Training images")
    ax.set_title("2D and 3D Torso Inclination")
    ax.legend()

    save(fig, "torso_inclination_distribution.png")

    # Figure 3: Asana-wise torso inclination.
    fig, ax = plt.subplots(figsize=(15, 7))

    sns.boxplot(
        data=labeled.dropna(
            subset=["asana_name", "world_torso_inclination"]
        ),
        x="asana_name",
        y="world_torso_inclination",
        ax=ax
    )

    ax.tick_params(axis="x", rotation=45)
    ax.set_ylabel("Inclination (degrees)")
    ax.set_title("World Torso Inclination by Asana")

    save(fig, "asana_torso_inclination.png")

    # Figure 4: Class-wise feature availability.
    heatmap = class_analysis.pivot(
        index="asana_name",
        columns="feature_name",
        values="availability_percentage"
    )

    fig, ax = plt.subplots(figsize=(18, 8))

    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".1f",
        vmin=0,
        vmax=100,
        cmap="viridis",
        ax=ax
    )

    ax.set_title("Asana-wise Orientation Availability (%)")

    save(fig, "asana_orientation_availability.png")

    # Figure 5: Shoulder and hip alignment.
    fig, ax = plt.subplots(figsize=(11, 6))

    for feature in [
        "world_shoulder_tilt",
        "world_hip_tilt",
        "world_shoulder_hip_alignment"
    ]:

        ax.hist(
            frame[feature].dropna(),
            bins=np.linspace(0, 180, 37),
            alpha=0.45,
            label=feature
        )

    ax.set_xlabel("Degrees")
    ax.set_ylabel("Training images")
    ax.set_title("Shoulder and Hip Orientation")
    ax.legend()

    save(fig, "shoulder_hip_orientation.png")

    # Figure 6: Available features per image.
    counts = frame[
        "available_orientation_count"
    ].value_counts().reindex(
        range(14),
        fill_value=0
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(counts.index, counts.values)

    ax.bar_label(bars)
    ax.set_xticks(range(14))
    ax.set_xlabel("Available orientation features")
    ax.set_ylabel("Training images")
    ax.set_title("Per-image Orientation Availability")

    save(fig, "orientation_features_per_image.png")

    # Figure 7: Missing feature reasons.
    fig, ax = plt.subplots(figsize=(10, 5))

    counts = failures["reason"].value_counts()

    if not counts.empty:

        bars = ax.barh(counts.index, counts.values)
        ax.bar_label(bars)

    else:

        ax.text(
            0.5, 0.5,
            "No unavailable features",
            ha="center"
        )

    ax.set_title("Orientation Feature Failure Reasons")

    save(fig, "orientation_failure_reasons.png")

    print("Seven orientation figures generated.")


# ============================================================
# 9. SAVE AND VERIFY DATASET
# ============================================================

def save_dataset(frame, features):

    temporary = ORIENTATION_TRAIN_PATH.with_suffix(".tmp")

    frame.to_csv(temporary, index=False)

    reloaded = pd.read_csv(temporary)

    masks = [
        feature + "_available"
        for feature in features
    ]

    require(
        reloaded.shape == frame.shape,
        "Serialized shape mismatch."
    )

    require(
        list(reloaded.columns) == list(frame.columns),
        "Serialized column order changed."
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

    temporary.replace(ORIENTATION_TRAIN_PATH)

    print("Serialized orientation dataset: VERIFIED")


# ============================================================
# 10. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 8.6: TORSO AND BODY ORIENTATION FEATURES")
    print("=" * 70)

    engine_summary = verify_prerequisites()

    initial_hashes = protected_hashes(engine_summary)

    engine = BodyOrientationEngine()

    features_2d = engine.feature_names("image")
    features_3d = engine.feature_names("world")

    features = features_2d + features_3d

    require(
        len(features_2d) == 6
        and len(features_3d) == 7,
        "Unexpected orientation feature count."
    )

    tests = run_synthetic_tests(engine)

    image, image_array, world_array = load_training_data()

    frame, failures = extract_features(
        engine,
        image,
        image_array,
        world_array
    )

    validate_dataset(
        frame,
        failures,
        image,
        features
    )

    independent_results = independent_verification(
        frame,
        image,
        image_array,
        world_array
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
        ORIENTATION_FAILURE_PATH,
        index=False
    )

    availability.to_csv(
        ORIENTATION_AVAILABILITY_PATH,
        index=False
    )

    statistics.to_csv(
        ORIENTATION_STATISTICS_PATH,
        index=False
    )

    class_analysis.to_csv(
        ORIENTATION_CLASS_REPORT_PATH,
        index=False
    )

    final_hashes = protected_hashes(engine_summary)

    require(
        initial_hashes == final_hashes,
        "Protected files changed."
    )

    total_candidates = len(frame) * len(features)

    total_available = int(
        frame["available_orientation_count"].sum()
    )

    summary = {
        "phase": "8.6",
        "phase_name": "Torso and Body Orientation Features",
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

        "orientation_2d_features": len(features_2d),
        "orientation_3d_features": len(features_3d),
        "total_orientation_features": len(features),
        "availability_masks": len(features),

        "total_candidate_measurements": total_candidates,
        "available_measurements": total_available,

        "unavailable_measurements":
            total_candidates - total_available,

        "availability_percentage":
            100.0 * total_available / total_candidates,

        "mean_available_features_per_image":
            float(frame["available_orientation_count"].mean()),

        "images_with_all_orientation_features": int(
            (frame["available_orientation_count"] == 13).sum()
        ),

        "images_without_orientation_features": int(
            (frame["available_orientation_count"] == 0).sum()
        ),

        "image_torso_inclination_available": int(
            frame["image_torso_inclination_available"].sum()
        ),

        "world_torso_inclination_available": int(
            frame["world_torso_inclination_available"].sum()
        ),

        "failure_reason_distribution": {
            str(name): int(count)
            for name, count in failures["reason"].value_counts().items()
        },

        "feature_dataset_shape": list(frame.shape),
        "availability_report_records": len(availability),
        "statistics_report_records": len(statistics),
        "class_analysis_records": len(class_analysis),

        "camera_relative_orientation_preserved": True,
        "calibrated_gravity_direction_assumed": False,
        "torso_normalization_required": False,
        "aspect_ratio_correction_applied_to_image": True,

        "visibility_threshold": ORIENTATION_VISIBILITY_THRESHOLD,
        "presence_threshold": ORIENTATION_PRESENCE_THRESHOLD,
        "proposed_vector_epsilon": ORIENTATION_VECTOR_EPSILON,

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
            file_hash(ORIENTATION_TRAIN_PATH),

        **independent_results,

        "orientation_feature_extraction_completed": True,
        "ready_for_bilateral_symmetry_features": True
    }

    write_json(
        ORIENTATION_SUMMARY_PATH,
        summary
    )

    print("\nORIENTATION FEATURE AVAILABILITY")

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
    print("BODY ORIENTATION SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nPHASE 8.6 COMPLETED SUCCESSFULLY")

    print(
        "READY FOR PHASE 8.7: "
        "BILATERAL SYMMETRY FEATURES"
    )


if __name__ == "__main__":
    main()
