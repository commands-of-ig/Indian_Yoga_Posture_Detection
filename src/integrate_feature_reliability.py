
"""
Phase 8.9: Unified Feature Reliability and Availability.

Training-only integration of Phase 8.4 through Phase 8.8.
"""

import json
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from feature_reliability_engine import (
    FeatureReliabilityEngine
)

from config import (
    FEATURE_DATA_DIR,
    REPORTS_DIR,
    BASELINE_IMAGE_LANDMARK_PATH,
    ASANA_MANIFEST_PATH,
    FEATURE_ENGINEERING_HANDOVER_PATH,

    FEATURE_RELIABILITY_VERSION,
    FEATURE_RELIABILITY_FIGURES_DIR,
    UNIFIED_TRAIN_FEATURE_PATH,
    FEATURE_RELIABILITY_METADATA_PATH,
    FEATURE_RELIABILITY_SUMMARY_PATH,
    UNIFIED_FEATURE_SCHEMA_PATH,
    FEATURE_RELIABILITY_REPORT_PATH,
    FEATURE_FAMILY_RELIABILITY_PATH,
    FEATURE_CLASS_RELIABILITY_PATH,
    FEATURE_MISSINGNESS_PATH,

    FEATURE_RELIABILITY_EXPECTED_IMAGES,
    FEATURE_RELIABILITY_EXPECTED_FEATURES,
    FEATURE_RELIABILITY_IDENTITY_COLUMNS,
    FEATURE_RELIABILITY_FAMILY_COUNTS
)


# ============================================================
# 1. SOURCE DATASET CONFIGURATION
# ============================================================

SOURCE_FILES = {
    "joint_angles_2d": (
        "train_2d_joint_angles.csv",
        "joint_angles_2d_summary.json"
    ),

    "joint_angles_3d": (
        "train_3d_joint_angles.csv",
        "joint_angles_3d_summary.json"
    ),

    "body_orientation": (
        "train_body_orientation.csv",
        "body_orientation_summary.json"
    ),

    "bilateral_symmetry": (
        "train_bilateral_symmetry.csv",
        "bilateral_symmetry_summary.json"
    ),

    "skeletal_distances": (
        "train_skeletal_distances.csv",
        "skeletal_distance_summary.json"
    )
}


IDENTITY = FEATURE_RELIABILITY_IDENTITY_COLUMNS

EXPECTED_IMAGES = FEATURE_RELIABILITY_EXPECTED_IMAGES

EXPECTED_FEATURES = FEATURE_RELIABILITY_EXPECTED_FEATURES


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    require(
        path.is_file(),
        f"Required report not found: {path}"
    )

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def write_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def locate_unique_file(root, filename):

    matches = list(root.rglob(filename))

    require(
        len(matches) == 1,
        f"Expected exactly one {filename}; "
        f"found {len(matches)}: {matches}"
    )

    return matches[0]


def collect_hash_strings(value):

    hashes = set()

    if isinstance(value, dict):

        for item in value.values():
            hashes.update(
                collect_hash_strings(item)
            )

    elif isinstance(value, list):

        for item in value:
            hashes.update(
                collect_hash_strings(item)
            )

    elif isinstance(value, str):

        candidate = value.lower()

        if (
            len(candidate) == 64
            and all(
                char in "0123456789abcdef"
                for char in candidate
            )
        ):
            hashes.add(candidate)

    return hashes


# ============================================================
# 3. VERIFY PREREQUISITES
# ============================================================

def verify_prerequisites():

    handover = read_json(
        FEATURE_ENGINEERING_HANDOVER_PATH
    )

    require(
        handover["ready_for_phase_8"],
        "Phase 7 handover is incomplete."
    )

    distance_summary = read_json(
        REPORTS_DIR / "skeletal_distance_summary.json"
    )

    require(
        distance_summary[
            "skeletal_feature_extraction_completed"
        ],
        "Phase 8.8 extraction is incomplete."
    )

    require(
        distance_summary[
            "ready_for_feature_reliability_masking"
        ],
        "Phase 8.8 prerequisites failed."
    )

    require(
        distance_summary[
            "independent_numerical_validation_passed"
        ],
        "Phase 8.8 numerical validation failed."
    )

    require(
        distance_summary[
            "independent_mask_mismatches"
        ] == 0,
        "Phase 8.8 mask mismatches detected."
    )

    require(
        distance_summary[
            "synthetic_tests_failed"
        ] == 0,
        "Phase 8.8 synthetic tests failed."
    )

    require(
        distance_summary[
            "training_images_retained"
        ] == EXPECTED_IMAGES,
        "Unexpected Phase 8.8 training count."
    )

    require(
        distance_summary[
            "validation_images_processed"
        ] == 0
        and distance_summary[
            "test_images_processed"
        ] == 0,
        "Unexpected Phase 8.8 partition processing."
    )

    protected = {}

    for name, expected_hash in handover[
        "protected_input_sha256"
    ].items():

        lookup_name = (
            "normalization_policy"
            if name == "final_normalization_policy"
            else name
        )

        from pathlib import Path

        path = Path(
            handover["input_files"][lookup_name]
        )

        require(
            path.is_file(),
            f"Protected file missing: {path}"
        )

        require(
            file_hash(path) == expected_hash,
            f"Protected file changed: {name}"
        )

        protected[name] = path

    print("Phase 8.8 prerequisites: PASSED")
    print("Phase 7 protected inputs: PASSED")

    return protected


# ============================================================
# 4. SYNTHETIC RELIABILITY TESTS
# ============================================================

def run_synthetic_tests():

    engine = FeatureReliabilityEngine(
        expected_features=3
    )

    names = ["feature_a", "feature_b", "feature_c"]

    tests = []

    def check(name, condition):

        require(
            bool(condition),
            f"Synthetic test failed: {name}"
        )

        tests.append({
            "test": name,
            "passed": True
        })

    def expect_error(name, function):

        try:
            function()

        except ValueError:
            check(name, True)

        else:
            check(name, False)

    values = np.array([
        [90.0, 0.0, np.nan],
        [np.nan, np.nan, np.nan],
        [180.0, 1.0, 0.5]
    ])

    masks = np.array([
        [1, 1, 0],
        [0, 0, 0],
        [1, 1, 1]
    ])

    result = engine.summarize_matrix(
        values,
        masks,
        names
    )

    check(
        "available_feature_counts",
        np.array_equal(
            result["available_counts"],
            [2, 0, 3]
        )
    )

    check(
        "missing_feature_counts",
        np.array_equal(
            result["missing_counts"],
            [1, 3, 0]
        )
    )

    check(
        "valid_zero_preserved",
        result["available_counts"][0] == 2
    )

    check(
        "empty_record_detected",
        result["empty_records"][1]
    )

    check(
        "complete_record_detected",
        result["complete_records"][2]
    )

    check(
        "total_available",
        result["total_available"] == 5
    )

    check(
        "total_missing",
        result["total_missing"] == 4
    )

    check(
        "availability_percentage",
        np.isclose(
            result["availability_percentage"][0],
            200 / 3
        )
    )

    expect_error(
        "non_binary_mask_rejected",
        lambda: engine.validate_feature_matrix(
            [[1.0]],
            [[2]]
        )
    )

    expect_error(
        "available_nan_rejected",
        lambda: engine.validate_feature_matrix(
            [[np.nan]],
            [[1]]
        )
    )

    expect_error(
        "available_infinity_rejected",
        lambda: engine.validate_feature_matrix(
            [[np.inf]],
            [[1]]
        )
    )

    expect_error(
        "unavailable_finite_value_rejected",
        lambda: engine.validate_feature_matrix(
            [[0.0]],
            [[0]]
        )
    )

    expect_error(
        "unavailable_infinity_rejected",
        lambda: engine.validate_feature_matrix(
            [[np.inf]],
            [[0]]
        )
    )

    expect_error(
        "shape_mismatch_rejected",
        lambda: engine.validate_feature_matrix(
            [[1.0, 2.0]],
            [[1]]
        )
    )

    expect_error(
        "duplicate_names_rejected",
        lambda: engine.validate_feature_names(
            ["a", "a"]
        )
    )

    expect_error(
        "incorrect_feature_count_rejected",
        lambda: engine.summarize_matrix(
            [[1.0]],
            [[1]],
            ["a"]
        )
    )

    single = engine.validate_single_record(
        {
            "feature_a": 0.0,
            "feature_b": np.nan,
            "feature_c": 45.0
        },
        {
            "feature_a_available": 1,
            "feature_b_available": 0,
            "feature_c_available": 1
        },
        names
    )

    check(
        "single_record_available_count",
        single["available_features"] == 2
    )

    check(
        "single_record_missing_names",
        single["unavailable_feature_names"]
        == ["feature_b"]
    )

    expect_error(
        "single_record_missing_mask_rejected",
        lambda: engine.validate_single_record(
            {
                "feature_a": 1,
                "feature_b": 2,
                "feature_c": 3
            },
            {
                "feature_a_available": 1
            },
            names
        )
    )

    expect_error(
        "empty_matrix_rejected",
        lambda: engine.summarize_matrix(
            np.empty((0, 3)),
            np.empty((0, 3)),
            names
        )
    )

    print(
        f"Synthetic reliability tests: "
        f"{len(tests)}/{len(tests)} PASSED"
    )

    return tests


# ============================================================
# 5. LOAD MASTER TRAINING IDENTITIES
# ============================================================

def load_training_identities():

    frame = pd.read_csv(
        BASELINE_IMAGE_LANDMARK_PATH,
        usecols=IDENTITY
    )

    frame = frame[
        frame["split"] == "train"
    ].reset_index(drop=True)

    require(
        len(frame) == EXPECTED_IMAGES,
        "Unexpected baseline training count."
    )

    require(
        frame["sha256"].is_unique,
        "Duplicate baseline training identities."
    )

    require(
        not frame[IDENTITY].isna().any().any(),
        "Missing training identity metadata."
    )

    require(
        set(frame["split"]) == {"train"},
        "Non-training records detected."
    )

    return frame


# ============================================================
# 6. DISCOVER AND VERIFY FEATURE SOURCES
# ============================================================

def load_feature_sources(master):

    sources = {}
    protected = {}

    for family, filenames in SOURCE_FILES.items():

        csv_name, summary_name = filenames

        path = locate_unique_file(
            FEATURE_DATA_DIR,
            csv_name
        )

        summary_path = locate_unique_file(
            REPORTS_DIR,
            summary_name
        )

        summary = read_json(summary_path)

        digest = file_hash(path)

        recorded_hashes = collect_hash_strings(
            summary
        )

        require(
            digest in recorded_hashes,
            f"Source dataset hash is not recorded "
            f"in its report: {family}"
        )

        # Validate explicit processing counts when present.

        for key in [
            "validation_images_processed",
            "test_images_processed",
            "validation_feature_values_analyzed",
            "test_feature_values_analyzed"
        ]:

            if key in summary:

                require(
                    summary[key] == 0,
                    f"Unexpected partition analysis: "
                    f"{family}, {key}"
                )

        for key in [
            "independent_numerical_validation_passed",
            "protected_files_unchanged"
        ]:

            if key in summary:

                require(
                    summary[key] is True,
                    f"Source validation failed: "
                    f"{family}, {key}"
                )

        frame = pd.read_csv(path)

        require(
            set(IDENTITY).issubset(frame.columns),
            f"Missing identity columns: {family}"
        )

        require(
            len(frame) == EXPECTED_IMAGES,
            f"Unexpected record count: {family}"
        )

        require(
            frame["sha256"].is_unique,
            f"Duplicate feature identities: {family}"
        )

        require(
            set(frame["split"]) == {"train"},
            f"Non-training feature records: {family}"
        )

        require(
            set(frame["sha256"]) == set(master["sha256"]),
            f"Training identity mismatch: {family}"
        )

        frame = (
            frame.set_index("sha256")
            .loc[master["sha256"].tolist()]
            .reset_index()
        )

        for column in IDENTITY:

            require(
                frame[column].equals(master[column]),
                f"Metadata mismatch: {family}, {column}"
            )

        # Discover feature-mask pairs without including
        # labels, paths or per-image aggregate counts.

        masks = [
            column
            for column in frame.columns
            if column.endswith("_available")
        ]

        features = [
            mask.removesuffix("_available")
            for mask in masks
        ]

        require(
            all(
                feature in frame.columns
                for feature in features
            ),
            f"Orphan availability mask: {family}"
        )

        expected_count = (
            FEATURE_RELIABILITY_FAMILY_COUNTS[family]
        )

        require(
            len(features) == expected_count,
            f"Expected {expected_count} features for "
            f"{family}; found {len(features)}."
        )

        require(
            all(
                feature.startswith(("image_", "world_"))
                for feature in features
            ),
            f"Unexpected feature naming: {family}"
        )

        values = frame[
            features
        ].to_numpy(dtype=float)

        mask_values = frame[
            masks
        ].to_numpy()

        FeatureReliabilityEngine.validate_feature_matrix(
            values,
            mask_values
        )

        sources[family] = {
            "frame": frame,
            "features": features,
            "masks": masks,
            "path": path,
            "summary_path": summary_path
        }

        protected[family + "_dataset"] = path

        protected[family + "_summary"] = summary_path

        print(
            f"{family:25s}: "
            f"{len(frame)} records, "
            f"{len(features)} features — PASSED"
        )

    return sources, protected


# ============================================================
# 7. INTEGRATE FEATURES AND MASKS
# ============================================================

def integrate_sources(master, sources):

    parts = [master.copy()]

    schema_records = []

    feature_names = []
    mask_names = []

    for family, source in sources.items():

        features = source["features"]
        masks = source["masks"]

        require(
            not set(features).intersection(feature_names),
            f"Duplicate features across families: {family}"
        )

        require(
            not set(masks).intersection(mask_names),
            f"Duplicate masks across families: {family}"
        )

        parts.append(
            source["frame"][
                features + masks
            ].copy()
        )

        feature_names.extend(features)
        mask_names.extend(masks)

        for feature, mask in zip(features, masks):

            schema_records.append({
                "feature_index": len(schema_records),
                "feature_name": feature,
                "availability_mask_name": mask,
                "feature_family": family,

                "coordinate_source": (
                    "image"
                    if feature.startswith("image_")
                    else "world"
                ),

                "feature_dtype": "float64",
                "mask_dtype": "binary",
                "missing_value": "NaN",
                "definition_status": "provisional",

                "source_file": source["path"].name
            })

    require(
        len(feature_names) == EXPECTED_FEATURES,
        "Unexpected total feature count."
    )

    require(
        len(mask_names) == EXPECTED_FEATURES,
        "Unexpected total mask count."
    )

    frame = pd.concat(
        parts,
        axis=1
    )

    # Standardized column ordering.

    frame = frame[
        IDENTITY + feature_names + mask_names
    ].copy()

    require(
        frame.columns.is_unique,
        "Duplicate unified dataset columns."
    )

    schema = pd.DataFrame(schema_records)

    return frame, schema


# ============================================================
# 8. RELIABILITY ANALYSIS
# ============================================================

def analyze_reliability(frame, schema):

    features = schema["feature_name"].tolist()

    masks = schema[
        "availability_mask_name"
    ].tolist()

    engine = FeatureReliabilityEngine()

    values = frame[
        features
    ].to_numpy(dtype=float)

    mask_values = frame[
        masks
    ].to_numpy()

    result = engine.summarize_matrix(
        values,
        mask_values,
        features
    )

    available = mask_values.astype(bool)

    metadata = frame[IDENTITY].copy()

    metadata["available_feature_count"] = (
        result["available_counts"]
    )

    metadata["unavailable_feature_count"] = (
        result["missing_counts"]
    )

    metadata["feature_availability_percentage"] = (
        result["availability_percentage"]
    )

    metadata["all_features_available"] = (
        result["complete_records"]
    )

    metadata["no_features_available"] = (
        result["empty_records"]
    )

    feature_report = schema.copy()

    feature_report["training_images"] = len(frame)

    feature_report["available_measurements"] = (
        result["feature_available_counts"]
    )

    feature_report["unavailable_measurements"] = (
        result["feature_missing_counts"]
    )

    feature_report["availability_percentage"] = (
        100.0
        * result["feature_available_counts"]
        / len(frame)
    )

    feature_report["missing_percentage"] = (
        100.0
        - feature_report["availability_percentage"]
    )

    family_records = []

    for family, group in schema.groupby(
        "feature_family",
        sort=False
    ):

        indices = group.index.to_numpy()

        family_masks = available[:, indices]

        count = family_masks.sum(axis=1)

        metadata[
            family + "_available_count"
        ] = count

        metadata[
            family + "_availability_percentage"
        ] = 100.0 * count / len(indices)

        family_records.append({
            "feature_family": family,
            "features": len(indices),
            "candidate_measurements": family_masks.size,
            "available_measurements":
                int(family_masks.sum()),

            "unavailable_measurements":
                int((~family_masks).sum()),

            "availability_percentage":
                float(100.0 * family_masks.mean()),

            "images_with_all_family_features":
                int(family_masks.all(axis=1).sum()),

            "images_without_family_features":
                int((~family_masks.any(axis=1)).sum())
        })

    family_report = pd.DataFrame(
        family_records
    )

    return (
        result,
        metadata,
        feature_report,
        family_report
    )


# ============================================================
# 9. ASANA-WISE RELIABILITY
# ============================================================

def analyze_class_reliability(frame, schema):

    labels = pd.read_csv(
        ASANA_MANIFEST_PATH,
        usecols=[
            "sha256",
            "asana_name"
        ]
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

    for asana, group in labeled.groupby(
        "asana_name"
    ):

        for _, definition in schema.iterrows():

            mask = definition[
                "availability_mask_name"
            ]

            available_count = int(
                group[mask].sum()
            )

            records.append({
                "asana_name": asana,

                "feature_name":
                    definition["feature_name"],

                "feature_family":
                    definition["feature_family"],

                "training_images": len(group),

                "available_measurements":
                    available_count,

                "unavailable_measurements":
                    len(group) - available_count,

                "availability_percentage":
                    100.0 * available_count / len(group)
            })

    report = pd.DataFrame(records)

    labeled_count = int(
        labeled["asana_name"].notna().sum()
    )

    require(
        labeled_count == 4515,
        "Unexpected resolved asana label count."
    )

    require(
        report["asana_name"].nunique() == 10,
        "Unexpected asana class count."
    )

    return report, labeled_count


# ============================================================
# 10. MISSINGNESS PATTERNS
# ============================================================

def analyze_missingness(frame, schema):

    masks = schema[
        "availability_mask_name"
    ].tolist()

    matrix = frame[
        masks
    ].to_numpy(dtype=np.uint8)

    patterns, counts = np.unique(
        matrix,
        axis=0,
        return_counts=True
    )

    records = []

    features = schema[
        "feature_name"
    ].tolist()

    for pattern, count in zip(
        patterns,
        counts
    ):

        missing_features = [
            name
            for name, value in zip(
                features,
                pattern
            )
            if value == 0
        ]

        records.append({
            "mask_pattern": "".join(
                str(value)
                for value in pattern
            ),

            "training_images": int(count),

            "available_features":
                int(pattern.sum()),

            "unavailable_features":
                int(len(pattern) - pattern.sum()),

            "percentage_of_training_images":
                100.0 * count / len(frame),

            "missing_feature_names":
                ";".join(missing_features)
        })

    report = pd.DataFrame(records)

    report = report.sort_values(
        "training_images",
        ascending=False
    ).reset_index(drop=True)

    report.insert(
        0,
        "pattern_id",
        np.arange(1, len(report) + 1)
    )

    require(
        report["training_images"].sum() == len(frame),
        "Missingness pattern count mismatch."
    )

    return report


# ============================================================
# 11. INDEPENDENT INTEGRATION VALIDATION
# ============================================================

def validate_integration(
    frame,
    schema,
    master,
    sources,
    metadata
):

    require(
        frame.shape == (
            EXPECTED_IMAGES,
            4 + 2 * EXPECTED_FEATURES
        ),
        "Unexpected unified feature dataset shape."
    )

    require(
        frame["sha256"].is_unique,
        "Duplicate unified training identities."
    )

    for column in IDENTITY:

        require(
            frame[column].equals(master[column]),
            f"Unified metadata mismatch: {column}"
        )

    verified_values = 0
    verified_masks = 0

    for family, source in sources.items():

        features = source["features"]
        masks = source["masks"]

        original_values = source[
            "frame"
        ][features].to_numpy(dtype=float)

        integrated_values = frame[
            features
        ].to_numpy(dtype=float)

        require(
            np.array_equal(
                original_values,
                integrated_values,
                equal_nan=True
            ),
            f"Feature values changed: {family}"
        )

        require(
            np.array_equal(
                source["frame"][masks].to_numpy(),
                frame[masks].to_numpy()
            ),
            f"Availability masks changed: {family}"
        )

        verified_values += original_values.size

        verified_masks += (
            source["frame"][masks].size
        )

    features = schema["feature_name"].tolist()

    masks = schema[
        "availability_mask_name"
    ].tolist()

    values = frame[
        features
    ].to_numpy(dtype=float)

    available = frame[
        masks
    ].to_numpy(dtype=bool)

    require(
        np.array_equal(
            np.isfinite(values),
            available
        ),
        "Independent finite-value mask mismatch."
    )

    require(
        np.isnan(values[~available]).all(),
        "Missing feature values were modified."
    )

    require(
        np.array_equal(
            available.sum(axis=1),
            metadata[
                "available_feature_count"
            ].to_numpy()
        ),
        "Independent availability count mismatch."
    )

    require(
        np.array_equal(
            (~available).sum(axis=1),
            metadata[
                "unavailable_feature_count"
            ].to_numpy()
        ),
        "Independent missing count mismatch."
    )

    forbidden_predictors = {
        "sha256",
        "image_path",
        "similarity_group_id",
        "split",
        "asana_name",
        "correctness",
        "step_number",
        "combined_label",
        "stratification_label"
    }

    require(
        not forbidden_predictors.intersection(
            features + masks
        ),
        "Metadata or label leakage detected."
    )

    print("Independent integration validation: PASSED")

    return {
        "verified_feature_measurements":
            verified_values,

        "verified_availability_masks":
            verified_masks,

        "feature_value_mismatches": 0,
        "availability_mask_mismatches": 0,

        "independent_integration_validation_passed":
            True
    }


# ============================================================
# 12. GENERATE VISUALIZATIONS
# ============================================================

def create_figures(
    frame,
    schema,
    metadata,
    feature_report,
    family_report,
    class_report,
    patterns
):

    def save(fig, filename):

        fig.tight_layout()

        fig.savefig(
            FEATURE_RELIABILITY_FIGURES_DIR / filename,
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

    # Figure 1: Family availability.

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.barh(
        family_report["feature_family"],
        family_report["availability_percentage"]
    )

    ax.bar_label(bars, fmt="%.2f%%")

    ax.set_xlim(0, 110)

    ax.set_xlabel("Available measurements (%)")

    ax.set_title("Feature Family Availability")

    save(fig, "feature_family_availability.png")

    # Figure 2: Lowest-availability features.

    lowest = feature_report.nsmallest(
        25,
        "availability_percentage"
    ).sort_values(
        "availability_percentage"
    )

    fig, ax = plt.subplots(figsize=(13, 11))

    bars = ax.barh(
        lowest["feature_name"],
        lowest["availability_percentage"]
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        fontsize=8
    )

    ax.set_xlim(0, 110)

    ax.set_title(
        "25 Features with Lowest Availability"
    )

    save(fig, "lowest_feature_availability.png")

    # Figure 3: Per-image availability.

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.hist(
        metadata["available_feature_count"],
        bins=np.arange(-0.5, 126.5, 1)
    )

    ax.set_xlabel("Available geometric features")
    ax.set_ylabel("Training images")

    ax.set_title("Per-image Feature Availability")

    save(fig, "per_image_feature_availability.png")

    # Figure 4: Missingness matrix.

    masks = schema[
        "availability_mask_name"
    ].tolist()

    matrix = frame[masks].to_numpy()

    order = np.argsort(
        metadata[
            "available_feature_count"
        ].to_numpy()
    )

    # Evenly sample up to 500 sorted training records.

    positions = np.linspace(
        0,
        len(order) - 1,
        min(500, len(order)),
        dtype=int
    )

    selected = order[positions]

    fig, ax = plt.subplots(figsize=(18, 9))

    ax.imshow(
        matrix[selected],
        aspect="auto",
        interpolation="nearest",
        cmap="RdYlGn",
        vmin=0,
        vmax=1
    )

    ax.set_xlabel("Geometric feature index")
    ax.set_ylabel("Training records sorted by availability")

    ax.set_title(
        "Feature Availability Matrix "
        "(0 = Missing, 1 = Available)"
    )

    save(fig, "feature_missingness_matrix.png")

    # Figure 5: Asana-wise family availability.

    grouped = class_report.groupby(
        ["asana_name", "feature_family"]
    )[
        [
            "available_measurements",
            "training_images"
        ]
    ].sum().reset_index()

    grouped["availability_percentage"] = (
        100.0
        * grouped["available_measurements"]
        / grouped["training_images"]
    )

    heatmap = grouped.pivot(
        index="asana_name",
        columns="feature_family",
        values="availability_percentage"
    )

    fig, ax = plt.subplots(figsize=(13, 7))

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
        "Asana-wise Feature Family Availability (%)"
    )

    save(fig, "asana_family_availability.png")

    # Figure 6: Common missingness patterns.

    common = patterns.head(15)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        common["pattern_id"].astype(str),
        common["training_images"]
    )

    ax.set_xlabel("Missingness pattern ID")
    ax.set_ylabel("Training images")

    ax.set_title("Most Common Feature Mask Patterns")

    save(fig, "common_missingness_patterns.png")

    print("Six reliability figures generated.")


# ============================================================
# 13. SAVE AND VERIFY UNIFIED DATASET
# ============================================================

def save_unified_dataset(frame, schema):

    temporary = (
        UNIFIED_TRAIN_FEATURE_PATH.with_suffix(".tmp")
    )

    frame.to_csv(
        temporary,
        index=False
    )

    reloaded = pd.read_csv(temporary)

    require(
        reloaded.shape == frame.shape,
        "Serialized dataset shape changed."
    )

    require(
        list(reloaded.columns) == list(frame.columns),
        "Serialized dataset schema changed."
    )

    for column in IDENTITY:

        require(
            reloaded[column].equals(frame[column]),
            f"Serialized identity mismatch: {column}"
        )

    features = schema["feature_name"].tolist()

    masks = schema[
        "availability_mask_name"
    ].tolist()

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

    require(
        np.array_equal(
            reloaded[masks].to_numpy(),
            frame[masks].to_numpy()
        ),
        "Serialized availability masks changed."
    )

    FeatureReliabilityEngine.validate_feature_matrix(
        reloaded[features].to_numpy(dtype=float),
        reloaded[masks].to_numpy()
    )

    temporary.replace(
        UNIFIED_TRAIN_FEATURE_PATH
    )

    print("Unified dataset serialization: VERIFIED")


# ============================================================
# 14. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 8.9: FEATURE RELIABILITY "
        "AND AVAILABILITY MASKING"
    )

    print("=" * 70)

    protected = verify_prerequisites()

    initial_hashes = {
        name: file_hash(path)
        for name, path in protected.items()
    }

    tests = run_synthetic_tests()

    master = load_training_identities()

    sources, source_protected = (
        load_feature_sources(master)
    )

    protected.update(source_protected)

    protected["resolved_asana_manifest"] = (
        ASANA_MANIFEST_PATH
    )

    for name, path in protected.items():

        if name not in initial_hashes:

            initial_hashes[name] = file_hash(path)

    frame, schema = integrate_sources(
        master,
        sources
    )

    print(
        f"\nUnified feature dataset shape: "
        f"{frame.shape}"
    )

    (
        result,
        metadata,
        feature_report,
        family_report
    ) = analyze_reliability(
        frame,
        schema
    )

    class_report, labeled_count = (
        analyze_class_reliability(
            frame,
            schema
        )
    )

    patterns = analyze_missingness(
        frame,
        schema
    )

    independent = validate_integration(
        frame,
        schema,
        master,
        sources,
        metadata
    )

    create_figures(
        frame,
        schema,
        metadata,
        feature_report,
        family_report,
        class_report,
        patterns
    )

    save_unified_dataset(
        frame,
        schema
    )

    outputs = {
        "reliability_metadata": (
            metadata,
            FEATURE_RELIABILITY_METADATA_PATH
        ),

        "feature_schema": (
            schema,
            UNIFIED_FEATURE_SCHEMA_PATH
        ),

        "feature_reliability": (
            feature_report,
            FEATURE_RELIABILITY_REPORT_PATH
        ),

        "family_reliability": (
            family_report,
            FEATURE_FAMILY_RELIABILITY_PATH
        ),

        "class_reliability": (
            class_report,
            FEATURE_CLASS_RELIABILITY_PATH
        ),

        "missingness_patterns": (
            patterns,
            FEATURE_MISSINGNESS_PATH
        )
    }

    output_hashes = {
        "unified_training_features":
            file_hash(UNIFIED_TRAIN_FEATURE_PATH)
    }

    for name, (table, path) in outputs.items():

        table.to_csv(
            path,
            index=False
        )

        output_hashes[name] = file_hash(path)

    final_hashes = {
        name: file_hash(path)
        for name, path in protected.items()
    }

    require(
        initial_hashes == final_hashes,
        "Protected input files changed."
    )

    total_candidates = (
        len(frame) * len(schema)
    )

    summary = {
        "phase": "8.9",

        "phase_name":
            "Feature Reliability and Availability Masking",

        "engine_version":
            FEATURE_RELIABILITY_VERSION,

        "analysis_partition": "train",

        "synthetic_tests_total": len(tests),
        "synthetic_tests_passed": len(tests),
        "synthetic_tests_failed": 0,
        "synthetic_test_results": tests,

        "source_feature_datasets": len(sources),

        "training_images_processed": len(frame),
        "training_images_retained": len(frame),

        "asana_labeled_training_images":
            labeled_count,

        "training_images_without_asana_label":
            len(frame) - labeled_count,

        "asana_classes_retained": 10,

        "total_geometric_features": len(schema),
        "total_availability_masks": len(schema),

        "image_features": int(
            (schema["coordinate_source"] == "image").sum()
        ),

        "world_features": int(
            (schema["coordinate_source"] == "world").sum()
        ),

        "total_candidate_measurements":
            total_candidates,

        "available_measurements":
            result["total_available"],

        "unavailable_measurements":
            result["total_missing"],

        "overall_availability_percentage":
            100.0 * result["total_available"]
            / total_candidates,

        "mean_available_features_per_image":
            float(result["available_counts"].mean()),

        "median_available_features_per_image":
            float(np.median(result["available_counts"])),

        "minimum_available_features_per_image":
            int(result["available_counts"].min()),

        "maximum_available_features_per_image":
            int(result["available_counts"].max()),

        "images_with_all_features":
            int(result["complete_records"].sum()),

        "images_without_any_features":
            int(result["empty_records"].sum()),

        "unique_missingness_patterns":
            len(patterns),

        "features_with_zero_availability":
            int(
                (
                    feature_report["available_measurements"]
                    == 0
                ).sum()
            ),

        "features_with_complete_availability":
            int(
                (
                    feature_report["available_measurements"]
                    == len(frame)
                ).sum()
            ),

        "unified_feature_dataset_shape":
            list(frame.shape),

        "reliability_metadata_shape":
            list(metadata.shape),

        "feature_schema_records": len(schema),

        "class_reliability_records":
            len(class_report),

        "feature_family_summary":
            family_report.to_dict(orient="records"),

        "protected_files_verified":
            len(final_hashes),

        "protected_files_unchanged": True,

        "protected_file_sha256":
            final_hashes,

        "output_file_sha256":
            output_hashes,

        "original_split_assignments_preserved": True,

        "original_similarity_groups_preserved": True,

        "availability_masks_binary": True,

        "missing_values_preserved_as_nan": True,

        "metadata_excluded_from_predictors": True,

        "labels_excluded_from_predictors": True,

        "serialized_dataset_verified": True,

        "visualization_figures_generated": 6,

        "validation_images_processed": 0,
        "test_images_processed": 0,

        "imputation_applied": False,
        "feature_scaling_applied": False,
        "feature_selection_performed": False,

        "models_trained": 0,
        "primary_records_removed": 0,

        "recovered_landmarks_merged": False,

        "feature_definitions_frozen": False,

        "anatomical_accuracy_established": False,

        **independent,

        "feature_reliability_validation_passed": True,

        "ready_for_training_feature_availability_analysis":
            True
    }

    write_json(
        FEATURE_RELIABILITY_SUMMARY_PATH,
        summary
    )

    print("\nFEATURE FAMILY AVAILABILITY")

    print(
        family_report.to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("FEATURE RELIABILITY SUMMARY")

    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nPHASE 8.9 COMPLETED SUCCESSFULLY")

    print(
        "READY FOR PHASE 8.10: "
        "TRAINING FEATURE AVAILABILITY ANALYSIS"
    )


if __name__ == "__main__":

    main()
