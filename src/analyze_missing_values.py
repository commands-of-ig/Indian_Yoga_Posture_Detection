
"""
Phase 9.3 - Missing Value and Zero-Feature Record Analysis

Indian Yoga Posture Detection

Training-only analysis of:
    - Feature-wise missingness
    - Record-wise missingness
    - Feature-family missingness
    - Class-dependent missingness
    - Zero-feature records
    - Candidate availability thresholds

No imputation, scaling, feature selection,
record removal, resampling or model training.
"""

import json
import hashlib

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import PROJECT_ROOT, DATA_DIR, REPORTS_DIR

from frozen_feature_schema import FrozenFeatureSchema


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_ROOT = (
    DATA_DIR
    / "model_preparation"
    / "separated"
)

PREVIOUS_SUMMARY_PATH = (
    REPORTS_DIR
    / "predictor_target_separation_summary.json"
)

PREVIOUS_INVENTORY_PATH = (
    REPORTS_DIR
    / "predictor_target_file_inventory.csv"
)

PREDICTOR_SCHEMA_PATH = (
    REPORTS_DIR
    / "model_predictor_schema.csv"
)

PHASE_9_1_SUMMARY_PATH = (
    REPORTS_DIR
    / "model_preparation_input_summary.json"
)

PHASE_9_1_INVENTORY_PATH = (
    REPORTS_DIR
    / "model_preparation_input_inventory.csv"
)

MASTER_TRAIN_PATH = (
    DATA_DIR
    / "features"
    / "complete"
    / "splits"
    / "train.csv"
)

FINAL_FEATURE_SCHEMA_PATH = (
    REPORTS_DIR
    / "final_feature_schema.csv"
)

SUMMARY_PATH = (
    REPORTS_DIR
    / "missing_value_analysis_summary.json"
)

RECOMMENDATIONS_PATH = (
    REPORTS_DIR
    / "missing_value_handling_recommendations.json"
)

TASKS = [
    "asana",
    "correctness",
    "conditioned_correctness",
    "supervised_correctness",
    "reference",
    "step"
]

PRIMARY_TASKS = [
    "asana",
    "supervised_correctness"
]

EXPECTED_TRAIN_COUNTS = {
    "master": 4846,
    "asana": 4515,
    "correctness": 4785,
    "conditioned_correctness": 4515,
    "supervised_correctness": 4416,
    "reference": 99,
    "step": 4005
}

# Candidate minimum available-feature counts.
# These are descriptive thresholds, not frozen policies.

AVAILABILITY_THRESHOLDS = [
    0, 1, 5, 10, 20, 25,
    40, 50, 63, 75, 100, 125
]

REPORT_NAMES = {
    "feature": "training_missingness_feature.csv",
    "record": "training_missingness_record.csv",
    "family": "training_missingness_family.csv",
    "class": "training_missingness_class.csv",
    "class_feature": "training_missingness_class_feature.csv",
    "thresholds": "training_missingness_thresholds.csv",
    "class_thresholds": "training_missingness_class_thresholds.csv",
    "zero": "training_zero_feature_records.csv",
    "task": "training_missingness_task_summary.csv"
}


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    require(
        path.is_file(),
        f"Missing JSON file: {path}"
    )

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def write_json(path, content):

    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            content,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def sha256_file(path):

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def relative_path(path):

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


def percentage(numerator, denominator):

    if denominator == 0:
        return 0.0

    return float(
        100 * numerator / denominator
    )


# ============================================================
# 3. VERIFY PHASE 9.2
# ============================================================

def verify_previous_phase():

    summary = read_json(
        PREVIOUS_SUMMARY_PATH
    )

    checks = {
        "correct_source_phase":
            summary["phase"] == "9.2",

        "previous_phase_completed":
            summary[
                "predictor_target_separation_completed"
            ],

        "ready_for_missingness_analysis":
            summary[
                "ready_for_missing_value_analysis"
            ],

        "previous_checks_passed":
            summary["previous_phase_checks_passed"]
            == summary["previous_phase_checks_total"]
            == 15,

        "primary_records_preserved":
            summary["primary_records_preserved"] == 6920,

        "correct_geometric_feature_count":
            summary["geometric_features"] == 125,

        "correct_availability_mask_count":
            summary["availability_masks"] == 125,

        "correct_predictor_count":
            summary["candidate_predictors"] == 250,

        "all_task_partitions_separated":
            summary["task_partitions_separated"] == 18,

        "all_dataset_files_verified":
            summary["serialized_dataset_files_verified"] == 72,

        "zero_hash_leakage":
            summary["cross_partition_hash_leakage"] == 0,

        "zero_group_leakage":
            summary["similarity_group_leakage"] == 0,

        "protected_files_unchanged":
            summary["protected_files_unchanged"],

        "frozen_implementations_unchanged":
            summary["frozen_implementations_unchanged"],

        "missing_values_preserved":
            summary["missing_values_preserved_as_nan"],

        "no_imputation":
            not summary["imputation_applied"],

        "no_scaling":
            not summary["feature_scaling_applied"],

        "no_feature_selection":
            not summary["feature_selection_applied"],

        "no_models_trained":
            summary["models_trained"] == 0,

        "no_records_removed":
            summary["primary_records_removed"] == 0
    }

    for name, passed in checks.items():

        require(
            bool(passed),
            f"Previous phase check failed: {name}"
        )

        print(f"[PASS] {name}")

    return summary, checks


# ============================================================
# 4. VERIFY PROTECTED INPUT ARTIFACTS
# ============================================================

def verify_protected_artifacts(previous_summary):

    protected = {}

    def register(name, expected):

        if name in protected:

            require(
                protected[name] == expected,
                f"Conflicting protected hash: {name}"
            )

        protected[name] = expected

    # Verify Phase 9.2 generated reports.

    for name, expected in previous_summary[
        "output_report_sha256"
    ].items():

        register(name, expected)

        require(
            sha256_file(PROJECT_ROOT / name)
            == expected,
            f"Phase 9.2 report changed: {name}"
        )

    # Verify all separated dataset files by hash.
    # Validation/test contents are not parsed.

    inventory = pd.read_csv(
        PREVIOUS_INVENTORY_PATH
    )

    require(
        len(inventory) == 72,
        "Separated file inventory count mismatch."
    )

    require(
        inventory["file_path"].is_unique,
        "Duplicate separated file paths."
    )

    for row in inventory.itertuples(index=False):

        register(
            row.file_path,
            row.sha256
        )

    # Recover historical Phase 9.1 protections.

    previous_9_1 = read_json(
        PHASE_9_1_SUMMARY_PATH
    )

    for name, expected in previous_9_1[
        "output_file_sha256"
    ].items():

        register(name, expected)

        require(
            sha256_file(PROJECT_ROOT / name)
            == expected,
            f"Phase 9.1 report changed: {name}"
        )

    historical_inventory = pd.read_csv(
        PHASE_9_1_INVENTORY_PATH
    )

    require(
        len(historical_inventory) == 106,
        "Historical inventory count mismatch."
    )

    for row in historical_inventory.itertuples(
        index=False
    ):

        require(
            row.expected_sha256 == row.actual_sha256,
            f"Historical hash mismatch: {row.artifact_path}"
        )

        register(
            row.artifact_path,
            row.expected_sha256
        )

    completion_path = (
        REPORTS_DIR
        / "feature_engineering_completion_summary.json"
    )

    register(
        relative_path(completion_path),
        previous_9_1[
            "completion_summary_current_sha256"
        ]
    )

    # Current execution baselines for summaries.

    for path in [
        PHASE_9_1_SUMMARY_PATH,
        PREVIOUS_SUMMARY_PATH
    ]:

        register(
            relative_path(path),
            sha256_file(path)
        )

    for name, expected in protected.items():

        require(
            sha256_file(PROJECT_ROOT / name)
            == expected,
            f"Protected input changed: {name}"
        )

    print(
        "Protected input artifacts verified:",
        len(protected)
    )

    return protected


# ============================================================
# 5. LOAD FROZEN FEATURE SCHEMA
# ============================================================

def load_feature_schema():

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    require(
        schema.feature_count == 125,
        "Incorrect feature count."
    )

    require(
        schema.predictor_count == 250,
        "Incorrect predictor count."
    )

    predictors = pd.read_csv(
        PREDICTOR_SCHEMA_PATH
    )

    require(
        predictors["predictor_name"].tolist()
        == list(schema.predictor_names),
        "Frozen predictor order changed."
    )

    feature_indices = np.array([
        list(schema.predictor_names).index(name)

        for name in schema.feature_names

    ], dtype=int)

    mask_indices = np.array([
        list(schema.predictor_names).index(name)

        for name in schema.mask_names

    ], dtype=int)

    require(
        len(feature_indices) == 125,
        "Incorrect feature index count."
    )

    require(
        len(mask_indices) == 125,
        "Incorrect mask index count."
    )

    feature_schema = pd.read_csv(
        FINAL_FEATURE_SCHEMA_PATH
    )

    required_columns = {
        "feature_name",
        "availability_mask_name",
        "feature_family",
        "coordinate_source"
    }

    require(
        required_columns.issubset(
            feature_schema.columns
        ),
        "Final feature schema columns missing."
    )

    require(
        feature_schema["feature_name"].is_unique,
        "Duplicate geometric feature names."
    )

    feature_schema = (
        feature_schema
        .set_index("feature_name")
        .loc[list(schema.feature_names)]
        .reset_index()
    )

    require(
        feature_schema[
            "availability_mask_name"
        ].tolist() == list(schema.mask_names),
        "Feature-mask correspondence changed."
    )

    print("Frozen feature schema: PASSED")

    return (
        schema,
        feature_schema,
        feature_indices,
        mask_indices
    )


# ============================================================
# 6. VALIDATE GEOMETRIC VALUES AND MASKS
# ============================================================

def validate_measurements(values, masks):

    require(
        values.ndim == 2,
        "Invalid feature matrix dimensions."
    )

    require(
        values.shape == masks.shape,
        "Feature-mask shape mismatch."
    )

    require(
        values.shape[1] == 125,
        "Incorrect geometric feature count."
    )

    require(
        np.isin(masks, [0, 1]).all(),
        "Nonbinary availability masks."
    )

    require(
        not np.isinf(values).any(),
        "Infinite geometric measurements."
    )

    require(
        np.array_equal(
            np.isfinite(values),
            masks.astype(bool)
        ),
        "Feature-mask consistency failure."
    )

    return masks.astype(bool)


# ============================================================
# 7. LOAD PRIMARY MASTER TRAINING DATASET
# ============================================================

def load_master_training(schema):

    frame = pd.read_csv(
        MASTER_TRAIN_PATH
    )

    require(
        frame.shape == (4846, 254),
        "Incorrect master training shape."
    )

    require(
        frame["split"].eq("train").all(),
        "Nontraining records in master dataset."
    )

    require(
        frame["sha256"].is_unique,
        "Duplicate master training hashes."
    )

    schema.validate_dataset(frame)

    values = frame[
        list(schema.feature_names)
    ].to_numpy(dtype=np.float64)

    masks = frame[
        list(schema.mask_names)
    ].to_numpy()

    masks = validate_measurements(
        values,
        masks
    )

    metadata = frame[
        [
            "sha256",
            "image_path",
            "similarity_group_id",
            "split"
        ]
    ].copy()

    metadata.insert(
        0,
        "row_index",
        np.arange(len(frame))
    )

    require(
        int(masks.sum()) == 332643,
        "Master available measurement mismatch."
    )

    require(
        int(masks.size - masks.sum()) == 273107,
        "Master missing measurement mismatch."
    )

    print(
        "Master training dataset:",
        values.shape
    )

    return values, masks, metadata


# ============================================================
# 8. LOAD SEPARATED TASK TRAINING DATASETS
# ============================================================

def load_task_training(
    task,
    feature_indices,
    mask_indices,
    previous_summary
):

    directory = INPUT_ROOT / task / "train"

    X = np.load(
        directory / "X.npy",
        allow_pickle=False
    )

    y = pd.read_csv(
        directory / "y.csv"
    )

    groups = pd.read_csv(
        directory / "groups.csv"
    )

    metadata = pd.read_csv(
        directory / "metadata.csv"
    )

    expected_records = (
        EXPECTED_TRAIN_COUNTS[task]
    )

    require(
        X.shape == (expected_records, 250),
        f"Unexpected predictor shape: {task}"
    )

    require(
        X.dtype == np.float64,
        f"Unexpected predictor dtype: {task}"
    )

    require(
        len(X) == len(y)
        == len(groups) == len(metadata),
        f"Row alignment mismatch: {task}"
    )

    for frame in [y, groups, metadata]:

        require(
            np.array_equal(
                frame["row_index"].to_numpy(),
                np.arange(expected_records)
            ),
            f"Row index mismatch: {task}"
        )

    require(
        metadata["split"].eq("train").all(),
        f"Nontraining records found: {task}"
    )

    require(
        metadata["sha256"].is_unique,
        f"Duplicate training hashes: {task}"
    )

    require(
        np.array_equal(
            groups["similarity_group_id"]
            .astype(str).to_numpy(),

            metadata["similarity_group_id"]
            .astype(str).to_numpy()
        ),
        f"Group alignment mismatch: {task}"
    )

    require(
        y["target"].notna().all(),
        f"Missing target labels: {task}"
    )

    require(
        y["task_class"].notna().all(),
        f"Missing task classes: {task}"
    )

    require(
        np.array_equal(
            y["task_class"].astype(str).to_numpy(),
            metadata["task_class"].astype(str).to_numpy()
        ),
        f"Task class alignment mismatch: {task}"
    )

    values = X[:, feature_indices]

    masks = validate_measurements(
        values,
        X[:, mask_indices]
    )

    previous = previous_summary[
        "task_summary"
    ][task]["training_statistics"]

    require(
        int(masks.sum())
        == previous["available_measurements"],
        f"Available measurement mismatch: {task}"
    )

    require(
        int(masks.size - masks.sum())
        == previous["missing_measurements"],
        f"Missing measurement mismatch: {task}"
    )

    require(
        int((masks.sum(axis=1) == 0).sum())
        == previous["zero_feature_records"],
        f"Zero-feature record mismatch: {task}"
    )

    metadata["target"] = (
        y["target"].astype(str)
    )

    print(
        f"[PASS] {task}/train: "
        f"{expected_records} records"
    )

    return values, masks, metadata


# ============================================================
# 9. FEATURE-WISE MISSINGNESS ANALYSIS
# ============================================================

def analyze_features(
    task,
    masks,
    feature_schema
):

    total_records = len(masks)

    available = masks.sum(axis=0)

    missing = total_records - available

    rows = []

    for index, row in enumerate(
        feature_schema.itertuples(index=False)
    ):

        available_pct = percentage(
            available[index],
            total_records
        )

        missing_pct = 100 - available_pct

        if missing_pct == 100:

            category = "completely_missing"

        elif missing_pct >= 75:

            category = "very_high_missingness"

        elif missing_pct >= 50:

            category = "high_missingness"

        elif missing_pct >= 25:

            category = "moderate_missingness"

        elif missing_pct > 0:

            category = "low_missingness"

        else:

            category = "complete"

        rows.append({
            "task": task,
            "feature_name": row.feature_name,
            "availability_mask_name":
                row.availability_mask_name,

            "feature_family": row.feature_family,
            "coordinate_source": row.coordinate_source,

            "training_records": total_records,

            "available_records":
                int(available[index]),

            "missing_records":
                int(missing[index]),

            "availability_percentage":
                available_pct,

            "missing_percentage":
                missing_pct,

            "missingness_category":
                category
        })

    return rows


# ============================================================
# 10. RECORD-WISE MISSINGNESS ANALYSIS
# ============================================================

def analyze_records(
    task,
    masks,
    metadata
):

    available = masks.sum(axis=1)

    rows = []

    for index, row in enumerate(
        metadata.to_dict("records")
    ):

        count = int(available[index])

        if count == 0:

            category = "zero_features"

        elif count <= 31:

            category = "very_low_availability"

        elif count <= 62:

            category = "low_availability"

        elif count <= 93:

            category = "moderate_availability"

        elif count < 125:

            category = "high_availability"

        else:

            category = "complete"

        rows.append({
            "task": task,

            "row_index": index,

            "sha256": row["sha256"],

            "image_path": row["image_path"],

            "similarity_group_id":
                row["similarity_group_id"],

            "split": "train",

            "asana_name":
                row.get("asana_name", ""),

            "correctness":
                row.get("correctness", ""),

            "target":
                row.get("target", ""),

            "task_class":
                row.get("task_class", ""),

            "available_features": count,

            "missing_features": 125 - count,

            "availability_percentage":
                percentage(count, 125),

            "missing_percentage":
                percentage(125 - count, 125),

            "availability_category":
                category,

            "zero_feature_record":
                count == 0
        })

    return rows


# ============================================================
# 11. FEATURE-FAMILY MISSINGNESS
# ============================================================

def analyze_feature_families(
    task,
    masks,
    feature_schema
):

    rows = []

    for family, frame in feature_schema.groupby(
        "feature_family"
    ):

        indices = frame.index.to_numpy(
            dtype=int
        )

        family_masks = masks[:, indices]

        available = int(
            family_masks.sum()
        )

        total = int(
            family_masks.size
        )

        rows.append({
            "task": task,

            "feature_family": family,

            "features": len(indices),

            "training_records": len(masks),

            "candidate_measurements": total,

            "available_measurements": available,

            "missing_measurements":
                total - available,

            "availability_percentage":
                percentage(available, total),

            "missing_percentage":
                percentage(total - available, total),

            "records_with_no_family_features":
                int(
                    (family_masks.sum(axis=1) == 0).sum()
                )
        })

    return rows


# ============================================================
# 12. CLASS-WISE MISSINGNESS
# ============================================================

def analyze_classes(
    task,
    masks,
    metadata,
    feature_schema
):

    class_rows = []

    class_feature_rows = []

    class_threshold_rows = []

    # Analyze task classes and, where available,
    # asana and binary correctness labels.

    label_columns = [
        name

        for name in [
            "task_class",
            "asana_name",
            "correctness"
        ]

        if name in metadata.columns
    ]

    for label_column in label_columns:

        labels = metadata[label_column]

        valid_labels = labels.dropna().unique()

        for label in sorted(
            valid_labels,
            key=str
        ):

            selection = (
                labels.eq(label)
                .fillna(False)
                .to_numpy(dtype=bool)
            )

            class_masks = masks[selection]

            class_metadata = metadata.loc[
                selection
            ]

            records = len(class_masks)

            available_counts = (
                class_masks.sum(axis=1)
            )

            available = int(
                class_masks.sum()
            )

            total = int(
                class_masks.size
            )

            class_rows.append({
                "task": task,

                "label_type": label_column,

                "class_label": str(label),

                "training_records": records,

                "similarity_groups":
                    int(
                        class_metadata[
                            "similarity_group_id"
                        ].nunique()
                    ),

                "available_measurements": available,

                "missing_measurements":
                    total - available,

                "availability_percentage":
                    percentage(available, total),

                "missing_percentage":
                    percentage(total - available, total),

                "mean_available_features":
                    float(available_counts.mean()),

                "median_available_features":
                    float(np.median(available_counts)),

                "zero_feature_records":
                    int((available_counts == 0).sum()),

                "complete_feature_records":
                    int((available_counts == 125).sum())
            })

            feature_available = (
                class_masks.sum(axis=0)
            )

            for index, name in enumerate(
                feature_schema["feature_name"]
            ):

                count = int(
                    feature_available[index]
                )

                class_feature_rows.append({
                    "task": task,

                    "label_type": label_column,

                    "class_label": str(label),

                    "feature_name": name,

                    "training_records": records,

                    "available_records": count,

                    "missing_records":
                        records - count,

                    "availability_percentage":
                        percentage(count, records),

                    "missing_percentage":
                        percentage(
                            records - count,
                            records
                        )
                })

            for threshold in AVAILABILITY_THRESHOLDS:

                retained = (
                    available_counts >= threshold
                )

                retained_count = int(
                    retained.sum()
                )

                retained_groups = int(
                    class_metadata.loc[
                        retained,
                        "similarity_group_id"
                    ].nunique()
                )

                class_threshold_rows.append({
                    "task": task,

                    "label_type": label_column,

                    "class_label": str(label),

                    "minimum_available_features":
                        threshold,

                    "original_records": records,

                    "retained_records":
                        retained_count,

                    "excluded_records":
                        records - retained_count,

                    "retention_percentage":
                        percentage(
                            retained_count,
                            records
                        ),

                    "retained_similarity_groups":
                        retained_groups
                })

    return (
        class_rows,
        class_feature_rows,
        class_threshold_rows
    )


# ============================================================
# 13. CANDIDATE THRESHOLD ANALYSIS
# ============================================================

def analyze_thresholds(
    task,
    masks,
    metadata
):

    available_counts = masks.sum(axis=1)

    total_records = len(masks)

    rows = []

    for threshold in AVAILABILITY_THRESHOLDS:

        retained = (
            available_counts >= threshold
        )

        retained_count = int(
            retained.sum()
        )

        retained_metadata = metadata.loc[
            retained
        ]

        if "task_class" in metadata.columns:

            original_classes = int(
                metadata["task_class"].nunique()
            )

            retained_classes = int(
                retained_metadata[
                    "task_class"
                ].nunique()
            )

            all_classes_retained = (
                original_classes == retained_classes
            )

        else:

            original_classes = 0

            retained_classes = 0

            all_classes_retained = None

        rows.append({
            "task": task,

            "minimum_available_features":
                threshold,

            "minimum_availability_percentage":
                percentage(threshold, 125),

            "original_records":
                total_records,

            "retained_records":
                retained_count,

            "excluded_records":
                total_records - retained_count,

            "retention_percentage":
                percentage(
                    retained_count,
                    total_records
                ),

            "retained_similarity_groups":
                int(
                    retained_metadata[
                        "similarity_group_id"
                    ].nunique()
                ),

            "original_task_classes":
                original_classes,

            "retained_task_classes":
                retained_classes,

            "all_task_classes_retained":
                all_classes_retained,

            "threshold_applied":
                False
        })

    return rows


# ============================================================
# 14. TASK-LEVEL SUMMARY
# ============================================================

def summarize_task(
    task,
    masks,
    metadata
):

    available_counts = masks.sum(axis=1)

    available = int(masks.sum())

    total = int(masks.size)

    return {
        "task": task,

        "training_records":
            len(masks),

        "unique_training_hashes":
            int(metadata["sha256"].nunique()),

        "similarity_groups":
            int(
                metadata[
                    "similarity_group_id"
                ].nunique()
            ),

        "candidate_measurements":
            total,

        "available_measurements":
            available,

        "missing_measurements":
            total - available,

        "availability_percentage":
            percentage(available, total),

        "missing_percentage":
            percentage(total - available, total),

        "zero_feature_records":
            int((available_counts == 0).sum()),

        "complete_feature_records":
            int((available_counts == 125).sum()),

        "features_with_zero_availability":
            int((masks.sum(axis=0) == 0).sum()),

        "features_with_complete_availability":
            int(masks.all(axis=0).sum()),

        "minimum_available_features":
            int(available_counts.min()),

        "maximum_available_features":
            int(available_counts.max()),

        "mean_available_features":
            float(available_counts.mean()),

        "median_available_features":
            float(np.median(available_counts)),

        "availability_q25":
            float(np.percentile(available_counts, 25)),

        "availability_q75":
            float(np.percentile(available_counts, 75))
    }


# ============================================================
# 15. VERIFY MASTER-TASK CORRESPONDENCE
# ============================================================

def verify_master_correspondence(
    values,
    masks,
    metadata,
    master_values,
    master_masks,
    master_index
):

    indices = master_index.get_indexer(
        metadata["sha256"]
    )

    require(
        (indices >= 0).all(),
        "Task record absent from master training data."
    )

    require(
        np.array_equal(
            masks,
            master_masks[indices]
        ),
        "Task-master mask mismatch."
    )

    require(
        np.allclose(
            values,
            master_values[indices],
            atol=1e-10,
            rtol=0,
            equal_nan=True
        ),
        "Task-master feature mismatch."
    )


# ============================================================
# 16. MISSING VALUE HANDLING RECOMMENDATIONS
# ============================================================

def build_recommendations(
    task_summary,
    threshold_report,
    class_threshold_report
):

    primary_recommendations = {}

    for task in PRIMARY_TASKS:

        task_thresholds = threshold_report[
            threshold_report["task"] == task
        ]

        nonzero = task_thresholds.loc[
            task_thresholds[
                "minimum_available_features"
            ] == 1
        ].iloc[0]

        class_thresholds = class_threshold_report[
            (
                class_threshold_report["task"]
                == task
            )
            &
            (
                class_threshold_report["label_type"]
                == "task_class"
            )
            &
            (
                class_threshold_report[
                    "minimum_available_features"
                ] == 1
            )
        ]

        primary_recommendations[task] = {
            "training_records":
                task_summary[task]["training_records"],

            "missing_percentage":
                task_summary[task]["missing_percentage"],

            "zero_feature_records":
                task_summary[task]["zero_feature_records"],

            "records_after_candidate_nonzero_gate":
                int(nonzero["retained_records"]),

            "classes_retained_after_candidate_nonzero_gate":
                int(nonzero["retained_task_classes"]),

            "minimum_class_retention_percentage":
                float(
                    class_thresholds[
                        "retention_percentage"
                    ].min()
                ),

            "candidate_nonzero_gate_applied":
                False
        }

    return {
        "source_phase": "9.3",

        "destination_phase": "9.4",

        "analysis_partition": "train",

        "primary_task_recommendations":
            primary_recommendations,

        "candidate_missing_value_strategies": [
            {
                "strategy": "native_nan_handling",
                "description":
                    "Use models supporting missing numerical values.",
                "preserve_availability_masks": True
            },
            {
                "strategy": "training_median_imputation",
                "description":
                    "Fit feature medians on training folds only.",
                "preserve_availability_masks": True
            },
            {
                "strategy": "training_mean_imputation",
                "description":
                    "Evaluate training-fitted mean imputation as a comparison.",
                "preserve_availability_masks": True
            }
        ],

        "required_comparison_baselines": [
            "geometry_only",
            "availability_masks_only",
            "geometry_plus_availability_masks"
        ],

        "zero_feature_record_recommendation": {
            "preserve_original_records": True,

            "candidate_training_exclusion":
                "Evaluate exclusion of zero-feature records from geometry-based fitting.",

            "candidate_inference_behavior":
                "Abstain when no geometric measurements are available.",

            "minimum_nonzero_feature_count": 1,

            "nonzero_gate_sufficient_for_reliable_prediction":
                False,

            "final_threshold_selected": False,

            "records_removed": 0
        },

        "missing_value_policy": {
            "replace_all_missing_values_with_zero":
                False,

            "impute_availability_masks":
                False,

            "preserve_original_nan_values":
                True,

            "fit_preprocessing_inside_cv_training_folds":
                True,

            "use_validation_for_strategy_selection":
                True,

            "use_test_for_strategy_selection":
                False,

            "evaluate_class_dependent_retention":
                True,

            "report_prediction_coverage":
                True
        },

        "limitations": [
            "Missingness may be associated with posture class and camera viewpoint.",

            "Availability masks may encode dataset-specific artifacts.",

            "Imputed values do not reconstruct anatomically verified landmarks.",

            "Candidate thresholds are descriptive and are not validated inference thresholds.",

            "Similarity groups do not establish participant independence.",

            "Clinical validity has not been established."
        ],

        "missing_value_strategy_selected": False,

        "imputation_parameters_fitted": False,

        "zero_feature_policy_frozen": False,

        "ready_for_phase_9_4": True
    }


# ============================================================
# 17. FINAL PROTECTED INPUT VERIFICATION
# ============================================================

def verify_inputs_unchanged(
    protected,
    schema
):

    for name, expected in protected.items():

        require(
            sha256_file(PROJECT_ROOT / name)
            == expected,
            f"Protected artifact modified: {name}"
        )

    schema.verify_implementation_files()

    print(
        "Final protected input verification: PASSED"
    )


# ============================================================
# 18. MAIN ANALYSIS PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print("PHASE 9.3: MISSING VALUE ANALYSIS")

    print("=" * 70)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    previous_summary, checks = (
        verify_previous_phase()
    )

    protected = verify_protected_artifacts(
        previous_summary
    )

    (
        schema,
        feature_schema,
        feature_indices,
        mask_indices
    ) = load_feature_schema()

    (
        master_values,
        master_masks,
        master_metadata
    ) = load_master_training(schema)

    master_index = pd.Index(
        master_metadata["sha256"]
    )

    all_feature_rows = []

    all_record_rows = []

    all_family_rows = []

    all_class_rows = []

    all_class_feature_rows = []

    all_threshold_rows = []

    all_class_threshold_rows = []

    task_summary = {}

    # Analyze master and six overlapping task datasets.

    for task in ["master"] + TASKS:

        if task == "master":

            values = master_values

            masks = master_masks

            metadata = master_metadata

        else:

            values, masks, metadata = (
                load_task_training(
                    task,
                    feature_indices,
                    mask_indices,
                    previous_summary
                )
            )

            verify_master_correspondence(
                values,
                masks,
                metadata,
                master_values,
                master_masks,
                master_index
            )

        all_feature_rows.extend(
            analyze_features(
                task,
                masks,
                feature_schema
            )
        )

        all_record_rows.extend(
            analyze_records(
                task,
                masks,
                metadata
            )
        )

        all_family_rows.extend(
            analyze_feature_families(
                task,
                masks,
                feature_schema
            )
        )

        (
            class_rows,
            class_feature_rows,
            class_threshold_rows
        ) = analyze_classes(
            task,
            masks,
            metadata,
            feature_schema
        )

        all_class_rows.extend(
            class_rows
        )

        all_class_feature_rows.extend(
            class_feature_rows
        )

        all_class_threshold_rows.extend(
            class_threshold_rows
        )

        all_threshold_rows.extend(
            analyze_thresholds(
                task,
                masks,
                metadata
            )
        )

        task_summary[task] = summarize_task(
            task,
            masks,
            metadata
        )

        print(
            f"[PASS] Missingness analysis: {task}"
        )

    # --------------------------------------------------------
    # Construct reports
    # --------------------------------------------------------

    feature_report = pd.DataFrame(
        all_feature_rows
    )

    record_report = pd.DataFrame(
        all_record_rows
    )

    family_report = pd.DataFrame(
        all_family_rows
    )

    class_report = pd.DataFrame(
        all_class_rows
    )

    class_feature_report = pd.DataFrame(
        all_class_feature_rows
    )

    threshold_report = pd.DataFrame(
        all_threshold_rows
    )

    class_threshold_report = pd.DataFrame(
        all_class_threshold_rows
    )

    zero_report = record_report[
        record_report["zero_feature_record"]
    ].copy()

    task_report = pd.DataFrame(
        list(task_summary.values())
    )

    # --------------------------------------------------------
    # Reconcile all generated statistics
    # --------------------------------------------------------

    require(
        len(feature_report) == 7 * 125,
        "Feature report row count mismatch."
    )

    require(
        len(record_report)
        == sum(EXPECTED_TRAIN_COUNTS.values()),
        "Record report row count mismatch."
    )

    require(
        len(threshold_report)
        == 7 * len(AVAILABILITY_THRESHOLDS),
        "Threshold report row count mismatch."
    )

    require(
        len(class_feature_report)
        == len(class_report) * 125,
        "Class-feature report row count mismatch."
    )

    require(
        len(class_threshold_report)
        == len(class_report)
        * len(AVAILABILITY_THRESHOLDS),
        "Class-threshold report row count mismatch."
    )

    require(
        len(task_report) == 7,
        "Task summary count mismatch."
    )

    for task, statistics in task_summary.items():

        feature_subset = feature_report[
            feature_report["task"] == task
        ]

        record_subset = record_report[
            record_report["task"] == task
        ]

        family_subset = family_report[
            family_report["task"] == task
        ]

        require(
            int(feature_subset[
                "available_records"
            ].sum())
            == statistics["available_measurements"],
            f"Feature reconciliation failed: {task}"
        )

        require(
            int(record_subset[
                "available_features"
            ].sum())
            == statistics["available_measurements"],
            f"Record reconciliation failed: {task}"
        )

        require(
            int(family_subset[
                "available_measurements"
            ].sum())
            == statistics["available_measurements"],
            f"Family reconciliation failed: {task}"
        )

        require(
            int(record_subset[
                "zero_feature_record"
            ].sum())
            == statistics["zero_feature_records"],
            f"Zero-feature reconciliation failed: {task}"
        )

    master_statistics = task_summary["master"]

    require(
        master_statistics["training_records"] == 4846,
        "Master training record mismatch."
    )

    require(
        master_statistics["zero_feature_records"] == 3,
        "Unexpected master zero-feature count."
    )

    require(
        master_statistics["complete_feature_records"] == 453,
        "Unexpected complete-feature record count."
    )

    require(
        master_statistics["features_with_zero_availability"] == 0,
        "Unexpected unavailable master feature."
    )

    require(
        master_statistics["available_measurements"] == 332643,
        "Unexpected master available measurement count."
    )

    require(
        master_statistics["missing_measurements"] == 273107,
        "Unexpected master missing measurement count."
    )

    unique_zero_hashes = int(
        zero_report["sha256"].nunique()
    )

    require(
        unique_zero_hashes == 3,
        "Unique zero-feature record count mismatch."
    )

    # --------------------------------------------------------
    # Save nine CSV reports
    # --------------------------------------------------------

    reports = {
        "feature": feature_report,
        "record": record_report,
        "family": family_report,
        "class": class_report,
        "class_feature": class_feature_report,
        "thresholds": threshold_report,
        "class_thresholds": class_threshold_report,
        "zero": zero_report,
        "task": task_report
    }

    report_hashes = {}

    report_row_counts = {}

    for key, frame in reports.items():

        path = REPORTS_DIR / REPORT_NAMES[key]

        frame.to_csv(
            path,
            index=False
        )

        loaded = pd.read_csv(path)

        require(
            loaded.shape == frame.shape,
            f"Serialized report mismatch: {path.name}"
        )

        report_hashes[
            relative_path(path)
        ] = sha256_file(path)

        report_row_counts[
            path.name
        ] = len(frame)

    # --------------------------------------------------------
    # Generate recommendations
    # --------------------------------------------------------

    recommendations = build_recommendations(
        task_summary,
        threshold_report,
        class_threshold_report
    )

    write_json(
        RECOMMENDATIONS_PATH,
        recommendations
    )

    require(
        read_json(RECOMMENDATIONS_PATH)
        == recommendations,
        "Recommendation serialization mismatch."
    )

    report_hashes[
        relative_path(RECOMMENDATIONS_PATH)
    ] = sha256_file(RECOMMENDATIONS_PATH)

    verify_inputs_unchanged(
        protected,
        schema
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    summary = {
        "phase": "9.3",

        "phase_name":
            "Missing Value and Zero-Feature Record Analysis",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "source_phase": "9.2",

        "previous_phase_checks_passed":
            sum(bool(value) for value in checks.values()),

        "previous_phase_checks_total":
            len(checks),

        "analysis_partition": "train",

        "primary_training_records_analyzed": 4846,

        "geometric_features_analyzed": 125,

        "availability_masks_analyzed": 125,

        "candidate_predictors": 250,

        "primary_candidate_measurements":
            master_statistics["candidate_measurements"],

        "primary_available_measurements":
            master_statistics["available_measurements"],

        "primary_missing_measurements":
            master_statistics["missing_measurements"],

        "primary_feature_availability_percentage":
            master_statistics["availability_percentage"],

        "primary_missing_percentage":
            master_statistics["missing_percentage"],

        "primary_zero_feature_records":
            master_statistics["zero_feature_records"],

        "primary_complete_feature_records":
            master_statistics["complete_feature_records"],

        "primary_features_with_zero_availability":
            master_statistics[
                "features_with_zero_availability"
            ],

        "unique_zero_feature_hashes":
            unique_zero_hashes,

        "zero_feature_report_rows":
            len(zero_report),

        "tasks_analyzed": 6,

        "analysis_datasets": 7,

        "primary_tasks": PRIMARY_TASKS,

        "task_summary": task_summary,

        "feature_families_analyzed":
            int(
                feature_schema[
                    "feature_family"
                ].nunique()
            ),

        "candidate_availability_thresholds":
            AVAILABILITY_THRESHOLDS,

        "thresholds_evaluated":
            len(AVAILABILITY_THRESHOLDS),

        "feature_report_rows":
            len(feature_report),

        "record_report_rows":
            len(record_report),

        "family_report_rows":
            len(family_report),

        "class_report_rows":
            len(class_report),

        "class_feature_report_rows":
            len(class_feature_report),

        "threshold_report_rows":
            len(threshold_report),

        "class_threshold_report_rows":
            len(class_threshold_report),

        "csv_reports_generated": 9,

        "report_row_counts":
            report_row_counts,

        "report_reconciliation_passed": True,

        "protected_files_verified":
            len(protected),

        "protected_files_unchanged": True,

        "frozen_implementations_unchanged": True,

        "original_split_assignments_preserved": True,

        "original_similarity_groups_preserved": True,

        "task_master_feature_consistency_verified": True,

        "availability_masks_binary": True,

        "missing_values_preserved_as_nan": True,

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0,

        "validation_test_hash_verification_only": True,

        "missing_value_strategy_selected": False,

        "imputation_applied": False,

        "feature_scaling_applied": False,

        "feature_selection_applied": False,

        "resampling_applied": False,

        "threshold_filtering_applied": False,

        "preprocessing_parameters_fitted": False,

        "zero_feature_policy_frozen": False,

        "primary_records_removed": 0,

        "models_trained": 0,

        "anatomical_accuracy_established": False,

        "recommendations_generated": True,

        "output_report_sha256":
            report_hashes,

        "missing_value_analysis_completed": True,

        "ready_for_missing_value_handling": True,

        "ready_for_phase_9_4": True,

        "ready_for_direct_model_fitting": False
    }

    write_json(
        SUMMARY_PATH,
        summary
    )

    require(
        read_json(SUMMARY_PATH) == summary,
        "Final summary serialization mismatch."
    )

    print("\n" + "=" * 70)

    print("PHASE 9.3 FINAL SUMMARY")

    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nPHASE 9.3 COMPLETED SUCCESSFULLY")

    print("READY FOR PHASE 9.4")

    print("MISSING VALUE HANDLING STRATEGIES")


if __name__ == "__main__":

    main()
