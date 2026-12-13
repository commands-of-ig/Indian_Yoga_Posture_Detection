
"""
Phase 8.15 - Task-Specific Feature Coverage Validation
Indian Yoga Posture Detection

Responsibilities:
1. Verify Phase 8.14 completion.
2. Protect frozen feature datasets.
3. Align task labels using SHA-256.
4. Preserve original split assignments.
5. Generate six task-specific feature datasets.
6. Validate class coverage and availability masks.
7. Verify serialized output files.
8. Generate coverage reports and figures.

No model training, feature selection, imputation,
scaling or outlier removal is performed.
"""

import json
import hashlib

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from config import (
    PROJECT_ROOT,
    DATA_DIR,
    REPORTS_DIR
)

from frozen_feature_schema import FrozenFeatureSchema


# ============================================================
# 1. CONFIGURATION
# ============================================================

COMPLETE_DIR = DATA_DIR / "features" / "complete"

MASTER_PATH = (
    COMPLETE_DIR / "complete_geometric_features.csv"
)

TASK_SPLIT_DIR = DATA_DIR / "splits"

TASK_OUTPUT_DIR = DATA_DIR / "features" / "tasks"

FIGURES_DIR = (
    PROJECT_ROOT / "results" / "figures"
    / "features" / "task_coverage"
)

EDA_SUMMARY_PATH = (
    REPORTS_DIR / "feature_visualization_summary.json"
)

GENERATION_SUMMARY_PATH = (
    REPORTS_DIR / "complete_feature_generation_summary.json"
)

VALIDATION_SUMMARY_PATH = (
    REPORTS_DIR / "independent_feature_validation_summary.json"
)

SUMMARY_PATH = (
    REPORTS_DIR / "task_feature_coverage_summary.json"
)

SPLITS = ["train", "validation", "test"]

IDENTITY_COLUMNS = [
    "sha256",
    "image_path",
    "similarity_group_id",
    "split"
]

EXPECTED_PRIMARY_COUNTS = {
    "train": 4846,
    "validation": 1058,
    "test": 1016
}

TASKS = {
    "asana": {
        "label_columns": ["asana_name"],
        "expected_classes": 10,
        "original_counts": [5934, 1270, 1272],
        "feature_counts": [4515, 975, 939]
    },

    "correctness": {
        "label_columns": ["correctness"],
        "expected_classes": 2,
        "original_counts": [6288, 1348, 1348],
        "feature_counts": [4785, 1044, 1003]
    },

    "conditioned_correctness": {
        "label_columns": [
            "asana_name", "correctness"
        ],
        "expected_classes": 18,
        "original_counts": [5934, 1270, 1272],
        "feature_counts": [4515, 975, 939]
    },

    "supervised_correctness": {
        "label_columns": [
            "asana_name", "correctness"
        ],
        "expected_classes": 16,
        "original_counts": [5782, 1238, 1239],
        "feature_counts": [4416, 955, 915]
    },

    "reference": {
        "label_columns": ["asana_name"],
        "expected_classes": 2,
        "original_counts": [152, 32, 33],
        "feature_counts": [99, 20, 24]
    },

    "step": {
        "label_columns": [
            "asana_name",
            "correctness",
            "step_number"
        ],
        "expected_classes": 49,
        "original_counts": [5208, 1110, 1112],
        "feature_counts": [4005, 858, 826]
    }
}

REFERENCE_ONLY_ASANAS = {
    "Sarvangasana",
    "Viparita Karani"
}


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def calculate_sha256(path):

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


def save_csv(frame, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    frame.to_csv(path, index=False)

    require(
        path.exists() and path.stat().st_size > 0,
        f"CSV generation failed: {path}"
    )

    print("Saved:", relative_path(path))


def save_figure(fig, filename):

    path = FIGURES_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    require(
        path.exists() and path.stat().st_size > 0,
        f"Figure generation failed: {filename}"
    )

    print("Saved figure:", filename)

    return path


# ============================================================
# 3. VERIFY PREREQUISITES
# ============================================================

def verify_prerequisites():

    eda = read_json(EDA_SUMMARY_PATH)

    generation = read_json(
        GENERATION_SUMMARY_PATH
    )

    validation = read_json(
        VALIDATION_SUMMARY_PATH
    )

    require(
        eda["feature_visualization_completed"],
        "Phase 8.14 has not completed."
    )

    require(
        eda["ready_for_task_specific_feature_coverage"],
        "Phase 8.15 handover unavailable."
    )

    require(
        eda["training_records_analyzed"] == 4846,
        "Unexpected Phase 8.14 training count."
    )

    require(
        eda["available_training_measurements"] == 332643,
        "Unexpected training measurement count."
    )

    require(
        eda["validation_records_analyzed"] == 0
        and eda["test_records_analyzed"] == 0,
        "Non-training EDA records detected."
    )

    require(
        validation[
            "independent_numerical_validation_passed"
        ],
        "Phase 8.13 validation has not passed."
    )

    require(
        generation[
            "complete_feature_generation_completed"
        ],
        "Phase 8.12 generation has not completed."
    )

    require(
        validation["availability_mask_mismatches"] == 0
        and validation["numerical_feature_mismatches"] == 0,
        "Independent feature validation mismatch."
    )

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    require(
        schema.feature_count == 125,
        "Unexpected geometric feature count."
    )

    require(
        schema.predictor_count == 250,
        "Unexpected candidate predictor count."
    )

    # Verify original complete dataset hashes.

    expected_hashes = generation[
        "output_file_sha256"
    ]

    require(
        calculate_sha256(MASTER_PATH)
        == expected_hashes["complete_dataset"],
        "Master feature dataset integrity failed."
    )

    for split in SPLITS:

        path = COMPLETE_DIR / "splits" / f"{split}.csv"

        require(
            calculate_sha256(path)
            == expected_hashes[split],
            f"Feature partition changed: {split}"
        )

    # Verify all Phase 8.14 protected inputs.

    for name, expected in eda[
        "protected_input_sha256"
    ].items():

        path = PROJECT_ROOT / name

        require(
            calculate_sha256(path) == expected,
            f"Phase 8.14 protected input changed: {name}"
        )

    # Verify generated EDA reports and figures.

    for name, expected in eda[
        "output_report_sha256"
    ].items():

        require(
            calculate_sha256(REPORTS_DIR / name)
            == expected,
            f"EDA report integrity failed: {name}"
        )

    eda_figures = (
        PROJECT_ROOT / "results" / "figures"
        / "features" / "eda"
    )

    for name, expected in eda[
        "output_figure_sha256"
    ].items():

        require(
            calculate_sha256(eda_figures / name)
            == expected,
            f"EDA figure integrity failed: {name}"
        )

    protected_paths = [
        MASTER_PATH,
        EDA_SUMMARY_PATH,
        GENERATION_SUMMARY_PATH,
        VALIDATION_SUMMARY_PATH,
        REPORTS_DIR / "final_feature_schema.csv",
        REPORTS_DIR / "final_feature_configuration.json",
        TASK_SPLIT_DIR / "master_split_assignment.csv",
        PROJECT_ROOT / "src" / "config.py"
    ]

    for split in SPLITS:

        protected_paths.append(
            COMPLETE_DIR / "splits" / f"{split}.csv"
        )

    for task in TASKS:

        for split in SPLITS:

            protected_paths.append(
                TASK_SPLIT_DIR / task / f"{split}.csv"
            )

    protected_hashes = {
        path: calculate_sha256(path)
        for path in protected_paths
    }

    print("Phase 8.12 prerequisites: PASSED")
    print("Phase 8.13 prerequisites: PASSED")
    print("Phase 8.14 prerequisites: PASSED")
    print("EDA artifact integrity: PASSED")
    print("Frozen implementation integrity: PASSED")

    return schema, protected_hashes


# ============================================================
# 4. VALIDATE PRIMARY FEATURE DATASET
# ============================================================

def load_primary_dataset(schema):

    master = pd.read_csv(MASTER_PATH)

    require(
        master.shape == (6920, 254),
        "Unexpected master feature dataset shape."
    )

    schema.validate_dataset(master)

    require(
        master["sha256"].is_unique,
        "Duplicate master feature hashes."
    )

    require(
        master.groupby(
            "similarity_group_id"
        )["split"].nunique().max() == 1,
        "Master feature similarity group leakage."
    )

    counts = master["split"].value_counts().to_dict()

    require(
        counts == EXPECTED_PRIMARY_COUNTS,
        "Unexpected primary split distribution."
    )

    assignments = pd.read_csv(
        TASK_SPLIT_DIR / "master_split_assignment.csv"
    )

    require(
        assignments["sha256"].is_unique,
        "Duplicate master split assignments."
    )

    assignment_index = assignments.set_index(
        "sha256"
    )

    require(
        master["sha256"].isin(
            assignment_index.index
        ).all(),
        "Unknown primary feature hashes."
    )

    aligned = assignment_index.loc[
        master["sha256"]
    ]

    for column in ["similarity_group_id", "split"]:

        require(
            np.array_equal(
                master[column].astype(str).to_numpy(),
                aligned[column].astype(str).to_numpy()
            ),
            f"Master assignment mismatch: {column}"
        )

    masks = master[
        schema.mask_names
    ].to_numpy()

    require(
        np.isin(masks, [0, 1]).all(),
        "Non-binary master availability masks."
    )

    require(
        int(masks.sum()) == 474331,
        "Unexpected master available measurements."
    )

    require(
        np.array_equal(
            np.isfinite(
                master[schema.feature_names].to_numpy()
            ),
            masks.astype(bool)
        ),
        "Master feature-mask consistency failed."
    )

    print("Master dataset shape:", master.shape)

    print("Master assignment validation: PASSED")

    return master, assignment_index


# ============================================================
# 5. LOAD AND VALIDATE TASK LABELS
# ============================================================

def load_task_labels(
    task,
    split,
    task_config,
    assignment_index
):

    path = TASK_SPLIT_DIR / task / f"{split}.csv"

    labels = pd.read_csv(path)

    split_index = SPLITS.index(split)

    required_columns = [
        "sha256",
        "similarity_group_id",
        "split",
        *task_config["label_columns"]
    ]

    # Reference posture must retain its Right label.

    if task == "reference":

        required_columns.append("correctness")

    require(
        all(
            column in labels.columns
            for column in required_columns
        ),
        f"Missing task label columns: {task}/{split}"
    )

    require(
        len(labels)
        == task_config["original_counts"][split_index],
        f"Unexpected original count: {task}/{split}"
    )

    require(
        labels["sha256"].is_unique,
        f"Duplicate task hashes: {task}/{split}"
    )

    require(
        labels["split"].eq(split).all(),
        f"Incorrect task split: {task}/{split}"
    )

    require(
        not labels[required_columns].isna().any().any(),
        f"Missing task labels: {task}/{split}"
    )

    require(
        labels["sha256"].isin(
            assignment_index.index
        ).all(),
        f"Unknown task hashes: {task}/{split}"
    )

    aligned = assignment_index.loc[
        labels["sha256"]
    ]

    for column in ["similarity_group_id", "split"]:

        require(
            np.array_equal(
                labels[column].astype(str).to_numpy(),
                aligned[column].astype(str).to_numpy()
            ),
            f"Assignment mismatch: {task}/{split}/{column}"
        )

    if "correctness" in labels.columns:

        require(
            labels["correctness"].isin(
                ["Right", "Wrong"]
            ).all(),
            f"Invalid correctness labels: {task}/{split}"
        )

    if task == "supervised_correctness":

        require(
            not labels["asana_name"].isin(
                REFERENCE_ONLY_ASANAS
            ).any(),
            "Reference-only asana in supervised correctness."
        )

    if task == "reference":

        require(
            set(labels["asana_name"])
            == REFERENCE_ONLY_ASANAS,
            "Unexpected reference asanas."
        )

        require(
            labels["correctness"].eq("Right").all(),
            "Non-Right reference labels detected."
        )

    if task == "step":

        steps = pd.to_numeric(
            labels["step_number"],
            errors="raise"
        )

        require(
            np.isfinite(steps).all()
            and (steps > 0).all()
            and (steps % 1 == 0).all(),
            "Invalid step numbers."
        )

        labels["step_number"] = steps.astype(int)

    return labels[required_columns].copy()


# ============================================================
# 6. CONSTRUCT TASK CLASS LABELS
# ============================================================

def build_class_labels(frame, label_columns):

    # Construct labels from resolved fields rather than
    # relying on inherited combined_label values.

    return (
        frame[label_columns]
        .astype(str)
        .agg(" | ".join, axis=1)
    )


# ============================================================
# 7. ALIGN TASK LABELS WITH GEOMETRIC FEATURES
# ============================================================

def align_task_features(
    task,
    split,
    task_config,
    labels,
    master,
    schema
):

    primary = master[
        master["split"] == split
    ]

    merged = primary.merge(
        labels,
        on=[
            "sha256",
            "similarity_group_id",
            "split"
        ],
        how="inner",
        validate="one_to_one"
    )

    split_index = SPLITS.index(split)

    require(
        len(merged)
        == task_config["feature_counts"][split_index],
        f"Unexpected feature coverage: {task}/{split}"
    )

    merged["task_class"] = build_class_labels(
        merged,
        task_config["label_columns"]
    )

    original_classes = set(
        build_class_labels(
            labels,
            task_config["label_columns"]
        )
    )

    retained_classes = set(
        merged["task_class"]
    )

    require(
        original_classes == retained_classes,
        f"Task class coverage lost: {task}/{split}"
    )

    require(
        len(retained_classes)
        == task_config["expected_classes"],
        f"Unexpected class count: {task}/{split}"
    )

    label_columns = list(
        task_config["label_columns"]
    )

    if task == "reference":

        label_columns.append("correctness")

    ordered_columns = (
        IDENTITY_COLUMNS
        + label_columns
        + ["task_class"]
        + list(schema.predictor_names)
    )

    merged = merged[ordered_columns].copy()

    schema.validate_dataset(
        merged[list(schema.dataset_columns)]
    )

    require(
        merged["sha256"].is_unique,
        f"Duplicate output hashes: {task}/{split}"
    )

    # Compare feature values against the original master.

    aligned_master = master.set_index(
        "sha256"
    ).loc[merged["sha256"]]

    for column in IDENTITY_COLUMNS[1:]:

        require(
            np.array_equal(
                merged[column].astype(str).to_numpy(),
                aligned_master[column].astype(str).to_numpy()
            ),
            f"Identity mismatch: {task}/{split}/{column}"
        )

    require(
        np.array_equal(
            merged[schema.mask_names].to_numpy(),
            aligned_master[schema.mask_names].to_numpy()
        ),
        f"Availability mask mismatch: {task}/{split}"
    )

    require(
        np.array_equal(
            merged[schema.feature_names].to_numpy(),
            aligned_master[schema.feature_names].to_numpy(),
            equal_nan=True
        ),
        f"Geometric feature mismatch: {task}/{split}"
    )

    return merged


# ============================================================
# 8. VERIFY SERIALIZED TASK DATASETS
# ============================================================

def verify_serialized_dataset(
    path,
    expected,
    schema
):

    loaded = pd.read_csv(
        path,
        float_precision="round_trip"
    )

    require(
        loaded.shape == expected.shape,
        f"Serialized shape mismatch: {path}"
    )

    require(
        list(loaded.columns) == list(expected.columns),
        f"Serialized column mismatch: {path}"
    )

    schema.validate_dataset(
        loaded[list(schema.dataset_columns)]
    )

    non_predictors = [
        column
        for column in expected.columns
        if column not in schema.predictor_names
    ]

    for column in non_predictors:

        require(
            np.array_equal(
                loaded[column].astype(str).to_numpy(),
                expected[column].astype(str).to_numpy()
            ),
            f"Serialized label or identity mismatch: {column}"
        )

    require(
        np.array_equal(
            loaded[schema.mask_names].to_numpy(),
            expected[schema.mask_names].to_numpy()
        ),
        f"Serialized mask mismatch: {path}"
    )

    require(
        np.array_equal(
            loaded[schema.feature_names].to_numpy(),
            expected[schema.feature_names].to_numpy(),
            equal_nan=True
        ),
        f"Serialized feature mismatch: {path}"
    )

    return True


# ============================================================
# 9. TASK-LEVEL COVERAGE STATISTICS
# ============================================================

def calculate_task_coverage(
    task,
    split,
    labels,
    features,
    schema
):

    masks = features[
        schema.mask_names
    ].to_numpy(dtype=np.int32)

    available_per_image = masks.sum(axis=1)

    total_measurements = int(masks.size)

    available_measurements = int(masks.sum())

    return {
        "task": task,

        "split": split,

        "original_records": len(labels),

        "records_with_features": len(features),

        "records_without_extracted_features":
            len(labels) - len(features),

        "record_coverage_percentage":
            100 * len(features) / len(labels),

        "classes_retained":
            int(features["task_class"].nunique()),

        "geometric_features":
            schema.feature_count,

        "availability_masks":
            len(schema.mask_names),

        "candidate_measurements":
            total_measurements,

        "available_measurements":
            available_measurements,

        "missing_measurements":
            total_measurements - available_measurements,

        "feature_availability_percentage":
            100 * available_measurements
            / total_measurements,

        "images_with_zero_available_features":
            int((available_per_image == 0).sum()),

        "images_with_at_least_one_available_feature":
            int((available_per_image > 0).sum()),

        "images_with_all_features_available":
            int(
                (
                    available_per_image
                    == schema.feature_count
                ).sum()
            ),

        "mean_available_features_per_image":
            float(available_per_image.mean()),

        "features_with_zero_availability":
            int((masks.sum(axis=0) == 0).sum()),

        "duplicate_hashes":
            int(features["sha256"].duplicated().sum()),

        "class_coverage_preserved": True,

        "original_split_preserved": True
    }


# ============================================================
# 10. CLASS-LEVEL COVERAGE STATISTICS
# ============================================================

def calculate_class_coverage(
    task,
    split,
    task_config,
    labels,
    features,
    schema
):

    labels = labels.copy()

    labels["task_class"] = build_class_labels(
        labels,
        task_config["label_columns"]
    )

    original_counts = (
        labels["task_class"].value_counts()
    )

    records = []

    for class_name, group in features.groupby(
        "task_class"
    ):

        masks = group[
            schema.mask_names
        ].to_numpy(dtype=np.int32)

        available = int(masks.sum())

        total = int(masks.size)

        original_count = int(
            original_counts.loc[class_name]
        )

        records.append({
            "task": task,

            "split": split,

            "task_class": class_name,

            "original_records": original_count,

            "records_with_features": len(group),

            "records_without_extracted_features":
                original_count - len(group),

            "record_coverage_percentage":
                100 * len(group) / original_count,

            "available_measurements": available,

            "missing_measurements":
                total - available,

            "feature_availability_percentage":
                100 * available / total,

            "images_with_zero_available_features":
                int((masks.sum(axis=1) == 0).sum()),

            "images_with_at_least_one_available_feature":
                int((masks.sum(axis=1) > 0).sum()),

            "images_with_all_features_available":
                int(
                    (
                        masks.sum(axis=1)
                        == schema.feature_count
                    ).sum()
                ),

            "mean_available_features_per_image":
                float(masks.sum(axis=1).mean()),

            "features_with_zero_availability":
                int((masks.sum(axis=0) == 0).sum()),

            "similarity_groups":
                int(
                    group["similarity_group_id"].nunique()
                )
        })

    return records


# ============================================================
# 11. INDIVIDUAL FEATURE AVAILABILITY
# ============================================================

def calculate_feature_availability(
    task,
    split,
    features,
    schema
):

    masks = features[
        schema.mask_names
    ].to_numpy(dtype=np.int32)

    available_counts = masks.sum(axis=0)

    records = []

    for index, feature_name in enumerate(
        schema.feature_names
    ):

        available = int(available_counts[index])

        records.append({
            "task": task,

            "split": split,

            "feature_name": feature_name,

            "records": len(features),

            "available_count": available,

            "missing_count":
                len(features) - available,

            "availability_percentage":
                100 * available / len(features)
        })

    return records


# ============================================================
# 12. CLASS-SPECIFIC FEATURE AVAILABILITY
# ============================================================

def calculate_class_feature_availability(
    task,
    split,
    features,
    schema
):

    records = []

    for class_name, group in features.groupby(
        "task_class"
    ):

        masks = group[
            schema.mask_names
        ].to_numpy(dtype=np.int32)

        counts = masks.sum(axis=0)

        for index, feature_name in enumerate(
            schema.feature_names
        ):

            available = int(counts[index])

            records.append({
                "task": task,

                "split": split,

                "task_class": class_name,

                "feature_name": feature_name,

                "records": len(group),

                "available_count": available,

                "missing_count":
                    len(group) - available,

                "availability_percentage":
                    100 * available / len(group)
            })

    return records


# ============================================================
# 13. VERIFY TASK PARTITION LEAKAGE
# ============================================================

def verify_task_leakage(task, partitions):

    hash_overlap = 0

    group_overlap = 0

    for first_index, first in enumerate(SPLITS):

        for second in SPLITS[first_index + 1:]:

            first_frame = partitions[first]

            second_frame = partitions[second]

            hash_overlap += len(
                set(first_frame["sha256"])
                & set(second_frame["sha256"])
            )

            group_overlap += len(
                set(first_frame["similarity_group_id"])
                & set(second_frame["similarity_group_id"])
            )

    require(
        hash_overlap == 0,
        f"Task hash leakage: {task}"
    )

    require(
        group_overlap == 0,
        f"Task similarity group leakage: {task}"
    )

    return hash_overlap, group_overlap


# ============================================================
# 14. GENERATE COVERAGE FIGURES
# ============================================================

def generate_figures(
    coverage,
    class_coverage,
    feature_availability
):

    # Detailed visual analysis is training-only.

    train = coverage[
        coverage["split"] == "train"
    ].copy()

    train_classes = class_coverage[
        class_coverage["split"] == "train"
    ].copy()

    train_features = feature_availability[
        feature_availability["split"] == "train"
    ].copy()

    generated = []

    # Figure 1: Original vs retained training records.

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(train))

    ax.bar(
        x - 0.18,
        train["original_records"],
        width=0.36,
        label="Original training records"
    )

    ax.bar(
        x + 0.18,
        train["records_with_features"],
        width=0.36,
        label="Records with extracted features"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        train["task"],
        rotation=25,
        ha="right"
    )

    ax.set_ylabel("Training records")

    ax.set_title("Task-Specific Training Record Coverage")

    ax.legend()

    generated.append(
        save_figure(
            fig,
            "task_training_record_coverage.png"
        )
    )

    # Figure 2: Record coverage percentage.

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.barh(
        train["task"],
        train["record_coverage_percentage"]
    )

    ax.set_xlim(0, 100)

    ax.set_xlabel("Record coverage (%)")

    ax.set_title("Training Record Coverage by Task")

    generated.append(
        save_figure(
            fig,
            "task_training_coverage_percentage.png"
        )
    )

    # Figure 3: Available feature measurements.

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.barh(
        train["task"],
        train["feature_availability_percentage"],
        label="Available"
    )

    ax.barh(
        train["task"],
        100 - train["feature_availability_percentage"],
        left=train["feature_availability_percentage"],
        label="Missing"
    )

    ax.set_xlim(0, 100)

    ax.set_xlabel("Geometric measurements (%)")

    ax.set_title("Task-Specific Training Feature Availability")

    ax.legend()

    generated.append(
        save_figure(
            fig,
            "task_training_feature_availability.png"
        )
    )

    # Figure 4: Asana class feature coverage.

    asana = train_classes[
        train_classes["task"] == "asana"
    ].sort_values(
        "record_coverage_percentage"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        asana["task_class"],
        asana["record_coverage_percentage"]
    )

    ax.set_xlim(0, 100)

    ax.set_xlabel("Record coverage (%)")

    ax.set_title("Asana-Wise Training Record Coverage")

    generated.append(
        save_figure(
            fig,
            "asana_training_class_coverage.png"
        )
    )

    # Figure 5: Supervised correctness class coverage.

    correctness = train_classes[
        train_classes["task"]
        == "supervised_correctness"
    ].sort_values(
        "feature_availability_percentage"
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    ax.barh(
        correctness["task_class"],
        correctness["feature_availability_percentage"]
    )

    ax.set_xlim(0, 100)

    ax.set_xlabel("Feature availability (%)")

    ax.set_title(
        "Supervised Correctness Training Class Availability"
    )

    generated.append(
        save_figure(
            fig,
            "correctness_training_class_availability.png"
        )
    )

    # Figure 6: Feature availability heatmap.

    matrix = train_features.pivot(
        index="task",
        columns="feature_name",
        values="availability_percentage"
    )

    fig, ax = plt.subplots(figsize=(15, 5))

    image = ax.imshow(
        matrix.to_numpy(),
        aspect="auto",
        cmap="viridis",
        vmin=0,
        vmax=100
    )

    ax.set_yticks(
        np.arange(len(matrix))
    )

    ax.set_yticklabels(matrix.index)

    ax.set_xlabel("125 geometric features")

    ax.set_title(
        "Training Feature Availability Across Tasks"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Availability (%)"
    )

    generated.append(
        save_figure(
            fig,
            "task_training_feature_heatmap.png"
        )
    )

    return generated


# ============================================================
# 15. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print("PHASE 8.15: TASK-SPECIFIC FEATURE COVERAGE")

    print("=" * 70)

    TASK_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    schema, protected_hashes = (
        verify_prerequisites()
    )

    master, assignment_index = (
        load_primary_dataset(schema)
    )

    coverage_records = []

    class_records = []

    feature_records = []

    class_feature_records = []

    task_summaries = {}

    output_hashes = {}

    serialized_datasets_verified = 0

    total_hash_leakage = 0

    total_group_leakage = 0

    for task, task_config in TASKS.items():

        print("\n" + "-" * 70)

        print("PROCESSING TASK:", task.upper())

        print("-" * 70)

        partitions = {}

        original_total = 0

        feature_total = 0

        task_split_counts = {}

        for split in SPLITS:

            labels = load_task_labels(
                task,
                split,
                task_config,
                assignment_index
            )

            features = align_task_features(
                task,
                split,
                task_config,
                labels,
                master,
                schema
            )

            output_path = (
                TASK_OUTPUT_DIR
                / task
                / f"{split}.csv"
            )

            save_csv(features, output_path)

            verify_serialized_dataset(
                output_path,
                features,
                schema
            )

            serialized_datasets_verified += 1

            output_hashes[
                relative_path(output_path)
            ] = calculate_sha256(output_path)

            coverage = calculate_task_coverage(
                task,
                split,
                labels,
                features,
                schema
            )

            coverage_records.append(coverage)

            class_records.extend(
                calculate_class_coverage(
                    task,
                    split,
                    task_config,
                    labels,
                    features,
                    schema
                )
            )

            feature_records.extend(
                calculate_feature_availability(
                    task,
                    split,
                    features,
                    schema
                )
            )

            class_feature_records.extend(
                calculate_class_feature_availability(
                    task,
                    split,
                    features,
                    schema
                )
            )

            # Keep only identity and class fields
            # for cross-partition leakage checks.

            partitions[split] = features[
                [
                    "sha256",
                    "similarity_group_id",
                    "task_class"
                ]
            ].copy()

            original_total += len(labels)

            feature_total += len(features)

            task_split_counts[split] = len(features)

            print(
                f"{task}/{split}: "
                f"{len(features)}/{len(labels)} records, "
                f"{coverage['classes_retained']} classes, "
                f"{coverage['feature_availability_percentage']:.2f}% "
                "feature availability"
            )

            print("Serialized dataset verification: PASSED")

        hash_leakage, group_leakage = (
            verify_task_leakage(
                task,
                partitions
            )
        )

        total_hash_leakage += hash_leakage

        total_group_leakage += group_leakage

        # Ensure identical class sets in all partitions.

        training_classes = set(
            partitions["train"]["task_class"]
        )

        for split in ["validation", "test"]:

            require(
                set(partitions[split]["task_class"])
                == training_classes,
                f"Cross-partition class mismatch: {task}"
            )

        task_summaries[task] = {
            "original_records": original_total,

            "records_with_features": feature_total,

            "records_without_extracted_features":
                original_total - feature_total,

            "record_coverage_percentage":
                100 * feature_total / original_total,

            "classes_retained":
                len(training_classes),

            "split_distribution":
                task_split_counts,

            "hash_leakage":
                hash_leakage,

            "similarity_group_leakage":
                group_leakage,

            "all_original_classes_retained": True
        }

        print("Task partition leakage checks: PASSED")

    # ========================================================
    # 16. CREATE CONSOLIDATED REPORTS
    # ========================================================

    coverage_frame = pd.DataFrame(
        coverage_records
    )

    class_frame = pd.DataFrame(
        class_records
    )

    feature_frame = pd.DataFrame(
        feature_records
    )

    class_feature_frame = pd.DataFrame(
        class_feature_records
    )

    require(
        len(coverage_frame) == 18,
        "Unexpected task coverage report size."
    )

    require(
        len(class_frame) == 291,
        "Unexpected task class coverage report size."
    )

    require(
        len(feature_frame) == 2250,
        "Unexpected feature availability report size."
    )

    require(
        len(class_feature_frame) == 36375,
        "Unexpected class feature availability report size."
    )

    # Independently reconcile aggregated counts.

    for row in coverage_records:

        task = row["task"]

        split = row["split"]

        class_subset = class_frame[
            (class_frame["task"] == task)
            & (class_frame["split"] == split)
        ]

        feature_subset = feature_frame[
            (feature_frame["task"] == task)
            & (feature_frame["split"] == split)
        ]

        class_feature_subset = class_feature_frame[
            (class_feature_frame["task"] == task)
            & (class_feature_frame["split"] == split)
        ]

        require(
            class_subset["records_with_features"].sum()
            == row["records_with_features"],
            f"Class record reconciliation failed: {task}/{split}"
        )

        require(
            class_subset["original_records"].sum()
            == row["original_records"],
            f"Original class count mismatch: {task}/{split}"
        )

        require(
            class_subset["available_measurements"].sum()
            == row["available_measurements"],
            f"Class measurement mismatch: {task}/{split}"
        )

        require(
            feature_subset["available_count"].sum()
            == row["available_measurements"],
            f"Feature measurement mismatch: {task}/{split}"
        )

        require(
            class_feature_subset["available_count"].sum()
            == row["available_measurements"],
            f"Class feature reconciliation failed: {task}/{split}"
        )

        require(
            row["available_measurements"]
            + row["missing_measurements"]
            == row["candidate_measurements"],
            f"Measurement accounting failed: {task}/{split}"
        )

    reports = {
        "task_feature_coverage.csv":
            coverage_frame,

        "task_class_feature_coverage.csv":
            class_frame,

        "task_feature_availability.csv":
            feature_frame,

        "task_feature_class_availability.csv":
            class_feature_frame
    }

    report_hashes = {}

    for filename, frame in reports.items():

        path = REPORTS_DIR / filename

        save_csv(frame, path)

        report_hashes[filename] = (
            calculate_sha256(path)
        )

    # ========================================================
    # 17. GENERATE TRAINING-ONLY FIGURES
    # ========================================================

    figures = generate_figures(
        coverage_frame,
        class_frame,
        feature_frame
    )

    figure_hashes = {
        path.name: calculate_sha256(path)
        for path in figures
    }

    # ========================================================
    # 18. FINAL PROTECTED FILE VERIFICATION
    # ========================================================

    for path, expected_hash in protected_hashes.items():

        require(
            calculate_sha256(path) == expected_hash,
            f"Protected input modified: {path}"
        )

    schema.verify_implementation_files()

    require(
        serialized_datasets_verified == 18,
        "Incomplete serialized dataset verification."
    )

    require(
        total_hash_leakage == 0,
        "Task hash leakage detected."
    )

    require(
        total_group_leakage == 0,
        "Task similarity group leakage detected."
    )

    # ========================================================
    # 19. MACHINE LEARNING READINESS AUDIT
    # ========================================================

    training_coverage = coverage_frame[
        coverage_frame["split"] == "train"
    ]

    training_classes = class_frame[
        class_frame["split"] == "train"
    ]

    training_classes_without_measurements = (
        training_classes[
            training_classes[
                "images_with_at_least_one_available_feature"
            ] == 0
        ]
    )

    tasks_with_unavailable_training_features = (
        training_coverage[
            training_coverage[
                "features_with_zero_availability"
            ] > 0
        ]["task"].tolist()
    )

    primary_training = master[
        master["split"] == "train"
    ]

    primary_train_masks = primary_training[
        schema.mask_names
    ].to_numpy(dtype=np.int32)

    require(
        int(primary_train_masks.sum()) == 332643,
        "Phase 8.14 measurement consistency failed."
    )

    require(
        int(
            (primary_train_masks.sum(axis=1) == 0).sum()
        ) == 3,
        "Phase 8.14 zero-feature count mismatch."
    )

    # Coverage validation is not equivalent to
    # immediate readiness for model fitting.

    readiness_notes = [
        "Missing geometric measurements remain NaN.",

        "Availability masks are retained as binary predictors.",

        "Task datasets overlap and are not independent datasets.",

        "Zero-feature images require a training and inference policy.",

        "Preprocessing must be fitted on training data only.",

        "Class imbalance must be handled during model preparation.",

        "Validation and test coverage is descriptive only.",

        "Sarvangasana and Viparita Karani are reference-only "
        "for correctness.",

        "Reference data is not a validated binary correctness dataset.",

        "Similarity group separation does not establish "
        "participant independence.",

        "Anatomical and clinical accuracy remain unestablished."
    ]

    # ========================================================
    # 20. FINAL SUMMARY
    # ========================================================

    summary = {
        "phase": "8.15",

        "phase_name":
            "Task-Specific Feature Coverage Validation",

        "primary_records_verified": len(master),

        "geometric_features": schema.feature_count,

        "availability_masks": len(schema.mask_names),

        "candidate_predictors": schema.predictor_count,

        "tasks_validated": len(TASKS),

        "task_datasets_generated": len(output_hashes),

        "serialized_task_datasets_verified":
            serialized_datasets_verified,

        "task_summary": task_summaries,

        "task_coverage_report_rows":
            len(coverage_frame),

        "task_class_coverage_report_rows":
            len(class_frame),

        "task_feature_availability_report_rows":
            len(feature_frame),

        "task_class_feature_availability_report_rows":
            len(class_feature_frame),

        "primary_training_images_with_zero_features":
            int(
                (primary_train_masks.sum(axis=1) == 0).sum()
            ),

        "training_classes_without_any_available_measurements":
            len(training_classes_without_measurements),

        "tasks_with_unavailable_training_features":
            tasks_with_unavailable_training_features,

        "all_original_task_classes_retained": True,

        "original_split_assignments_preserved": True,

        "original_similarity_groups_preserved": True,

        "feature_values_preserved": True,

        "availability_masks_preserved": True,

        "availability_masks_binary": True,

        "missing_values_preserved_as_nan": True,

        "duplicate_output_hashes_within_partitions":
            int(coverage_frame["duplicate_hashes"].sum()),

        "cross_partition_hash_leakage":
            total_hash_leakage,

        "similarity_group_leakage":
            total_group_leakage,

        "serialized_output_validation_passed": True,

        "coverage_report_reconciliation_passed": True,

        "protected_files_verified":
            len(protected_hashes),

        "protected_files_unchanged": True,

        "frozen_implementations_unchanged": True,

        "figures_generated": len(figures),

        "csv_reports_generated": len(reports),

        "figure_analysis_partition": "train",

        "validation_used_for_feature_selection": False,

        "test_used_for_feature_selection": False,

        "feature_selection_applied": False,

        "imputation_applied": False,

        "feature_scaling_applied": False,

        "outlier_removal_applied": False,

        "preprocessing_parameters_fitted": False,

        "primary_records_removed": 0,

        "models_trained": 0,

        "anatomical_accuracy_established": False,

        "ready_for_direct_model_fitting": False,

        "readiness_notes": readiness_notes,

        "protected_input_sha256": {
            relative_path(path): digest
            for path, digest in protected_hashes.items()
        },

        "output_dataset_sha256": output_hashes,

        "output_report_sha256": report_hashes,

        "output_figure_sha256": figure_hashes,

        "task_feature_coverage_validation_passed": True,

        "ready_for_feature_engineering_completion": True
    }

    temporary = SUMMARY_PATH.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(SUMMARY_PATH)

    print("\n" + "=" * 70)

    print("PHASE 8.15 FINAL SUMMARY")

    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nPHASE 8.15 COMPLETED SUCCESSFULLY")

    print(
        "READY FOR PHASE 8.16: "
        "FEATURE ENGINEERING COMPLETION"
    )


if __name__ == "__main__":

    main()
