"""
Phase 7.11: Final Normalization and Task Coverage Validation

Validates:
- Primary normalized dataset integrity
- Original split preservation
- Similarity group isolation
- Task-specific landmark coverage
- Task-specific normalization availability
- Class coverage across all six tasks
- Protected file integrity

No model training.
No preprocessing parameter selection.
No imputation.
No dataset modification.
"""

import json
import hashlib

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    REPORTS_DIR,
    BASELINE_IMAGE_LANDMARK_PATH,
    BASELINE_WORLD_LANDMARK_PATH,
    NORMALIZED_IMAGE_LANDMARK_PATH,
    NORMALIZED_WORLD_LANDMARK_PATH,
    NORMALIZATION_METADATA_PATH,
    FINAL_NORMALIZATION_POLICY_PATH,
    NORMALIZATION_NUMERICAL_SUMMARY_PATH,
    NORMALIZED_VISUALIZATION_SUMMARY_PATH,
    FINAL_NORMALIZATION_VALIDATION_SUMMARY_PATH,
    NORMALIZED_TASK_COVERAGE_PATH,
    NORMALIZED_TASK_CLASS_COVERAGE_PATH,
    NORMALIZED_TASK_EXCEPTION_PATH,
    FINAL_NORMALIZATION_FIGURES_DIR,
    NORMALIZATION_TASK_SPLITS_DIR,
    NORMALIZATION_TASKS,
    NORMALIZATION_SPLIT_NAMES
)


# ============================================================
# 1. EXPECTED DATASET COUNTS
# ============================================================

EXPECTED_PRIMARY_COUNTS = {
    "train": 4846,
    "validation": 1058,
    "test": 1016
}

EXPECTED_TASK_COUNTS = {

    "asana": {
        "train": 5934,
        "validation": 1270,
        "test": 1272
    },

    "correctness": {
        "train": 6288,
        "validation": 1348,
        "test": 1348
    },

    "conditioned_correctness": {
        "train": 5934,
        "validation": 1270,
        "test": 1272
    },

    "supervised_correctness": {
        "train": 5782,
        "validation": 1238,
        "test": 1239
    },

    "reference": {
        "train": 152,
        "validation": 32,
        "test": 33
    },

    "step": {
        "train": 5208,
        "validation": 1110,
        "test": 1112
    }
}

EXPECTED_BASELINE_TASK_COUNTS = {

    "asana": {
        "train": 4515,
        "validation": 975,
        "test": 939
    },

    "correctness": {
        "train": 4785,
        "validation": 1044,
        "test": 1003
    },

    "conditioned_correctness": {
        "train": 4515,
        "validation": 975,
        "test": 939
    },

    "supervised_correctness": {
        "train": 4416,
        "validation": 955,
        "test": 915
    },

    "reference": {
        "train": 99,
        "validation": 20,
        "test": 24
    },

    "step": {
        "train": 4005,
        "validation": 858,
        "test": 826
    }
}

EXPECTED_SOURCE_AVAILABILITY = {
    "both_sources_eligible": 6893,
    "image_only_eligible": 3,
    "world_only_eligible": 9,
    "neither_source_eligible": 15
}

EXPECTED_TOTAL_IMAGES = 6920

sns.set_theme(style="whitegrid")


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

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


def parse_boolean(value):

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    value = str(value).strip().lower()

    if value in ["true", "1"]:
        return True

    if value in ["false", "0"]:
        return False

    raise ValueError(
        f"Invalid boolean value: {value}"
    )


def percentage(numerator, denominator):

    if denominator == 0:
        return 0.0

    return float(
        100 * numerator / denominator
    )


def save_figure(fig, path):

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 3. PREREQUISITE VERIFICATION
# ============================================================

def verify_prerequisites():

    numerical = read_json(
        NORMALIZATION_NUMERICAL_SUMMARY_PATH
    )

    visualization = read_json(
        NORMALIZED_VISUALIZATION_SUMMARY_PATH
    )

    generation = read_json(
        REPORTS_DIR /
        "normalization_generation_summary.json"
    )

    freeze = read_json(
        REPORTS_DIR /
        "normalization_policy_freeze_summary.json"
    )

    landmark_policy = read_json(
        REPORTS_DIR /
        "final_landmark_dataset_policy.json"
    )

    require(
        numerical["numerical_validation_passed"],
        "Phase 7.9 has not passed."
    )

    require(
        visualization[
            "normalization_visualization_completed"
        ],
        "Phase 7.10 has not completed."
    )

    require(
        visualization[
            "ready_for_final_dataset_validation"
        ],
        "Final validation prerequisite failed."
    )

    require(
        freeze[
            "normalization_configuration_frozen"
        ],
        "Normalization configuration is not frozen."
    )

    require(
        landmark_policy[
            "primary_dataset_policy_frozen"
        ],
        "Primary landmark policy is not frozen."
    )

    require(
        numerical["total_images_verified"]
        == EXPECTED_TOTAL_IMAGES,
        "Unexpected primary dataset size."
    )

    require(
        numerical["similarity_group_leakage"] == 0,
        "Previous similarity group validation failed."
    )

    require(
        not numerical[
            "test_used_for_policy_selection"
        ],
        "Test data was used for policy selection."
    )

    require(
        visualization[
            "validation_feature_values_analyzed"
        ] == 0,
        "Validation features were used for EDA."
    )

    require(
        visualization[
            "test_feature_values_analyzed"
        ] == 0,
        "Test features were used for EDA."
    )

    paths = {

        "baseline_image_landmarks":
            BASELINE_IMAGE_LANDMARK_PATH,

        "baseline_world_landmarks":
            BASELINE_WORLD_LANDMARK_PATH,

        "normalized_image_landmarks":
            NORMALIZED_IMAGE_LANDMARK_PATH,

        "normalized_world_landmarks":
            NORMALIZED_WORLD_LANDMARK_PATH,

        "normalization_metadata":
            NORMALIZATION_METADATA_PATH,

        "final_normalization_policy":
            FINAL_NORMALIZATION_POLICY_PATH
    }

    expected_hashes = {

        **generation["input_file_sha256"],

        **generation["output_file_sha256"]
    }

    hashes = {}

    for name, path in paths.items():

        require(
            path.is_file(),
            f"Required file missing: {path}"
        )

        hashes[name] = file_hash(path)

        require(
            hashes[name] == expected_hashes[name],
            f"Protected file hash mismatch: {name}"
        )

    require(
        hashes["final_normalization_policy"]
        == freeze["final_policy_sha256"],
        "Frozen policy integrity failed."
    )

    print("Prerequisite verification: PASSED")
    print("Protected file integrity: PASSED")

    return (
        paths,
        hashes,
        numerical,
        visualization
    )


# ============================================================
# 4. LOAD AND VALIDATE PRIMARY DATASET
# ============================================================

def load_primary_dataset():

    metadata = pd.read_csv(

        NORMALIZATION_METADATA_PATH,

        dtype={
            "sha256": str,
            "similarity_group_id": str
        }
    )

    required_columns = [

        "sha256",
        "similarity_group_id",
        "split",
        "image_normalization_valid",
        "world_normalization_valid"
    ]

    require(
        set(required_columns).issubset(
            metadata.columns
        ),
        "Required normalization metadata missing."
    )

    require(
        len(metadata) == EXPECTED_TOTAL_IMAGES,
        "Primary dataset size mismatch."
    )

    require(
        metadata["sha256"].notna().all(),
        "Missing image identifiers."
    )

    require(
        metadata["sha256"].is_unique,
        "Duplicate primary image identifiers."
    )

    require(
        metadata[
            "similarity_group_id"
        ].notna().all(),
        "Missing similarity group identifiers."
    )

    for source in ["image", "world"]:

        column = f"{source}_normalization_valid"

        metadata[column] = metadata[
            column
        ].map(parse_boolean)

    actual_counts = {

        split: int(
            metadata["split"].eq(split).sum()
        )

        for split in NORMALIZATION_SPLIT_NAMES
    }

    require(
        actual_counts == EXPECTED_PRIMARY_COUNTS,
        "Primary split distribution mismatch."
    )

    require(
        set(metadata["split"].unique())
        == set(NORMALIZATION_SPLIT_NAMES),
        "Unexpected split labels."
    )

    # Verify similarity groups remain isolated.

    group_split_counts = metadata.groupby(
        "similarity_group_id"
    )["split"].nunique()

    leakage = int(
        (group_split_counts > 1).sum()
    )

    require(
        leakage == 0,
        "Primary similarity group leakage detected."
    )

    # Compare metadata against all four landmark files.
    # Read identifiers only, not coordinate values.

    identity_columns = [
        "sha256",
        "similarity_group_id",
        "split"
    ]

    reference = metadata[
        identity_columns
    ].sort_values(
        "sha256"
    ).reset_index(drop=True)

    landmark_paths = [

        BASELINE_IMAGE_LANDMARK_PATH,

        BASELINE_WORLD_LANDMARK_PATH,

        NORMALIZED_IMAGE_LANDMARK_PATH,

        NORMALIZED_WORLD_LANDMARK_PATH
    ]

    for path in landmark_paths:

        identities = pd.read_csv(

            path,

            usecols=identity_columns,

            dtype={
                "sha256": str,
                "similarity_group_id": str
            }
        )

        require(
            identities["sha256"].is_unique,
            f"Duplicate identifiers: {path}"
        )

        identities = identities[
            identity_columns
        ].sort_values(
            "sha256"
        ).reset_index(drop=True)

        require(
            reference.equals(identities),
            f"Primary dataset alignment failed: {path}"
        )

    # Compare against original master split assignment.

    master = pd.read_csv(

        NORMALIZATION_TASK_SPLITS_DIR /
        "master_split_assignment.csv",

        usecols=identity_columns,

        dtype={
            "sha256": str,
            "similarity_group_id": str
        }
    )

    require(
        master["sha256"].is_unique,
        "Duplicate master identifiers."
    )

    master_subset = master.loc[

        master["sha256"].isin(
            reference["sha256"]
        ),

        identity_columns
    ].sort_values(
        "sha256"
    ).reset_index(drop=True)

    require(
        reference.equals(master_subset),
        "Original master split assignment changed."
    )

    print("\nPRIMARY DATASET")

    print(
        f"Total images: {len(metadata)}"
    )

    print(
        f"Split distribution: {actual_counts}"
    )

    print(
        f"Similarity group leakage: {leakage}"
    )

    print("Primary dataset alignment: PASSED")
    print("Original split preservation: PASSED")

    return metadata, master


# ============================================================
# 5. PRIMARY SOURCE AVAILABILITY
# ============================================================

def verify_source_availability(metadata):

    image_valid = metadata[
        "image_normalization_valid"
    ].to_numpy(dtype=bool)

    world_valid = metadata[
        "world_normalization_valid"
    ].to_numpy(dtype=bool)

    availability = {

        "both_sources_eligible":
            int(
                (image_valid & world_valid).sum()
            ),

        "image_only_eligible":
            int(
                (image_valid & ~world_valid).sum()
            ),

        "world_only_eligible":
            int(
                (~image_valid & world_valid).sum()
            ),

        "neither_source_eligible":
            int(
                (~image_valid & ~world_valid).sum()
            )
    }

    require(
        availability == EXPECTED_SOURCE_AVAILABILITY,
        "Primary source availability mismatch."
    )

    require(
        int(image_valid.sum()) == 6896,
        "Unexpected valid image representation count."
    )

    require(
        int(world_valid.sum()) == 6902,
        "Unexpected valid world representation count."
    )

    require(
        sum(availability.values())
        == EXPECTED_TOTAL_IMAGES,
        "Source availability accounting failed."
    )

    print("\nPRIMARY SOURCE AVAILABILITY")

    for key, value in availability.items():

        print(f"{key:40s}: {value}")

    print("Source availability verification: PASSED")

    return availability


# ============================================================
# 6. LOAD INDIVIDUAL TASK DATASET
# ============================================================

def load_task_split(task, split):

    path = (

        NORMALIZATION_TASK_SPLITS_DIR /

        task /

        f"{split}.csv"
    )

    require(
        path.is_file(),
        f"Task split missing: {path}"
    )

    df = pd.read_csv(

        path,

        dtype={
            "sha256": str,
            "similarity_group_id": str
        }
    )

    required_columns = [

        "sha256",

        "similarity_group_id",

        "split",

        "stratification_label"
    ]

    require(
        set(required_columns).issubset(df.columns),
        f"Task schema mismatch: {task}/{split}"
    )

    require(
        len(df) == EXPECTED_TASK_COUNTS[task][split],
        f"Task size mismatch: {task}/{split}"
    )

    require(
        df["sha256"].notna().all(),
        f"Missing identifiers: {task}/{split}"
    )

    require(
        df["sha256"].is_unique,
        f"Duplicate task images: {task}/{split}"
    )

    require(
        df["similarity_group_id"].notna().all(),
        f"Missing groups: {task}/{split}"
    )

    require(
        df["split"].eq(split).all(),
        f"Incorrect split assignment: {task}/{split}"
    )

    require(
        df["stratification_label"].notna().all(),
        f"Missing class labels: {task}/{split}"
    )

    df["stratification_label"] = df[
        "stratification_label"
    ].astype(str)

    return df


# ============================================================
# 7. VERIFY TASK IDENTITIES AGAINST MASTER
# ============================================================

def verify_task_identity(df, master, task, split):

    master_lookup = master.set_index(
        "sha256"
    )

    require(
        df["sha256"].isin(
            master_lookup.index
        ).all(),
        f"Task identifiers missing from master: {task}"
    )

    expected = master_lookup.loc[
        df["sha256"].tolist()
    ]

    require(
        np.array_equal(
            expected["split"].to_numpy(),
            df["split"].to_numpy()
        ),
        f"Master split mismatch: {task}/{split}"
    )

    require(
        np.array_equal(

            expected[
                "similarity_group_id"
            ].astype(str).to_numpy(),

            df[
                "similarity_group_id"
            ].astype(str).to_numpy()
        ),
        f"Master group mismatch: {task}/{split}"
    )


# ============================================================
# 8. JOIN TASK WITH NORMALIZATION METADATA
# ============================================================

def join_task_metadata(
    df,
    metadata,
    task,
    split
):

    # Task labels remain authoritative.
    # Join only source eligibility metadata.

    columns = [

        "sha256",

        "image_normalization_valid",

        "world_normalization_valid"
    ]

    joined = df.merge(

        metadata[columns],

        on="sha256",

        how="left",

        validate="one_to_one",

        indicator=True
    )

    joined["baseline_landmarks_available"] = (
        joined["_merge"].eq("both")
    )

    for source in ["image", "world"]:

        column = f"{source}_normalization_valid"

        joined[column] = joined[column].map(

            lambda value:

                False if pd.isna(value)

                else parse_boolean(value)
        )

    joined = joined.drop(columns="_merge")

    joined["both_sources_available"] = (

        joined["image_normalization_valid"]

        & joined["world_normalization_valid"]
    )

    joined["at_least_one_source_available"] = (

        joined["image_normalization_valid"]

        | joined["world_normalization_valid"]
    )

    joined["neither_source_available"] = (

        joined["baseline_landmarks_available"]

        & ~joined["at_least_one_source_available"]
    )

    baseline_count = int(

        joined[
            "baseline_landmarks_available"
        ].sum()
    )

    require(
        baseline_count
        == EXPECTED_BASELINE_TASK_COUNTS[task][split],
        f"Baseline coverage mismatch: {task}/{split}"
    )

    require(
        len(joined) == len(df),
        f"Task rows lost during join: {task}/{split}"
    )

    return joined


# ============================================================
# 9. CALCULATE COVERAGE STATISTICS
# ============================================================

def calculate_coverage(df):

    total = len(df)

    baseline = int(
        df["baseline_landmarks_available"].sum()
    )

    image = int(
        df["image_normalization_valid"].sum()
    )

    world = int(
        df["world_normalization_valid"].sum()
    )

    both = int(
        df["both_sources_available"].sum()
    )

    either = int(
        df["at_least_one_source_available"].sum()
    )

    neither = int(
        df["neither_source_available"].sum()
    )

    image_only = image - both

    world_only = world - both

    require(
        both + image_only + world_only + neither
        == baseline,
        "Task coverage accounting failed."
    )

    require(
        either + neither == baseline,
        "Task source availability mismatch."
    )

    require(
        image <= baseline and world <= baseline,
        "Normalized coverage exceeds baseline coverage."
    )

    return {

        "original_task_images": total,

        "baseline_landmark_images": baseline,

        "baseline_missing_images":
            total - baseline,

        "image_normalization_valid": image,

        "world_normalization_valid": world,

        "both_sources_available": both,

        "image_only_available": image_only,

        "world_only_available": world_only,

        "at_least_one_source_available": either,

        "neither_source_available": neither,

        "baseline_detection_coverage_percentage":
            percentage(baseline, total),

        "image_coverage_of_original_percentage":
            percentage(image, total),

        "world_coverage_of_original_percentage":
            percentage(world, total),

        "image_coverage_of_baseline_percentage":
            percentage(image, baseline),

        "world_coverage_of_baseline_percentage":
            percentage(world, baseline),

        "either_source_coverage_of_baseline_percentage":
            percentage(either, baseline)
    }


# ============================================================
# 10. CREATE TASK EXCEPTION RECORDS
# ============================================================

def create_exception_records(joined, task, split):

    exceptions = joined.loc[

        ~joined["baseline_landmarks_available"]

        | ~joined["image_normalization_valid"]

        | ~joined["world_normalization_valid"]
    ].copy()

    records = []

    for _, row in exceptions.iterrows():

        if not row["baseline_landmarks_available"]:

            reason = "baseline_landmarks_unavailable"

        elif row["neither_source_available"]:

            reason = "both_normalized_sources_unavailable"

        elif not row["image_normalization_valid"]:

            reason = "image_normalization_unavailable"

        else:

            reason = "world_normalization_unavailable"

        records.append({

            "task": task,

            "split": split,

            "sha256": row["sha256"],

            "similarity_group_id":
                row["similarity_group_id"],

            "class_label":
                row["stratification_label"],

            "baseline_landmarks_available":
                bool(
                    row["baseline_landmarks_available"]
                ),

            "image_normalization_valid":
                bool(
                    row["image_normalization_valid"]
                ),

            "world_normalization_valid":
                bool(
                    row["world_normalization_valid"]
                ),

            "exception_reason": reason
        })

    return records


# ============================================================
# 11. VALIDATE ALL SIX TASKS
# ============================================================

def validate_all_tasks(metadata, master):

    task_records = []

    class_records = []

    exception_records = []

    task_class_counts = {}

    for task in NORMALIZATION_TASKS:

        print(f"\nVALIDATING TASK: {task.upper()}")

        task_splits = []

        class_sets = {}

        for split in NORMALIZATION_SPLIT_NAMES:

            df = load_task_split(task, split)

            verify_task_identity(
                df,
                master,
                task,
                split
            )

            task_splits.append(

                df[
                    [
                        "sha256",
                        "similarity_group_id",
                        "split"
                    ]
                ]
            )

            joined = join_task_metadata(

                df,

                metadata,

                task,

                split
            )

            coverage = calculate_coverage(joined)

            original_classes = set(

                joined[
                    "stratification_label"
                ].unique()
            )

            baseline_classes = set(

                joined.loc[

                    joined[
                        "baseline_landmarks_available"
                    ],

                    "stratification_label"
                ].unique()
            )

            image_classes = set(

                joined.loc[

                    joined[
                        "image_normalization_valid"
                    ],

                    "stratification_label"
                ].unique()
            )

            world_classes = set(

                joined.loc[

                    joined[
                        "world_normalization_valid"
                    ],

                    "stratification_label"
                ].unique()
            )

            either_classes = set(

                joined.loc[

                    joined[
                        "at_least_one_source_available"
                    ],

                    "stratification_label"
                ].unique()
            )

            class_sets[split] = original_classes

            task_records.append({

                "task": task,

                "split": split,

                **coverage,

                "original_classes":
                    len(original_classes),

                "baseline_classes":
                    len(baseline_classes),

                "image_classes":
                    len(image_classes),

                "world_classes":
                    len(world_classes),

                "either_source_classes":
                    len(either_classes),

                "all_baseline_classes_retained":
                    original_classes == baseline_classes,

                "all_image_classes_retained":
                    original_classes == image_classes,

                "all_world_classes_retained":
                    original_classes == world_classes,

                "all_either_source_classes_retained":
                    original_classes == either_classes
            })

            for label, group in joined.groupby(

                "stratification_label",

                sort=True
            ):

                class_records.append({

                    "task": task,

                    "split": split,

                    "class_label": label,

                    **calculate_coverage(group)
                })

            exception_records.extend(

                create_exception_records(

                    joined,

                    task,

                    split
                )
            )

            print(

                f"{split:12s} | "

                f"original={len(joined):5d} | "

                f"baseline="
                f"{coverage['baseline_landmark_images']:5d} | "

                f"image="
                f"{coverage['image_normalization_valid']:5d} | "

                f"world="
                f"{coverage['world_normalization_valid']:5d} | "

                f"classes={len(original_classes)}"
            )

        # Check cross-partition task isolation.

        combined = pd.concat(

            task_splits,

            ignore_index=True
        )

        require(
            combined["sha256"].is_unique,
            f"Exact-image leakage in task: {task}"
        )

        group_counts = combined.groupby(

            "similarity_group_id"

        )["split"].nunique()

        require(
            not (group_counts > 1).any(),
            f"Similarity group leakage in task: {task}"
        )

        require(
            class_sets["train"]
            == class_sets["validation"]
            == class_sets["test"],
            f"Original task class coverage differs: {task}"
        )

        task_class_counts[task] = len(
            class_sets["train"]
        )

        print(
            f"Task split isolation: PASSED ({task})"
        )

    return (

        pd.DataFrame(task_records),

        pd.DataFrame(class_records),

        pd.DataFrame(exception_records),

        task_class_counts
    )


# ============================================================
# 12. GENERATE TRAINING-ONLY COVERAGE FIGURES
# ============================================================

def create_figures(task_report):

    train = task_report.loc[

        task_report["split"].eq("train")

    ].copy()

    # Figure 1: Coverage relative to baseline landmarks.

    coverage = train.melt(

        id_vars=["task"],

        value_vars=[

            "image_coverage_of_baseline_percentage",

            "world_coverage_of_baseline_percentage"
        ],

        var_name="source",

        value_name="coverage"
    )

    coverage["source"] = coverage["source"].map({

        "image_coverage_of_baseline_percentage":
            "Image",

        "world_coverage_of_baseline_percentage":
            "World"
    })

    fig, ax = plt.subplots(
        figsize=(13, 6)
    )

    sns.barplot(

        data=coverage,

        x="task",

        y="coverage",

        hue="source",

        ax=ax
    )

    ax.set_ylim(0, 105)

    ax.set_title(
        "Training normalization coverage by task"
    )

    ax.set_xlabel("Machine learning task")

    ax.set_ylabel(
        "Coverage of baseline landmarks (%)"
    )

    ax.tick_params(
        axis="x",
        rotation=25
    )

    save_figure(

        fig,

        FINAL_NORMALIZATION_FIGURES_DIR /

        "training_task_normalization_coverage.png"
    )

    # Figure 2: Original, baseline and normalized counts.

    counts = train.melt(

        id_vars=["task"],

        value_vars=[

            "original_task_images",

            "baseline_landmark_images",

            "image_normalization_valid",

            "world_normalization_valid"
        ],

        var_name="stage",

        value_name="images"
    )

    counts["stage"] = counts["stage"].map({

        "original_task_images":
            "Original task",

        "baseline_landmark_images":
            "Baseline landmarks",

        "image_normalization_valid":
            "Normalized image",

        "world_normalization_valid":
            "Normalized world"
    })

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    sns.barplot(

        data=counts,

        x="task",

        y="images",

        hue="stage",

        ax=ax
    )

    ax.set_title(
        "Training data availability across processing stages"
    )

    ax.set_xlabel("Machine learning task")

    ax.set_ylabel("Images")

    ax.tick_params(
        axis="x",
        rotation=25
    )

    save_figure(

        fig,

        FINAL_NORMALIZATION_FIGURES_DIR /

        "training_task_dataset_counts.png"
    )

    # Figure 3: Normalization exceptions.

    fig, ax = plt.subplots(
        figsize=(13, 6)
    )

    positions = np.arange(len(train))

    image_missing = (

        train["baseline_landmark_images"]

        - train["image_normalization_valid"]
    )

    world_missing = (

        train["baseline_landmark_images"]

        - train["world_normalization_valid"]
    )

    ax.bar(

        positions - 0.18,

        image_missing,

        width=0.36,

        label="Image unavailable"
    )

    ax.bar(

        positions + 0.18,

        world_missing,

        width=0.36,

        label="World unavailable"
    )

    ax.set_xticks(

        positions,

        train["task"],

        rotation=25
    )

    ax.set_title(
        "Training normalization exceptions by task"
    )

    ax.set_ylabel("Baseline landmark images")

    ax.legend()

    save_figure(

        fig,

        FINAL_NORMALIZATION_FIGURES_DIR /

        "training_task_normalization_exceptions.png"
    )

    return 3


# ============================================================
# 13. CREATE FINAL VALIDATION SUMMARY
# ============================================================

def create_summary(

    metadata,

    task_report,

    class_report,

    exception_report,

    task_class_counts,

    availability,

    paths,

    hashes,

    numerical,

    visualization,

    figure_count
):

    # Recheck protected files after processing.

    for name, path in paths.items():

        require(
            file_hash(path) == hashes[name],
            f"Protected file modified: {name}"
        )

    expected_rows = (

        len(NORMALIZATION_TASKS)

        * len(NORMALIZATION_SPLIT_NAMES)
    )

    require(
        len(task_report) == expected_rows,
        "Task coverage report is incomplete."
    )

    require(
        task_report[
            "all_baseline_classes_retained"
        ].all(),
        "Baseline task class coverage failed."
    )

    missing_class_records = task_report.loc[

        ~task_report[
            "all_image_classes_retained"
        ]

        | ~task_report[
            "all_world_classes_retained"
        ]

        | ~task_report[
            "all_either_source_classes_retained"
        ],

        [
            "task",

            "split",

            "original_classes",

            "image_classes",

            "world_classes",

            "either_source_classes"
        ]
    ]

    all_image_classes = bool(

        task_report[
            "all_image_classes_retained"
        ].all()
    )

    all_world_classes = bool(

        task_report[
            "all_world_classes_retained"
        ].all()
    )

    all_either_classes = bool(

        task_report[
            "all_either_source_classes_retained"
        ].all()
    )

    # Do not silently change the frozen policy
    # if a task loses class coverage.

    all_task_classes_retained = (

        all_image_classes

        and all_world_classes

        and all_either_classes
    )

    task_totals = {}

    for task in NORMALIZATION_TASKS:

        subset = task_report.loc[

            task_report["task"].eq(task)
        ]

        task_totals[task] = {

            "original_images":
                int(
                    subset["original_task_images"].sum()
                ),

            "baseline_landmark_images":
                int(
                    subset["baseline_landmark_images"].sum()
                ),

            "image_normalization_valid":
                int(
                    subset["image_normalization_valid"].sum()
                ),

            "world_normalization_valid":
                int(
                    subset["world_normalization_valid"].sum()
                ),

            "both_sources_available":
                int(
                    subset["both_sources_available"].sum()
                ),

            "at_least_one_source_available":
                int(
                    subset[
                        "at_least_one_source_available"
                    ].sum()
                ),

            "classes":
                int(task_class_counts[task])
        }

    return {

        "phase": "7.11",

        "primary_dataset_images":
            len(metadata),

        "primary_split_distribution":
            EXPECTED_PRIMARY_COUNTS,

        "tasks_validated":
            len(NORMALIZATION_TASKS),

        "task_split_combinations_validated":
            len(task_report),

        "task_class_coverage_records":
            len(class_report),

        "task_exception_records":
            len(exception_report),

        "task_exception_records_may_overlap":
            True,

        "task_class_counts":
            task_class_counts,

        "task_totals":
            task_totals,

        "image_normalization_valid":
            int(
                metadata[
                    "image_normalization_valid"
                ].sum()
            ),

        "world_normalization_valid":
            int(
                metadata[
                    "world_normalization_valid"
                ].sum()
            ),

        **availability,

        "all_baseline_task_classes_retained":
            True,

        "all_image_task_classes_retained":
            all_image_classes,

        "all_world_task_classes_retained":
            all_world_classes,

        "all_either_source_task_classes_retained":
            all_either_classes,

        "task_class_coverage_exceptions":
            missing_class_records.to_dict(
                orient="records"
            ),

        "original_task_counts_verified":
            True,

        "baseline_task_counts_verified":
            True,

        "primary_dataset_alignment_verified":
            True,

        "original_split_assignments_preserved":
            True,

        "exact_image_leakage":
            0,

        "similarity_group_leakage":
            0,

        "protected_file_hashes_verified":
            len(paths),

        "baseline_landmark_files_unchanged":
            True,

        "normalized_dataset_files_unchanged":
            True,

        "frozen_policy_unchanged":
            True,

        "normalization_configuration_changed":
            False,

        "numerical_validation_passed":
            numerical["numerical_validation_passed"],

        "normalization_visualization_completed":
            visualization[
                "normalization_visualization_completed"
            ],

        "manual_visual_review_completed":
            visualization[
                "manual_visual_review_completed"
            ],

        "training_figures_generated":
            figure_count,

        "visualization_partition":
            "train",

        "validation_coordinate_values_analyzed":
            0,

        "test_coordinate_values_analyzed":
            0,

        "validation_metadata_coverage_verified":
            True,

        "test_metadata_coverage_verified":
            True,

        "validation_used_for_policy_selection":
            False,

        "test_used_for_policy_selection":
            False,

        "preprocessing_parameters_fitted":
            False,

        "imputation_applied":
            False,

        "recovered_landmarks_merged":
            False,

        "images_removed_from_primary_dataset":
            0,

        "anatomical_accuracy_established":
            False,

        "structural_validation_passed":
            True,

        "final_normalization_validation_passed":
            all_task_classes_retained,

        "ready_for_phase_completion_report":
            all_task_classes_retained
    }


# ============================================================
# 14. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 7.11: FINAL DATASET "
        "AND TASK COVERAGE VALIDATION"
    )

    print("=" * 70)

    (
        paths,
        hashes,
        numerical,
        visualization
    ) = verify_prerequisites()

    metadata, master = load_primary_dataset()

    availability = verify_source_availability(
        metadata
    )

    (

        task_report,

        class_report,

        exception_report,

        task_class_counts

    ) = validate_all_tasks(
        metadata,
        master
    )

    figure_count = create_figures(
        task_report
    )

    summary = create_summary(

        metadata,

        task_report,

        class_report,

        exception_report,

        task_class_counts,

        availability,

        paths,

        hashes,

        numerical,

        visualization,

        figure_count
    )

    task_report.to_csv(

        NORMALIZED_TASK_COVERAGE_PATH,

        index=False
    )

    class_report.to_csv(

        NORMALIZED_TASK_CLASS_COVERAGE_PATH,

        index=False
    )

    exception_report.to_csv(

        NORMALIZED_TASK_EXCEPTION_PATH,

        index=False
    )

    FINAL_NORMALIZATION_VALIDATION_SUMMARY_PATH.write_text(

        json.dumps(

            summary,

            indent=4,

            allow_nan=False
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("FINAL TASK COVERAGE")

    print("=" * 70)

    display_columns = [

        "task",

        "split",

        "original_task_images",

        "baseline_landmark_images",

        "image_normalization_valid",

        "world_normalization_valid",

        "original_classes",

        "image_classes",

        "world_classes"
    ]

    print(

        task_report[
            display_columns
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("FINAL NORMALIZATION VALIDATION SUMMARY")

    print("=" * 70)

    print(
        json.dumps(summary, indent=4)
    )

    print("\nREPORTS SAVED")

    for path in [

        FINAL_NORMALIZATION_VALIDATION_SUMMARY_PATH,

        NORMALIZED_TASK_COVERAGE_PATH,

        NORMALIZED_TASK_CLASS_COVERAGE_PATH,

        NORMALIZED_TASK_EXCEPTION_PATH,

        FINAL_NORMALIZATION_FIGURES_DIR
    ]:

        print(path)

    if not summary[
        "final_normalization_validation_passed"
    ]:

        print(
            "\nClass coverage exceptions require review."
        )

        print(
            "The frozen policy and datasets remain unchanged."
        )

        raise RuntimeError(
            "Final task class coverage validation failed."
        )

    print(
        "\nPHASE 7.11 COMPLETED SUCCESSFULLY"
    )

    print(
        "READY FOR PHASE 7.12: "
        "NORMALIZATION PHASE COMPLETION REPORT"
    )


if __name__ == "__main__":

    main()