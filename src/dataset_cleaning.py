
import json

import pandas as pd

from tqdm import tqdm

from config import (
    MANIFEST_PATH,
    IMAGE_QUALITY_PATH,
    ASANA_CLASSES,
    CLEANED_DATA_DIR,
    ASANA_MANIFEST_PATH,
    CORRECTNESS_MANIFEST_PATH,
    CONDITIONED_CORRECTNESS_MANIFEST_PATH,
    STEP_MANIFEST_PATH,
    CLEANING_SUMMARY_PATH,
    CLEANING_DECISIONS_PATH,
    CLEANED_CLASS_DISTRIBUTION_PATH,
    create_directories
)


# ==================================================
# LOAD AND VALIDATE DATASET
# ==================================================

def load_dataset():

    df = pd.read_csv(MANIFEST_PATH)

    quality_df = pd.read_csv(
        IMAGE_QUALITY_PATH,
        dtype={"perceptual_hash": "string"}
    )

    required_columns = [
        "image_id",
        "image_path",
        "asana_name",
        "correctness",
        "step_number",
        "sha256",
        "is_valid"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing manifest columns: {missing_columns}"
        )

    quality_columns = [
        "image_id",
        "brightness",
        "contrast",
        "sharpness",
        "aspect_ratio",
        "perceptual_hash",
        "potentially_dark",
        "potentially_bright",
        "potentially_low_contrast",
        "potentially_blurred",
        "quality_extraction_success"
    ]

    # Avoid duplicate column names during merging.

    overlapping = [
        col for col in quality_columns
        if col != "image_id" and col in df.columns
    ]

    df = df.drop(columns=overlapping)

    df = df.merge(

        quality_df[quality_columns],

        on="image_id",

        how="left",

        validate="one_to_one"

    )

    return df


# ==================================================
# FILTER INVALID RECORDS
# ==================================================

def filter_invalid_records(df):

    valid = df[

        (df["is_valid"] == True)

        &

        (df["asana_name"].isin(ASANA_CLASSES))

        &

        (df["correctness"].isin(["Right", "Wrong"]))

        &

        (df["sha256"].notna())

    ].copy()

    print("Original images:", len(df))

    print("Valid labeled images:", len(valid))

    print("Excluded invalid records:", len(df) - len(valid))

    return valid


# ==================================================
# TASK-SPECIFIC CLEANING
# ==================================================

def clean_dataset(df):

    asana_records = []

    correctness_records = []

    conditioned_records = []

    step_records = []

    decisions = []

    groups = df.groupby("sha256", sort=True)

    for file_hash, group in tqdm(

        groups,

        total=groups.ngroups,

        desc="Cleaning exact image groups"

    ):

        asanas = sorted(
            group["asana_name"].dropna().unique()
        )

        correctness = sorted(
            group["correctness"].dropna().unique()
        )

        steps = sorted(
            group["step_number"].dropna().unique()
        )

        asana_conflict = len(asanas) > 1

        correctness_conflict = len(correctness) > 1

        step_conflict = len(steps) > 1

        # Deterministic representative selection.

        representative = (

            group.sort_values(

                "image_path",

                kind="stable"

            ).iloc[0].to_dict()

        )

        representative["exact_group_size"] = len(group)

        representative["asana_conflict"] = asana_conflict

        representative["correctness_conflict"] = (
            correctness_conflict
        )

        representative["step_conflict"] = step_conflict

        representative["all_asana_labels"] = (
            " | ".join(asanas)
        )

        representative["all_correctness_labels"] = (
            " | ".join(correctness)
        )

        representative["all_step_labels"] = (
            " | ".join(str(step) for step in steps)
        )

        # Do not assign arbitrary labels to ambiguous images.

        if asana_conflict:

            representative["asana_name"] = None

        if correctness_conflict:

            representative["correctness"] = None

        if step_conflict or group["step_number"].isna().any():

            representative["step_number"] = None

        asana_eligible = len(asanas) == 1

        correctness_eligible = len(correctness) == 1

        conditioned_eligible = (

            asana_eligible

            and correctness_eligible

        )

        step_eligible = (

            conditioned_eligible

            and len(steps) == 1

            and not group["step_number"].isna().any()

        )

        if asana_eligible:

            asana_records.append(
                representative.copy()
            )

        if correctness_eligible:

            correctness_records.append(
                representative.copy()
            )

        if conditioned_eligible:

            conditioned_records.append(
                representative.copy()
            )

        if step_eligible:

            step_records.append(
                representative.copy()
            )

        decisions.append({

            "sha256": file_hash,

            "original_image_count": len(group),

            "redundant_copies": len(group) - 1,

            "representative_path":
                representative["image_path"],

            "asana_conflict": asana_conflict,

            "correctness_conflict":
                correctness_conflict,

            "step_conflict": step_conflict,

            "asana_labels": " | ".join(asanas),

            "correctness_labels":
                " | ".join(correctness),

            "step_labels":
                " | ".join(str(step) for step in steps),

            "asana_eligible": asana_eligible,

            "correctness_eligible":
                correctness_eligible,

            "conditioned_eligible":
                conditioned_eligible,

            "step_eligible": step_eligible

        })

    return {

        "asana": pd.DataFrame(asana_records),

        "correctness": pd.DataFrame(correctness_records),

        "conditioned": pd.DataFrame(conditioned_records),

        "step": pd.DataFrame(step_records),

        "decisions": pd.DataFrame(decisions)

    }


# ==================================================
# SAVE CLEANED MANIFESTS
# ==================================================

def save_manifests(results):

    manifests = {

        "asana": ASANA_MANIFEST_PATH,

        "correctness": CORRECTNESS_MANIFEST_PATH,

        "conditioned":
            CONDITIONED_CORRECTNESS_MANIFEST_PATH,

        "step": STEP_MANIFEST_PATH

    }

    for task, path in manifests.items():

        manifest = results[task].copy()

        if manifest.empty:

            raise ValueError(
                f"No eligible samples for {task}"
            )

        if manifest["sha256"].duplicated().any():

            raise ValueError(
                f"Duplicate SHA-256 hashes in {task}"
            )

        # Rebuild combined labels using resolved values.

        manifest["combined_class"] = None

        mask = (

            manifest["asana_name"].notna()

            &

            manifest["correctness"].notna()

        )

        manifest.loc[mask, "combined_class"] = (

            manifest.loc[mask, "asana_name"]

            + "_"

            + manifest.loc[mask, "correctness"]

        )

        manifest.to_csv(
            path,
            index=False
        )

        results[task] = manifest

        print(f"{task}: {len(manifest)} images")

    results["decisions"].to_csv(

        CLEANING_DECISIONS_PATH,

        index=False

    )


# ==================================================
# CLEANED CLASS DISTRIBUTION
# ==================================================

def generate_class_distribution(results):

    records = []

    task_columns = {

        "asana": ["asana_name"],

        "correctness": ["correctness"],

        "conditioned": [
            "asana_name",
            "correctness"
        ],

        "step": [
            "asana_name",
            "correctness",
            "step_number"
        ]

    }

    for task, columns in task_columns.items():

        manifest = results[task]

        distribution = (

            manifest.groupby(

                columns,

                dropna=False

            ).size()

            .reset_index(name="image_count")

        )

        for _, row in distribution.iterrows():

            label = " | ".join(

                str(row[col])

                for col in columns

            )

            records.append({

                "task": task,

                "class_label": label,

                "image_count":
                    int(row["image_count"]),

                "percentage": round(

                    row["image_count"]
                    / len(manifest) * 100,

                    4

                )

            })

    distribution_df = pd.DataFrame(records)

    distribution_df.to_csv(

        CLEANED_CLASS_DISTRIBUTION_PATH,

        index=False

    )

    return distribution_df


# ==================================================
# GENERATE CLEANING SUMMARY
# ==================================================

def generate_summary(raw_df, valid_df, results):

    decisions = results["decisions"]

    summary = {

        "original_images": int(len(raw_df)),

        "valid_labeled_images": int(len(valid_df)),

        "invalid_records_excluded":
            int(len(raw_df) - len(valid_df)),

        "unique_exact_images":
            int(valid_df["sha256"].nunique()),

        "redundant_exact_copies":
            int(decisions["redundant_copies"].sum()),

        "asana_conflict_groups":
            int(decisions["asana_conflict"].sum()),

        "correctness_conflict_groups":
            int(decisions["correctness_conflict"].sum()),

        "step_conflict_groups":
            int(decisions["step_conflict"].sum()),

        "asana_manifest_images":
            int(len(results["asana"])),

        "correctness_manifest_images":
            int(len(results["correctness"])),

        "conditioned_correctness_manifest_images":
            int(len(results["conditioned"])),

        "step_manifest_images":
            int(len(results["step"])),

        "asana_classes": int(

            results["asana"]["asana_name"].nunique()

        ),

        "conditioned_classes": int(

            results["conditioned"][
                "combined_class"
            ].nunique()

        ),

        "raw_images_physically_deleted": 0,

        "raw_images_physically_modified": 0

    }

    with open(

        CLEANING_SUMMARY_PATH,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 70)

    print("DATASET CLEANING SUMMARY")

    print("=" * 70)

    for key, value in summary.items():

        print(f"{key:45}: {value}")

    return summary


# ==================================================
# MAIN FUNCTION
# ==================================================

def main():

    create_directories()

    CLEANED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)

    print("INDIAN YOGA POSTURE DETECTION")

    print("PHASE 4: DATASET CLEANING")

    print("=" * 70)

    raw_df = load_dataset()

    valid_df = filter_invalid_records(raw_df)

    results = clean_dataset(valid_df)

    save_manifests(results)

    generate_class_distribution(results)

    generate_summary(

        raw_df,

        valid_df,

        results

    )

    print("\nDataset cleaning completed successfully.")

    print("Cleaned manifests:", CLEANED_DATA_DIR)


if __name__ == "__main__":

    main()
