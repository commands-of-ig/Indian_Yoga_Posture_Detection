
import hashlib
import json
import re

import pandas as pd

from PIL import Image
from tqdm import tqdm

from config import (
    PROJECT_ROOT,
    IMAGE_DIR,
    IMAGE_EXTENSIONS,
    ASANA_CLASSES,
    EXPECTED_COUNTS,
    EXPECTED_TOTAL_IMAGES,
    MANIFEST_PATH,
    COUNT_COMPARISON_PATH,
    ISSUES_PATH,
    AUDIT_SUMMARY_PATH,
    create_directories
)


# ==================================================
# EXTRACT LABELS FROM FOLDER STRUCTURE
# ==================================================

def extract_labels(image_path):

    relative_path = image_path.relative_to(IMAGE_DIR)

    parts = relative_path.parts

    asana = parts[0] if len(parts) > 1 else None

    folder_text = " ".join(parts[1:-1])

    correctness_matches = set(
        re.findall(
            r"\b(Right|Wrong)\b",
            folder_text,
            flags=re.IGNORECASE
        )
    )

    correctness_matches = {
        label.capitalize()
        for label in correctness_matches
    }

    correctness = None

    if len(correctness_matches) == 1:
        correctness = correctness_matches.pop()

    step_matches = re.findall(
        r"\bStep\s*(\d+)\b",
        folder_text,
        flags=re.IGNORECASE
    )

    step_number = (
        int(step_matches[-1])
        if step_matches
        else None
    )

    return asana, correctness, step_number


# ==================================================
# GENERATE SHA-256 HASH
# ==================================================

def calculate_hash(image_path):

    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


# ==================================================
# VERIFY IMAGE INTEGRITY
# ==================================================

def verify_image(image_path):

    try:

        with Image.open(image_path) as image:

            width, height = image.size
            image_format = image.format
            image_mode = image.mode

            image.verify()

        # Reopen and decode the actual pixel data
        with Image.open(image_path) as image:
            image.load()

        return {
            "width": width,
            "height": height,
            "format": image_format,
            "mode": image_mode,
            "is_valid": True,
            "error": ""
        }

    except Exception as error:

        return {
            "width": None,
            "height": None,
            "format": None,
            "mode": None,
            "is_valid": False,
            "error": str(error)
        }


# ==================================================
# MAIN DATASET AUDIT
# ==================================================

def audit_dataset():

    create_directories()

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Dataset not found: {IMAGE_DIR}"
        )

    print("=" * 70)
    print("INDIAN YOGA POSTURE DETECTION")
    print("DATASET INTEGRITY AUDIT")
    print("=" * 70)

    image_paths = sorted([
        path
        for path in IMAGE_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ])

    print(f"\nDiscovered images: {len(image_paths)}")

    if not image_paths:
        raise RuntimeError("No images found.")

    records = []
    issues = []

    # ----------------------------------------------
    # Inspect every image
    # ----------------------------------------------

    for index, image_path in enumerate(
        tqdm(image_paths, desc="Auditing images"),
        start=1
    ):

        asana, correctness, step_number = (
            extract_labels(image_path)
        )

        relative_path = image_path.relative_to(
            PROJECT_ROOT
        ).as_posix()

        image_info = verify_image(image_path)

        file_hash = None
        file_size = None

        try:

            file_hash = calculate_hash(image_path)
            file_size = image_path.stat().st_size

        except OSError as error:

            issues.append({
                "image_path": relative_path,
                "issue_type": "FileReadError",
                "description": str(error)
            })

        valid_label = (
            asana in ASANA_CLASSES
            and correctness in ["Right", "Wrong"]
        )

        if not image_info["is_valid"]:

            issues.append({
                "image_path": relative_path,
                "issue_type": "CorruptedImage",
                "description": image_info["error"]
            })

        if not valid_label:

            issues.append({
                "image_path": relative_path,
                "issue_type": "InvalidLabel",
                "description": (
                    f"Asana={asana}, "
                    f"Correctness={correctness}"
                )
            })

        if step_number is None:

            issues.append({
                "image_path": relative_path,
                "issue_type": "MissingStep",
                "description": "Step number not found"
            })

        combined_label = (
            f"{asana}_{correctness}"
            if valid_label
            else None
        )

        records.append({
            "image_id": f"IMG_{index:05d}",
            "image_path": relative_path,
            "file_name": image_path.name,
            "asana_name": asana,
            "correctness": correctness,
            "step_number": step_number,
            "combined_label": combined_label,
            "width": image_info["width"],
            "height": image_info["height"],
            "image_format": image_info["format"],
            "image_mode": image_info["mode"],
            "file_size_bytes": file_size,
            "sha256": file_hash,
            "is_valid": image_info["is_valid"],
            "valid_label": valid_label,
            "error": image_info["error"]
        })

    df = pd.DataFrame(records)

    # ----------------------------------------------
    # Detect exact duplicates
    # ----------------------------------------------

    df["is_duplicate"] = False
    df["has_label_conflict"] = False

    hashed_df = df[df["sha256"].notna()]

    duplicate_groups = hashed_df.groupby("sha256")

    for file_hash, group in duplicate_groups:

        if len(group) <= 1:
            continue

        df.loc[group.index, "is_duplicate"] = True

        for _, row in group.iterrows():

            issues.append({
                "image_path": row["image_path"],
                "issue_type": "ExactDuplicate",
                "description": (
                    f"Hash group contains "
                    f"{len(group)} images"
                )
            })

        labels = group[
            [
                "asana_name",
                "correctness",
                "step_number"
            ]
        ].drop_duplicates()

        if len(labels) > 1:

            df.loc[
                group.index,
                "has_label_conflict"
            ] = True

            for _, row in group.iterrows():

                issues.append({
                    "image_path": row["image_path"],
                    "issue_type": "ConflictingLabels",
                    "description": (
                        "Identical file has different "
                        "asana, correctness or step labels"
                    )
                })

    # ----------------------------------------------
    # Mark eligible samples
    # ----------------------------------------------

    df["eligible_for_training"] = (
        df["is_valid"]
        & df["valid_label"]
        & df["sha256"].notna()
        & ~df["has_label_conflict"]
    )

    # Exact duplicates with matching labels will
    # be deduplicated during dataset cleaning.

    # ----------------------------------------------
    # Compare actual and expected image counts
    # ----------------------------------------------

    comparison_records = []

    for asana in ASANA_CLASSES:

        for correctness in ["Right", "Wrong"]:

            actual = int(
                (
                    (df["asana_name"] == asana)
                    & (
                        df["correctness"]
                        == correctness
                    )
                ).sum()
            )

            expected = EXPECTED_COUNTS[
                asana
            ][correctness]

            comparison_records.append({
                "asana_name": asana,
                "correctness": correctness,
                "expected_count": expected,
                "actual_count": actual,
                "difference": actual - expected
            })

    comparison_df = pd.DataFrame(
        comparison_records
    )

    issues_df = pd.DataFrame(
        issues,
        columns=[
            "image_path",
            "issue_type",
            "description"
        ]
    )

    # ----------------------------------------------
    # Generate audit summary
    # ----------------------------------------------

    summary = {
        "expected_images": EXPECTED_TOTAL_IMAGES,

        "total_images": int(len(df)),

        "valid_images": int(
            df["is_valid"].sum()
        ),

        "corrupted_images": int(
            (~df["is_valid"]).sum()
        ),

        "right_images": int(
            (df["correctness"] == "Right").sum()
        ),

        "wrong_images": int(
            (df["correctness"] == "Wrong").sum()
        ),

        "invalid_labels": int(
            (~df["valid_label"]).sum()
        ),

        "missing_step_numbers": int(
            df["step_number"].isna().sum()
        ),

        "duplicate_group_members": int(
            df["is_duplicate"].sum()
        ),

        "redundant_exact_copies": int(
            hashed_df["sha256"].duplicated().sum()
        ),

        "conflicting_label_images": int(
            df["has_label_conflict"].sum()
        ),

        "eligible_before_deduplication": int(
            df["eligible_for_training"].sum()
        ),

        "asana_classes": int(
            df.loc[
                df["valid_label"],
                "asana_name"
            ].nunique()
        ),

        "combined_classes": int(
            df["combined_label"].nunique()
        ),

        "total_reported_issues": int(
            len(issues_df)
        )
    }

    # ----------------------------------------------
    # Save all reports
    # ----------------------------------------------

    df.to_csv(
        MANIFEST_PATH,
        index=False
    )

    comparison_df.to_csv(
        COUNT_COMPARISON_PATH,
        index=False
    )

    issues_df.to_csv(
        ISSUES_PATH,
        index=False
    )

    with open(
        AUDIT_SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # ----------------------------------------------
    # Display results
    # ----------------------------------------------

    print("\n" + "=" * 70)
    print("AUDIT SUMMARY")
    print("=" * 70)

    for key, value in summary.items():
        print(f"{key:35}: {value}")

    print("\nGENERATED FILES")

    print(MANIFEST_PATH)
    print(COUNT_COMPARISON_PATH)
    print(ISSUES_PATH)
    print(AUDIT_SUMMARY_PATH)

    print("\nDataset audit completed successfully.")


if __name__ == "__main__":
    audit_dataset()
