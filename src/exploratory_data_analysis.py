
import json

import cv2
import imagehash
import numpy as np
import pandas as pd

from PIL import Image
from tqdm import tqdm

from config import (
    PROJECT_ROOT,
    MANIFEST_PATH,
    REPORTS_DIR,
    ASANA_CLASSES,
    EDA_FIGURES_DIR,
    EDA_SUMMARY_PATH,
    CLASS_IMBALANCE_PATH,
    STEP_DISTRIBUTION_PATH,
    IMAGE_RESOLUTION_PATH,
    IMAGE_QUALITY_PATH,
    IMAGE_QUALITY_SUMMARY_PATH,
    PERCEPTUAL_HASH_GROUPS_PATH,
    QUALITY_ANALYSIS_SIZE,
    DARK_IMAGE_THRESHOLD,
    BRIGHT_IMAGE_THRESHOLD,
    LOW_CONTRAST_THRESHOLD,
    BLUR_THRESHOLD,
    PHASH_SIZE,
    create_directories
)


# ==================================================
# LOAD DATASET
# ==================================================

def load_dataset():

    if not MANIFEST_PATH.exists():

        raise FileNotFoundError(
            "Dataset manifest not found. "
            "Run dataset_audit.py first."
        )

    df = pd.read_csv(MANIFEST_PATH)

    print(f"Total dataset records: {len(df)}")

    return df


# ==================================================
# CLASS IMBALANCE ANALYSIS
# ==================================================

def analyze_class_imbalance(df):

    distribution = pd.crosstab(
        df["asana_name"],
        df["correctness"]
    ).reindex(
        index=ASANA_CLASSES,
        columns=["Right", "Wrong"],
        fill_value=0
    )

    distribution["Total"] = (
        distribution["Right"]
        + distribution["Wrong"]
    )

    distribution["Percentage"] = (
        distribution["Total"]
        / distribution["Total"].sum()
        * 100
    )

    distribution["Right_Percentage"] = (
        distribution["Right"]
        / distribution["Total"].replace(0, np.nan)
        * 100
    )

    distribution["Wrong_Percentage"] = (
        distribution["Wrong"]
        / distribution["Total"].replace(0, np.nan)
        * 100
    )

    distribution = distribution.reset_index()

    distribution.to_csv(
        CLASS_IMBALANCE_PATH,
        index=False
    )

    print("\nCLASS DISTRIBUTION")

    print(
        distribution.round(2).to_string(
            index=False
        )
    )

    return distribution


# ==================================================
# POSTURE STEP ANALYSIS
# ==================================================

def analyze_step_distribution(df):

    step_distribution = (
        df.groupby(
            [
                "asana_name",
                "correctness",
                "step_number"
            ],
            dropna=False
        )
        .size()
        .reset_index(name="image_count")
    )

    step_distribution.to_csv(
        STEP_DISTRIBUTION_PATH,
        index=False
    )

    print(
        "\nTotal asana-correctness-step combinations:",
        len(step_distribution)
    )

    return step_distribution


# ==================================================
# IMAGE RESOLUTION ANALYSIS
# ==================================================

def analyze_image_resolution(df):

    valid = df[df["is_valid"] == True].copy()

    valid["aspect_ratio"] = (
        valid["width"]
        / valid["height"]
    )

    resolution_report = (
        valid.groupby(
            ["width", "height"]
        )
        .size()
        .reset_index(name="image_count")
        .sort_values(
            "image_count",
            ascending=False
        )
    )

    resolution_report["percentage"] = (
        resolution_report["image_count"]
        / len(valid)
        * 100
    )

    resolution_report.to_csv(
        IMAGE_RESOLUTION_PATH,
        index=False
    )

    print("\nIMAGE RESOLUTION DISTRIBUTION")

    print(
        resolution_report.head(10).to_string(
            index=False
        )
    )

    return resolution_report


# ==================================================
# EXTRACT IMAGE QUALITY FEATURES
# ==================================================

def extract_image_quality(image_path):

    try:

        with Image.open(image_path) as image:

            rgb_image = image.convert("RGB")

            width, height = rgb_image.size

            phash = str(
                imagehash.phash(
                    rgb_image,
                    hash_size=PHASH_SIZE
                )
            )

            # Preserve aspect ratio while resizing
            # the longest side to 256 pixels.

            scale = (
                QUALITY_ANALYSIS_SIZE
                / max(width, height)
            )

            new_width = max(
                1, round(width * scale)
            )

            new_height = max(
                1, round(height * scale)
            )

            resized = rgb_image.resize(
                (new_width, new_height),
                Image.Resampling.LANCZOS
            )

            image_array = np.array(resized)

        gray = cv2.cvtColor(
            image_array,
            cv2.COLOR_RGB2GRAY
        )

        brightness = float(
            np.mean(gray)
        )

        contrast = float(
            np.std(gray)
        )

        sharpness = float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F
            ).var()
        )

        aspect_ratio = float(
            width / height
        )

        return {

            "brightness": brightness,

            "contrast": contrast,

            "sharpness": sharpness,

            "aspect_ratio": aspect_ratio,

            "perceptual_hash": phash,

            "potentially_dark": (
                brightness < DARK_IMAGE_THRESHOLD
            ),

            "potentially_bright": (
                brightness > BRIGHT_IMAGE_THRESHOLD
            ),

            "potentially_low_contrast": (
                contrast < LOW_CONTRAST_THRESHOLD
            ),

            "potentially_blurred": (
                sharpness < BLUR_THRESHOLD
            ),

            "quality_extraction_success": True,

            "quality_error": ""

        }

    except Exception as error:

        return {

            "brightness": np.nan,

            "contrast": np.nan,

            "sharpness": np.nan,

            "aspect_ratio": np.nan,

            "perceptual_hash": None,

            "potentially_dark": None,

            "potentially_bright": None,

            "potentially_low_contrast": None,

            "potentially_blurred": None,

            "quality_extraction_success": False,

            "quality_error": str(error)

        }


# ==================================================
# ANALYZE IMAGE QUALITY
# ==================================================

def analyze_image_quality(df):

    valid = df[
        df["is_valid"] == True
    ].copy()

    records = []

    # Analyze each exact image only once.
    # Reuse its features for byte-identical copies.

    feature_cache = {}

    for _, row in tqdm(

        valid.iterrows(),

        total=len(valid),

        desc="Analyzing image quality"

    ):

        image_path = (
            PROJECT_ROOT / row["image_path"]
        )

        file_hash = row["sha256"]

        if (
            pd.notna(file_hash)
            and file_hash in feature_cache
        ):

            features = feature_cache[file_hash]

        else:

            features = extract_image_quality(
                image_path
            )

            if (
                pd.notna(file_hash)
                and features["quality_extraction_success"]
            ):

                feature_cache[file_hash] = features

        records.append({

            "image_id": row["image_id"],

            "image_path": row["image_path"],

            "asana_name": row["asana_name"],

            "correctness": row["correctness"],

            "step_number": row["step_number"],

            "sha256": file_hash,

            **features

        })

    quality_df = pd.DataFrame(records)

    quality_df.to_csv(
        IMAGE_QUALITY_PATH,
        index=False
    )

    print(
        "\nUnique image hashes processed:",
        len(feature_cache)
    )

    return quality_df


# ==================================================
# IMAGE QUALITY STATISTICS
# ==================================================

def generate_quality_summary(quality_df):

    successful = quality_df[
        quality_df["quality_extraction_success"]
        == True
    ]

    # Statistics based on unique exact images.

    unique_images = successful.drop_duplicates(
        subset=["sha256"]
    )

    quality_summary = unique_images[
        [
            "brightness",
            "contrast",
            "sharpness",
            "aspect_ratio"
        ]
    ].describe().transpose()

    quality_summary.to_csv(
        IMAGE_QUALITY_SUMMARY_PATH
    )

    print("\nIMAGE QUALITY STATISTICS")

    print(
        quality_summary.round(3).to_string()
    )

    return quality_summary


# ==================================================
# PERCEPTUAL HASH GROUP ANALYSIS
# ==================================================

def analyze_perceptual_hashes(quality_df):

    valid = quality_df[
        quality_df["quality_extraction_success"]
        == True
    ].copy()

    valid = valid.dropna(
        subset=["perceptual_hash", "sha256"]
    )

    records = []

    for phash, group in valid.groupby(
        "perceptual_hash"
    ):

        unique_exact_images = (
            group["sha256"].nunique()
        )

        # Ignore groups containing only
        # byte-identical copies.

        if unique_exact_images <= 1:
            continue

        records.append({

            "perceptual_hash": phash,

            "image_count": len(group),

            "unique_exact_images":
                unique_exact_images,

            "asana_count":
                group["asana_name"].nunique(),

            "correctness_count":
                group["correctness"].nunique(),

            "asana_labels": " | ".join(
                sorted(
                    group["asana_name"]
                    .dropna()
                    .unique()
                )
            ),

            "correctness_labels": " | ".join(
                sorted(
                    group["correctness"]
                    .dropna()
                    .unique()
                )
            ),

            "sample_path":
                group.iloc[0]["image_path"]

        })

    hash_df = pd.DataFrame(

        records,

        columns=[

            "perceptual_hash",

            "image_count",

            "unique_exact_images",

            "asana_count",

            "correctness_count",

            "asana_labels",

            "correctness_labels",

            "sample_path"

        ]

    )

    hash_df = hash_df.sort_values(

        "unique_exact_images",

        ascending=False

    )

    hash_df.to_csv(

        PERCEPTUAL_HASH_GROUPS_PATH,

        index=False

    )

    print(
        "\nMatching perceptual hash groups:",
        len(hash_df)
    )

    return hash_df


# ==================================================
# GENERATE EDA SUMMARY
# ==================================================

def generate_eda_summary(
    df,
    class_df,
    step_df,
    resolution_df,
    quality_df,
    hash_df
):

    successful = quality_df[
        quality_df["quality_extraction_success"]
        == True
    ]

    unique_quality = successful.drop_duplicates(
        subset=["sha256"]
    )

    largest = class_df.loc[
        class_df["Total"].idxmax()
    ]

    smallest = class_df.loc[
        class_df["Total"].idxmin()
    ]

    summary = {

        "total_images": int(len(df)),

        "valid_images": int(
            df["is_valid"].sum()
        ),

        "asana_classes": int(
            df["asana_name"].nunique()
        ),

        "right_images": int(
            (df["correctness"] == "Right").sum()
        ),

        "wrong_images": int(
            (df["correctness"] == "Wrong").sum()
        ),

        "unique_exact_images": int(
            df["sha256"].nunique()
        ),

        "largest_class": str(
            largest["asana_name"]
        ),

        "largest_class_count": int(
            largest["Total"]
        ),

        "smallest_class": str(
            smallest["asana_name"]
        ),

        "smallest_class_count": int(
            smallest["Total"]
        ),

        "class_imbalance_ratio": round(
            float(
                largest["Total"]
                / smallest["Total"]
            ),
            3
        ) if smallest["Total"] > 0 else None,

        "step_combinations": int(
            len(step_df)
        ),

        "unique_resolutions": int(
            len(resolution_df)
        ),

        "quality_analyzed_images": int(
            len(successful)
        ),

        "unique_quality_analyzed_images": int(
            len(unique_quality)
        ),

        "quality_extraction_failures": int(
            len(quality_df) - len(successful)
        ),

        "potentially_dark_unique_images": int(
            unique_quality["potentially_dark"].sum()
        ),

        "potentially_bright_unique_images": int(
            unique_quality["potentially_bright"].sum()
        ),

        "potentially_low_contrast_unique_images": int(
            unique_quality[
                "potentially_low_contrast"
            ].sum()
        ),

        "potentially_blurred_unique_images": int(
            unique_quality["potentially_blurred"].sum()
        ),

        "matching_perceptual_hash_groups": int(
            len(hash_df)
        ),

        "unique_images_in_matching_phash_groups": int(
            hash_df["unique_exact_images"].sum()
        )

    }

    with open(

        EDA_SUMMARY_PATH,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            summary,

            file,

            indent=4,

            allow_nan=False

        )

    print("\n" + "=" * 70)

    print("FINAL EDA SUMMARY")

    print("=" * 70)

    for key, value in summary.items():

        print(f"{key:45}: {value}")

    return summary


# ==================================================
# MAIN FUNCTION
# ==================================================

def main():

    create_directories()

    EDA_FIGURES_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    print("=" * 70)

    print("INDIAN YOGA POSTURE DETECTION")

    print("PHASE 3: EXPLORATORY DATA ANALYSIS")

    print("=" * 70)

    df = load_dataset()

    class_df = analyze_class_imbalance(df)

    step_df = analyze_step_distribution(df)

    resolution_df = analyze_image_resolution(df)

    quality_df = analyze_image_quality(df)

    generate_quality_summary(quality_df)

    hash_df = analyze_perceptual_hashes(
        quality_df
    )

    generate_eda_summary(

        df,

        class_df,

        step_df,

        resolution_df,

        quality_df,

        hash_df

    )

    print("\nEDA completed successfully.")

    print("\nReports saved in:")

    print(REPORTS_DIR)


if __name__ == "__main__":

    main()
