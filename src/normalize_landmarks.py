"""
Phase 7.8: Complete Normalized Dataset Generation

Objectives:
1. Load all baseline image and world landmarks.
2. Verify the frozen normalization policy.
3. Preserve original image identifiers and splits.
4. Apply the validated LandmarkNormalizer.
5. Preserve confidence attributes and reliability masks.
6. Generate permanent normalized datasets.
7. Generate separate partition datasets.
8. Verify serialized dataset integrity.

No preprocessing parameters are fitted.
No recovered landmarks are merged.
No missing-value imputation is performed.
No original images or baseline landmarks are modified.
"""

import json
import hashlib

import numpy as np
import pandas as pd

from tqdm import tqdm

from landmark_normalizer import LandmarkNormalizer

from validate_hip_translation import verify_policy

from validate_reliability_masks import (
    verify_masks
)

from config import (
    DATA_DIR,
    REPORTS_DIR,
    NORMALIZATION_DATA_DIR,
    POSE_LANDMARK_NAMES,
    BASELINE_IMAGE_LANDMARK_PATH,
    BASELINE_WORLD_LANDMARK_PATH,
    RELIABILITY_MASK_SUMMARY_PATH,
    NORMALIZATION_POLICY_FREEZE_SUMMARY_PATH,
    NORMALIZED_IMAGE_LANDMARK_PATH,
    NORMALIZED_WORLD_LANDMARK_PATH,
    NORMALIZATION_METADATA_PATH,
    NORMALIZATION_GENERATION_SUMMARY_PATH,
    NORMALIZATION_FEATURE_SCHEMA_PATH,
    NORMALIZATION_SPLIT_DATA_DIR,
    NORMALIZATION_EXPECTED_SPLIT_COUNTS,
    NORMALIZATION_EXPECTED_TOTAL_IMAGES
)


# ============================================================
# 1. CONSTANTS
# ============================================================

ATTRIBUTES = [
    "x",
    "y",
    "z",
    "visibility",
    "presence"
]

IDENTIFIER_COLUMNS = [
    "sha256",
    "similarity_group_id",
    "split"
]

MASTER_SPLIT_PATH = (
    DATA_DIR /
    "splits" /
    "master_split_assignment.csv"
)

FINAL_POLICY_PATH = (
    REPORTS_DIR /
    "final_normalization_policy.json"
)

TOLERANCE = 1e-8


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def read_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def calculate_file_hash(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


def save_csv(dataframe, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    dataframe.to_csv(
        temporary_path,
        index=False,
        na_rep="NaN",
        float_format="%.17g"
    )

    temporary_path.replace(path)


def save_json(data, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary_path.write_text(

        json.dumps(
            data,
            indent=4,
            allow_nan=False
        ),

        encoding="utf-8"
    )

    temporary_path.replace(path)


# ============================================================
# 3. VERIFY PREREQUISITES
# ============================================================

def verify_prerequisites():

    verify_policy()

    mask_summary = read_json(
        RELIABILITY_MASK_SUMMARY_PATH
    )

    policy_summary = read_json(
        NORMALIZATION_POLICY_FREEZE_SUMMARY_PATH
    )

    assert mask_summary[
        "reliability_mask_validation_passed"
    ]

    assert mask_summary[
        "ready_for_normalized_dataset_generation"
    ]

    assert mask_summary[
        "synthetic_tests_passed"
    ] == 30

    assert mask_summary[
        "source_availability_matches_frozen_policy"
    ]

    assert policy_summary[
        "normalization_configuration_frozen"
    ]

    assert policy_summary[
        "primary_dataset_images"
    ] == NORMALIZATION_EXPECTED_TOTAL_IMAGES

    assert mask_summary[
        "validation_feature_values_analyzed"
    ] == 0

    assert mask_summary[
        "test_feature_values_analyzed"
    ] == 0

    actual_policy_hash = calculate_file_hash(
        FINAL_POLICY_PATH
    )

    assert actual_policy_hash == policy_summary[
        "final_policy_sha256"
    ]

    print(
        "Prerequisite verification: PASSED"
    )

    print(
        "Frozen policy integrity: PASSED"
    )

    return mask_summary, policy_summary


# ============================================================
# 4. BASELINE FEATURE SCHEMA
# ============================================================

def get_baseline_columns(prefix):

    return [

        f"{prefix}_{landmark}_{attribute}"

        for landmark in POSE_LANDMARK_NAMES

        for attribute in ATTRIBUTES
    ]


def get_normalized_columns():

    return [

        f"norm_{landmark}_{attribute}"

        for landmark in POSE_LANDMARK_NAMES

        for attribute in ATTRIBUTES
    ]


def get_reliability_columns():

    return [

        f"reliable_{landmark}"

        for landmark in POSE_LANDMARK_NAMES
    ]


def get_coordinate_mask_columns():

    return [

        f"available_{landmark}"

        for landmark in POSE_LANDMARK_NAMES
    ]


# ============================================================
# 5. LOAD ALL BASELINE LANDMARKS
# ============================================================

def load_all_landmarks():

    image_df = pd.read_csv(

        BASELINE_IMAGE_LANDMARK_PATH,

        dtype={"sha256": str},

        float_precision="round_trip"
    )

    world_df = pd.read_csv(

        BASELINE_WORLD_LANDMARK_PATH,

        dtype={"sha256": str},

        float_precision="round_trip"
    )

    assert image_df["sha256"].is_unique

    assert world_df["sha256"].is_unique

    assert len(image_df) == (
        NORMALIZATION_EXPECTED_TOTAL_IMAGES
    )

    assert len(world_df) == len(image_df)

    assert set(image_df["sha256"]) == set(
        world_df["sha256"]
    )

    # Establish deterministic ordering.

    image_df = image_df.sort_values(

        "sha256"

    ).reset_index(drop=True)

    world_df = world_df.set_index(

        "sha256"

    ).loc[

        image_df["sha256"]

    ].reset_index()

    # Verify identifier alignment.

    for column in IDENTIFIER_COLUMNS:

        assert image_df[column].notna().all()

        assert world_df[column].notna().all()

        assert np.array_equal(

            image_df[column].to_numpy(),

            world_df[column].to_numpy()
        ), f"Mismatch in {column}"

    # Verify original split distribution.

    split_counts = {

        str(key): int(value)

        for key, value in image_df[
            "split"
        ].value_counts().items()
    }

    assert split_counts == (
        NORMALIZATION_EXPECTED_SPLIT_COUNTS
    )

    # Verify master split assignments.

    master = pd.read_csv(

        MASTER_SPLIT_PATH,

        dtype={"sha256": str},

        usecols=IDENTIFIER_COLUMNS
    )

    assert master["sha256"].is_unique

    comparison = image_df[
        IDENTIFIER_COLUMNS
    ].merge(

        master,

        on="sha256",

        how="left",

        validate="one_to_one",

        suffixes=("_baseline", "_master")
    )

    assert len(comparison) == len(image_df)

    assert comparison[
        "split_master"
    ].notna().all()

    assert comparison[
        "split_baseline"
    ].eq(

        comparison["split_master"]

    ).all()

    assert comparison[
        "similarity_group_id_baseline"
    ].eq(

        comparison[
            "similarity_group_id_master"
        ]

    ).all()

    # Verify similarity group isolation.

    group_split_counts = image_df.groupby(

        "similarity_group_id"

    )["split"].nunique()

    assert group_split_counts.max() == 1

    # Verify image dimensions.

    dimensions = image_df[
        ["width", "height"]
    ].to_numpy(dtype=np.float64)

    assert np.isfinite(dimensions).all()

    assert (dimensions > 0).all()

    # Extract features by explicit names.

    image_columns = get_baseline_columns(
        "lm"
    )

    world_columns = get_baseline_columns(
        "world"
    )

    assert set(image_columns).issubset(
        image_df.columns
    )

    assert set(world_columns).issubset(
        world_df.columns
    )

    image_array = image_df[

        image_columns

    ].to_numpy(

        dtype=np.float64

    ).reshape(-1, 33, 5)

    world_array = world_df[

        world_columns

    ].to_numpy(

        dtype=np.float64

    ).reshape(-1, 33, 5)

    assert image_array.shape == (
        len(image_df), 33, 5
    )

    assert world_array.shape == (
        len(image_df), 33, 5
    )

    print("\nBASELINE DATASET")

    print("Total images:", len(image_df))

    print("Image array:", image_array.shape)

    print("World array:", world_array.shape)

    print("\nOriginal split distribution:")

    for split, count in split_counts.items():

        print(f"{split:15s}: {count}")

    print(
        "\nMaster split verification: PASSED"
    )

    print(
        "Similarity group isolation: PASSED"
    )

    return image_df, image_array, world_array


# ============================================================
# 6. NORMALIZE ALL REPRESENTATIONS
# ============================================================

def normalize_all_landmarks(
    normalizer,
    image_df,
    image_array,
    world_array
):

    total = len(image_df)

    normalized_image = np.full(

        (total, 33, 5),

        np.nan,

        dtype=np.float64
    )

    normalized_world = np.full(

        (total, 33, 5),

        np.nan,

        dtype=np.float64
    )

    image_reliability = np.zeros(

        (total, 33),

        dtype=bool
    )

    world_reliability = np.zeros(

        (total, 33),

        dtype=bool
    )

    image_coordinate_mask = np.zeros(

        (total, 33),

        dtype=bool
    )

    world_coordinate_mask = np.zeros(

        (total, 33),

        dtype=bool
    )

    metadata_records = []

    for index in tqdm(

        range(total),

        desc="Generating normalized landmarks"
    ):

        row = image_df.iloc[index]

        width = float(row["width"])

        height = float(row["height"])

        original_image = image_array[index]

        original_world = world_array[index]

        image_result = normalizer.normalize_image(

            original_image,

            width,

            height
        )

        world_result = normalizer.normalize_world(

            original_world
        )

        # Independently verify the frozen
        # transformation for every representation.

        verify_masks(

            original_image,

            image_result,

            "image",

            width,

            height
        )

        verify_masks(

            original_world,

            world_result,

            "world"
        )

        normalized_image[index] = image_result[
            "landmarks"
        ]

        normalized_world[index] = world_result[
            "landmarks"
        ]

        image_reliability[index] = image_result[
            "reliability_mask"
        ]

        world_reliability[index] = world_result[
            "reliability_mask"
        ]

        image_coordinate_mask[index] = image_result[
            "coordinate_mask"
        ]

        world_coordinate_mask[index] = world_result[
            "coordinate_mask"
        ]

        image_valid = bool(

            image_result["normalization_valid"]
        )

        world_valid = bool(

            world_result["normalization_valid"]
        )

        if image_valid and world_valid:

            availability = "both"

        elif image_valid:

            availability = "image_only"

        elif world_valid:

            availability = "world_only"

        else:

            availability = "neither"

        metadata_records.append({

            "sha256": row["sha256"],

            "image_path": row["image_path"],

            "similarity_group_id":
                row["similarity_group_id"],

            "split": row["split"],

            "width": int(width),

            "height": int(height),

            "landmark_source":
                "baseline_mediapipe_full",

            "image_normalization_valid":
                image_valid,

            "world_normalization_valid":
                world_valid,

            "source_availability":
                availability,

            "image_normalization_reason":
                str(image_result["reason"]),

            "world_normalization_reason":
                str(world_result["reason"]),

            "image_reliable_landmarks":
                int(image_reliability[index].sum()),

            "world_reliable_landmarks":
                int(world_reliability[index].sum()),

            "image_available_landmarks":
                int(image_coordinate_mask[index].sum()),

            "world_available_landmarks":
                int(world_coordinate_mask[index].sum()),

            "image_missing_landmarks":
                int((~image_coordinate_mask[index]).sum()),

            "world_missing_landmarks":
                int((~world_coordinate_mask[index]).sum()),

            "independent_verification_passed":
                True
        })

    metadata = pd.DataFrame(
        metadata_records
    )

    assert len(metadata) == total

    assert metadata["sha256"].is_unique

    return {

        "normalized_image": normalized_image,

        "normalized_world": normalized_world,

        "image_reliability": image_reliability,

        "world_reliability": world_reliability,

        "image_coordinate_mask":
            image_coordinate_mask,

        "world_coordinate_mask":
            world_coordinate_mask,

        "metadata": metadata
    }


# ============================================================
# 7. BUILD PERMANENT DATAFRAMES
# ============================================================

def build_normalized_dataframe(
    metadata,
    landmarks,
    reliability,
    coordinate_mask,
    source
):

    total = len(metadata)

    identifiers = metadata[

        [
            "sha256",
            "image_path",
            "similarity_group_id",
            "split"
        ]

    ].reset_index(drop=True).copy()

    identifiers["coordinate_source"] = source

    identifiers["normalization_valid"] = metadata[

        f"{source}_normalization_valid"

    ].to_numpy(dtype=bool)

    landmark_df = pd.DataFrame(

        landmarks.reshape(total, 165),

        columns=get_normalized_columns()
    )

    reliability_df = pd.DataFrame(

        reliability.astype(np.uint8),

        columns=get_reliability_columns()
    )

    coordinate_mask_df = pd.DataFrame(

        coordinate_mask.astype(np.uint8),

        columns=get_coordinate_mask_columns()
    )

    result = pd.concat(

        [
            identifiers,
            landmark_df,
            reliability_df,
            coordinate_mask_df
        ],

        axis=1
    )

    assert len(result) == total

    assert result["sha256"].is_unique

    assert result.columns.is_unique

    assert result.shape[1] == 237

    return result


# ============================================================
# 8. VALIDATE TRAINING POLICY AGREEMENT
# ============================================================

def verify_training_agreement(
    generated,
    mask_summary
):

    metadata = generated["metadata"]

    train_mask = metadata[

        "split"

    ].eq("train").to_numpy()

    train = metadata.loc[train_mask]

    assert len(train) == mask_summary[
        "training_images"
    ]

    assert int(

        train["image_normalization_valid"].sum()

    ) == mask_summary[
        "image_normalization_valid"
    ]

    assert int(

        train["world_normalization_valid"].sum()

    ) == mask_summary[
        "world_normalization_valid"
    ]

    comparisons = {

        "image_reliability":
            "image_reliable_landmark_instances",

        "world_reliability":
            "world_reliable_landmark_instances",

        "image_coordinate_mask":
            "image_available_landmark_instances",

        "world_coordinate_mask":
            "world_available_landmark_instances"
    }

    for array_name, summary_key in (
        comparisons.items()
    ):

        actual = int(

            generated[array_name][train_mask].sum()
        )

        expected = mask_summary[summary_key]

        assert actual == expected, (

            f"{array_name}: "
            f"expected {expected}, got {actual}"
        )

    availability = train[

        "source_availability"

    ].value_counts().to_dict()

    expected_availability = {

        "both":
            mask_summary["both_sources_eligible"],

        "image_only":
            mask_summary["image_only_eligible"],

        "world_only":
            mask_summary["world_only_eligible"],

        "neither":
            mask_summary["neither_source_eligible"]
    }

    for key, expected in (
        expected_availability.items()
    ):

        assert int(

            availability.get(key, 0)

        ) == expected

    print(
        "\nTraining policy agreement: PASSED"
    )


# ============================================================
# 9. VERIFY COMPLETE ARRAY INTEGRITY
# ============================================================

def verify_generated_arrays(
    generated,
    image_array,
    world_array
):

    for source, original in [

        ("image", image_array),

        ("world", world_array)
    ]:

        normalized = generated[
            f"normalized_{source}"
        ]

        reliability = generated[
            f"{source}_reliability"
        ]

        coordinate_mask = generated[
            f"{source}_coordinate_mask"
        ]

        assert normalized.shape == original.shape

        assert np.array_equal(

            normalized[:, :, 3:],

            original[:, :, 3:],

            equal_nan=True
        )

        assert not (

            coordinate_mask & ~reliability

        ).any()

        coordinates = normalized[:, :, :3]

        assert np.isfinite(

            coordinates[coordinate_mask]

        ).all()

        assert np.isnan(

            coordinates[~coordinate_mask]

        ).all()

        assert not np.isinf(

            coordinates

        ).any()

        eligibility = generated["metadata"][

            f"{source}_normalization_valid"

        ].to_numpy(dtype=bool)

        assert not coordinate_mask[

            ~eligibility

        ].any()

        assert coordinate_mask[

            eligibility

        ][:, [11, 12, 23, 24]].all()

    print(
        "Generated array integrity: PASSED"
    )


# ============================================================
# 10. GENERATE FEATURE SCHEMA
# ============================================================

def create_feature_schema(dataframe):

    records = []

    for column in dataframe.columns:

        if column.startswith("norm_"):

            attribute = column.rsplit(
                "_", 1
            )[-1]

            if attribute in ["x", "y", "z"]:

                category = "normalized_coordinate"

                description = (
                    "Hip-centred and torso-scaled "
                    "coordinate; NaN when unavailable"
                )

            else:

                category = "original_confidence"

                description = (
                    "Original MediaPipe confidence "
                    "preserved without normalization"
                )

        elif column.startswith("reliable_"):

            category = "reliability_mask"

            description = (
                "1 if original landmark satisfies "
                "frozen reliability conditions"
            )

        elif column.startswith("available_"):

            category = "coordinate_mask"

            description = (
                "1 if normalized landmark "
                "coordinates are available"
            )

        else:

            category = "metadata"

            description = (
                "Identifier or source-level metadata"
            )

        records.append({

            "column_name": column,

            "feature_category": category,

            "data_type": str(
                dataframe[column].dtype
            ),

            "description": description
        })

    schema = pd.DataFrame(records)

    save_csv(

        schema,

        NORMALIZATION_FEATURE_SCHEMA_PATH
    )

    return schema


# ============================================================
# 11. SAVE PERMANENT DATASETS
# ============================================================

def save_normalized_datasets(
    image_df,
    world_df,
    metadata
):

    save_csv(

        image_df,

        NORMALIZED_IMAGE_LANDMARK_PATH
    )

    save_csv(

        world_df,

        NORMALIZED_WORLD_LANDMARK_PATH
    )

    save_csv(

        metadata,

        NORMALIZATION_METADATA_PATH
    )

    print("\nMASTER DATASETS SAVED")

    print(NORMALIZED_IMAGE_LANDMARK_PATH)

    print(NORMALIZED_WORLD_LANDMARK_PATH)

    print(NORMALIZATION_METADATA_PATH)


# ============================================================
# 12. GENERATE PARTITION DATASETS
# ============================================================

def save_partition_datasets(
    image_df,
    world_df,
    metadata
):

    partition_counts = {}

    for split in [

        "train",

        "validation",

        "test"
    ]:

        split_directory = (

            NORMALIZATION_SPLIT_DATA_DIR /

            split
        )

        split_directory.mkdir(

            parents=True,

            exist_ok=True
        )

        image_partition = image_df.loc[

            image_df["split"].eq(split)

        ].reset_index(drop=True)

        world_partition = world_df.loc[

            world_df["split"].eq(split)

        ].reset_index(drop=True)

        metadata_partition = metadata.loc[

            metadata["split"].eq(split)

        ].reset_index(drop=True)

        expected = (
            NORMALIZATION_EXPECTED_SPLIT_COUNTS[
                split
            ]
        )

        assert len(image_partition) == expected

        assert len(world_partition) == expected

        assert len(metadata_partition) == expected

        assert np.array_equal(

            image_partition["sha256"],

            world_partition["sha256"]
        )

        assert np.array_equal(

            image_partition["sha256"],

            metadata_partition["sha256"]
        )

        save_csv(

            image_partition,

            split_directory /
            "normalized_image_landmarks.csv"
        )

        save_csv(

            world_partition,

            split_directory /
            "normalized_world_landmarks.csv"
        )

        save_csv(

            metadata_partition,

            split_directory /
            "normalization_metadata.csv"
        )

        partition_counts[split] = expected

        print(

            f"{split:15s}: "

            f"{expected} records saved"
        )

    return partition_counts


# ============================================================
# 13. VERIFY SAVED CSV FILES
# ============================================================

def verify_saved_dataframe(
    path,
    expected
):

    loaded = pd.read_csv(

        path,

        dtype={"sha256": str},

        float_precision="round_trip",

        keep_default_na=False,

        na_values=["NaN"]
    )

    assert loaded.shape == expected.shape

    assert list(loaded.columns) == list(
        expected.columns
    )

    assert loaded["sha256"].is_unique

    # Verify identifiers and split assignments.

    for column in IDENTIFIER_COLUMNS:

        assert np.array_equal(

            loaded[column].astype(str),

            expected[column].astype(str)
        )

    # Verify every saved column.

    for column in expected.columns:

        if pd.api.types.is_float_dtype(

            expected[column]
        ):

            np.testing.assert_allclose(

                loaded[column].to_numpy(
                    dtype=np.float64
                ),

                expected[column].to_numpy(
                    dtype=np.float64
                ),

                atol=TOLERANCE,

                rtol=0,

                equal_nan=True
            )

        else:

            pd.testing.assert_series_equal(

                loaded[column].reset_index(
                    drop=True
                ),

                expected[column].reset_index(
                    drop=True
                ),

                check_dtype=False
            )

    return True


def verify_serialized_datasets(
    image_df,
    world_df,
    metadata
):

    datasets = [

        (
            NORMALIZED_IMAGE_LANDMARK_PATH,
            image_df
        ),

        (
            NORMALIZED_WORLD_LANDMARK_PATH,
            world_df
        ),

        (
            NORMALIZATION_METADATA_PATH,
            metadata
        )
    ]

    verified = 0

    for path, expected in datasets:

        verify_saved_dataframe(

            path,

            expected
        )

        verified += 1

    for split in [

        "train",

        "validation",

        "test"
    ]:

        directory = (

            NORMALIZATION_SPLIT_DATA_DIR /

            split
        )

        for filename, dataframe in [

            (
                "normalized_image_landmarks.csv",
                image_df
            ),

            (
                "normalized_world_landmarks.csv",
                world_df
            ),

            (
                "normalization_metadata.csv",
                metadata
            )
        ]:

            expected = dataframe.loc[

                dataframe["split"].eq(split)

            ].reset_index(drop=True)

            verify_saved_dataframe(

                directory / filename,

                expected
            )

            verified += 1

    print(

        "\nSerialized dataset verification: PASSED"

    )

    print("CSV datasets verified:", verified)

    return verified


# ============================================================
# 14. CREATE GENERATION SUMMARY
# ============================================================

def create_generation_summary(
    generated,
    image_df,
    world_df,
    partition_counts,
    verified_files,
    input_hashes,
    policy_summary
):

    metadata = generated["metadata"]

    total = len(metadata)

    image_valid = metadata[

        "image_normalization_valid"

    ].to_numpy(dtype=bool)

    world_valid = metadata[

        "world_normalization_valid"

    ].to_numpy(dtype=bool)

    both = int(

        (image_valid & world_valid).sum()
    )

    image_only = int(

        (image_valid & ~world_valid).sum()
    )

    world_only = int(

        (~image_valid & world_valid).sum()
    )

    neither = int(

        (~image_valid & ~world_valid).sum()
    )

    assert (

        both + image_only + world_only + neither

    ) == total

    group_leakage = int(

        (

            metadata.groupby(
                "similarity_group_id"
            )["split"].nunique() > 1

        ).sum()
    )

    assert group_leakage == 0

    # Verify baseline files and policy
    # have not changed during execution.

    current_hashes = {

        "baseline_image_landmarks":

            calculate_file_hash(
                BASELINE_IMAGE_LANDMARK_PATH
            ),

        "baseline_world_landmarks":

            calculate_file_hash(
                BASELINE_WORLD_LANDMARK_PATH
            ),

        "final_normalization_policy":

            calculate_file_hash(
                FINAL_POLICY_PATH
            )
    }

    assert input_hashes == current_hashes

    output_hashes = {

        "normalized_image_landmarks":

            calculate_file_hash(
                NORMALIZED_IMAGE_LANDMARK_PATH
            ),

        "normalized_world_landmarks":

            calculate_file_hash(
                NORMALIZED_WORLD_LANDMARK_PATH
            ),

        "normalization_metadata":

            calculate_file_hash(
                NORMALIZATION_METADATA_PATH
            )
    }

    return {

        "phase": "7.8",

        "policy_version":
            policy_summary["policy_version"],

        "primary_landmark_source":
            "baseline_mediapipe_full",

        "total_baseline_images":
            NORMALIZATION_EXPECTED_TOTAL_IMAGES,

        "normalized_dataset_records":
            total,

        "representations_processed":
            total * 2,

        "landmark_instances_per_source":
            total * 33,

        "total_landmark_instances_processed":
            total * 33 * 2,

        "split_distribution":
            partition_counts,

        "normalized_image_dataset_shape":
            list(image_df.shape),

        "normalized_world_dataset_shape":
            list(world_df.shape),

        "normalization_metadata_shape":
            list(metadata.shape),

        "normalized_coordinate_features_per_source":
            99,

        "confidence_features_per_source":
            66,

        "reliability_mask_features_per_source":
            33,

        "coordinate_mask_features_per_source":
            33,

        "landmark_related_features_per_source":
            231,

        "image_normalization_valid":
            int(image_valid.sum()),

        "world_normalization_valid":
            int(world_valid.sum()),

        "image_normalization_invalid":
            int((~image_valid).sum()),

        "world_normalization_invalid":
            int((~world_valid).sum()),

        "image_normalization_coverage":
            float(100.0 * image_valid.mean()),

        "world_normalization_coverage":
            float(100.0 * world_valid.mean()),

        "both_sources_eligible":
            both,

        "image_only_eligible":
            image_only,

        "world_only_eligible":
            world_only,

        "neither_source_eligible":
            neither,

        "at_least_one_source_eligible":
            total - neither,

        "image_reliable_landmark_instances":
            int(
                generated[
                    "image_reliability"
                ].sum()
            ),

        "world_reliable_landmark_instances":
            int(
                generated[
                    "world_reliability"
                ].sum()
            ),

        "image_available_landmark_instances":
            int(
                generated[
                    "image_coordinate_mask"
                ].sum()
            ),

        "world_available_landmark_instances":
            int(
                generated[
                    "world_coordinate_mask"
                ].sum()
            ),

        "image_available_coordinate_percentage":
            float(
                100.0 * generated[
                    "image_coordinate_mask"
                ].mean()
            ),

        "world_available_coordinate_percentage":
            float(
                100.0 * generated[
                    "world_coordinate_mask"
                ].mean()
            ),

        "duplicate_image_identifiers":
            int(
                metadata["sha256"].duplicated().sum()
            ),

        "similarity_group_leakage":
            group_leakage,

        "training_policy_agreement":
            True,

        "original_split_assignments_preserved":
            True,

        "confidence_preservation_verified":
            True,

        "coordinate_mask_integrity_verified":
            True,

        "unavailable_coordinates_are_nan":
            True,

        "available_coordinates_are_finite":
            True,

        "independent_representations_verified":
            total * 2,

        "serialized_csv_datasets_verified":
            verified_files,

        "serialized_dataset_integrity_verified":
            True,

        "normalization_configuration_changed":
            False,

        "preprocessing_parameters_fitted":
            False,

        "validation_records_transformed":
            partition_counts["validation"],

        "test_records_transformed":
            partition_counts["test"],

        "validation_used_for_policy_selection":
            False,

        "test_used_for_policy_selection":
            False,

        "imputation_applied":
            False,

        "recovered_landmarks_merged":
            False,

        "baseline_landmark_files_unchanged":
            True,

        "frozen_policy_unchanged":
            True,

        "raw_images_modified":
            0,

        "raw_images_deleted":
            0,

        "images_removed_from_primary_dataset":
            0,

        "input_file_sha256":
            input_hashes,

        "output_file_sha256":
            output_hashes,

        "anatomical_accuracy_established":
            False,

        "normalized_dataset_generation_completed":
            True,

        "ready_for_numerical_validation":
            True
    }


# ============================================================
# 15. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 7.8: NORMALIZED DATASET GENERATION"
    )

    print("=" * 70)

    mask_summary, policy_summary = (
        verify_prerequisites()
    )

    NORMALIZATION_DATA_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    input_hashes = {

        "baseline_image_landmarks":

            calculate_file_hash(
                BASELINE_IMAGE_LANDMARK_PATH
            ),

        "baseline_world_landmarks":

            calculate_file_hash(
                BASELINE_WORLD_LANDMARK_PATH
            ),

        "final_normalization_policy":

            calculate_file_hash(
                FINAL_POLICY_PATH
            )
    }

    # Load all baseline records.

    (
        baseline_df,
        image_array,
        world_array
    ) = load_all_landmarks()

    # Reuse the existing verified normalizer.

    normalizer = LandmarkNormalizer()

    generated = normalize_all_landmarks(

        normalizer,

        baseline_df,

        image_array,

        world_array
    )

    # Verify training results against Phase 7.7.

    verify_training_agreement(

        generated,

        mask_summary
    )

    verify_generated_arrays(

        generated,

        image_array,

        world_array
    )

    metadata = generated["metadata"]

    # Build permanent feature datasets.

    image_df = build_normalized_dataframe(

        metadata,

        generated["normalized_image"],

        generated["image_reliability"],

        generated["image_coordinate_mask"],

        "image"
    )

    world_df = build_normalized_dataframe(

        metadata,

        generated["normalized_world"],

        generated["world_reliability"],

        generated["world_coordinate_mask"],

        "world"
    )

    print("\nGENERATED DATASET SHAPES")

    print("Image dataset:", image_df.shape)

    print("World dataset:", world_df.shape)

    print("Metadata:", metadata.shape)

    # Generate feature documentation.

    create_feature_schema(image_df)

    # Save master datasets.

    save_normalized_datasets(

        image_df,

        world_df,

        metadata
    )

    # Save separate partition datasets.

    print("\nSAVING PARTITION DATASETS")

    partition_counts = save_partition_datasets(

        image_df,

        world_df,

        metadata
    )

    # Reload and verify saved files.

    verified_files = verify_serialized_datasets(

        image_df,

        world_df,

        metadata
    )

    # Verify frozen policy again.

    verify_policy()

    # Generate final execution report.

    summary = create_generation_summary(

        generated,

        image_df,

        world_df,

        partition_counts,

        verified_files,

        input_hashes,

        policy_summary
    )

    save_json(

        summary,

        NORMALIZATION_GENERATION_SUMMARY_PATH
    )

    print("\n" + "=" * 70)

    print("NORMALIZED DATASET GENERATION SUMMARY")

    print("=" * 70)

    print(

        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nREPORTS SAVED")

    print(
        NORMALIZATION_GENERATION_SUMMARY_PATH
    )

    print(
        NORMALIZATION_FEATURE_SCHEMA_PATH
    )

    print(
        "\nPHASE 7.8 COMPLETED SUCCESSFULLY"
    )

    print(
        "READY FOR PHASE 7.9: "
        "NUMERICAL VALIDATION"
    )


if __name__ == "__main__":

    main()