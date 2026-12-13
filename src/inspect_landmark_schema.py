"""
Phase 7.1: Baseline Landmark Schema Inspection

Verifies the structure of the frozen primary
MediaPipe landmark datasets.

This script does not modify existing datasets.
"""

import json

import numpy as np
import pandas as pd

from config import (
    BASELINE_IMAGE_LANDMARK_PATH,
    BASELINE_WORLD_LANDMARK_PATH,
    FINAL_LANDMARK_POLICY_PATH,
    LANDMARK_SCHEMA_REPORT_PATH,
    LANDMARK_COLUMN_REPORT_PATH,
    NORMALIZATION_EXPECTED_IMAGES,
    NORMALIZATION_EXPECTED_LANDMARKS,
    NORMALIZATION_EXPECTED_ATTRIBUTES
)


def load_policy():

    with FINAL_LANDMARK_POLICY_PATH.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        policy = json.load(file)

    assert policy[
        "primary_dataset_policy_frozen"
    ], "Primary dataset policy is not frozen."

    assert policy[
        "ready_for_landmark_normalization"
    ], "Dataset is not ready for normalization."

    assert not policy[
        "selection_rules"
    ]["merge_recovered_landmarks"]

    return policy


def load_landmarks(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Landmark file not found: {path}"
        )

    df = pd.read_csv(
        path,
        dtype={"sha256": "string"}
    )

    assert "sha256" in df.columns

    assert df["sha256"].notna().all()

    assert df["sha256"].is_unique

    return df


def inspect_columns(df, dataset_name):

    records = []

    for index, column in enumerate(df.columns):

        records.append({

            "dataset": dataset_name,

            "column_index": index,

            "column_name": column,

            "data_type": str(
                df[column].dtype
            )
        })

    return pd.DataFrame(records)


def print_schema(df, dataset_name):

    print("\n" + "=" * 70)

    print(dataset_name.upper())

    print("=" * 70)

    print("Dataset shape:", df.shape)

    print("\nCOMPLETE COLUMN STRUCTURE")

    for index, column in enumerate(df.columns):

        print(
            f"{index:>3} | "
            f"{column:<45} | "
            f"{df[column].dtype}"
        )

    print("\nFIRST 25 COLUMN NAMES")

    print(df.columns[:25].tolist())

    print("\nLAST 15 COLUMN NAMES")

    print(df.columns[-15:].tolist())


def main():

    print("=" * 70)

    print(
        "PHASE 7.1: BASELINE LANDMARK SCHEMA INSPECTION"
    )

    print("=" * 70)

    policy = load_policy()

    image_df = load_landmarks(
        BASELINE_IMAGE_LANDMARK_PATH
    )

    world_df = load_landmarks(
        BASELINE_WORLD_LANDMARK_PATH
    )

    expected_images = policy[
        "primary_landmark_images"
    ]

    assert expected_images == (
        NORMALIZATION_EXPECTED_IMAGES
    )

    assert len(image_df) == expected_images

    assert len(world_df) == expected_images

    # Verify matching image identities.

    image_hashes = set(image_df["sha256"])

    world_hashes = set(world_df["sha256"])

    assert image_hashes == world_hashes, (
        "Image and world landmark hashes differ."
    )

    assert "split" in image_df.columns

    assert "split" in world_df.columns

    # Verify split assignments.

    image_splits = (
        image_df
        .set_index("sha256")["split"]
        .sort_index()
    )

    world_splits = (
        world_df
        .set_index("sha256")["split"]
        .sort_index()
    )

    pd.testing.assert_series_equal(
        image_splits,
        world_splits,
        check_dtype=False
    )

    actual_split_counts = {

        str(split): int(count)

        for split, count in (
            image_df["split"]
            .value_counts()
            .items()
        )
    }

    assert actual_split_counts == policy[
        "primary_split_distribution"
    ]

    expected_features = (
        NORMALIZATION_EXPECTED_LANDMARKS
        *
        NORMALIZATION_EXPECTED_ATTRIBUTES
    )

    # Identify feature columns from the existing
    # validated CSV layout.

    image_features = image_df.columns[
        -expected_features:
    ].tolist()

    world_features = world_df.columns[
        -expected_features:
    ].tolist()

    image_metadata = image_df.columns[
        :-expected_features
    ].tolist()

    world_metadata = world_df.columns[
        :-expected_features
    ].tolist()

    assert len(image_features) == 165

    assert len(world_features) == 165

    assert len(image_metadata) == 11

    assert len(world_metadata) == 4

    assert "sha256" in image_metadata

    assert "sha256" in world_metadata

    assert "split" in image_metadata

    assert "split" in world_metadata

    # Inspect feature values using training only.
    # Validation and test feature distributions
    # are not used to choose preprocessing rules.

    image_train = image_df[
        image_df["split"] == "train"
    ]

    world_train = world_df[
        world_df["split"] == "train"
    ]

    image_values = image_train[
        image_features
    ].to_numpy(dtype=np.float64)

    world_values = world_train[
        world_features
    ].to_numpy(dtype=np.float64)

    image_finite = bool(
        np.isfinite(image_values).all()
    )

    world_finite = bool(
        np.isfinite(world_values).all()
    )

    assert image_finite

    assert world_finite

    # Export complete column schema.

    schema_df = pd.concat(

        [
            inspect_columns(
                image_df,
                "image_landmarks"
            ),

            inspect_columns(
                world_df,
                "world_landmarks"
            )
        ],

        ignore_index=True
    )

    schema_df.to_csv(
        LANDMARK_COLUMN_REPORT_PATH,
        index=False
    )

    # Display existing column structures.

    print_schema(
        image_df,
        "Image landmarks"
    )

    print_schema(
        world_df,
        "World landmarks"
    )

    summary = {

        "primary_dataset_policy_verified":
            True,

        "image_landmark_rows":
            len(image_df),

        "world_landmark_rows":
            len(world_df),

        "image_total_columns":
            len(image_df.columns),

        "world_total_columns":
            len(world_df.columns),

        "image_metadata_columns":
            image_metadata,

        "world_metadata_columns":
            world_metadata,

        "image_landmark_features":
            len(image_features),

        "world_landmark_features":
            len(world_features),

        "first_15_image_feature_columns":
            image_features[:15],

        "last_10_image_feature_columns":
            image_features[-10:],

        "first_15_world_feature_columns":
            world_features[:15],

        "last_10_world_feature_columns":
            world_features[-10:],

        "landmarks_per_image":
            NORMALIZATION_EXPECTED_LANDMARKS,

        "attributes_per_landmark":
            NORMALIZATION_EXPECTED_ATTRIBUTES,

        "matching_image_hashes":
            True,

        "matching_split_assignments":
            True,

        "split_distribution":
            actual_split_counts,

        "training_image_features_finite":
            image_finite,

        "training_world_features_finite":
            world_finite,

        "training_image_feature_min":
            float(image_values.min()),

        "training_image_feature_max":
            float(image_values.max()),

        "training_world_feature_min":
            float(world_values.min()),

        "training_world_feature_max":
            float(world_values.max()),

        "feature_value_analysis_partition":
            "train",

        "feature_semantics_verified":
            False,

        "recovered_landmarks_merged":
            False,

        "baseline_landmarks_modified":
            0,

        "raw_images_modified":
            0,

        "raw_images_deleted":
            0,

        "schema_inspection_completed":
            True
    }

    LANDMARK_SCHEMA_REPORT_PATH.write_text(

        json.dumps(
            summary,
            indent=4
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("LANDMARK SCHEMA SUMMARY")

    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nREPORTS SAVED")

    print(LANDMARK_SCHEMA_REPORT_PATH)

    print(LANDMARK_COLUMN_REPORT_PATH)

    print(
        "\nPHASE 7.1 SCHEMA INSPECTION COMPLETED"
    )


if __name__ == "__main__":

    main()