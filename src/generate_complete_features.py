
"""
Phase 8.12: Complete Feature Dataset Generation.

Project:
Indian Yoga Posture Detection to Improve Human Health
Using Machine Learning and Data Science.
"""

import json
import hashlib

import numpy as np
import pandas as pd

from tqdm import tqdm

from config import (
    PROJECT_ROOT,
    DATA_DIR,
    REPORTS_DIR,
    POSE_LANDMARK_NAMES,
    POSE_LANDMARK_ATTRIBUTES,
    BASELINE_IMAGE_LANDMARK_PATH,
    BASELINE_WORLD_LANDMARK_PATH,
    NORMALIZATION_METADATA_PATH,
    UNIFIED_TRAIN_FEATURE_PATH,
    FEATURE_GENERATION_HANDOVER_PATH,
    FEATURE_CONFIGURATION_FREEZE_SUMMARY_PATH
)

from frozen_feature_schema import FrozenFeatureSchema
from feature_extraction_adapter import CompleteFeatureExtractor


# ============================================================
# 1. OUTPUT CONFIGURATION
# ============================================================

OUTPUT_DIR = DATA_DIR / "features" / "complete"

SPLIT_DIR = OUTPUT_DIR / "splits"

MASTER_OUTPUT = (
    OUTPUT_DIR / "complete_geometric_features.csv"
)

SUMMARY_OUTPUT = (
    REPORTS_DIR / "complete_feature_generation_summary.json"
)

EXPECTED_SPLITS = {
    "train": 4846,
    "validation": 1058,
    "test": 1016
}

EXPECTED_TOTAL = 6920

IDENTITY_COLUMNS = [
    "sha256",
    "image_path",
    "similarity_group_id",
    "split"
]

PILOT_TOLERANCE = 1e-8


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

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def write_json(path, content):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            content,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


# ============================================================
# 3. VERIFY FROZEN CONFIGURATION
# ============================================================

def verify_prerequisites():

    summary = read_json(
        FEATURE_CONFIGURATION_FREEZE_SUMMARY_PATH
    )

    handover = read_json(
        FEATURE_GENERATION_HANDOVER_PATH
    )

    require(
        summary[
            "feature_configuration_freezing_completed"
        ],
        "Phase 8.11 is incomplete."
    )

    require(
        handover["ready_for_phase_8_12"],
        "Phase 8.12 handover is incomplete."
    )

    require(
        file_hash(FEATURE_GENERATION_HANDOVER_PATH)
        == summary["generation_handover_sha256"],
        "Generation handover hash mismatch."
    )

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    require(
        handover["configuration_sha256"]
        == summary["feature_configuration_sha256"],
        "Configuration hash mismatch."
    )

    schema_path = (
        PROJECT_ROOT / handover["schema_path"]
    )

    require(
        file_hash(schema_path)
        == handover["schema_sha256"]
        == summary["feature_schema_sha256"],
        "Frozen schema hash mismatch."
    )

    require(
        handover["expected_split_distribution"]
        == EXPECTED_SPLITS,
        "Unexpected split distribution."
    )

    require(
        schema.feature_count == 125,
        "Unexpected feature count."
    )

    require(
        schema.predictor_count == 250,
        "Unexpected predictor count."
    )

    print("Phase 8.11 prerequisites: PASSED")
    print("Frozen implementation integrity: PASSED")

    return schema


# ============================================================
# 4. VERIFY PROTECTED DATASET INPUTS
# ============================================================

def verify_protected_inputs(schema):

    protected = {
        "baseline_image_landmarks":
            BASELINE_IMAGE_LANDMARK_PATH,

        "baseline_world_landmarks":
            BASELINE_WORLD_LANDMARK_PATH,

        "normalization_metadata":
            NORMALIZATION_METADATA_PATH,

        "unified_training_features":
            UNIFIED_TRAIN_FEATURE_PATH
    }

    expected = schema.configuration[
        "protected_input_sha256"
    ]

    hashes = {}

    for name, path in protected.items():

        actual = file_hash(path)

        require(
            actual == expected[name],
            f"Protected input changed: {name}"
        )

        hashes[name] = actual

    return protected, hashes


# ============================================================
# 5. LOAD COMPLETE LANDMARK DATASET
# ============================================================

def load_landmarks():

    image = pd.read_csv(
        BASELINE_IMAGE_LANDMARK_PATH
    )

    world = pd.read_csv(
        BASELINE_WORLD_LANDMARK_PATH
    )

    metadata = pd.read_csv(
        NORMALIZATION_METADATA_PATH
    )

    datasets = {
        "image": image,
        "world": world,
        "metadata": metadata
    }

    for name, frame in datasets.items():

        require(
            len(frame) == EXPECTED_TOTAL,
            f"Unexpected {name} dataset size."
        )

        require(
            frame["sha256"].is_unique,
            f"Duplicate hashes in {name}."
        )

        require(
            not frame[
                IDENTITY_COLUMNS
            ].isna().any().any(),
            f"Missing identity in {name}."
        )

    image = image.sort_values(
        "sha256"
    ).reset_index(drop=True)

    world = world.sort_values(
        "sha256"
    ).reset_index(drop=True)

    metadata = metadata.sort_values(
        "sha256"
    ).reset_index(drop=True)

    for column in IDENTITY_COLUMNS:

        require(
            image[column].equals(world[column]),
            f"Image/world mismatch: {column}"
        )

        require(
            image[column].equals(metadata[column]),
            f"Image/metadata mismatch: {column}"
        )

    split_counts = {
        key: int(value)
        for key, value in image[
            "split"
        ].value_counts().items()
    }

    require(
        split_counts == EXPECTED_SPLITS,
        "Primary split counts changed."
    )

    require(
        image.groupby(
            "similarity_group_id"
        )["split"].nunique().max() == 1,
        "Similarity group leakage detected."
    )

    image_columns = [
        f"lm_{landmark}_{attribute}"
        for landmark in POSE_LANDMARK_NAMES
        for attribute in POSE_LANDMARK_ATTRIBUTES
    ]

    world_columns = [
        f"world_{landmark}_{attribute}"
        for landmark in POSE_LANDMARK_NAMES
        for attribute in POSE_LANDMARK_ATTRIBUTES
    ]

    image_array = image[
        image_columns
    ].to_numpy(dtype=float).reshape(-1, 33, 5)

    world_array = world[
        world_columns
    ].to_numpy(dtype=float).reshape(-1, 33, 5)

    widths = image[
        "width"
    ].to_numpy(dtype=float)

    heights = image[
        "height"
    ].to_numpy(dtype=float)

    require(
        np.isfinite(image_array).all(),
        "Non-finite baseline image landmarks."
    )

    require(
        np.isfinite(world_array).all(),
        "Non-finite baseline world landmarks."
    )

    require(
        np.isfinite(widths).all()
        and np.isfinite(heights).all()
        and (widths > 0).all()
        and (heights > 0).all(),
        "Invalid image dimensions."
    )

    require(
        np.array_equal(
            image_array[:, :, 3:],
            world_array[:, :, 3:]
        ),
        "Image/world confidence mismatch."
    )

    print("Complete landmark dataset: LOADED")
    print("Image landmarks:", image_array.shape)
    print("World landmarks:", world_array.shape)
    print("Similarity group leakage: 0")

    return (
        image,
        image_array,
        world_array,
        widths,
        heights
    )


# ============================================================
# 6. GENERATE FEATURE RECORDS
# ============================================================

def generate_partition(
    indices,
    image,
    image_array,
    world_array,
    widths,
    heights,
    extractor,
    schema,
    split
):

    values = np.full(
        (len(indices), schema.feature_count),
        np.nan,
        dtype=np.float64
    )

    masks = np.zeros(
        (len(indices), schema.feature_count),
        dtype=np.uint8
    )

    for position, index in enumerate(
        tqdm(
            indices,
            desc=f"Extracting {split} features"
        )
    ):

        result = extractor.extract(
            image_landmarks=image_array[index],
            world_landmarks=world_array[index],
            width=widths[index],
            height=heights[index]
        )

        values[position] = [
            result["feature_values"][name]
            for name in schema.feature_names
        ]

        masks[position] = [
            result["availability_masks"][name]
            for name in schema.mask_names
        ]

    schema.validate_matrix(
        values,
        masks
    )

    identity = image.iloc[
        indices
    ][IDENTITY_COLUMNS].reset_index(drop=True)

    frame = pd.concat(
        [
            identity,

            pd.DataFrame(
                values,
                columns=schema.feature_names
            ),

            pd.DataFrame(
                masks,
                columns=schema.mask_names
            )
        ],
        axis=1
    )

    frame = frame[schema.dataset_columns]

    schema.validate_dataset(frame)

    require(
        len(frame) == EXPECTED_SPLITS[split],
        f"Unexpected {split} output size."
    )

    return frame


# ============================================================
# 7. VERIFY TRAINING PILOT CONSISTENCY
# ============================================================

def verify_training_pilot(
    generated,
    schema
):

    pilot = pd.read_csv(
        UNIFIED_TRAIN_FEATURE_PATH
    )

    schema.validate_dataset(pilot)

    pilot = pilot.sort_values(
        "sha256"
    ).reset_index(drop=True)

    generated = generated.sort_values(
        "sha256"
    ).reset_index(drop=True)

    for column in IDENTITY_COLUMNS:

        require(
            pilot[column].equals(generated[column]),
            f"Training pilot identity mismatch: {column}"
        )

    old_values = pilot[
        schema.feature_names
    ].to_numpy(dtype=float)

    new_values = generated[
        schema.feature_names
    ].to_numpy(dtype=float)

    old_masks = pilot[
        schema.mask_names
    ].to_numpy()

    new_masks = generated[
        schema.mask_names
    ].to_numpy()

    require(
        np.array_equal(old_masks, new_masks),
        "Training pilot availability masks changed."
    )

    available = old_masks.astype(bool)

    differences = np.abs(
        old_values[available]
        - new_values[available]
    )

    maximum_error = (
        float(differences.max())
        if differences.size
        else 0.0
    )

    require(
        np.allclose(
            old_values,
            new_values,
            rtol=0,
            atol=PILOT_TOLERANCE,
            equal_nan=True
        ),
        "Generated features differ from training pilot. "
        f"Maximum error: {maximum_error}"
    )

    print("Training pilot consistency: PASSED")

    return {
        "training_pilot_records_verified":
            len(pilot),

        "training_pilot_mask_mismatches": 0,

        "maximum_training_pilot_error":
            maximum_error,

        "training_pilot_tolerance":
            PILOT_TOLERANCE,

        "training_pilot_consistency_passed":
            True
    }


# ============================================================
# 8. SAVE AND VERIFY DATASET
# ============================================================

def save_verified_dataset(
    frame,
    path,
    schema
):

    schema.validate_dataset(frame)

    temporary = path.with_suffix(".tmp")

    frame.to_csv(
        temporary,
        index=False
    )

    reloaded = pd.read_csv(
        temporary
    )

    schema.validate_dataset(reloaded)

    require(
        reloaded.shape == frame.shape,
        "Serialized dataset shape mismatch."
    )

    for column in IDENTITY_COLUMNS:

        require(
            frame[column].equals(reloaded[column]),
            f"Serialized identity mismatch: {column}"
        )

    require(
        np.array_equal(
            frame[schema.mask_names].to_numpy(),
            reloaded[schema.mask_names].to_numpy()
        ),
        "Serialized mask mismatch."
    )

    require(
        np.allclose(
            frame[
                schema.feature_names
            ].to_numpy(dtype=float),

            reloaded[
                schema.feature_names
            ].to_numpy(dtype=float),

            atol=1e-10,
            rtol=1e-12,
            equal_nan=True
        ),
        "Serialized feature mismatch."
    )

    temporary.replace(path)

    print(f"Saved: {path}")

    return file_hash(path)


# ============================================================
# 9. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 8.12: COMPLETE FEATURE GENERATION")
    print("=" * 70)

    schema = verify_prerequisites()

    protected, initial_hashes = (
        verify_protected_inputs(schema)
    )

    extractor = CompleteFeatureExtractor()

    adapter_path = (
        PROJECT_ROOT / "src"
        / "feature_extraction_adapter.py"
    )

    adapter_hash = file_hash(adapter_path)

    (
        image,
        image_array,
        world_array,
        widths,
        heights
    ) = load_landmarks()

    partitions = {}

    # --------------------------------------------------------
    # Generate training features first.
    # --------------------------------------------------------

    train_indices = np.flatnonzero(
        image["split"].to_numpy() == "train"
    )

    partitions["train"] = generate_partition(
        train_indices,
        image,
        image_array,
        world_array,
        widths,
        heights,
        extractor,
        schema,
        "train"
    )

    pilot_validation = verify_training_pilot(
        partitions["train"],
        schema
    )

    # --------------------------------------------------------
    # Apply unchanged extractor to validation and test.
    # --------------------------------------------------------

    for split in ["validation", "test"]:

        indices = np.flatnonzero(
            image["split"].to_numpy() == split
        )

        partitions[split] = generate_partition(
            indices,
            image,
            image_array,
            world_array,
            widths,
            heights,
            extractor,
            schema,
            split
        )

    # --------------------------------------------------------
    # Combine all partitions.
    # --------------------------------------------------------

    complete = pd.concat(
        [
            partitions["train"],
            partitions["validation"],
            partitions["test"]
        ],
        ignore_index=True
    )

    schema.validate_dataset(complete)

    require(
        complete.shape == (6920, 254),
        "Complete dataset shape mismatch."
    )

    require(
        complete["sha256"].is_unique,
        "Duplicate output hashes detected."
    )

    require(
        complete.groupby(
            "similarity_group_id"
        )["split"].nunique().max() == 1,
        "Output similarity group leakage."
    )

    expected_identity = image[
        IDENTITY_COLUMNS
    ].sort_values(
        "sha256"
    ).reset_index(drop=True)

    actual_identity = complete[
        IDENTITY_COLUMNS
    ].sort_values(
        "sha256"
    ).reset_index(drop=True)

    require(
        expected_identity.equals(actual_identity),
        "Primary dataset identities changed."
    )

    # --------------------------------------------------------
    # Verify protected implementations and inputs.
    # --------------------------------------------------------

    schema.verify_implementation_files()

    require(
        file_hash(adapter_path) == adapter_hash,
        "Feature adapter changed during generation."
    )

    final_hashes = {
        name: file_hash(path)
        for name, path in protected.items()
    }

    require(
        initial_hashes == final_hashes,
        "Protected input files changed."
    )

    # --------------------------------------------------------
    # Create output directories.
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    SPLIT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Save complete dataset and individual partitions.
    # --------------------------------------------------------

    output_hashes = {
        "complete_dataset":
            save_verified_dataset(
                complete,
                MASTER_OUTPUT,
                schema
            )
    }

    for split, frame in partitions.items():

        output_hashes[split] = (
            save_verified_dataset(
                frame,
                SPLIT_DIR / f"{split}.csv",
                schema
            )
        )

    # --------------------------------------------------------
    # Calculate final feature availability.
    # --------------------------------------------------------

    available_measurements = int(
        complete[
            schema.mask_names
        ].to_numpy(dtype=np.int64).sum()
    )

    total_measurements = (
        len(complete) * schema.feature_count
    )

    missing_measurements = (
        total_measurements
        - available_measurements
    )

    availability_percentage = (
        available_measurements
        / total_measurements
        * 100
    )

    # --------------------------------------------------------
    # Generate completion summary.
    # --------------------------------------------------------

    summary = {
        "phase": "8.12",

        "phase_name":
            "Complete Feature Dataset Generation",

        "primary_landmark_source":
            "baseline_mediapipe_full",

        "primary_images_processed":
            len(complete),

        "primary_images_retained":
            len(complete),

        "split_distribution":
            EXPECTED_SPLITS,

        "master_dataset_shape":
            list(complete.shape),

        "partition_shapes": {
            name: list(frame.shape)
            for name, frame in partitions.items()
        },

        "geometric_features":
            schema.feature_count,

        "availability_masks":
            len(schema.mask_names),

        "candidate_predictors":
            schema.predictor_count,

        "candidate_geometric_measurements":
            total_measurements,

        "available_measurements":
            available_measurements,

        "missing_measurements":
            missing_measurements,

        "feature_availability_percentage":
            availability_percentage,

        "duplicate_output_hashes": 0,

        "similarity_group_leakage": 0,

        "original_split_assignments_preserved":
            True,

        "original_similarity_groups_preserved":
            True,

        "frozen_feature_order_preserved":
            True,

        "missing_values_preserved_as_nan":
            True,

        "availability_masks_binary":
            True,

        "protected_input_files_unchanged":
            True,

        "protected_input_sha256":
            final_hashes,

        "feature_adapter_sha256":
            adapter_hash,

        "output_file_sha256":
            output_hashes,

        "serialized_datasets_verified": 4,

        "feature_selection_applied": False,

        "imputation_applied": False,

        "feature_scaling_applied": False,

        "preprocessing_parameters_fitted": False,

        "models_trained": 0,

        "primary_records_removed": 0,

        "recovered_landmarks_merged": False,

        "validation_used_for_feature_selection":
            False,

        "test_used_for_feature_selection":
            False,

        "anatomical_accuracy_established": False,

        **pilot_validation,

        "complete_feature_generation_completed":
            True,

        "ready_for_independent_feature_validation":
            True
    }

    write_json(
        SUMMARY_OUTPUT,
        summary
    )

    print("\n" + "=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nPHASE 8.12 COMPLETED SUCCESSFULLY")

    print(
        "READY FOR PHASE 8.13: "
        "INDEPENDENT NUMERICAL FEATURE VALIDATION"
    )


# ============================================================
# 10. EXECUTE MAIN FUNCTION
# ============================================================

if __name__ == "__main__":

    main()
