"""
Phase 7.9: Independent Numerical Validation

Validate permanent normalized datasets against
original baseline MediaPipe landmark records.

No LandmarkNormalizer dependency.
No preprocessing parameter fitting.
No normalization policy changes.
No imputation.
No dataset modification.
"""

import json
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm

from config import (
    REPORTS_DIR,
    POSE_LANDMARK_NAMES,
    BASELINE_IMAGE_LANDMARK_PATH,
    BASELINE_WORLD_LANDMARK_PATH,
    NORMALIZED_IMAGE_LANDMARK_PATH,
    NORMALIZED_WORLD_LANDMARK_PATH,
    NORMALIZATION_METADATA_PATH,
    NORMALIZATION_GENERATION_SUMMARY_PATH,
    NORMALIZATION_NUMERICAL_SUMMARY_PATH,
    NORMALIZATION_NUMERICAL_DETAILS_PATH,
    NORMALIZATION_NUMERICAL_SOURCE_PATH,
    NORMALIZATION_NUMERICAL_FIGURES_DIR,
    NORMALIZATION_NUMERICAL_TOLERANCE
)


# ============================================================
# 1. CONSTANTS
# ============================================================

TOLERANCE = NORMALIZATION_NUMERICAL_TOLERANCE

FINAL_POLICY_PATH = (
    REPORTS_DIR /
    "final_normalization_policy.json"
)

FREEZE_SUMMARY_PATH = (
    REPORTS_DIR /
    "normalization_policy_freeze_summary.json"
)

ATTRIBUTES = [
    "x",
    "y",
    "z",
    "visibility",
    "presence"
]

HIP_INDICES = [23, 24]

SHOULDER_INDICES = [11, 12]

ANCHOR_INDICES = [11, 12, 23, 24]

IDENTIFIERS = [
    "sha256",
    "similarity_group_id",
    "split"
]

EXPECTED_SPLITS = {
    "train": 4846,
    "validation": 1058,
    "test": 1016
}


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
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


def read_csv(path):

    return pd.read_csv(
        path,
        dtype={"sha256": str}
    )


def maximum_absolute_error(a, b):

    a = np.asarray(a)

    b = np.asarray(b)

    if a.size == 0:

        return 0.0

    return float(
        np.max(
            np.abs(a - b)
        )
    )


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


# ============================================================
# 3. VERIFY FROZEN POLICY AND FILE INTEGRITY
# ============================================================

def verify_prerequisites():

    generation = read_json(
        NORMALIZATION_GENERATION_SUMMARY_PATH
    )

    freeze = read_json(
        FREEZE_SUMMARY_PATH
    )

    policy = read_json(
        FINAL_POLICY_PATH
    )

    require(
        generation[
            "normalized_dataset_generation_completed"
        ],
        "Phase 7.8 is incomplete."
    )

    require(
        generation[
            "serialized_dataset_integrity_verified"
        ],
        "Phase 7.8 serialization verification failed."
    )

    require(
        freeze[
            "normalization_configuration_frozen"
        ],
        "Normalization policy is not frozen."
    )

    require(
        file_hash(FINAL_POLICY_PATH)
        == freeze["final_policy_sha256"],
        "Frozen policy hash mismatch."
    )

    require(
        freeze["visibility_threshold"] == 0.5,
        "Unexpected visibility threshold."
    )

    require(
        freeze["presence_threshold"] == 0.5,
        "Unexpected presence threshold."
    )

    require(
        freeze["image_minimum_torso_scale"] == 0.02,
        "Unexpected image torso threshold."
    )

    require(
        freeze["world_minimum_torso_scale"] == 0.10,
        "Unexpected world torso threshold."
    )

    require(
        freeze["policy_version"] == "1.0",
        "Unexpected normalization policy version."
    )

    require(
        policy["normalization_configuration_frozen"],
        "Final policy is not marked frozen."
    )

    paths = {

        "baseline_image_landmarks":
            BASELINE_IMAGE_LANDMARK_PATH,

        "baseline_world_landmarks":
            BASELINE_WORLD_LANDMARK_PATH,

        "final_normalization_policy":
            FINAL_POLICY_PATH,

        "normalized_image_landmarks":
            NORMALIZED_IMAGE_LANDMARK_PATH,

        "normalized_world_landmarks":
            NORMALIZED_WORLD_LANDMARK_PATH,

        "normalization_metadata":
            NORMALIZATION_METADATA_PATH
    }

    expected_hashes = {

        **generation["input_file_sha256"],

        **generation["output_file_sha256"]
    }

    actual_hashes = {}

    for name, path in paths.items():

        actual_hashes[name] = file_hash(path)

        require(
            actual_hashes[name]
            == expected_hashes[name],
            f"File integrity failure: {name}"
        )

    print("Prerequisite verification: PASSED")

    print("Frozen policy integrity: PASSED")

    print("Input and output file hashes: PASSED")

    return generation, freeze, paths, actual_hashes


# ============================================================
# 4. LOAD AND ALIGN DATASETS
# ============================================================

def load_datasets():

    datasets = {

        "baseline_image":
            read_csv(BASELINE_IMAGE_LANDMARK_PATH),

        "baseline_world":
            read_csv(BASELINE_WORLD_LANDMARK_PATH),

        "normalized_image":
            read_csv(NORMALIZED_IMAGE_LANDMARK_PATH),

        "normalized_world":
            read_csv(NORMALIZED_WORLD_LANDMARK_PATH),

        "metadata":
            read_csv(NORMALIZATION_METADATA_PATH)
    }

    reference = datasets[
        "baseline_image"
    ].sort_values(
        "sha256"
    ).reset_index(drop=True)

    require(
        len(reference) == 6920,
        "Unexpected baseline record count."
    )

    reference_hashes = reference[
        "sha256"
    ].tolist()

    for name, dataframe in datasets.items():

        require(
            dataframe["sha256"].is_unique,
            f"Duplicate identifiers: {name}"
        )

        require(
            set(dataframe["sha256"])
            == set(reference_hashes),
            f"Identifier mismatch: {name}"
        )

        dataframe = dataframe.set_index(
            "sha256"
        ).loc[
            reference_hashes
        ].reset_index().copy()

        for column in IDENTIFIERS:

            require(
                dataframe[column].notna().all(),
                f"Missing identifiers: {name}, {column}"
            )

            require(
                np.array_equal(
                    dataframe[column].astype(str),
                    reference[column].astype(str)
                ),
                f"Identifier alignment failed: "
                f"{name}, {column}"
            )

        datasets[name] = dataframe

    split_counts = reference[
        "split"
    ].value_counts().to_dict()

    require(
        split_counts == EXPECTED_SPLITS,
        "Unexpected split distribution."
    )

    require(
        datasets["normalized_image"].shape
        == (6920, 237),
        "Invalid image dataset shape."
    )

    require(
        datasets["normalized_world"].shape
        == (6920, 237),
        "Invalid world dataset shape."
    )

    require(
        datasets["metadata"].shape
        == (6920, 19),
        "Invalid metadata shape."
    )

    require(
        reference.groupby(
            "similarity_group_id"
        )["split"].nunique().max() == 1,
        "Similarity group leakage detected."
    )

    print("\nDataset alignment: PASSED")

    print("Original split preservation: PASSED")

    print("Similarity group isolation: PASSED")

    return datasets


# ============================================================
# 5. EXTRACT EXPLICIT LANDMARK COLUMNS
# ============================================================

def extract_landmarks(dataframe, prefix):

    columns = [

        f"{prefix}_{name}_{attribute}"

        for name in POSE_LANDMARK_NAMES

        for attribute in ATTRIBUTES
    ]

    require(
        len(columns) == 165,
        "Unexpected landmark schema."
    )

    return dataframe[columns].to_numpy(
        dtype=np.float64
    ).reshape(-1, 33, 5)


def extract_masks(dataframe, prefix):

    columns = [

        f"{prefix}_{name}"

        for name in POSE_LANDMARK_NAMES
    ]

    values = dataframe[columns].to_numpy(
        dtype=np.float64
    )

    require(
        np.isin(values, [0, 1]).all(),
        f"Invalid binary mask: {prefix}"
    )

    return values.astype(bool)


# ============================================================
# 6. INDEPENDENT RELIABILITY CALCULATION
# ============================================================

def calculate_reliability(
    landmarks,
    visibility_threshold,
    presence_threshold
):

    finite = np.isfinite(
        landmarks
    ).all(axis=1)

    visibility = landmarks[:, 3]

    presence = landmarks[:, 4]

    confidence_valid = (

        (visibility >= 0)

        & (visibility <= 1)

        & (presence >= 0)

        & (presence <= 1)
    )

    reliable = (

        finite

        & confidence_valid

        & (visibility >= visibility_threshold)

        & (presence >= presence_threshold)
    )

    return reliable


# ============================================================
# 7. INDEPENDENT NORMALIZATION FORMULA
# ============================================================

def calculate_expected(
    original,
    source,
    width,
    height,
    freeze
):

    reliable = calculate_reliability(

        original,

        freeze["visibility_threshold"],

        freeze["presence_threshold"]
    )

    coordinates = original[
        :, :3
    ].copy()

    if source == "image":

        require(
            np.isfinite(width)
            and np.isfinite(height)
            and width > 0
            and height > 0,
            "Invalid image dimensions."
        )

        coordinates[:, 1] *= height / width

        dimensions = 2

        minimum_scale = freeze[
            "image_minimum_torso_scale"
        ]

    elif source == "world":

        dimensions = 3

        minimum_scale = freeze[
            "world_minimum_torso_scale"
        ]

    else:

        raise ValueError(
            f"Unknown coordinate source: {source}"
        )

    expected = np.full(
        (33, 3),
        np.nan,
        dtype=np.float64
    )

    available = np.zeros(
        33,
        dtype=bool
    )

    result = {

        "expected_coordinates": expected,

        "reliability_mask": reliable,

        "coordinate_mask": available,

        "original_geometry": coordinates,

        "hip_center": None,

        "torso_scale": np.nan,

        "dimensions": dimensions,

        "valid": False,

        "reason": "unreliable_primary_anchors"
    }

    # Both hips and both shoulders
    # must satisfy the frozen policy.

    if not reliable[ANCHOR_INDICES].all():

        return result

    hip_center = (

        coordinates[23]

        + coordinates[24]

    ) / 2.0

    shoulder_center = (

        coordinates[11]

        + coordinates[12]

    ) / 2.0

    torso_vector = (

        shoulder_center[:dimensions]

        - hip_center[:dimensions]
    )

    torso_scale = float(
        np.linalg.norm(torso_vector)
    )

    result["hip_center"] = hip_center

    result["torso_scale"] = torso_scale

    if (

        not np.isfinite(torso_scale)

        or torso_scale <= 1e-8
    ):

        result["reason"] = (
            "invalid_numerical_scale"
        )

        return result

    if torso_scale < minimum_scale:

        result["reason"] = (
            "torso_scale_below_threshold"
        )

        return result

    expected[reliable] = (

        coordinates[reliable] - hip_center

    ) / torso_scale

    available = reliable.copy()

    result.update({

        "expected_coordinates": expected,

        "coordinate_mask": available,

        "valid": True,

        "reason": "valid"
    })

    return result


# ============================================================
# 8. VERIFY ONE SAVED REPRESENTATION
# ============================================================

def verify_representation(
    original,
    normalized,
    saved_reliability,
    saved_available,
    saved_valid,
    source,
    width,
    height,
    freeze,
    sha256,
    split
):

    expected = calculate_expected(

        original,

        source,

        width,

        height,

        freeze
    )

    reliable = expected[
        "reliability_mask"
    ]

    available = expected[
        "coordinate_mask"
    ]

    valid = expected["valid"]

    coordinates = normalized[:, :3]

    reliability_match = np.array_equal(

        saved_reliability,

        reliable
    )

    coordinate_mask_match = np.array_equal(

        saved_available,

        available
    )

    eligibility_match = (

        parse_boolean(saved_valid) == valid
    )

    confidence_match = np.allclose(

        original[:, 3:],

        normalized[:, 3:],

        atol=TOLERANCE,

        rtol=0,

        equal_nan=True
    )

    missing_are_nan = np.isnan(

        coordinates[~available]

    ).all()

    available_are_finite = np.isfinite(

        coordinates[available]

    ).all()

    coordinate_match = np.allclose(

        coordinates,

        expected["expected_coordinates"],

        atol=TOLERANCE,

        rtol=0,

        equal_nan=True
    )

    require(
        reliability_match,
        f"Reliability mask mismatch: {sha256}, {source}"
    )

    require(
        coordinate_mask_match,
        f"Coordinate mask mismatch: {sha256}, {source}"
    )

    require(
        eligibility_match,
        f"Eligibility mismatch: {sha256}, {source}"
    )

    require(
        confidence_match,
        f"Confidence mismatch: {sha256}, {source}"
    )

    require(
        missing_are_nan,
        f"Invalid missing coordinates: {sha256}, {source}"
    )

    require(
        available_are_finite,
        f"Nonfinite coordinates: {sha256}, {source}"
    )

    require(
        coordinate_match,
        f"Independent coordinate mismatch: "
        f"{sha256}, {source}"
    )

    require(
        not (saved_available & ~saved_reliability).any(),
        f"Invalid mask subset: {sha256}, {source}"
    )

    require(
        not np.isinf(coordinates).any(),
        f"Infinite coordinate detected: {sha256}"
    )

    record = {

        "sha256": sha256,

        "split": split,

        "source": source,

        "normalization_valid": valid,

        "independent_reason":
            expected["reason"],

        "reliable_landmarks":
            int(reliable.sum()),

        "available_landmarks":
            int(available.sum()),

        "torso_scale":
            expected["torso_scale"],

        "coordinate_error": np.nan,

        "hip_center_error": np.nan,

        "unit_torso_error": np.nan,

        "reconstruction_error": np.nan,

        "distance_error": np.nan,

        "direction_error": np.nan,

        "confidence_preserved": True,

        "reliability_mask_matches": True,

        "coordinate_mask_matches": True,

        "eligibility_matches": True,

        "numerical_validation_passed": True
    }

    # Invalid geometry is expected for
    # records that fail the frozen policy.

    if not valid:

        require(
            not available.any(),
            "Invalid geometry contains available landmarks."
        )

        return record

    scale = expected["torso_scale"]

    hip_center = expected["hip_center"]

    dimensions = expected["dimensions"]

    geometry = expected["original_geometry"]

    # --------------------------------------------------------
    # A. Independent coordinate comparison
    # --------------------------------------------------------

    coordinate_error = maximum_absolute_error(

        coordinates[available],

        expected[
            "expected_coordinates"
        ][available]
    )

    # --------------------------------------------------------
    # B. Hip midpoint at origin
    # --------------------------------------------------------

    normalized_hip = coordinates[
        HIP_INDICES
    ].mean(axis=0)

    hip_center_error = float(
        np.linalg.norm(normalized_hip)
    )

    # --------------------------------------------------------
    # C. Unit torso length
    # --------------------------------------------------------

    normalized_shoulder = coordinates[
        SHOULDER_INDICES
    ].mean(axis=0)

    normalized_torso = np.linalg.norm(

        normalized_shoulder[:dimensions]

        - normalized_hip[:dimensions]
    )

    unit_torso_error = float(

        abs(normalized_torso - 1.0)
    )

    # --------------------------------------------------------
    # D. Coordinate reconstruction
    # --------------------------------------------------------

    reconstructed = (

        coordinates[available] * scale

        + hip_center
    )

    reconstruction_error = maximum_absolute_error(

        reconstructed,

        geometry[available]
    )

    # --------------------------------------------------------
    # E. Pairwise skeletal distances
    # --------------------------------------------------------

    original_points = geometry[
        available
    ]

    normalized_points = coordinates[
        available
    ]

    original_vectors = (

        original_points[:, None, :]

        - original_points[None, :, :]
    )

    normalized_vectors = (

        normalized_points[:, None, :]

        - normalized_points[None, :, :]
    )

    original_distances = np.linalg.norm(

        original_vectors,

        axis=2
    )

    normalized_distances = np.linalg.norm(

        normalized_vectors,

        axis=2
    )

    distance_error = maximum_absolute_error(

        original_distances,

        normalized_distances * scale
    )

    # --------------------------------------------------------
    # F. Direction and orientation preservation
    # --------------------------------------------------------

    direction_error = maximum_absolute_error(

        original_vectors,

        normalized_vectors * scale
    )

    errors = {

        "coordinate_error":
            coordinate_error,

        "hip_center_error":
            hip_center_error,

        "unit_torso_error":
            unit_torso_error,

        "reconstruction_error":
            reconstruction_error,

        "distance_error":
            distance_error,

        "direction_error":
            direction_error
    }

    for name, value in errors.items():

        require(

            np.isfinite(value)

            and value <= TOLERANCE,

            f"{name} exceeded tolerance: "
            f"{sha256}, {source}, {value}"
        )

    record.update(errors)

    return record


# ============================================================
# 9. VALIDATE COMPLETE DATASETS
# ============================================================

def validate_all(datasets, freeze):

    baseline = datasets["baseline_image"]

    metadata = datasets["metadata"]

    records = []

    for source, prefix in [

        ("image", "lm"),

        ("world", "world")
    ]:

        original_df = datasets[
            f"baseline_{source}"
        ]

        normalized_df = datasets[
            f"normalized_{source}"
        ]

        original_array = extract_landmarks(

            original_df,

            prefix
        )

        normalized_array = extract_landmarks(

            normalized_df,

            "norm"
        )

        reliability_masks = extract_masks(

            normalized_df,

            "reliable"
        )

        coordinate_masks = extract_masks(

            normalized_df,

            "available"
        )

        require(

            normalized_df[
                "coordinate_source"
            ].eq(source).all(),

            f"Incorrect coordinate source: {source}"
        )

        print(
            f"\nValidating {source.upper()} representations"
        )

        for index in tqdm(

            range(len(baseline)),

            desc=f"{source} numerical validation"
        ):

            row = baseline.iloc[index]

            meta = metadata.iloc[index]

            record = verify_representation(

                original_array[index],

                normalized_array[index],

                reliability_masks[index],

                coordinate_masks[index],

                normalized_df.iloc[index][
                    "normalization_valid"
                ],

                source,

                float(row["width"]),

                float(row["height"]),

                freeze,

                row["sha256"],

                row["split"]
            )

            require(

                record["normalization_valid"]

                == parse_boolean(

                    meta[
                        f"{source}_normalization_valid"
                    ]
                ),

                "Metadata eligibility mismatch."
            )

            require(

                record["reliable_landmarks"]

                == int(

                    meta[
                        f"{source}_reliable_landmarks"
                    ]
                ),

                "Metadata reliability count mismatch."
            )

            require(

                record["available_landmarks"]

                == int(

                    meta[
                        f"{source}_available_landmarks"
                    ]
                ),

                "Metadata availability count mismatch."
            )

            require(

                33 - record["available_landmarks"]

                == int(

                    meta[
                        f"{source}_missing_landmarks"
                    ]
                ),

                "Metadata missing count mismatch."
            )

            records.append(record)

    details = pd.DataFrame(records)

    require(
        len(details) == 13840,
        "Unexpected representation count."
    )

    require(

        not details.duplicated(

            ["sha256", "source"]

        ).any(),

        "Duplicate representation records."
    )

    return details


# ============================================================
# 10. VERIFY SOURCE AVAILABILITY
# ============================================================

def verify_source_availability(
    details,
    metadata,
    generation
):

    availability = details.pivot(

        index="sha256",

        columns="source",

        values="normalization_valid"
    )

    availability = availability.loc[
        metadata["sha256"]
    ]

    image_valid = availability[
        "image"
    ].to_numpy(dtype=bool)

    world_valid = availability[
        "world"
    ].to_numpy(dtype=bool)

    labels = np.select(

        [

            image_valid & world_valid,

            image_valid & ~world_valid,

            ~image_valid & world_valid
        ],

        [

            "both",

            "image_only",

            "world_only"
        ],

        default="neither"
    )

    require(

        np.array_equal(

            labels,

            metadata[
                "source_availability"
            ].to_numpy()
        ),

        "Source availability metadata mismatch."
    )

    counts = {

        "both_sources_eligible":
            int((image_valid & world_valid).sum()),

        "image_only_eligible":
            int((image_valid & ~world_valid).sum()),

        "world_only_eligible":
            int((~image_valid & world_valid).sum()),

        "neither_source_eligible":
            int((~image_valid & ~world_valid).sum())
    }

    for name, count in counts.items():

        require(

            count == generation[name],

            f"Generation summary mismatch: {name}"
        )

    print("\nSource availability verification: PASSED")

    return counts


# ============================================================
# 11. CREATE SOURCE SUMMARY
# ============================================================

def create_source_summary(details, generation):

    records = []

    error_columns = [

        "coordinate_error",

        "hip_center_error",

        "unit_torso_error",

        "reconstruction_error",

        "distance_error",

        "direction_error"
    ]

    for source in ["image", "world"]:

        subset = details.loc[

            details["source"].eq(source)
        ]

        valid = subset.loc[

            subset["normalization_valid"]
        ]

        record = {

            "source": source,

            "representations": len(subset),

            "valid_normalization": len(valid),

            "invalid_normalization":
                len(subset) - len(valid),

            "normalization_coverage":
                100 * len(valid) / len(subset),

            "reliable_landmark_instances":
                int(subset["reliable_landmarks"].sum()),

            "available_landmark_instances":
                int(subset["available_landmarks"].sum()),

            "all_numerical_checks_passed":

                bool(
                    subset[
                        "numerical_validation_passed"
                    ].all()
                )
        }

        for column in error_columns:

            record[
                f"maximum_{column}"
            ] = float(valid[column].max())

        require(

            record["valid_normalization"]

            == generation[
                f"{source}_normalization_valid"
            ],

            "Normalization coverage mismatch."
        )

        require(

            record["reliable_landmark_instances"]

            == generation[
                f"{source}_reliable_landmark_instances"
            ],

            "Reliability total mismatch."
        )

        require(

            record["available_landmark_instances"]

            == generation[
                f"{source}_available_landmark_instances"
            ],

            "Availability total mismatch."
        )

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# 12. TRAINING-ONLY NUMERICAL VISUALIZATIONS
# ============================================================

def create_figures(details):

    train = details.loc[

        details["split"].eq("train")

        & details["normalization_valid"]
    ]

    error_columns = [

        "coordinate_error",

        "hip_center_error",

        "unit_torso_error",

        "reconstruction_error",

        "distance_error",

        "direction_error"
    ]

    labels = [

        "Coordinate",

        "Hip centre",

        "Unit torso",

        "Reconstruction",

        "Distance",

        "Direction"
    ]

    # A. Maximum numerical errors

    image_errors = []

    world_errors = []

    for column in error_columns:

        image_errors.append(

            train.loc[
                train["source"].eq("image"),
                column
            ].max()
        )

        world_errors.append(

            train.loc[
                train["source"].eq("world"),
                column
            ].max()
        )

    x = np.arange(len(labels))

    # Plot zero errors at a small positive
    # display floor for the logarithmic axis.
    # The CSV reports retain actual values.

    display_floor = 1e-18

    plt.figure(figsize=(12, 6))

    plt.bar(

        x - 0.18,

        np.maximum(image_errors, display_floor),

        width=0.36,

        label="Image"
    )

    plt.bar(

        x + 0.18,

        np.maximum(world_errors, display_floor),

        width=0.36,

        label="World"
    )

    plt.axhline(

        TOLERANCE,

        linestyle="--",

        label="Acceptance tolerance"
    )

    plt.yscale("log")

    plt.xticks(
        x,
        labels,
        rotation=20
    )

    plt.ylabel("Maximum absolute error")

    plt.title(
        "Training Numerical Validation Errors\n"
        "Zero errors displayed at 1e-18"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        NORMALIZATION_NUMERICAL_FIGURES_DIR /

        "maximum_numerical_errors.png",

        dpi=200
    )

    plt.close()

    # B. Coordinate reconstruction errors

    plt.figure(figsize=(10, 5))

    for source in ["image", "world"]:

        values = train.loc[

            train["source"].eq(source),

            "reconstruction_error"
        ].to_numpy()

        plt.hist(

            np.log10(

                np.maximum(values, display_floor)
            ),

            bins=30,

            histtype="step",

            linewidth=2,

            label=source.capitalize()
        )

    plt.xlabel(
        "log10 reconstruction error "
        "(zero displayed at -18)"
    )

    plt.ylabel("Training representations")

    plt.title(
        "Coordinate Reconstruction Error Distribution"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        NORMALIZATION_NUMERICAL_FIGURES_DIR /

        "reconstruction_error_distribution.png",

        dpi=200
    )

    plt.close()

    print("\nTraining numerical figures saved.")


# ============================================================
# 13. CREATE FINAL VALIDATION SUMMARY
# ============================================================

def create_summary(
    details,
    source_summary,
    availability,
    paths,
    original_hashes
):

    for name, path in paths.items():

        require(

            file_hash(path) == original_hashes[name],

            f"Protected input changed: {name}"
        )

    image = source_summary.loc[

        source_summary["source"].eq("image")

    ].iloc[0]

    world = source_summary.loc[

        source_summary["source"].eq("world")

    ].iloc[0]

    valid = details.loc[

        details["normalization_valid"]
    ]

    split_counts = details.groupby(

        "split"

    )["sha256"].nunique().to_dict()

    require(

        split_counts == EXPECTED_SPLITS,

        "Validation split count mismatch."
    )

    summary = {

        "phase": "7.9",

        "validation_method":
            "independent_numpy_reconstruction",

        "landmark_normalizer_imported":
            False,

        "total_images_verified":
            int(details["sha256"].nunique()),

        "total_representations_verified":
            len(details),

        "landmark_instances_verified":
            len(details) * 33,

        "split_distribution":
            split_counts,

        "image_representations_verified":
            int(image["representations"]),

        "world_representations_verified":
            int(world["representations"]),

        "image_normalization_valid":
            int(image["valid_normalization"]),

        "world_normalization_valid":
            int(world["valid_normalization"]),

        "image_normalization_invalid":
            int(image["invalid_normalization"]),

        "world_normalization_invalid":
            int(world["invalid_normalization"]),

        "image_normalization_coverage":
            float(image["normalization_coverage"]),

        "world_normalization_coverage":
            float(world["normalization_coverage"]),

        "numerical_tolerance":
            TOLERANCE,

        "maximum_independent_coordinate_error":
            float(valid["coordinate_error"].max()),

        "maximum_hip_center_error":
            float(valid["hip_center_error"].max()),

        "maximum_unit_torso_error":
            float(valid["unit_torso_error"].max()),

        "maximum_reconstruction_error":
            float(valid["reconstruction_error"].max()),

        "maximum_distance_error":
            float(valid["distance_error"].max()),

        "maximum_direction_error":
            float(valid["direction_error"].max()),

        "reliability_mask_mismatches":
            0,

        "coordinate_mask_mismatches":
            0,

        "eligibility_mismatches":
            0,

        "confidence_preservation_verified":
            True,

        "metadata_consistency_verified":
            True,

        "independent_coordinate_verification_passed":
            True,

        "hip_center_verification_passed":
            True,

        "unit_torso_verification_passed":
            True,

        "coordinate_reconstruction_verified":
            True,

        "skeletal_distance_preservation_verified":
            True,

        "orientation_preservation_verified":
            True,

        "missing_coordinate_handling_verified":
            True,

        "similarity_group_leakage":
            0,

        "original_split_assignments_preserved":
            True,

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

        "preprocessing_parameters_fitted":
            False,

        "validation_used_for_policy_selection":
            False,

        "test_used_for_policy_selection":
            False,

        "visualization_partition":
            "train",

        "imputation_applied":
            False,

        "recovered_landmarks_merged":
            False,

        "images_removed_from_primary_dataset":
            0,

        "anatomical_accuracy_established":
            False,

        "numerical_validation_passed":
            True,

        "ready_for_normalization_visualization":
            True,

        **availability
    }

    return summary


# ============================================================
# 14. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 7.9: INDEPENDENT NUMERICAL VALIDATION"
    )

    print("=" * 70)

    (

        generation,

        freeze,

        paths,

        original_hashes

    ) = verify_prerequisites()

    datasets = load_datasets()

    details = validate_all(

        datasets,

        freeze
    )

    availability = verify_source_availability(

        details,

        datasets["metadata"],

        generation
    )

    source_summary = create_source_summary(

        details,

        generation
    )

    print("\nSOURCE VALIDATION SUMMARY")

    print(
        source_summary.to_string(index=False)
    )

    create_figures(details)

    summary = create_summary(

        details,

        source_summary,

        availability,

        paths,

        original_hashes
    )

    details.to_csv(

        NORMALIZATION_NUMERICAL_DETAILS_PATH,

        index=False,

        na_rep="NaN"
    )

    source_summary.to_csv(

        NORMALIZATION_NUMERICAL_SOURCE_PATH,

        index=False
    )

    NORMALIZATION_NUMERICAL_SUMMARY_PATH.write_text(

        json.dumps(

            summary,

            indent=4,

            allow_nan=False
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("NUMERICAL VALIDATION SUMMARY")

    print("=" * 70)

    print(

        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nREPORTS SAVED")

    print(
        NORMALIZATION_NUMERICAL_SUMMARY_PATH
    )

    print(
        NORMALIZATION_NUMERICAL_DETAILS_PATH
    )

    print(
        NORMALIZATION_NUMERICAL_SOURCE_PATH
    )

    print(
        NORMALIZATION_NUMERICAL_FIGURES_DIR
    )

    print(
        "\nPHASE 7.9 COMPLETED SUCCESSFULLY"
    )

    print(
        "READY FOR PHASE 7.10: "
        "NORMALIZED SKELETON VISUALIZATION"
    )


if __name__ == "__main__":

    main()