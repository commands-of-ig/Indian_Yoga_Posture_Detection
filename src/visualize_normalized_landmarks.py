"""
Phase 7.10: Normalized Skeleton Visualization and EDA

Training-only exploratory analysis.

- Original image skeleton visualization
- Normalized image skeleton visualization
- Normalized 3D world skeleton visualization
- Class-wise normalization coverage
- Landmark availability analysis
- Coordinate distribution analysis
- Unavailable geometry visualization

No normalization policy modification.
No imputation.
No model training.
No validation or test exploratory analysis.
"""

import json
import hashlib

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image, ImageOps
from tqdm import tqdm

from config import (
    PROJECT_ROOT,
    REPORTS_DIR,
    ASANA_CLASSES,
    ASANA_MANIFEST_PATH,
    RANDOM_STATE,
    POSE_LANDMARK_NAMES,
    BASELINE_IMAGE_LANDMARK_PATH,
    BASELINE_WORLD_LANDMARK_PATH,
    NORMALIZED_IMAGE_LANDMARK_PATH,
    NORMALIZED_WORLD_LANDMARK_PATH,
    NORMALIZATION_METADATA_PATH,
    NORMALIZATION_NUMERICAL_SUMMARY_PATH,
    NORMALIZED_SKELETON_FIGURES_DIR,
    NORMALIZED_EDA_FIGURES_DIR,
    NORMALIZED_VISUALIZATION_SUMMARY_PATH,
    NORMALIZED_CLASS_ANALYSIS_PATH,
    NORMALIZED_LANDMARK_ANALYSIS_PATH,
    NORMALIZED_VISUALIZATION_SAMPLES_PATH,
    NORMALIZED_COORDINATE_STATISTICS_PATH,
    NORMALIZED_VISUALIZATION_SAMPLES_PER_CLASS
)


# ============================================================
# 1. CONSTANTS
# ============================================================

ATTRIBUTES = [
    "x", "y", "z", "visibility", "presence"
]

EXPECTED_TRAINING_IMAGES = 4846

CORE_JOINTS = [
    11, 12, 13, 14, 15, 16,
    23, 24, 25, 26, 27, 28
]

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),

    (11, 12),

    (11, 13), (13, 15),
    (15, 17), (15, 19), (15, 21),
    (17, 19),

    (12, 14), (14, 16),
    (16, 18), (16, 20), (16, 22),
    (18, 20),

    (11, 23), (12, 24), (23, 24),

    (23, 25), (25, 27),
    (27, 29), (29, 31), (27, 31),

    (24, 26), (26, 28),
    (28, 30), (30, 32), (28, 32)
]

LEFT_JOINTS = {
    1, 2, 3, 7, 9,
    11, 13, 15, 17, 19, 21,
    23, 25, 27, 29, 31
}

RIGHT_JOINTS = {
    4, 5, 6, 8, 10,
    12, 14, 16, 18, 20, 22,
    24, 26, 28, 30, 32
}

LEFT_COLOR = "#2563eb"
RIGHT_COLOR = "#dc2626"
CENTER_COLOR = "#16a34a"
BONE_COLOR = "#64748b"

sns.set_theme(style="whitegrid")


# ============================================================
# 2. UTILITIES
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


def read_training_csv(path):

    # Retain only training records for EDA.

    parts = []

    for chunk in pd.read_csv(
        path,
        dtype={"sha256": str},
        chunksize=1000
    ):

        selected = chunk.loc[
            chunk["split"].eq("train")
        ]

        if not selected.empty:

            parts.append(selected.copy())

    require(
        len(parts) > 0,
        f"No training records: {path}"
    )

    return pd.concat(
        parts,
        ignore_index=True
    )


def save_figure(fig, path):

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


def joint_color(index):

    if index in LEFT_JOINTS:

        return LEFT_COLOR

    if index in RIGHT_JOINTS:

        return RIGHT_COLOR

    return CENTER_COLOR


# ============================================================
# 3. VERIFY PREREQUISITES
# ============================================================

def verify_prerequisites():

    numerical = read_json(
        NORMALIZATION_NUMERICAL_SUMMARY_PATH
    )

    generation = read_json(
        REPORTS_DIR /
        "normalization_generation_summary.json"
    )

    freeze = read_json(
        REPORTS_DIR /
        "normalization_policy_freeze_summary.json"
    )

    require(
        numerical["numerical_validation_passed"],
        "Phase 7.9 has not passed."
    )

    require(
        numerical[
            "ready_for_normalization_visualization"
        ],
        "Visualization prerequisite failed."
    )

    require(
        numerical["total_images_verified"] == 6920,
        "Unexpected validated image count."
    )

    require(
        numerical["similarity_group_leakage"] == 0,
        "Similarity group leakage detected."
    )

    require(
        freeze["normalization_configuration_frozen"],
        "Normalization policy is not frozen."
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
            REPORTS_DIR /
            "final_normalization_policy.json"
    }

    expected_hashes = {
        **generation["input_file_sha256"],
        **generation["output_file_sha256"]
    }

    hashes = {}

    for name, path in paths.items():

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

    return paths, hashes, freeze


# ============================================================
# 4. LOAD TRAINING DATA
# ============================================================

def load_training_data():

    datasets = {

        "baseline_image":
            read_training_csv(
                BASELINE_IMAGE_LANDMARK_PATH
            ),

        "baseline_world":
            read_training_csv(
                BASELINE_WORLD_LANDMARK_PATH
            ),

        "normalized_image":
            read_training_csv(
                NORMALIZED_IMAGE_LANDMARK_PATH
            ),

        "normalized_world":
            read_training_csv(
                NORMALIZED_WORLD_LANDMARK_PATH
            ),

        "metadata":
            read_training_csv(
                NORMALIZATION_METADATA_PATH
            )
    }

    reference = datasets[
        "baseline_image"
    ].sort_values(
        "sha256"
    ).reset_index(drop=True)

    require(
        len(reference) == EXPECTED_TRAINING_IMAGES,
        "Unexpected training record count."
    )

    hashes = reference["sha256"].tolist()

    for name, df in datasets.items():

        require(
            df["sha256"].is_unique,
            f"Duplicate identifiers: {name}"
        )

        require(
            set(df["sha256"]) == set(hashes),
            f"Identifier mismatch: {name}"
        )

        df = df.set_index(
            "sha256"
        ).loc[hashes].reset_index()

        for column in [
            "sha256",
            "similarity_group_id",
            "split"
        ]:

            require(
                np.array_equal(
                    df[column].astype(str),
                    reference[column].astype(str)
                ),
                f"Alignment mismatch: {name}, {column}"
            )

        require(
            df["split"].eq("train").all(),
            "Non-training record encountered."
        )

        datasets[name] = df

    manifest = pd.read_csv(
        ASANA_MANIFEST_PATH,
        usecols=["sha256", "asana_name"],
        dtype={"sha256": str}
    )

    require(
        manifest["sha256"].is_unique,
        "Duplicate asana manifest identifiers."
    )

    label_map = manifest.set_index(
        "sha256"
    )["asana_name"]

    metadata = datasets["metadata"].copy()

    metadata["asana_name"] = (
        metadata["sha256"].map(label_map)
    )

    metadata["image_path"] = reference[
        "image_path"
    ].to_numpy()

    metadata["row_index"] = np.arange(
        len(metadata)
    )

    for source in ["image", "world"]:

        column = f"{source}_normalization_valid"

        metadata[column] = metadata[
            column
        ].map(parse_boolean)

    datasets["metadata"] = metadata

    require(
        set(
            metadata["asana_name"].dropna().unique()
        ) == set(ASANA_CLASSES),
        "Not all ten asana classes are present."
    )

    print("\nTRAINING DATA")
    print(f"Training records: {len(metadata)}")

    print(
        "Asana-labeled records:",
        metadata["asana_name"].notna().sum()
    )

    print(
        "Records without resolved asana label:",
        metadata["asana_name"].isna().sum()
    )

    print("Training dataset alignment: PASSED")

    return datasets


# ============================================================
# 5. EXTRACT LANDMARK ARRAYS AND MASKS
# ============================================================

def extract_landmarks(df, prefix):

    columns = [
        f"{prefix}_{name}_{attribute}"

        for name in POSE_LANDMARK_NAMES

        for attribute in ATTRIBUTES
    ]

    return df[columns].to_numpy(
        dtype=np.float64
    ).reshape(-1, 33, 5)


def extract_masks(df, prefix):

    columns = [
        f"{prefix}_{name}"

        for name in POSE_LANDMARK_NAMES
    ]

    values = df[columns].to_numpy(
        dtype=np.float64
    )

    require(
        np.isin(values, [0, 1]).all(),
        f"Invalid mask: {prefix}"
    )

    return values.astype(bool)


def prepare_arrays(datasets):

    arrays = {}

    for source, prefix in [
        ("image", "lm"),
        ("world", "world")
    ]:

        baseline = datasets[
            f"baseline_{source}"
        ]

        normalized = datasets[
            f"normalized_{source}"
        ]

        arrays[f"{source}_original"] = (
            extract_landmarks(
                baseline,
                prefix
            )
        )

        arrays[f"{source}_normalized"] = (
            extract_landmarks(
                normalized,
                "norm"
            )
        )

        arrays[f"{source}_reliable"] = (
            extract_masks(
                normalized,
                "reliable"
            )
        )

        arrays[f"{source}_available"] = (
            extract_masks(
                normalized,
                "available"
            )
        )

        coordinates = arrays[
            f"{source}_normalized"
        ][:, :, :3]

        available = arrays[
            f"{source}_available"
        ]

        require(
            np.isfinite(
                coordinates[available]
            ).all(),
            "Available coordinates are nonfinite."
        )

        require(
            np.isnan(
                coordinates[~available]
            ).all(),
            "Unavailable coordinates are not NaN."
        )

        require(
            not (
                available
                & ~arrays[f"{source}_reliable"]
            ).any(),
            "Invalid coordinate mask subset."
        )

    print("Landmark array verification: PASSED")

    return arrays


# ============================================================
# 6. SELECT REPRESENTATIVE TRAINING EXAMPLES
# ============================================================

def select_examples(metadata, arrays):

    selection = metadata.copy()

    selection["image_available_count"] = (
        arrays["image_available"].sum(axis=1)
    )

    selection["world_available_count"] = (
        arrays["world_available"].sum(axis=1)
    )

    selection["total_available_count"] = (

        selection["image_available_count"]

        + selection["world_available_count"]
    )

    selection = selection.loc[

        selection["image_normalization_valid"]

        & selection["world_normalization_valid"]

        & selection["asana_name"].notna()
    ]

    samples = []

    for asana in ASANA_CLASSES:

        subset = selection.loc[
            selection["asana_name"].eq(asana)
        ].sort_values(
            ["total_available_count", "sha256"],
            ascending=[False, True]
        )

        # Avoid selecting multiple images from
        # the same similarity group within a class.

        subset = subset.drop_duplicates(
            "similarity_group_id"
        )

        require(
            len(subset)
            >= NORMALIZED_VISUALIZATION_SAMPLES_PER_CLASS,
            f"Insufficient examples: {asana}"
        )

        # Select high, median and low availability
        # examples rather than only perfect examples.

        positions = np.linspace(
            0,
            len(subset) - 1,
            NORMALIZED_VISUALIZATION_SAMPLES_PER_CLASS,
            dtype=int
        )

        selected = subset.iloc[
            positions
        ].copy()

        selected["selection_type"] = [
            "high_availability",
            "median_availability",
            "low_availability"
        ] if len(selected) == 3 else [
            f"availability_rank_{i + 1}"
            for i in range(len(selected))
        ]

        samples.append(selected)

    return pd.concat(
        samples,
        ignore_index=True
    )


# ============================================================
# 7. ORIGINAL IMAGE LOADING
# ============================================================

def load_image(relative_path):

    path = PROJECT_ROOT / str(relative_path)

    require(
        path.is_file(),
        f"Image file missing: {path}"
    )

    with Image.open(path) as image:

        image = ImageOps.exif_transpose(image)

        return np.asarray(
            image.convert("RGB")
        )


# ============================================================
# 8. TWO-DIMENSIONAL SKELETON DRAWING
# ============================================================

def draw_skeleton_2d(
    ax,
    coordinates,
    mask,
    normalized=False
):

    points = np.asarray(
        coordinates,
        dtype=np.float64
    )

    mask = (

        np.asarray(mask, dtype=bool)

        & np.isfinite(points[:, :2]).all(axis=1)
    )

    for start, end in POSE_CONNECTIONS:

        if mask[start] and mask[end]:

            ax.plot(
                points[[start, end], 0],
                points[[start, end], 1],
                color=BONE_COLOR,
                linewidth=1.8,
                alpha=0.9
            )

    for index in np.flatnonzero(mask):

        ax.scatter(
            points[index, 0],
            points[index, 1],
            color=joint_color(index),
            s=24,
            zorder=5
        )

    if normalized:

        ax.axhline(
            0,
            color="gray",
            linestyle="--",
            linewidth=0.8
        )

        ax.axvline(
            0,
            color="gray",
            linestyle="--",
            linewidth=0.8
        )

        ax.scatter(
            0, 0,
            color="black",
            marker="+",
            s=80,
            label="Hip centre"
        )

        ax.set_aspect(
            "equal",
            adjustable="box"
        )

        # MediaPipe image Y increases downward.

        ax.invert_yaxis()

        ax.set_xlabel("Normalized X")
        ax.set_ylabel("Normalized Y")

        ax.legend(
            loc="best",
            fontsize=7
        )


# ============================================================
# 9. THREE-DIMENSIONAL SKELETON DRAWING
# ============================================================

def draw_skeleton_3d(
    ax,
    coordinates,
    mask
):

    points = np.asarray(
        coordinates,
        dtype=np.float64
    )

    mask = (

        np.asarray(mask, dtype=bool)

        & np.isfinite(points).all(axis=1)
    )

    if not mask.any():

        ax.text2D(
            0.5,
            0.5,
            "Geometry unavailable",
            transform=ax.transAxes,
            ha="center"
        )

        return

    for start, end in POSE_CONNECTIONS:

        if mask[start] and mask[end]:

            ax.plot(
                points[[start, end], 0],
                points[[start, end], 2],
                -points[[start, end], 1],
                color=BONE_COLOR,
                linewidth=1.8
            )

    for index in np.flatnonzero(mask):

        ax.scatter(
            points[index, 0],
            points[index, 2],
            -points[index, 1],
            color=joint_color(index),
            s=20
        )

    ax.scatter(
        0, 0, 0,
        color="black",
        marker="+",
        s=80
    )

    # Display-only axis mapping:
    # X = horizontal
    # Z = estimated depth
    # -Y = upward display direction
    #
    # Stored normalized coordinates are unchanged.

    displayed = np.column_stack([
        points[mask, 0],
        points[mask, 2],
        -points[mask, 1]
    ])

    minimum = displayed.min(axis=0)
    maximum = displayed.max(axis=0)

    centre = (minimum + maximum) / 2

    radius = max(
        float((maximum - minimum).max()) / 2,
        0.5
    ) * 1.1

    ax.set_xlim(
        centre[0] - radius,
        centre[0] + radius
    )

    ax.set_ylim(
        centre[1] - radius,
        centre[1] + radius
    )

    ax.set_zlim(
        centre[2] - radius,
        centre[2] + radius
    )

    ax.set_box_aspect([1, 1, 1])

    ax.set_xlabel("X")
    ax.set_ylabel("Z (depth)")
    ax.set_zlabel("-Y")

    ax.view_init(
        elev=15,
        azim=-75
    )


# ============================================================
# 10. CREATE FOUR-PANEL COMPARISON
# ============================================================

def create_comparison(
    row,
    arrays,
    output_path
):

    index = int(row["row_index"])

    image = load_image(
        row["image_path"]
    )

    height, width = image.shape[:2]

    original = arrays[
        "image_original"
    ][index, :, :3].copy()

    original[:, 0] *= width
    original[:, 1] *= height

    original_mask = arrays[
        "image_reliable"
    ][index]

    image_normalized = arrays[
        "image_normalized"
    ][index, :, :3]

    world_normalized = arrays[
        "world_normalized"
    ][index, :, :3]

    image_mask = arrays[
        "image_available"
    ][index]

    world_mask = arrays[
        "world_available"
    ][index]

    fig = plt.figure(
        figsize=(17, 5.5)
    )

    ax1 = fig.add_subplot(141)
    ax2 = fig.add_subplot(142)
    ax3 = fig.add_subplot(143)

    ax4 = fig.add_subplot(
        144,
        projection="3d"
    )

    # Panel 1: Original image.

    ax1.imshow(image)

    ax1.set_title("Original image")

    ax1.axis("off")

    # Panel 2: Original reliable skeleton.

    ax2.imshow(image)

    draw_skeleton_2d(
        ax2,
        original,
        original_mask
    )

    ax2.set_xlim(0, width)

    ax2.set_ylim(height, 0)

    ax2.set_title(
        f"Original skeleton\n"
        f"{original_mask.sum()}/33 reliable"
    )

    ax2.axis("off")

    # Panel 3: Normalized image geometry.

    if image_mask.any():

        draw_skeleton_2d(
            ax3,
            image_normalized,
            image_mask,
            normalized=True
        )

    else:

        ax3.text(
            0.5,
            0.5,
            "Image geometry unavailable",
            ha="center",
            va="center",
            transform=ax3.transAxes
        )

        ax3.axis("off")

    ax3.set_title(
        f"Normalized image\n"
        f"{image_mask.sum()}/33 available"
    )

    # Panel 4: Normalized world geometry.

    draw_skeleton_3d(
        ax4,
        world_normalized,
        world_mask
    )

    ax4.set_title(
        f"Normalized world\n"
        f"{world_mask.sum()}/33 available"
    )

    asana = row["asana_name"]

    if pd.isna(asana):

        asana = "Unresolved asana label"

    fig.suptitle(
        f"{asana} | Training sample\n"
        f"SHA256: {row['sha256'][:16]}...",
        fontsize=13
    )

    save_figure(
        fig,
        output_path
    )


# ============================================================
# 11. GENERATE CLASS VISUALIZATIONS
# ============================================================

def visualize_samples(samples, arrays):

    records = []

    for number, row in tqdm(

        samples.iterrows(),

        total=len(samples),

        desc="Creating skeleton comparisons"
    ):

        asana = str(
            row["asana_name"]
        ).replace(" ", "_")

        filename = (

            f"{asana}_"

            f"{row['selection_type']}_"

            f"{row['sha256'][:10]}.png"
        )

        output_path = (

            NORMALIZED_SKELETON_FIGURES_DIR

            / filename
        )

        create_comparison(
            row,
            arrays,
            output_path
        )

        records.append({

            "sha256": row["sha256"],

            "asana_name": row["asana_name"],

            "split": "train",

            "similarity_group_id":
                row["similarity_group_id"],

            "selection_type":
                row["selection_type"],

            "image_available_landmarks":
                int(row["image_available_count"]),

            "world_available_landmarks":
                int(row["world_available_count"]),

            "figure_path":
                output_path.relative_to(
                    PROJECT_ROOT
                ).as_posix()
        })

    return pd.DataFrame(records)


# ============================================================
# 12. VISUALIZE UNAVAILABLE GEOMETRY
# ============================================================

def visualize_exceptions(metadata, arrays):

    exception_dir = (

        NORMALIZED_SKELETON_FIGURES_DIR

        / "exceptions"
    )

    exception_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    image_valid = metadata[
        "image_normalization_valid"
    ]

    world_valid = metadata[
        "world_normalization_valid"
    ]

    categories = {

        "image_only":
            image_valid & ~world_valid,

        "world_only":
            ~image_valid & world_valid,

        "neither":
            ~image_valid & ~world_valid
    }

    count = 0

    for category, mask in categories.items():

        subset = metadata.loc[
            mask
        ].sort_values("sha256")

        # At most three examples per category.

        subset = subset.head(3)

        for _, row in subset.iterrows():

            output_path = (

                exception_dir /

                f"{category}_{row['sha256'][:12]}.png"
            )

            create_comparison(
                row,
                arrays,
                output_path
            )

            count += 1

    return count


# ============================================================
# 13. CLASS-WISE NORMALIZATION ANALYSIS
# ============================================================

def analyze_classes(metadata, arrays):

    records = []

    for asana in ASANA_CLASSES:

        indices = np.flatnonzero(

            metadata["asana_name"].eq(asana)
        )

        total = len(indices)

        for source in ["image", "world"]:

            valid = metadata.iloc[
                indices
            ][
                f"{source}_normalization_valid"
            ].to_numpy(dtype=bool)

            reliable = arrays[
                f"{source}_reliable"
            ][indices]

            available = arrays[
                f"{source}_available"
            ][indices]

            records.append({

                "asana_name": asana,

                "source": source,

                "training_images": total,

                "valid_normalization":
                    int(valid.sum()),

                "invalid_normalization":
                    int(total - valid.sum()),

                "normalization_coverage":
                    float(100 * valid.mean()),

                "mean_reliable_landmarks":
                    float(
                        reliable.sum(axis=1).mean()
                    ),

                "mean_available_landmarks":
                    float(
                        available.sum(axis=1).mean()
                    ),

                "landmark_availability_percentage":
                    float(100 * available.mean()),

                "core_landmark_availability_percentage":
                    float(
                        100 *
                        available[:, CORE_JOINTS].mean()
                    )
            })

    return pd.DataFrame(records)


# ============================================================
# 14. LANDMARK-WISE ANALYSIS
# ============================================================

def analyze_landmarks(arrays):

    records = []

    for source in ["image", "world"]:

        reliable = arrays[
            f"{source}_reliable"
        ]

        available = arrays[
            f"{source}_available"
        ]

        normalized = arrays[
            f"{source}_normalized"
        ]

        for index, name in enumerate(
            POSE_LANDMARK_NAMES
        ):

            records.append({

                "source": source,

                "landmark_index": index,

                "landmark_name": name,

                "is_core_joint":
                    index in CORE_JOINTS,

                "training_images":
                    len(reliable),

                "reliable_count":
                    int(reliable[:, index].sum()),

                "available_count":
                    int(available[:, index].sum()),

                "reliability_percentage":
                    float(
                        100 * reliable[:, index].mean()
                    ),

                "availability_percentage":
                    float(
                        100 * available[:, index].mean()
                    ),

                "mean_visibility":
                    float(
                        np.nanmean(
                            normalized[:, index, 3]
                        )
                    ),

                "mean_presence":
                    float(
                        np.nanmean(
                            normalized[:, index, 4]
                        )
                    )
            })

    return pd.DataFrame(records)


# ============================================================
# 15. COORDINATE DISTRIBUTION ANALYSIS
# ============================================================

def analyze_coordinates(
    datasets,
    arrays
):

    records = []

    original_image = arrays[
        "image_original"
    ][:, :, :3].copy()

    dimensions = datasets[
        "baseline_image"
    ]

    aspect_ratio = (

        dimensions["height"].to_numpy(dtype=float)

        / dimensions["width"].to_numpy(dtype=float)
    )

    original_image[:, :, 1] *= (
        aspect_ratio[:, None]
    )

    original_world = arrays[
        "world_original"
    ][:, :, :3]

    geometries = {

        "image": original_image,

        "world": original_world
    }

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16, 9)
    )

    for row, source in enumerate(
        ["image", "world"]
    ):

        mask = arrays[
            f"{source}_available"
        ]

        original = geometries[source]

        normalized = arrays[
            f"{source}_normalized"
        ][:, :, :3]

        # Compare exactly the same landmark instances
        # before and after normalization.

        for axis, coordinate in enumerate(
            ["x", "y", "z"]
        ):

            before = original[
                :, :, axis
            ][mask]

            after = normalized[
                :, :, axis
            ][mask]

            for stage, values in [
                ("before", before),
                ("after", after)
            ]:

                records.append({

                    "source": source,

                    "stage": stage,

                    "coordinate": coordinate,

                    "count": int(values.size),

                    "minimum": float(values.min()),

                    "maximum": float(values.max()),

                    "mean": float(values.mean()),

                    "standard_deviation":
                        float(values.std()),

                    "median":
                        float(np.median(values)),

                    "percentile_1":
                        float(
                            np.percentile(values, 1)
                        ),

                    "percentile_99":
                        float(
                            np.percentile(values, 99)
                        )
                })

            ax = axes[row, axis]

            ax.hist(
                before,
                bins=70,
                density=True,
                histtype="step",
                linewidth=1.5,
                label="Before"
            )

            ax.hist(
                after,
                bins=70,
                density=True,
                histtype="step",
                linewidth=1.5,
                label="After"
            )

            ax.set_title(
                f"{source.capitalize()} "
                f"{coordinate.upper()}"
            )

            ax.set_xlabel("Coordinate value")
            ax.set_ylabel("Density")
            ax.legend()

    fig.suptitle(

        "Training coordinate distributions\n"

        "Before and after use different units"
    )

    save_figure(

        fig,

        NORMALIZED_EDA_FIGURES_DIR /

        "coordinate_distribution_comparison.png"
    )

    return pd.DataFrame(records)


# ============================================================
# 16. GENERATE EXPLORATORY FIGURES
# ============================================================

def create_eda_figures(
    class_analysis,
    landmark_analysis,
    metadata,
    arrays
):

    # A. Class-wise normalization coverage.

    fig, ax = plt.subplots(
        figsize=(14, 6)
    )

    sns.barplot(

        data=class_analysis,

        x="asana_name",

        y="normalization_coverage",

        hue="source",

        ax=ax
    )

    ax.set_ylim(0, 105)

    ax.set_title(
        "Training normalization coverage by asana"
    )

    ax.set_xlabel("Asana")

    ax.set_ylabel("Coverage (%)")

    ax.tick_params(
        axis="x",
        rotation=35
    )

    save_figure(

        fig,

        NORMALIZED_EDA_FIGURES_DIR /

        "class_normalization_coverage.png"
    )

    # B. Mean available landmarks by asana.

    fig, ax = plt.subplots(
        figsize=(14, 6)
    )

    sns.barplot(

        data=class_analysis,

        x="asana_name",

        y="mean_available_landmarks",

        hue="source",

        ax=ax
    )

    ax.set_ylim(0, 35)

    ax.axhline(
        33,
        linestyle="--",
        color="gray",
        linewidth=1
    )

    ax.set_title(
        "Mean available normalized landmarks by asana"
    )

    ax.set_xlabel("Asana")

    ax.set_ylabel("Mean landmarks")

    ax.tick_params(
        axis="x",
        rotation=35
    )

    save_figure(

        fig,

        NORMALIZED_EDA_FIGURES_DIR /

        "class_mean_available_landmarks.png"
    )

    # C. Landmark availability heatmap.

    pivot = landmark_analysis.pivot(

        index="landmark_name",

        columns="source",

        values="availability_percentage"
    ).reindex(POSE_LANDMARK_NAMES)

    fig, ax = plt.subplots(
        figsize=(7, 13)
    )

    sns.heatmap(

        pivot,

        annot=True,

        fmt=".1f",

        cmap="YlGnBu",

        vmin=0,

        vmax=100,

        ax=ax,

        cbar_kws={
            "label": "Availability (%)"
        }
    )

    ax.set_title(
        "Training landmark availability"
    )

    ax.set_xlabel("Coordinate source")

    ax.set_ylabel("Landmark")

    save_figure(

        fig,

        NORMALIZED_EDA_FIGURES_DIR /

        "landmark_availability_heatmap.png"
    )

    # D. Available landmark count distribution.

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for source in ["image", "world"]:

        counts = arrays[
            f"{source}_available"
        ].sum(axis=1)

        ax.hist(

            counts,

            bins=np.arange(-0.5, 34.5, 1),

            histtype="step",

            linewidth=2,

            label=source.capitalize()
        )

    ax.set_title(
        "Available landmarks per training image"
    )

    ax.set_xlabel(
        "Number of available landmarks"
    )

    ax.set_ylabel("Training images")

    ax.legend()

    save_figure(

        fig,

        NORMALIZED_EDA_FIGURES_DIR /

        "available_landmark_count_distribution.png"
    )

    # E. Source availability.

    image_valid = metadata[
        "image_normalization_valid"
    ].to_numpy(dtype=bool)

    world_valid = metadata[
        "world_normalization_valid"
    ].to_numpy(dtype=bool)

    categories = [
        "Both",
        "Image only",
        "World only",
        "Neither"
    ]

    counts = [
        int((image_valid & world_valid).sum()),
        int((image_valid & ~world_valid).sum()),
        int((~image_valid & world_valid).sum()),
        int((~image_valid & ~world_valid).sum())
    ]

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    bars = ax.bar(
        categories,
        counts
    )

    ax.bar_label(
        bars,
        padding=3
    )

    ax.set_ylim(
        0,
        max(counts) * 1.12
    )

    ax.set_title(
        "Training normalized source availability"
    )

    ax.set_ylabel("Training images")

    save_figure(

        fig,

        NORMALIZED_EDA_FIGURES_DIR /

        "training_source_availability.png"
    )

    # F. Class-wise core joint availability.

    fig, ax = plt.subplots(
        figsize=(14, 6)
    )

    sns.barplot(

        data=class_analysis,

        x="asana_name",

        y="core_landmark_availability_percentage",

        hue="source",

        ax=ax
    )

    ax.set_ylim(0, 105)

    ax.set_title(
        "Core joint availability by asana"
    )

    ax.set_xlabel("Asana")

    ax.set_ylabel("Availability (%)")

    ax.tick_params(
        axis="x",
        rotation=35
    )

    save_figure(

        fig,

        NORMALIZED_EDA_FIGURES_DIR /

        "class_core_joint_availability.png"
    )


# ============================================================
# 17. CREATE FINAL SUMMARY
# ============================================================

def create_summary(
    metadata,
    arrays,
    samples,
    class_analysis,
    landmark_analysis,
    coordinate_statistics,
    exception_count,
    paths,
    hashes,
    freeze
):

    for name, path in paths.items():

        require(
            file_hash(path) == hashes[name],
            f"Protected file changed: {name}"
        )

    image_valid = metadata[
        "image_normalization_valid"
    ].to_numpy(dtype=bool)

    world_valid = metadata[
        "world_normalization_valid"
    ].to_numpy(dtype=bool)

    require(
        int(image_valid.sum())
        == freeze["image_eligible_training_images"],
        "Image coverage changed."
    )

    require(
        int(world_valid.sum())
        == freeze["world_eligible_training_images"],
        "World coverage changed."
    )

    availability = {

        "both_sources_eligible":
            int((image_valid & world_valid).sum()),

        "image_only_eligible":
            int((image_valid & ~world_valid).sum()),

        "world_only_eligible":
            int((~image_valid & world_valid).sum()),

        "neither_source_eligible":
            int((~image_valid & ~world_valid).sum())
    }

    for name, count in availability.items():

        if name in freeze:

            require(
                count == freeze[name],
                f"Source availability changed: {name}"
            )

    require(
        samples["asana_name"].nunique()
        == len(ASANA_CLASSES),
        "Visualization class coverage failed."
    )

    require(
        len(samples)
        == len(ASANA_CLASSES)
        * NORMALIZED_VISUALIZATION_SAMPLES_PER_CLASS,
        "Unexpected visualization sample count."
    )

    summary = {

        "phase": "7.10",

        "analysis_partition": "train",

        "training_images_analyzed":
            len(metadata),

        "asana_labeled_training_images":
            int(
                metadata["asana_name"].notna().sum()
            ),

        "training_images_without_asana_label":
            int(
                metadata["asana_name"].isna().sum()
            ),

        "asana_classes_analyzed":
            len(ASANA_CLASSES),

        "asana_classes_visualized":
            int(samples["asana_name"].nunique()),

        "samples_per_asana":
            NORMALIZED_VISUALIZATION_SAMPLES_PER_CLASS,

        "principal_skeleton_figures":
            len(samples),

        "exception_skeleton_figures":
            exception_count,

        "eda_figures_generated": 7,

        "total_figures_generated":
            len(samples) + exception_count + 7,

        "class_analysis_records":
            len(class_analysis),

        "landmark_analysis_records":
            len(landmark_analysis),

        "coordinate_statistics_records":
            len(coordinate_statistics),

        "image_normalization_valid":
            int(image_valid.sum()),

        "world_normalization_valid":
            int(world_valid.sum()),

        "image_normalization_coverage":
            float(100 * image_valid.mean()),

        "world_normalization_coverage":
            float(100 * world_valid.mean()),

        "image_mean_available_landmarks":
            float(
                arrays["image_available"]
                .sum(axis=1).mean()
            ),

        "world_mean_available_landmarks":
            float(
                arrays["world_available"]
                .sum(axis=1).mean()
            ),

        "all_asana_classes_visualized": True,

        "unreliable_landmarks_excluded_from_skeletons":
            True,

        "three_dimensional_visualization_completed":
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

        "validation_feature_values_analyzed": 0,

        "test_feature_values_analyzed": 0,

        "imputation_applied": False,

        "preprocessing_parameters_fitted": False,

        "recovered_landmarks_merged": False,

        "images_removed_from_primary_dataset": 0,

        "manual_visual_review_completed": False,

        "anatomical_accuracy_established": False,

        "normalization_visualization_completed": True,

        "ready_for_final_dataset_validation": True,

        **availability
    }

    return summary


# ============================================================
# 18. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 7.10: NORMALIZED SKELETON "
        "VISUALIZATION AND EDA"
    )

    print("=" * 70)

    paths, hashes, freeze = (
        verify_prerequisites()
    )

    datasets = load_training_data()

    metadata = datasets["metadata"]

    arrays = prepare_arrays(datasets)

    samples = select_examples(
        metadata,
        arrays
    )

    sample_report = visualize_samples(
        samples,
        arrays
    )

    exception_count = visualize_exceptions(
        metadata,
        arrays
    )

    class_analysis = analyze_classes(
        metadata,
        arrays
    )

    landmark_analysis = analyze_landmarks(
        arrays
    )

    coordinate_statistics = analyze_coordinates(
        datasets,
        arrays
    )

    create_eda_figures(

        class_analysis,

        landmark_analysis,

        metadata,

        arrays
    )

    print("\nCLASS-WISE ANALYSIS")

    print(
        class_analysis.to_string(index=False)
    )

    summary = create_summary(

        metadata,

        arrays,

        samples,

        class_analysis,

        landmark_analysis,

        coordinate_statistics,

        exception_count,

        paths,

        hashes,

        freeze
    )

    class_analysis.to_csv(

        NORMALIZED_CLASS_ANALYSIS_PATH,

        index=False
    )

    landmark_analysis.to_csv(

        NORMALIZED_LANDMARK_ANALYSIS_PATH,

        index=False
    )

    sample_report.to_csv(

        NORMALIZED_VISUALIZATION_SAMPLES_PATH,

        index=False
    )

    coordinate_statistics.to_csv(

        NORMALIZED_COORDINATE_STATISTICS_PATH,

        index=False
    )

    NORMALIZED_VISUALIZATION_SUMMARY_PATH.write_text(

        json.dumps(

            summary,

            indent=4,

            allow_nan=False
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("NORMALIZED VISUALIZATION SUMMARY")

    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nREPORTS SAVED")

    for path in [

        NORMALIZED_VISUALIZATION_SUMMARY_PATH,

        NORMALIZED_CLASS_ANALYSIS_PATH,

        NORMALIZED_LANDMARK_ANALYSIS_PATH,

        NORMALIZED_VISUALIZATION_SAMPLES_PATH,

        NORMALIZED_COORDINATE_STATISTICS_PATH,

        NORMALIZED_SKELETON_FIGURES_DIR,

        NORMALIZED_EDA_FIGURES_DIR
    ]:

        print(path)

    print(
        "\nPHASE 7.10 COMPLETED SUCCESSFULLY"
    )

    print(
        "READY FOR PHASE 7.11: "
        "FINAL DATASET AND TASK COVERAGE VALIDATION"
    )


if __name__ == "__main__":

    main()