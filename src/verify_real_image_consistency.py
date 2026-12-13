"""
Phase 6B.28:
Real-Image Landmark Consistency Verification

Uses training images only.
Does not modify existing landmark datasets.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm

from config import (
    PROJECT_ROOT,
    DATA_DIR,
    REPORTS_DIR,
    FIGURES_DIR
)

from pose_recovery import PoseRecovery


TRAIN_PATH = (
    DATA_DIR / "splits" / "asana" / "train.csv"
)

OUTPUT_DIR = (
    FIGURES_DIR / "coordinate_consistency"
)

RESULT_PATH = (
    REPORTS_DIR / "real_image_consistency.csv"
)

COMPARISON_PATH = (
    REPORTS_DIR / "real_image_consistency_comparison.csv"
)

SUMMARY_PATH = (
    REPORTS_DIR / "real_image_consistency_summary.json"
)

RANDOM_STATE = 42

SAMPLES_PER_ASANA = 5

MAX_CANDIDATES_PER_ASANA = 50

VISIBILITY_THRESHOLD = 0.5

PRESENCE_THRESHOLD = 0.5

MIN_COMMON_JOINTS = 4


CONFIGURATIONS = [
    ("C01", 0, 0.10),
    ("C02", 0, 0.20),
    ("C03", 90, 0.00),
    ("C04", 180, 0.00),
    ("C05", 270, 0.00),
    ("C06", 90, 0.20),
    ("C07", 270, 0.20)
]


CORE_JOINTS = np.array([
    11, 12,
    13, 14,
    15, 16,
    23, 24,
    25, 26,
    27, 28
])


CONNECTIONS = [
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
    (27, 29),
    (29, 31),
    (28, 30),
    (30, 32)
]


ANGLE_DEFINITIONS = {
    "left_elbow": (11, 13, 15),
    "right_elbow": (12, 14, 16),
    "left_shoulder": (13, 11, 23),
    "right_shoulder": (14, 12, 24),
    "left_hip": (11, 23, 25),
    "right_hip": (12, 24, 26),
    "left_knee": (23, 25, 27),
    "right_knee": (24, 26, 28),
    "left_ankle": (25, 27, 31),
    "right_ankle": (26, 28, 32)
}


def reliable_mask(landmarks):

    return (
        (landmarks[:, 3] >= VISIBILITY_THRESHOLD)
        &
        (landmarks[:, 4] >= PRESENCE_THRESHOLD)
        &
        (landmarks[:, 0] >= 0)
        &
        (landmarks[:, 0] <= 1)
        &
        (landmarks[:, 1] >= 0)
        &
        (landmarks[:, 1] <= 1)
    )


def valid_result(result):

    if not result.get("detected", False):

        return False

    if "normalized_landmarks" not in result:

        return False

    if "world_landmarks" not in result:

        return False

    normalized = result["normalized_landmarks"]

    world = result["world_landmarks"]

    return (
        normalized.shape == (33, 5)
        and world.shape == (33, 5)
        and np.isfinite(normalized).all()
        and np.isfinite(world).all()
    )


def calculate_angle(a, b, c):

    first = a - b

    second = c - b

    denominator = (
        np.linalg.norm(first)
        * np.linalg.norm(second)
    )

    if denominator < 1e-10:

        return np.nan

    cosine = (
        np.dot(first, second)
        / denominator
    )

    cosine = np.clip(
        cosine,
        -1.0,
        1.0
    )

    return float(
        np.degrees(
            np.arccos(cosine)
        )
    )


def compare_landmarks(
    baseline,
    candidate,
    image_shape
):

    height, width = image_shape[:2]

    baseline_normalized = (
        baseline["normalized_landmarks"]
    )

    candidate_normalized = (
        candidate["normalized_landmarks"]
    )

    baseline_world = (
        baseline["world_landmarks"]
    )

    candidate_world = (
        candidate["world_landmarks"]
    )

    common = (
        reliable_mask(baseline_normalized)
        &
        reliable_mask(candidate_normalized)
    )

    core_common = CORE_JOINTS[
        common[CORE_JOINTS]
    ]

    result = {
        "common_reliable_landmarks":
            int(common.sum()),

        "common_reliable_core_joints":
            int(len(core_common)),

        "mean_pixel_displacement":
            np.nan,

        "median_pixel_displacement":
            np.nan,

        "maximum_pixel_displacement":
            np.nan,

        "mean_diagonal_displacement_percentage":
            np.nan,

        "mean_world_displacement":
            np.nan,

        "mean_joint_angle_difference":
            np.nan,

        "maximum_joint_angle_difference":
            np.nan,

        "available_joint_angles":
            0
    }

    if len(core_common) < MIN_COMMON_JOINTS:

        return result

    baseline_xy = (
        baseline_normalized[
            core_common, :2
        ].copy()
    )

    candidate_xy = (
        candidate_normalized[
            core_common, :2
        ].copy()
    )

    baseline_xy *= [width, height]

    candidate_xy *= [width, height]

    pixel_distances = np.linalg.norm(

        baseline_xy - candidate_xy,

        axis=1
    )

    diagonal = np.hypot(
        width,
        height
    )

    world_distances = np.linalg.norm(

        baseline_world[core_common, :3]
        -
        candidate_world[core_common, :3],

        axis=1
    )

    angle_differences = []

    for a, b, c in ANGLE_DEFINITIONS.values():

        if not common[[a, b, c]].all():

            continue

        baseline_angle = calculate_angle(
            baseline_world[a, :3],
            baseline_world[b, :3],
            baseline_world[c, :3]
        )

        candidate_angle = calculate_angle(
            candidate_world[a, :3],
            candidate_world[b, :3],
            candidate_world[c, :3]
        )

        if (
            np.isfinite(baseline_angle)
            and np.isfinite(candidate_angle)
        ):

            angle_differences.append(

                abs(
                    baseline_angle
                    - candidate_angle
                )
            )

    result.update({

        "mean_pixel_displacement":
            float(pixel_distances.mean()),

        "median_pixel_displacement":
            float(np.median(pixel_distances)),

        "maximum_pixel_displacement":
            float(pixel_distances.max()),

        "mean_diagonal_displacement_percentage":
            float(
                pixel_distances.mean()
                / diagonal
                * 100
            ),

        "mean_world_displacement":
            float(world_distances.mean()),

        "available_joint_angles":
            len(angle_differences)
    })

    if angle_differences:

        result.update({

            "mean_joint_angle_difference":
                float(
                    np.mean(angle_differences)
                ),

            "maximum_joint_angle_difference":
                float(
                    np.max(angle_differences)
                )
        })

    return result


def draw_landmarks(
    axis,
    image,
    landmarks,
    title
):

    height, width = image.shape[:2]

    axis.imshow(image)

    xy = landmarks[:, :2].copy()

    xy *= [width, height]

    reliable = reliable_mask(landmarks)

    for start, end in CONNECTIONS:

        if reliable[start] and reliable[end]:

            axis.plot(

                [xy[start, 0], xy[end, 0]],

                [xy[start, 1], xy[end, 1]],

                color="lime",

                linewidth=1.5
            )

    axis.scatter(

        xy[reliable, 0],

        xy[reliable, 1],

        color="red",

        s=10
    )

    axis.set_xlim(0, width)

    axis.set_ylim(height, 0)

    axis.set_title(
        title,
        fontsize=9
    )

    axis.axis("off")


def save_comparison_figure(
    image,
    baseline,
    candidate,
    asana,
    configuration,
    metrics
):

    fig, axes = plt.subplots(

        1,
        3,
        figsize=(13, 5)
    )

    axes[0].imshow(image)

    axes[0].set_title("Original image")

    axes[0].axis("off")

    draw_landmarks(

        axes[1],

        image,

        baseline["normalized_landmarks"],

        "Baseline landmarks"
    )

    draw_landmarks(

        axes[2],

        image,

        candidate["normalized_landmarks"],

        f"Restored landmarks: {configuration}"
    )

    displacement = metrics[
        "mean_diagonal_displacement_percentage"
    ]

    angle_difference = metrics[
        "mean_joint_angle_difference"
    ]

    fig.suptitle(

        f"{asana} | {configuration}\n"

        f"Mean displacement: {displacement:.2f}% "

        f"of image diagonal | "

        f"Mean angle difference: "
        f"{angle_difference:.2f} degrees"
    )

    fig.tight_layout()

    filename = (

        asana.replace(" ", "_")

        + "_"

        + configuration

        + ".png"
    )

    fig.savefig(

        OUTPUT_DIR / filename,

        dpi=120,

        bbox_inches="tight"
    )

    plt.close(fig)


def select_training_images(recovery):

    df = pd.read_csv(TRAIN_PATH)

    assert df["sha256"].is_unique

    assert df["split"].eq("train").all()

    selected = []

    candidates_checked = 0

    used_groups = set()

    for asana, group in df.groupby(
        "asana_name"
    ):

        group = group.sample(

            frac=1,

            random_state=RANDOM_STATE
        )

        class_selected = 0

        for _, row in group.head(
            MAX_CANDIDATES_PER_ASANA
        ).iterrows():

            group_id = row[
                "similarity_group_id"
            ]

            if group_id in used_groups:

                continue

            image_path = (

                PROJECT_ROOT
                / row["image_path"]
            )

            image = recovery.load_image(
                image_path
            )

            candidates_checked += 1

            baseline = recovery.recover(

                image,

                rotation=0,

                padding_ratio=0.0,

                confidence=0.5
            )

            if not valid_result(baseline):

                continue

            reliable = reliable_mask(
                baseline["normalized_landmarks"]
            )

            if reliable[CORE_JOINTS].sum() < 8:

                continue

            selected.append({

                "sha256": row["sha256"],

                "asana_name": asana,

                "image_path": row["image_path"],

                "similarity_group_id": group_id,

                "baseline": baseline
            })

            used_groups.add(group_id)

            class_selected += 1

            if class_selected >= SAMPLES_PER_ASANA:

                break

        print(

            f"{asana}: "

            f"{class_selected} selected images"
        )

    return selected, candidates_checked


def main():

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    REPORTS_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    print("=" * 70)

    print(
        "PHASE 6B.28: REAL-IMAGE "
        "LANDMARK CONSISTENCY"
    )

    print("=" * 70)

    records = []

    saved_figures = set()

    with PoseRecovery() as recovery:

        selected, candidates_checked = (
            select_training_images(recovery)
        )

        if not selected:

            raise RuntimeError(
                "No suitable training images found."
            )

        print(

            "\nSelected training images:",

            len(selected)
        )

        for sample in tqdm(

            selected,

            desc="Testing consistency"
        ):

            image = recovery.load_image(

                PROJECT_ROOT
                / sample["image_path"]
            )

            baseline = sample["baseline"]

            asana = sample["asana_name"]

            for name, rotation, padding in (
                CONFIGURATIONS
            ):

                candidate = recovery.recover(

                    image,

                    rotation=rotation,

                    padding_ratio=padding,

                    confidence=0.5
                )

                valid = valid_result(candidate)

                record = {

                    "sha256":
                        sample["sha256"],

                    "asana_name":
                        asana,

                    "split":
                        "train",

                    "similarity_group_id":
                        sample["similarity_group_id"],

                    "configuration":
                        name,

                    "rotation":
                        rotation,

                    "padding_ratio":
                        padding,

                    "confidence":
                        0.5,

                    "detected":
                        candidate.get(
                            "detected",
                            False
                        ),

                    "valid_landmarks":
                        valid,

                    "accepted_by_recovery":
                        candidate.get(
                            "accepted",
                            False
                        )
                }

                if valid:

                    metrics = compare_landmarks(

                        baseline,

                        candidate,

                        image.shape
                    )

                    record.update(metrics)

                    figure_key = (
                        asana,
                        name
                    )

                    if (
                        figure_key not in saved_figures

                        and metrics[
                            "common_reliable_core_joints"
                        ] >= MIN_COMMON_JOINTS
                    ):

                        save_comparison_figure(

                            image,

                            baseline,

                            candidate,

                            asana,

                            name,

                            metrics
                        )

                        saved_figures.add(
                            figure_key
                        )

                records.append(record)

    results = pd.DataFrame(records)

    metric_columns = [

        "common_reliable_core_joints",

        "mean_pixel_displacement",

        "mean_diagonal_displacement_percentage",

        "mean_world_displacement",

        "mean_joint_angle_difference",

        "maximum_joint_angle_difference",

        "available_joint_angles"
    ]

    for column in metric_columns:

        if column not in results:

            results[column] = np.nan

    results["comparable"] = (

        results["valid_landmarks"]

        &

        results[
            "common_reliable_core_joints"
        ].ge(MIN_COMMON_JOINTS)
    )

    results.to_csv(

        RESULT_PATH,

        index=False
    )

    comparison = results.groupby(

        "configuration"

    ).agg(

        attempted_images=(
            "sha256", "count"
        ),

        detected_images=(
            "detected", "sum"
        ),

        valid_landmark_images=(
            "valid_landmarks", "sum"
        ),

        accepted_images=(
            "accepted_by_recovery", "sum"
        ),

        comparable_images=(
            "comparable", "sum"
        ),

        mean_core_joints=(
            "common_reliable_core_joints",
            "mean"
        ),

        mean_displacement_percentage=(
            "mean_diagonal_displacement_percentage",
            "mean"
        ),

        median_displacement_percentage=(
            "mean_diagonal_displacement_percentage",
            "median"
        ),

        mean_angle_difference=(
            "mean_joint_angle_difference",
            "mean"
        ),

        mean_world_displacement=(
            "mean_world_displacement",
            "mean"
        )
    ).reset_index()

    comparison["detection_rate"] = (

        comparison["detected_images"]

        / comparison["attempted_images"]

        * 100
    )

    comparison.to_csv(

        COMPARISON_PATH,

        index=False
    )

    # Coordinate displacement boxplot.

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    plot_data = []

    plot_labels = []

    for name, group in results.groupby(
        "configuration"
    ):

        values = group[

            "mean_diagonal_displacement_percentage"

        ].dropna().to_numpy()

        if len(values):

            plot_data.append(values)

            plot_labels.append(name)

    if plot_data:

        ax.boxplot(plot_data)

        ax.set_xticks(
            range(1, len(plot_labels) + 1)
        )

        ax.set_xticklabels(plot_labels)

    ax.set_title(

        "Real-Image Landmark "
        "Coordinate Consistency"
    )

    ax.set_xlabel(
        "Transformation configuration"
    )

    ax.set_ylabel(
        "Mean displacement (% of image diagonal)"
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(

        OUTPUT_DIR
        / "coordinate_displacement_boxplot.png",

        dpi=150
    )

    plt.close(fig)

    # Joint-angle difference boxplot.

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    plot_data = []

    plot_labels = []

    for name, group in results.groupby(
        "configuration"
    ):

        values = group[

            "mean_joint_angle_difference"

        ].dropna().to_numpy()

        if len(values):

            plot_data.append(values)

            plot_labels.append(name)

    if plot_data:

        ax.boxplot(plot_data)

        ax.set_xticks(
            range(1, len(plot_labels) + 1)
        )

        ax.set_xticklabels(plot_labels)

    ax.set_title(
        "Joint-Angle Consistency"
    )

    ax.set_xlabel(
        "Transformation configuration"
    )

    ax.set_ylabel(
        "Mean absolute angle difference (degrees)"
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(

        OUTPUT_DIR
        / "joint_angle_consistency_boxplot.png",

        dpi=150
    )

    plt.close(fig)

    selected_classes = pd.Series([

        sample["asana_name"]

        for sample in selected
    ]).value_counts()

    summary = {

        "evaluation_partition":
            "train",

        "training_candidates_checked":
            candidates_checked,

        "selected_training_images":
            len(selected),

        "selected_asana_classes":
            int(len(selected_classes)),

        "selected_images_per_asana": {

            str(key): int(value)

            for key, value
            in selected_classes.items()
        },

        "baseline_configurations":
            1,

        "transformed_configurations":
            len(CONFIGURATIONS),

        "transformed_inference_attempts":
            len(results),

        "successful_transformed_detections":
            int(results["detected"].sum()),

        "valid_landmark_predictions":
            int(results["valid_landmarks"].sum()),

        "comparable_predictions":
            int(results["comparable"].sum()),

        "accepted_transformed_predictions":
            int(
                results[
                    "accepted_by_recovery"
                ].sum()
            ),

        "visual_comparison_figures":
            len(saved_figures),

        "real_image_consistency_evaluation_completed":
            True,

        "anatomical_accuracy_established":
            False,

        "configuration_frozen":
            False,

        "validation_images_processed":
            0,

        "test_images_processed":
            0,

        "raw_images_modified":
            0,

        "baseline_landmarks_modified":
            0,

        "recovered_landmarks_modified":
            0
    }

    SUMMARY_PATH.write_text(

        json.dumps(
            summary,
            indent=4
        ),

        encoding="utf-8"
    )

    print("\nCONFIGURATION COMPARISON")

    print(
        comparison.round(3).to_string(
            index=False
        )
    )

    print("\nCONSISTENCY SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nReports saved:", REPORTS_DIR)

    print("Figures saved:", OUTPUT_DIR)

    print(
        "\nREAL-IMAGE CONSISTENCY "
        "EVALUATION COMPLETED"
    )


if __name__ == "__main__":

    main()