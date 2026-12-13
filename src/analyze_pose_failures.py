"""
Phase 6B: Pose Detection Failure Analysis

Objectives:
1. Preserve Phase 6 baseline.
2. Identify failed pose detections.
3. Preserve original dataset partitions.
4. Generate recovery manifests.
5. Analyze training class-wise detection failures.
6. Prepare training images for visual inspection.
"""

import json

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image, ImageOps

from config import (
    PROJECT_ROOT,
    REPORTS_DIR,
    MASTER_SPLIT_PATH,
    SIMILARITY_GROUPS_PATH,
    ASANA_MANIFEST_PATH,
    BASELINE_NORMALIZED_LANDMARKS_PATH,
    BASELINE_WORLD_LANDMARKS_PATH,
    BASELINE_EXTRACTION_SUMMARY_PATH,
    BASELINE_VALIDATION_SUMMARY_PATH,
    RECOVERY_FAILURE_MANIFEST_PATH,
    RECOVERY_TRAIN_FAILURES_PATH,
    RECOVERY_VALIDATION_FAILURES_PATH,
    RECOVERY_TEST_FAILURES_PATH,
    POSE_FAILURE_ANALYSIS_PATH,
    POSE_FAILURE_CLASS_DISTRIBUTION_PATH,
    POSE_RECOVERY_FIGURES_DIR,
    RECOVERY_RANDOM_STATE,
)


def load_json(path):

    with open(path, "r", encoding="utf-8") as file:

        return json.load(file)


def load_baseline():

    summary = load_json(
        BASELINE_EXTRACTION_SUMMARY_PATH
    )

    validation = load_json(
        BASELINE_VALIDATION_SUMMARY_PATH
    )

    assert summary["extraction_complete"], (
        "Phase 6 extraction is incomplete."
    )

    assert validation["phase_6_core_validation_passed"], (
        "Phase 6 core validation failed."
    )

    master = pd.read_csv(
        MASTER_SPLIT_PATH,
        dtype={"sha256": "string"}
    )

    similarity = pd.read_csv(
        SIMILARITY_GROUPS_PATH,
        dtype={"sha256": "string"}
    )

    normalized = pd.read_csv(
        BASELINE_NORMALIZED_LANDMARKS_PATH,
        usecols=["sha256"],
        dtype={"sha256": "string"}
    )

    world = pd.read_csv(
        BASELINE_WORLD_LANDMARKS_PATH,
        usecols=["sha256"],
        dtype={"sha256": "string"}
    )

    assert master["sha256"].is_unique
    assert similarity["sha256"].is_unique
    assert normalized["sha256"].is_unique
    assert world["sha256"].is_unique

    assert master["sha256"].notna().all()
    assert normalized["sha256"].notna().all()
    assert world["sha256"].notna().all()

    master_hashes = set(master["sha256"])

    normalized_hashes = set(
        normalized["sha256"]
    )

    world_hashes = set(world["sha256"])

    assert normalized_hashes == world_hashes

    assert normalized_hashes.issubset(
        master_hashes
    )

    assert len(master) == summary[
        "total_master_images"
    ]

    assert len(normalized) == summary[
        "successful_detections"
    ]

    master = master.merge(
        similarity[["sha256", "image_path"]],
        on="sha256",
        how="left",
        validate="one_to_one"
    )

    assert master["image_path"].notna().all()

    master["pose_detected"] = (
        master["sha256"].isin(normalized_hashes)
    )

    return master, summary


def identify_failures(master):

    failures = master.loc[
        ~master["pose_detected"]
    ].copy()

    asana_manifest = pd.read_csv(
        ASANA_MANIFEST_PATH,
        dtype={"sha256": "string"}
    )

    labels = asana_manifest[
        [
            "sha256",
            "asana_name",
            "correctness",
            "step_number"
        ]
    ].copy()

    assert labels["sha256"].is_unique

    failures = failures.merge(
        labels,
        on="sha256",
        how="left",
        validate="one_to_one"
    )

    failures["failure_reason"] = (
        "no_pose_detected"
    )

    assert failures["sha256"].is_unique

    failures = failures.sort_values(
        ["split", "sha256"]
    ).reset_index(drop=True)

    return failures


def save_failure_manifests(failures):

    failures.to_csv(
        RECOVERY_FAILURE_MANIFEST_PATH,
        index=False
    )

    train = failures.loc[
        failures["split"] == "train"
    ].copy()

    validation = failures.loc[
        failures["split"] == "validation"
    ].copy()

    test = failures.loc[
        failures["split"] == "test"
    ].copy()

    train.to_csv(
        RECOVERY_TRAIN_FAILURES_PATH,
        index=False
    )

    validation.to_csv(
        RECOVERY_VALIDATION_FAILURES_PATH,
        index=False
    )

    test.to_csv(
        RECOVERY_TEST_FAILURES_PATH,
        index=False
    )

    assert len(failures) == (
        len(train)
        + len(validation)
        + len(test)
    )

    train_hashes = set(train["sha256"])

    validation_hashes = set(
        validation["sha256"]
    )

    test_hashes = set(test["sha256"])

    assert not train_hashes.intersection(
        validation_hashes
    )

    assert not train_hashes.intersection(
        test_hashes
    )

    assert not validation_hashes.intersection(
        test_hashes
    )

    return train, validation, test


def analyze_training_classes(master):

    labels = pd.read_csv(
        ASANA_MANIFEST_PATH,
        dtype={"sha256": "string"}
    )

    train = master.loc[
        master["split"] == "train"
    ].merge(
        labels[["sha256", "asana_name"]],
        on="sha256",
        how="inner",
        validate="one_to_one"
    )

    distribution = (
        train.groupby("asana_name")
        .agg(
            total_images=("sha256", "size"),
            successful_detections=(
                "pose_detected", "sum"
            )
        )
        .reset_index()
    )

    distribution["failed_detections"] = (
        distribution["total_images"]
        - distribution["successful_detections"]
    )

    distribution["detection_rate"] = (
        distribution["successful_detections"]
        / distribution["total_images"]
        * 100
    ).round(3)

    distribution["failure_rate"] = (
        100 - distribution["detection_rate"]
    ).round(3)

    distribution = distribution.sort_values(
        "failure_rate",
        ascending=False
    )

    distribution.to_csv(
        POSE_FAILURE_CLASS_DISTRIBUTION_PATH,
        index=False
    )

    return distribution


def plot_failure_distribution(distribution):

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=distribution,
        x="failure_rate",
        y="asana_name",
        color="indianred"
    )

    plt.title(
        "Training Pose Detection Failure Rate by Asana"
    )

    plt.xlabel("Failure Rate (%)")
    plt.ylabel("Yoga Asana")
    plt.xlim(0, 100)

    plt.tight_layout()

    plt.savefig(
        POSE_RECOVERY_FIGURES_DIR
        / "training_failure_rate_by_asana.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=distribution,
        x="failed_detections",
        y="asana_name",
        color="steelblue"
    )

    plt.title(
        "Failed Training Images by Asana"
    )

    plt.xlabel("Failed Images")
    plt.ylabel("Yoga Asana")

    plt.tight_layout()

    plt.savefig(
        POSE_RECOVERY_FIGURES_DIR
        / "training_failed_images_by_asana.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


def visualize_training_failures(train_failures):

    labeled = train_failures.dropna(
        subset=["asana_name"]
    )

    samples = []

    for asana, group in labeled.groupby(
        "asana_name"
    ):

        sample = group.sample(
            n=min(3, len(group)),
            random_state=RECOVERY_RANDOM_STATE
        )

        samples.append(sample)

    if not samples:

        print("No labeled training failures available.")

        return

    sample_df = pd.concat(
        samples,
        ignore_index=True
    )

    columns = 3

    rows = (
        len(sample_df) + columns - 1
    ) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(12, rows * 3.5),
        squeeze=False
    )

    axes = axes.flatten()

    for ax in axes:

        ax.axis("off")

    for ax, (_, record) in zip(
        axes,
        sample_df.iterrows()
    ):

        image_path = (
            PROJECT_ROOT / record["image_path"]
        )

        try:

            with Image.open(image_path) as image:

                image = ImageOps.exif_transpose(
                    image
                ).convert("RGB")

                image.thumbnail((640, 640))

                ax.imshow(image)

            ax.set_title(
                f"{record['asana_name']}\n"
                f"{record['correctness']}",
                fontsize=10
            )

        except Exception as error:

            ax.set_title(
                f"Image loading error: {error}",
                fontsize=8
            )

    fig.suptitle(
        "Sample Failed Training Yoga Images",
        fontsize=18
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.97]
    )

    plt.savefig(
        POSE_RECOVERY_FIGURES_DIR
        / "failed_training_image_samples.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


def save_analysis_summary(
    master,
    baseline,
    failures,
    train,
    validation,
    test
):

    assert len(failures) == baseline[
        "failed_detections"
    ]

    assert len(master) == (
        baseline["successful_detections"]
        + len(failures)
    )

    summary = {

        "master_images": int(len(master)),

        "baseline_successful_detections": int(
            baseline["successful_detections"]
        ),

        "baseline_failed_detections": int(
            len(failures)
        ),

        "baseline_detection_rate": float(
            baseline["detection_rate_percentage"]
        ),

        "training_failures": int(len(train)),

        "validation_failures": int(
            len(validation)
        ),

        "test_failures": int(len(test)),

        "labeled_training_failures": int(
            train["asana_name"].notna().sum()
        ),

        "ambiguous_training_failures": int(
            train["asana_name"].isna().sum()
        ),

        "training_failure_asana_classes": int(
            train["asana_name"].nunique()
        ),

        "baseline_landmarks_modified": 0,

        "raw_images_modified": 0,

        "raw_images_deleted": 0,

        "failure_analysis_complete": True
    }

    with open(
        POSE_FAILURE_ANALYSIS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    return summary


def main():

    print("=" * 65)

    print(
        "PHASE 6B: POSE DETECTION FAILURE ANALYSIS"
    )

    print("=" * 65)

    master, baseline = load_baseline()

    failures = identify_failures(master)

    train, validation, test = (
        save_failure_manifests(failures)
    )

    distribution = analyze_training_classes(
        master
    )

    plot_failure_distribution(distribution)

    visualize_training_failures(train)

    summary = save_analysis_summary(
        master,
        baseline,
        failures,
        train,
        validation,
        test
    )

    print("\nFAILURE ANALYSIS SUMMARY")

    print(
        json.dumps(summary, indent=4)
    )

    print("\nTRAINING CLASS FAILURE DISTRIBUTION")

    print(
        distribution.to_string(index=False)
    )

    print("\nFAILURE MANIFEST:")

    print(RECOVERY_FAILURE_MANIFEST_PATH)

    print("\nFIGURES DIRECTORY:")

    print(POSE_RECOVERY_FIGURES_DIR)

    print("\nPHASE 6B FAILURE ANALYSIS COMPLETED")


if __name__ == "__main__":

    main()