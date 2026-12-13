"""
Phase 6B: Pose Recovery Pilot Experiment

Uses training failures only.

No baseline landmark files are modified.
No test images are processed.
"""

import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm

from pose_recovery import PoseRecovery

from config import (
    PROJECT_ROOT,
    REPORTS_DIR,
    POSE_RECOVERY_DIR,
    POSE_RECOVERY_FIGURES_DIR,
    RECOVERY_TRAIN_FAILURES_PATH,
    RECOVERY_EXPERIMENT_RESULTS_PATH,
    RECOVERY_RANDOM_STATE,
    RECOVERY_PILOT_SIZE,
)


PILOT_MANIFEST_PATH = (
    POSE_RECOVERY_DIR
    / "recovery_pilot_manifest.csv"
)

PILOT_SUMMARY_PATH = (
    REPORTS_DIR
    / "recovery_pilot_summary.json"
)

EXPERIMENT_COMPARISON_PATH = (
    REPORTS_DIR
    / "recovery_experiment_comparison.csv"
)

PILOT_CLASS_COMPARISON_PATH = (
    REPORTS_DIR
    / "recovery_pilot_class_comparison.csv"
)

PILOT_CANDIDATES_PATH = (
    POSE_RECOVERY_DIR
    / "pilot_recovered_candidates.npz"
)


EXPERIMENTS = [

    ("E00", 0,   0.00, 0.5),

    ("E01", 90,  0.00, 0.5),

    ("E02", 180, 0.00, 0.5),

    ("E03", 270, 0.00, 0.5),

    ("E04", 0,   0.10, 0.5),

    ("E05", 0,   0.20, 0.5),

    ("E06", 0,   0.00, 0.4),

    ("E07", 0,   0.00, 0.3),

    ("E08", 90,  0.10, 0.4),

    ("E09", 180, 0.10, 0.4),

    ("E10", 270, 0.10, 0.4),

    ("E11", 0,   0.20, 0.3),
]


def create_pilot_manifest():

    failures = pd.read_csv(

        RECOVERY_TRAIN_FAILURES_PATH,

        dtype={"sha256": "string"}
    )

    assert failures["sha256"].is_unique

    assert failures["split"].eq("train").all()

    labeled = failures.dropna(

        subset=["asana_name"]
    ).copy()

    classes = sorted(

        labeled["asana_name"].unique()
    )

    samples_per_class = (

        RECOVERY_PILOT_SIZE // len(classes)
    )

    samples = []

    for asana in classes:

        group = labeled.loc[

            labeled["asana_name"] == asana
        ]

        # Prefer distinct similarity groups.

        group = group.sample(

            frac=1,

            random_state=RECOVERY_RANDOM_STATE
        )

        group = group.drop_duplicates(

            subset=["similarity_group_id"]
        )

        sample = group.head(
            samples_per_class
        )

        samples.append(sample)

    pilot = pd.concat(

        samples,

        ignore_index=True
    )

    remaining_count = (

        RECOVERY_PILOT_SIZE - len(pilot)
    )

    if remaining_count > 0:

        remaining = labeled.loc[

            ~labeled["similarity_group_id"].isin(

                pilot["similarity_group_id"]
            )
        ]

        remaining = remaining.drop_duplicates(

            subset=["similarity_group_id"]
        )

        additional = remaining.sample(

            n=min(
                remaining_count,
                len(remaining)
            ),

            random_state=RECOVERY_RANDOM_STATE
        )

        pilot = pd.concat(

            [pilot, additional],

            ignore_index=True
        )

    assert pilot["sha256"].is_unique

    assert pilot["split"].eq("train").all()

    pilot.to_csv(

        PILOT_MANIFEST_PATH,

        index=False
    )

    return pilot


def run_experiments(pilot):

    records = []

    candidate_hashes = []

    candidate_experiments = []

    candidate_normalized = []

    candidate_world = []

    with PoseRecovery() as engine:

        # Initialize detectors before timing.

        for confidence in [0.5, 0.4, 0.3]:

            engine.get_detector(confidence)

        for _, row in tqdm(

            pilot.iterrows(),

            total=len(pilot),

            desc="Recovery pilot"
        ):

            image_path = (

                PROJECT_ROOT

                / row["image_path"]
            )

            image = engine.load_image(
                image_path
            )

            for (
                experiment,
                rotation,
                padding,
                confidence
            ) in EXPERIMENTS:

                start = time.perf_counter()

                result = engine.recover(

                    image,

                    rotation=rotation,

                    padding_ratio=padding,

                    confidence=confidence
                )

                elapsed = (

                    time.perf_counter() - start
                )

                record = {

                    "sha256": row["sha256"],

                    "image_path": row["image_path"],

                    "asana_name": row["asana_name"],

                    "correctness": row["correctness"],

                    "split": row["split"],

                    "similarity_group_id":
                        row["similarity_group_id"],

                    "experiment": experiment,

                    "rotation": rotation,

                    "padding_ratio": padding,

                    "confidence": confidence,

                    "detected": result["detected"],

                    "accepted": result["accepted"],

                    "reason": result["reason"],

                    "mean_visibility":
                        result.get(
                            "mean_visibility",
                            np.nan
                        ),

                    "mean_presence":
                        result.get(
                            "mean_presence",
                            np.nan
                        ),

                    "reliable_landmarks":
                        result.get(
                            "reliable_landmarks",
                            np.nan
                        ),

                    "quality_score":
                        result.get(
                            "quality_score",
                            np.nan
                        ),

                    "inference_seconds": elapsed
                }

                records.append(record)

                if result["accepted"]:

                    candidate_hashes.append(
                        str(row["sha256"])
                    )

                    candidate_experiments.append(
                        experiment
                    )

                    candidate_normalized.append(

                        result[
                            "normalized_landmarks"
                        ]
                    )

                    candidate_world.append(

                        result[
                            "world_landmarks"
                        ]
                    )

    results = pd.DataFrame(records)

    results.to_csv(

        RECOVERY_EXPERIMENT_RESULTS_PATH,

        index=False
    )

    normalized_array = np.asarray(

        candidate_normalized,

        dtype=np.float32

    ).reshape(-1, 33, 5)

    world_array = np.asarray(

        candidate_world,

        dtype=np.float32

    ).reshape(-1, 33, 5)

    np.savez_compressed(

        PILOT_CANDIDATES_PATH,

        sha256=np.asarray(
            candidate_hashes,
            dtype="U64"
        ),

        experiment=np.asarray(
            candidate_experiments,
            dtype="U3"
        ),

        normalized=normalized_array,

        world=world_array
    )

    return results


def compare_experiments(results):

    comparison = (

        results.groupby(

            [
                "experiment",
                "rotation",
                "padding_ratio",
                "confidence"
            ]
        )

        .agg(

            attempted_images=(
                "sha256", "size"
            ),

            detected_images=(
                "detected", "sum"
            ),

            accepted_images=(
                "accepted", "sum"
            ),

            mean_inference_seconds=(
                "inference_seconds", "mean"
            )
        )

        .reset_index()
    )

    comparison["detection_rate"] = (

        comparison["detected_images"]

        / comparison["attempted_images"]

        * 100
    ).round(3)

    comparison["accepted_recovery_rate"] = (

        comparison["accepted_images"]

        / comparison["attempted_images"]

        * 100
    ).round(3)

    accepted = results.loc[
        results["accepted"]
    ]

    quality = (

        accepted.groupby("experiment")

        .agg(

            mean_accepted_visibility=(
                "mean_visibility", "mean"
            ),

            mean_accepted_presence=(
                "mean_presence", "mean"
            ),

            mean_accepted_reliable_landmarks=(
                "reliable_landmarks", "mean"
            ),

            mean_accepted_quality=(
                "quality_score", "mean"
            )
        )

        .reset_index()
    )

    comparison = comparison.merge(

        quality,

        on="experiment",

        how="left"
    )

    comparison = comparison.sort_values(

        [
            "accepted_images",
            "mean_accepted_quality"
        ],

        ascending=False
    )

    comparison.to_csv(

        EXPERIMENT_COMPARISON_PATH,

        index=False
    )

    return comparison


def compare_classes(results):

    per_image = (

        results.groupby(

            ["asana_name", "sha256"]
        )

        .agg(

            detected=("detected", "max"),

            recovered=("accepted", "max")
        )

        .reset_index()
    )

    comparison = (

        per_image.groupby("asana_name")

        .agg(

            attempted_images=(
                "sha256", "size"
            ),

            detected_images=(
                "detected", "sum"
            ),

            recovered_images=(
                "recovered", "sum"
            )
        )

        .reset_index()
    )

    comparison["recovery_rate"] = (

        comparison["recovered_images"]

        / comparison["attempted_images"]

        * 100
    ).round(3)

    comparison.to_csv(

        PILOT_CLASS_COMPARISON_PATH,

        index=False
    )

    return comparison


def generate_figures(
    comparison,
    class_comparison
):

    sns.set_theme(style="whitegrid")

    ordered = comparison.sort_values(

        "accepted_recovery_rate",

        ascending=False
    )

    plt.figure(figsize=(12, 6))

    sns.barplot(

        data=ordered,

        x="experiment",

        y="accepted_recovery_rate",

        color="steelblue"
    )

    plt.title(
        "Accepted Recovery Rate by Experiment"
    )

    plt.ylabel("Accepted Recovery Rate (%)")

    plt.ylim(0, 100)

    plt.tight_layout()

    plt.savefig(

        POSE_RECOVERY_FIGURES_DIR

        / "pilot_experiment_comparison.png",

        dpi=150
    )

    plt.close()

    plt.figure(figsize=(12, 7))

    sns.barplot(

        data=class_comparison.sort_values(

            "recovery_rate",

            ascending=False
        ),

        x="recovery_rate",

        y="asana_name",

        color="seagreen"
    )

    plt.title(
        "Pilot Recovery Rate by Yoga Asana"
    )

    plt.xlabel("Recovery Rate (%)")

    plt.xlim(0, 100)

    plt.tight_layout()

    plt.savefig(

        POSE_RECOVERY_FIGURES_DIR

        / "pilot_recovery_by_asana.png",

        dpi=150
    )

    plt.close()


def visualize_candidates(results):

    accepted = results.loc[

        results["accepted"]
    ].copy()

    if accepted.empty:

        print("No accepted candidates to visualize.")

        return

    best = (

        accepted.sort_values(

            "quality_score",

            ascending=False
        )

        .drop_duplicates("sha256")
    )

    samples = (

        best.groupby("asana_name")

        .head(2)

        .reset_index(drop=True)
    )

    connections = [

        (11, 12),

        (11, 13), (13, 15),

        (12, 14), (14, 16),

        (11, 23), (12, 24),

        (23, 24),

        (23, 25), (25, 27),

        (24, 26), (26, 28),

        (27, 29), (29, 31),

        (28, 30), (30, 32)
    ]

    columns = 4

    rows = (

        len(samples) + columns - 1
    ) // columns

    fig, axes = plt.subplots(

        rows,

        columns,

        figsize=(16, rows * 4),

        squeeze=False
    )

    axes = axes.flatten()

    for ax in axes:

        ax.axis("off")

    with np.load(

        PILOT_CANDIDATES_PATH,

        allow_pickle=False

    ) as candidates:

        lookup = {

            (sha, experiment): i

            for i, (sha, experiment)

            in enumerate(

                zip(

                    candidates["sha256"],

                    candidates["experiment"]
                )
            )
        }

        for ax, (_, row) in zip(

            axes,

            samples.iterrows()
        ):

            image = PoseRecovery.load_image(

                PROJECT_ROOT / row["image_path"]
            )

            index = lookup[

                (
                    row["sha256"],

                    row["experiment"]
                )
            ]

            landmarks = candidates[

                "normalized"
            ][index]

            height, width = image.shape[:2]

            points = landmarks[:, :2].copy()

            points[:, 0] *= width

            points[:, 1] *= height

            reliable = (

                (landmarks[:, 3] >= 0.5)

                & (landmarks[:, 4] >= 0.5)
            )

            ax.imshow(image)

            for start, end in connections:

                if reliable[start] and reliable[end]:

                    ax.plot(

                        points[[start, end], 0],

                        points[[start, end], 1],

                        color="lime",

                        linewidth=2
                    )

            ax.scatter(

                points[reliable, 0],

                points[reliable, 1],

                color="red",

                s=20
            )

            ax.set_xlim(0, width)

            ax.set_ylim(height, 0)

            ax.set_title(

                f"{row['asana_name']}\n"

                f"{row['experiment']} | "

                f"Visibility: "

                f"{row['mean_visibility']:.3f}",

                fontsize=10
            )

    fig.suptitle(

        "Recovered Training Pose Landmarks",

        fontsize=18
    )

    plt.tight_layout(

        rect=[0, 0, 1, 0.96]
    )

    plt.savefig(

        POSE_RECOVERY_FIGURES_DIR

        / "pilot_recovered_landmark_samples.png",

        dpi=150
    )

    plt.close()


def save_summary(
    pilot,
    results,
    comparison
):

    detected = results.loc[
        results["detected"]
    ]

    accepted = results.loc[
        results["accepted"]
    ]

    unique_detected = int(

        detected["sha256"].nunique()
    )

    unique_recovered = int(

        accepted["sha256"].nunique()
    )

    best_experiment = comparison.iloc[0]

    summary = {

        "pilot_images": int(len(pilot)),

        "pilot_asana_classes": int(

            pilot["asana_name"].nunique()
        ),

        "experiments": len(EXPERIMENTS),

        "total_inference_attempts":
            int(len(results)),

        "unique_detected_images":
            unique_detected,

        "unique_accepted_recovered_images":
            unique_recovered,

        "remaining_failed_images":

            int(len(pilot) - unique_recovered),

        "pilot_recovery_rate_percentage":

            round(

                unique_recovered

                / len(pilot)

                * 100,

                3
            ),

        "best_training_experiment":

            str(best_experiment["experiment"]),

        "best_experiment_accepted_images":

            int(best_experiment["accepted_images"]),

        "mean_accepted_visibility":

            float(accepted["mean_visibility"].mean())

            if not accepted.empty else None,

        "mean_accepted_presence":

            float(accepted["mean_presence"].mean())

            if not accepted.empty else None,

        "mean_accepted_reliable_landmarks":

            float(
                accepted["reliable_landmarks"].mean()
            )

            if not accepted.empty else None,

        "validation_images_processed": 0,

        "test_images_processed": 0,

        "baseline_landmarks_modified": 0,

        "raw_images_modified": 0,

        "recovery_configuration_frozen": False,

        "pilot_complete": True
    }

    with open(

        PILOT_SUMMARY_PATH,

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

    print("PHASE 6B: POSE RECOVERY PILOT")

    print("=" * 65)

    pilot = create_pilot_manifest()

    print("\nPILOT CLASS DISTRIBUTION")

    print(

        pilot["asana_name"]

        .value_counts()

        .to_string()
    )

    results = run_experiments(pilot)

    comparison = compare_experiments(
        results
    )

    class_comparison = compare_classes(
        results
    )

    generate_figures(

        comparison,

        class_comparison
    )

    visualize_candidates(results)

    summary = save_summary(

        pilot,

        results,

        comparison
    )

    print("\nEXPERIMENT COMPARISON")

    print(

        comparison.to_string(index=False)
    )

    print("\nCLASS-WISE RECOVERY")

    print(

        class_comparison.to_string(
            index=False
        )
    )

    print("\nPILOT SUMMARY")

    print(

        json.dumps(summary, indent=4)
    )

    print("\nPHASE 6B RECOVERY PILOT COMPLETED")


if __name__ == "__main__":

    main()