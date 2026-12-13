"""
Phase 6B: Validation Pose Recovery Experiment

Objectives:
- Process validation failures only.
- Evaluate six training-selected configurations.
- Select the highest-quality accepted candidate.
- Preserve original landmark datasets.
- Generate numerical and visual validation reports.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm

from pose_recovery import PoseRecovery

from config import PROJECT_ROOT, REPORTS_DIR


# ============================================================
# CONFIGURATION
# ============================================================

LANDMARK_DIR = PROJECT_ROOT / "data" / "landmarks"

RECOVERY_DIR = LANDMARK_DIR / "recovery"

FIGURES_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "pose_recovery"
)

FAILURE_MANIFEST_PATH = (
    RECOVERY_DIR / "failure_manifest.csv"
)

CANDIDATE_CONFIG_PATH = (
    RECOVERY_DIR / "candidate_recovery_config.json"
)

VALIDATION_RESULTS_PATH = (
    RECOVERY_DIR / "validation_recovery_results.csv"
)

VALIDATION_BEST_PATH = (
    RECOVERY_DIR / "validation_best_candidates.csv"
)

VALIDATION_CANDIDATES_PATH = (
    RECOVERY_DIR / "validation_recovery_candidates.npz"
)

VALIDATION_SUMMARY_PATH = (
    REPORTS_DIR / "validation_recovery_summary.json"
)

VALIDATION_CLASS_PATH = (
    REPORTS_DIR
    / "validation_recovery_class_distribution.csv"
)

VALIDATION_COMPARISON_PATH = (
    REPORTS_DIR
    / "validation_recovery_experiment_comparison.csv"
)

BASELINE_NORMALIZED_PATH = (
    LANDMARK_DIR / "pose_landmarks.csv"
)

BASELINE_WORLD_PATH = (
    LANDMARK_DIR / "pose_world_landmarks.csv"
)

EXPECTED_VALIDATION_FAILURES = 305

RANDOM_STATE = 42

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD CONFIGURATION
# ============================================================

def load_configuration():

    with open(
        CANDIDATE_CONFIG_PATH,
        encoding="utf-8"
    ) as file:

        configuration = json.load(file)

    assert configuration["selection_partition"] == "train"

    experiments = configuration["configurations"]

    expected_order = [
        "E08",
        "E03",
        "E05",
        "E01",
        "E09",
        "E07"
    ]

    actual_order = [
        experiment["experiment"]
        for experiment in experiments
    ]

    assert actual_order == expected_order

    assert len(experiments) == 6

    return configuration, experiments


# ============================================================
# LOAD VALIDATION FAILURES
# ============================================================

def load_validation_failures():

    failures = pd.read_csv(

        FAILURE_MANIFEST_PATH,

        dtype={"sha256": "string"}
    )

    required_columns = [

        "sha256",
        "image_path",
        "similarity_group_id",
        "split",
        "asana_name"
    ]

    for column in required_columns:

        assert column in failures.columns, (
            f"Missing column: {column}"
        )

    validation = failures.loc[

        failures["split"] == "validation"

    ].copy()

    assert validation["sha256"].is_unique

    assert validation["sha256"].notna().all()

    assert validation["split"].eq(
        "validation"
    ).all()

    assert len(validation) == (
        EXPECTED_VALIDATION_FAILURES
    ), (
        f"Expected 305 validation failures, "
        f"found {len(validation)}"
    )

    baseline = pd.read_csv(

        BASELINE_NORMALIZED_PATH,

        usecols=["sha256"],

        dtype={"sha256": "string"}
    )

    baseline_hashes = set(baseline["sha256"])

    assert not (

        set(validation["sha256"])
        & baseline_hashes
    ), "Validation failures overlap baseline successes."

    master = pd.read_csv(

        PROJECT_ROOT
        / "data"
        / "splits"
        / "master_split_assignment.csv",

        dtype={"sha256": "string"}
    )

    assert master["sha256"].is_unique

    master_index = master.set_index("sha256")

    expected_splits = validation["sha256"].map(
        master_index["split"]
    )

    expected_groups = validation["sha256"].map(
        master_index["similarity_group_id"]
    )

    assert expected_splits.notna().all()

    assert expected_groups.notna().all()

    assert expected_splits.eq(
        validation["split"]
    ).all()

    assert expected_groups.eq(
        validation["similarity_group_id"]
    ).all()

    return validation.reset_index(drop=True)


# ============================================================
# VALIDATION RECOVERY
# ============================================================

def run_validation_recovery(
    validation,
    experiments
):

    records = []

    best_records = []

    best_hashes = []

    best_normalized = []

    best_world = []

    start_time = time.perf_counter()

    with PoseRecovery() as engine:

        confidence_values = sorted({

            float(experiment["confidence"])

            for experiment in experiments
        })

        for confidence in confidence_values:

            engine.get_detector(confidence)

        for _, row in tqdm(

            validation.iterrows(),

            total=len(validation),

            desc="Validation recovery"
        ):

            image_path = (

                PROJECT_ROOT / row["image_path"]
            )

            image = engine.load_image(image_path)

            height, width = image.shape[:2]

            best_candidate = None

            best_record = None

            for experiment in experiments:

                attempt_start = time.perf_counter()

                result = engine.recover(

                    image,

                    rotation=int(
                        experiment["rotation"]
                    ),

                    padding_ratio=float(
                        experiment["padding_ratio"]
                    ),

                    confidence=float(
                        experiment["confidence"]
                    )
                )

                elapsed = (

                    time.perf_counter()
                    - attempt_start
                )

                record = {

                    "sha256": str(row["sha256"]),

                    "image_path": row["image_path"],

                    "similarity_group_id":
                        row["similarity_group_id"],

                    "split": row["split"],

                    "asana_name": row["asana_name"],

                    "correctness":
                        row.get("correctness", None),

                    "width": width,

                    "height": height,

                    "experiment":
                        experiment["experiment"],

                    "rotation":
                        experiment["rotation"],

                    "padding_ratio":
                        experiment["padding_ratio"],

                    "confidence":
                        experiment["confidence"],

                    "detected":
                        bool(result["detected"]),

                    "accepted":
                        bool(result["accepted"]),

                    "reason":
                        result["reason"],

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

                    "reliable_torso_landmarks":
                        result.get(
                            "reliable_torso_landmarks",
                            np.nan
                        ),

                    "quality_score":
                        result.get(
                            "quality_score",
                            np.nan
                        ),

                    "inference_seconds":
                        elapsed
                }

                records.append(record)

                if not result["accepted"]:

                    continue

                if (

                    best_candidate is None

                    or result["quality_score"]

                    > best_candidate["quality_score"]
                ):

                    best_candidate = result

                    best_record = record.copy()

            if best_candidate is not None:

                best_records.append(best_record)

                best_hashes.append(
                    str(row["sha256"])
                )

                best_normalized.append(

                    best_candidate[
                        "normalized_landmarks"
                    ]
                )

                best_world.append(

                    best_candidate[
                        "world_landmarks"
                    ]
                )

    results = pd.DataFrame(records)

    best = pd.DataFrame(

        best_records,

        columns=results.columns
    )

    assert len(results) == (

        len(validation) * len(experiments)
    )

    assert best["sha256"].is_unique

    assert best["split"].eq(
        "validation"
    ).all()

    results.to_csv(

        VALIDATION_RESULTS_PATH,

        index=False
    )

    best.to_csv(

        VALIDATION_BEST_PATH,

        index=False
    )

    normalized = np.asarray(

        best_normalized,

        dtype=np.float32

    ).reshape(-1, 33, 5)

    world = np.asarray(

        best_world,

        dtype=np.float32

    ).reshape(-1, 33, 5)

    assert np.isfinite(normalized).all()

    assert np.isfinite(world).all()

    assert len(normalized) == len(best)

    assert len(world) == len(best)

    np.savez_compressed(

        VALIDATION_CANDIDATES_PATH,

        sha256=np.asarray(
            best_hashes,
            dtype="U64"
        ),

        normalized=normalized,

        world=world
    )

    total_seconds = (

        time.perf_counter() - start_time
    )

    return results, best, total_seconds


# ============================================================
# EXPERIMENT COMPARISON
# ============================================================

def compare_experiments(results):

    comparison = (

        results.groupby("experiment")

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

    accepted_quality = (

        results.loc[results["accepted"]]

        .groupby("experiment")

        .agg(

            mean_accepted_quality=(
                "quality_score", "mean"
            ),

            mean_accepted_visibility=(
                "mean_visibility", "mean"
            )
        )

        .reset_index()
    )

    comparison = comparison.merge(

        accepted_quality,

        on="experiment",

        how="left"
    )

    comparison = comparison.sort_values(

        "accepted_recovery_rate",

        ascending=False
    )

    comparison.to_csv(

        VALIDATION_COMPARISON_PATH,

        index=False
    )

    return comparison


# ============================================================
# CLASS-WISE RECOVERY
# ============================================================

def compare_classes(validation, best):

    attempted = validation.copy()

    attempted["asana_name"] = (

        attempted["asana_name"]

        .fillna("Ambiguous")
    )

    recovered_hashes = set(best["sha256"])

    attempted["recovered"] = (

        attempted["sha256"]

        .isin(recovered_hashes)
    )

    comparison = (

        attempted.groupby("asana_name")

        .agg(

            failed_baseline_images=(
                "sha256", "size"
            ),

            recovered_images=(
                "recovered", "sum"
            )
        )

        .reset_index()
    )

    comparison["remaining_failures"] = (

        comparison["failed_baseline_images"]

        - comparison["recovered_images"]
    )

    comparison["recovery_rate"] = (

        comparison["recovered_images"]

        / comparison["failed_baseline_images"]

        * 100

    ).round(3)

    comparison.to_csv(

        VALIDATION_CLASS_PATH,

        index=False
    )

    return comparison


# ============================================================
# GENERATE COMPARISON FIGURES
# ============================================================

def generate_figures(
    comparison,
    class_comparison,
    recovered_count
):

    sns.set_theme(style="whitegrid")

    # Figure 1: Experiment performance

    plt.figure(figsize=(11, 6))

    sns.barplot(

        data=comparison,

        x="experiment",

        y="accepted_recovery_rate",

        color="steelblue"
    )

    plt.title(
        "Validation Recovery by Experiment"
    )

    plt.ylabel("Accepted Recovery Rate (%)")

    plt.ylim(0, 100)

    plt.tight_layout()

    plt.savefig(

        FIGURES_DIR
        / "validation_experiment_comparison.png",

        dpi=150
    )

    plt.close()

    # Figure 2: Class-wise recovery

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
        "Validation Recovery by Yoga Asana"
    )

    plt.xlabel("Recovery Rate (%)")

    plt.xlim(0, 100)

    plt.tight_layout()

    plt.savefig(

        FIGURES_DIR
        / "validation_class_recovery.png",

        dpi=150
    )

    plt.close()

    # Figure 3: Baseline vs recovered coverage

    baseline = 1058

    total = 1363

    optimized = baseline + recovered_count

    plt.figure(figsize=(8, 6))

    bars = plt.bar(

        ["Baseline", "After Recovery"],

        [
            baseline / total * 100,

            optimized / total * 100
        ],

        color=["steelblue", "seagreen"]
    )

    plt.bar_label(

        bars,

        fmt="%.2f%%"
    )

    plt.ylim(0, 105)

    plt.ylabel("Landmark Coverage (%)")

    plt.title(
        "Validation Landmark Coverage Improvement"
    )

    plt.tight_layout()

    plt.savefig(

        FIGURES_DIR
        / "validation_coverage_improvement.png",

        dpi=150
    )

    plt.close()


# ============================================================
# VISUAL QUALITY INSPECTION
# ============================================================

def visualize_candidates(best):

    if best.empty:

        print("No accepted candidates to visualize.")

        return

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

    labeled = best.dropna(

        subset=["asana_name"]
    )

    # Random samples, rather than only the
    # highest-scoring recovered candidates.

    random_samples = (

        labeled.sample(

            frac=1,

            random_state=RANDOM_STATE
        )

        .groupby("asana_name")

        .head(2)
    )

    # Include the lowest-quality accepted
    # candidates for additional inspection.

    difficult_samples = (

        labeled.sort_values("quality_score")

        .groupby("asana_name")

        .head(1)
    )

    samples = pd.concat(

        [
            random_samples,
            difficult_samples
        ],

        ignore_index=True

    ).drop_duplicates("sha256")

    if samples.empty:

        return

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

        VALIDATION_CANDIDATES_PATH,

        allow_pickle=False

    ) as candidates:

        lookup = {

            sha: index

            for index, sha in enumerate(

                candidates["sha256"]
            )
        }

        for ax, (_, row) in zip(

            axes,

            samples.iterrows()
        ):

            image = PoseRecovery.load_image(

                PROJECT_ROOT / row["image_path"]
            )

            landmarks = candidates[

                "normalized"

            ][lookup[row["sha256"]]]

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

                s=18
            )

            ax.set_xlim(0, width)

            ax.set_ylim(height, 0)

            ax.set_title(

                f"{row['asana_name']}\n"

                f"{row['experiment']} | "

                f"Quality: "

                f"{row['quality_score']:.3f}",

                fontsize=10
            )

    fig.suptitle(

        "Recovered Validation Landmarks",

        fontsize=18
    )

    plt.tight_layout(

        rect=[0, 0, 1, 0.97]
    )

    plt.savefig(

        FIGURES_DIR
        / "validation_recovered_landmark_samples.png",

        dpi=150
    )

    plt.close()


# ============================================================
# SAVE VALIDATION SUMMARY
# ============================================================

def save_summary(
    validation,
    experiments,
    results,
    best,
    total_seconds
):

    baseline_validation_images = 1363

    baseline_successes = 1058

    recovered_count = int(len(best))

    detected_count = int(

        results.loc[

            results["detected"],

            "sha256"

        ].nunique()
    )

    optimized_successes = (

        baseline_successes + recovered_count
    )

    summary = {

        "selection_partition": "train",

        "evaluation_partition": "validation",

        "validation_total_images":
            baseline_validation_images,

        "baseline_successful_detections":
            baseline_successes,

        "baseline_failed_detections":
            int(len(validation)),

        "baseline_detection_rate":

            round(

                baseline_successes

                / baseline_validation_images

                * 100,

                3
            ),

        "selected_experiments":
            len(experiments),

        "total_inference_attempts":
            int(len(results)),

        "unique_detected_images":
            detected_count,

        "accepted_recovered_images":
            recovered_count,

        "rejected_detected_images":

            detected_count - recovered_count,

        "remaining_failed_images":

            int(len(validation) - recovered_count),

        "validation_recovery_rate":

            round(

                recovered_count

                / len(validation)

                * 100,

                3
            ),

        "optimized_validation_landmark_images":
            optimized_successes,

        "optimized_validation_detection_rate":

            round(

                optimized_successes

                / baseline_validation_images

                * 100,

                3
            ),

        "mean_recovered_visibility":

            float(best["mean_visibility"].mean())

            if not best.empty else None,

        "mean_recovered_presence":

            float(best["mean_presence"].mean())

            if not best.empty else None,

        "mean_reliable_landmarks":

            float(best["reliable_landmarks"].mean())

            if not best.empty else None,

        "mean_recovered_quality":

            float(best["quality_score"].mean())

            if not best.empty else None,

        "selected_candidate_experiments": {

            str(key): int(value)

            for key, value in

            best["experiment"]

            .value_counts()

            .items()
        },

        "execution_seconds":
            round(total_seconds, 3),

        "training_images_processed": 0,

        "test_images_processed": 0,

        "baseline_landmarks_modified": 0,

        "raw_images_modified": 0,

        "raw_images_deleted": 0,

        "validation_completed": True,

        "anatomical_verification_completed": False,

        "configuration_frozen": False
    }

    with open(

        VALIDATION_SUMMARY_PATH,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            summary,

            file,

            indent=4
        )

    return summary


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 65)

    print(
        "PHASE 6B: VALIDATION POSE RECOVERY"
    )

    print("=" * 65)

    configuration, experiments = (

        load_configuration()
    )

    validation = load_validation_failures()

    print(

        "Validation failures:",

        len(validation)
    )

    print(

        "Selected experiments:",

        len(experiments)
    )

    print(

        "Maximum inference attempts:",

        len(validation) * len(experiments)
    )

    print(

        "Test images to process: 0"
    )

    results, best, total_seconds = (

        run_validation_recovery(

            validation,

            experiments
        )
    )

    comparison = compare_experiments(
        results
    )

    class_comparison = compare_classes(

        validation,

        best
    )

    generate_figures(

        comparison,

        class_comparison,

        len(best)
    )

    visualize_candidates(best)

    summary = save_summary(

        validation,

        experiments,

        results,

        best,

        total_seconds
    )

    print("\nEXPERIMENT COMPARISON")

    print(

        comparison.to_string(index=False)
    )

    print("\nCLASS-WISE RECOVERY")

    print(

        class_comparison.to_string(index=False)
    )

    print("\nVALIDATION RECOVERY SUMMARY")

    print(

        json.dumps(summary, indent=4)
    )

    print(

        "\nPHASE 6B VALIDATION RECOVERY COMPLETED"
    )

    print(

        "Configuration remains unfrozen."
    )


if __name__ == "__main__":

    main()