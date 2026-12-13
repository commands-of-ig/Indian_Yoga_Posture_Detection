"""
Phase 6B.26: Recovery Experiment Anatomical Audit

Objectives:
- Analyze manual anatomical assessments.
- Compare the six recovery experiments.
- Identify potentially problematic configurations.
- Preserve all original data.
- Avoid processing test images.
"""

import json

import pandas as pd
import matplotlib.pyplot as plt

from config import PROJECT_ROOT, REPORTS_DIR


# ============================================================
# CONFIGURATION
# ============================================================

RECOVERY_DIR = (
    PROJECT_ROOT / "data" / "landmarks" / "recovery"
)

FIGURES_DIR = (
    PROJECT_ROOT / "results" / "figures" / "pose_recovery"
)

REVIEW_PATH = (
    RECOVERY_DIR / "manual_landmark_review.csv"
)

EXPERIMENT_REPORT_PATH = (
    REPORTS_DIR / "recovery_experiment_anatomical_audit.csv"
)

SUMMARY_PATH = (
    REPORTS_DIR / "recovery_experiment_anatomical_summary.json"
)

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_EXPERIMENTS = [
    "E08",
    "E03",
    "E05",
    "E01",
    "E09",
    "E07"
]

STATUSES = [
    "Acceptable",
    "Partially acceptable",
    "Anatomically incorrect",
    "Uncertain"
]


# ============================================================
# LOAD REVIEW DATA
# ============================================================

def load_review_data():

    df = pd.read_csv(
        REVIEW_PATH,
        dtype={"sha256": "string"},
        keep_default_na=False
    )

    required_columns = [
        "sha256",
        "split",
        "asana_name",
        "experiment",
        "quality_score",
        "quality_category",
        "manual_anatomical_status"
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    assert df["sha256"].is_unique

    assert df["split"].eq("validation").all()

    assert df["experiment"].isin(
        SELECTED_EXPERIMENTS
    ).all()

    reviewed = df[
        df["manual_anatomical_status"].isin(
            STATUSES
        )
    ].copy()

    if reviewed.empty:

        raise ValueError(
            "No manual assessments found."
        )

    return df, reviewed


# ============================================================
# EXPERIMENT ANALYSIS
# ============================================================

def analyze_experiments(df, reviewed):

    records = []

    for experiment in SELECTED_EXPERIMENTS:

        all_candidates = df[
            df["experiment"] == experiment
        ]

        reviewed_candidates = reviewed[
            reviewed["experiment"] == experiment
        ]

        counts = (
            reviewed_candidates[
                "manual_anatomical_status"
            ].value_counts()
        )

        acceptable = int(
            counts.get("Acceptable", 0)
        )

        partial = int(
            counts.get("Partially acceptable", 0)
        )

        incorrect = int(
            counts.get("Anatomically incorrect", 0)
        )

        uncertain = int(
            counts.get("Uncertain", 0)
        )

        total_reviewed = len(reviewed_candidates)

        determinate = (
            acceptable + partial + incorrect
        )

        record = {

            "experiment": experiment,

            "total_recovered_images":
                len(all_candidates),

            "reviewed_images":
                total_reviewed,

            "unreviewed_images":
                len(all_candidates) - total_reviewed,

            "acceptable_images":
                acceptable,

            "partially_acceptable_images":
                partial,

            "anatomically_incorrect_images":
                incorrect,

            "uncertain_images":
                uncertain,

            "determinate_assessments":
                determinate,

            "incorrect_percentage_reviewed":
                round(
                    incorrect / total_reviewed * 100,
                    3
                ) if total_reviewed else None,

            "uncertain_percentage":
                round(
                    uncertain / total_reviewed * 100,
                    3
                ) if total_reviewed else None,

            "incorrect_percentage_determinate":
                round(
                    incorrect / determinate * 100,
                    3
                ) if determinate else None,

            "mean_reviewed_quality_score":
                float(
                    reviewed_candidates[
                        "quality_score"
                    ].mean()
                ) if total_reviewed else None
        }

        records.append(record)

    report = pd.DataFrame(records)

    report.to_csv(
        EXPERIMENT_REPORT_PATH,
        index=False
    )

    return report


# ============================================================
# QUALITY SCORE ANALYSIS
# ============================================================

def analyze_quality_scores(reviewed):

    report = (
        reviewed.groupby(
            "manual_anatomical_status"
        )["quality_score"]
        .agg([
            "count",
            "mean",
            "median",
            "min",
            "max"
        ])
        .round(4)
    )

    report.to_csv(
        REPORTS_DIR /
        "manual_assessment_quality_scores.csv"
    )

    return report


# ============================================================
# VISUALIZATIONS
# ============================================================

def generate_figures(report, reviewed):

    # Figure 1: Experiment-wise manual assessment

    columns = [
        "acceptable_images",
        "partially_acceptable_images",
        "anatomically_incorrect_images",
        "uncertain_images"
    ]

    plot_data = (
        report.set_index("experiment")[columns]
    )

    plot_data.columns = [
        "Acceptable",
        "Partially acceptable",
        "Anatomically incorrect",
        "Uncertain"
    ]

    ax = plot_data.plot(
        kind="bar",
        stacked=True,
        figsize=(12, 7),
        color=[
            "seagreen",
            "steelblue",
            "indianred",
            "orange"
        ]
    )

    ax.set_title(
        "Manual Anatomical Assessment by Recovery Experiment"
    )

    ax.set_xlabel("Recovery experiment")
    ax.set_ylabel("Reviewed images")

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR /
        "recovery_experiment_anatomical_assessment.png",
        dpi=150
    )

    plt.close()

    # Figure 2: Confidence score versus manual assessment

    groups = [
        reviewed.loc[
            reviewed["manual_anatomical_status"] == status,
            "quality_score"
        ].to_numpy()
        for status in STATUSES
    ]

    plt.figure(figsize=(12, 7))

    plt.boxplot(groups)

    plt.xticks(
        range(1, len(STATUSES) + 1),
        STATUSES,
        rotation=15
    )

    plt.title(
        "Recovery Quality Score vs Manual Assessment"
    )

    plt.ylabel("Automated quality score")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR /
        "recovery_quality_vs_manual_assessment.png",
        dpi=150
    )

    plt.close()


# ============================================================
# SUMMARY
# ============================================================

def save_summary(df, reviewed, report):

    counts = (
        reviewed["manual_anatomical_status"]
        .value_counts()
    )

    summary = {

        "total_recovered_validation_images":
            len(df),

        "manually_reviewed_images":
            len(reviewed),

        "acceptable_images":
            int(counts.get("Acceptable", 0)),

        "partially_acceptable_images":
            int(counts.get("Partially acceptable", 0)),

        "anatomically_incorrect_images":
            int(counts.get("Anatomically incorrect", 0)),

        "uncertain_images":
            int(counts.get("Uncertain", 0)),

        "experiments_analyzed":
            len(report),

        "all_low_reliability_images_reviewed":
            bool(
                df.loc[
                    df["quality_category"] == "Needs review",
                    "manual_anatomical_status"
                ].isin(STATUSES).all()
            ),

        "manual_sample_review_completed":
            True,

        "anatomical_accuracy_established":
            False,

        "configuration_frozen":
            False,

        "test_images_processed":
            0,

        "raw_images_modified":
            0,

        "baseline_landmarks_modified":
            0,

        "recovered_landmarks_deleted":
            0
    }

    with open(
        SUMMARY_PATH,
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
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 6B.26: RECOVERY EXPERIMENT ANATOMICAL AUDIT"
    )

    print("=" * 70)

    df, reviewed = load_review_data()

    report = analyze_experiments(
        df,
        reviewed
    )

    quality_report = analyze_quality_scores(
        reviewed
    )

    generate_figures(
        report,
        reviewed
    )

    summary = save_summary(
        df,
        reviewed,
        report
    )

    print("\nEXPERIMENT-WISE ANATOMICAL ASSESSMENT")

    print(report.to_string(index=False))

    print("\nQUALITY SCORE ANALYSIS")

    print(quality_report.to_string())

    print("\nAUDIT SUMMARY")

    print(json.dumps(summary, indent=4))

    print("\nAUDIT COMPLETED SUCCESSFULLY")


if __name__ == "__main__":

    main()