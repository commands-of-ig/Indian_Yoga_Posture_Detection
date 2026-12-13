
"""
Phase 10.11: Comprehensive CV performance comparison.

Reuses previously generated predictions.
Additional classifier fits: zero.
"""

import json
import hashlib
import os

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from model_ready_dataset import (
    ModelReadyDatasetLoader
)

from asana_cv_comparison_engine import (
    require,
    rank_experiments,
    AsanaCVComparisonEngine,
    build_paired_comparison
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent

ASANA_REPORTS = (
    PROJECT_ROOT
    / "results/reports/asana"
)

PREVIOUS_DIR = (
    ASANA_REPORTS
    / "strategy_comparison"
)

OUTPUT_DIR = (
    ASANA_REPORTS
    / "cv_comparison"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "asana_cv_comparison_summary.json"
)

HANDOVER_PATH = (
    OUTPUT_DIR
    / "asana_cv_comparison_handover.json"
)

SHORTLIST_SIZE = 3

SOURCE_REPORTS = [

    ("BASELINE", "baselines", "asana_baseline"),

    ("LR", "logistic_regression", "logistic_regression"),

    ("RF", "random_forest", "random_forest"),

    ("ET", "extra_trees", "extra_trees"),

    ("SVM", "svm", "svm"),

    ("HGB", "histogram_gradient_boosting", "hgb"),

    ("XGB", "xgboost", "xgboost"),

    ("STRATEGY", "strategy_comparison", "strategy")
]


# ============================================================
# 2. FILE UTILITIES
# ============================================================

def relative_path(path):

    return Path(path).resolve().relative_to(
        PROJECT_ROOT
    ).as_posix()


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):

    require(
        Path(path).is_file(),
        f"Required JSON missing: {path}"
    )

    with Path(path).open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def make_json_safe(value):

    if isinstance(value, dict):

        return {

            str(key): make_json_safe(item)

            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, np.ndarray)):

        return [

            make_json_safe(item)

            for item in value
        ]

    if isinstance(value, np.generic):

        return make_json_safe(value.item())

    if isinstance(value, float):

        if not np.isfinite(value):

            return None

    if value is pd.NA:

        return None

    if isinstance(value, Path):

        return str(value)

    return value


def write_json(path, payload):

    path = Path(path)

    temporary = path.with_suffix(".tmp")

    with temporary.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(

            make_json_safe(payload),

            file,

            indent=4,

            ensure_ascii=False,

            allow_nan=False
        )

    os.replace(
        temporary,
        path
    )

    print("[SAVED]", path.name)


def merge_registry(destination, source):

    for filename, expected_hash in source.items():

        require(

            filename not in destination

            or destination[filename] == expected_hash,

            f"Conflicting artifact hash: {filename}"
        )

        destination[filename] = expected_hash


def verify_hash_registry(registry):

    for filename, expected_hash in registry.items():

        path = PROJECT_ROOT / filename

        require(
            path.is_file(),
            f"Protected artifact missing: {filename}"
        )

        require(
            sha256_file(path) == expected_hash,
            f"Protected artifact modified: {filename}"
        )

    return len(registry)


def save_csv(filename, frame, registry):

    path = OUTPUT_DIR / filename

    temporary = path.with_suffix(".tmp")

    frame.to_csv(
        temporary,
        index=False
    )

    os.replace(
        temporary,
        path
    )

    registry[relative_path(path)] = (
        sha256_file(path)
    )

    print("[SAVED]", filename)


# ============================================================
# 3. PREVIOUS PHASE VERIFICATION
# ============================================================

def verify_previous_phase():

    summary_path = (

        PREVIOUS_DIR

        / "asana_strategy_comparison_summary.json"
    )

    handover_path = (

        PREVIOUS_DIR

        / "asana_strategy_comparison_handover.json"
    )

    previous = read_json(summary_path)

    handover = read_json(handover_path)

    checks = {

        "previous_phase":
            previous["phase"] == "10.10",

        "strategy_comparison_completed":
            previous["strategy_comparison_completed"],

        "ready_for_phase_10_11":
            previous["ready_for_phase_10_11"],

        "handover_destination":
            handover["destination_phase"] == "10.11",

        "handover_ready":
            handover["ready_for_phase_10_11"],

        "training_partition":
            previous["analysis_partition"] == "train",

        "training_records":
            previous["training_records"] == 4515,

        "class_count":
            previous["asana_classes"] == 10,

        "raw_predictors":
            previous["raw_predictors"] == 250,

        "cv_folds":
            previous["cv_folds"] == 5,

        "cv_std_ddof":
            previous["cv_std_ddof"] == 1,

        "historical_experiments":
            previous["historical_experiments_reused"] == 27,

        "strategy_budget":
            0 <= previous["strategy_experiments"] <= 4,

        "classifier_fits_completed":
            previous["classifier_fits_completed"]
            == previous["strategy_experiments"] * 5,

        "complete_oof":
            previous["oof_predictions_complete"],

        "zero_group_leakage":
            previous["group_leakage"] == 0,

        "training_matrix_preserved":
            previous["original_training_matrix_preserved"],

        "targets_preserved":
            previous["original_targets_preserved"],

        "groups_preserved":
            previous["original_similarity_groups_preserved"],

        "folds_preserved":
            previous["original_cv_assignments_preserved"],

        "fold_specific_preprocessing":
            previous["preprocessing_fitted_inside_cv_folds"],

        "validation_untouched":
            previous["validation_records_analyzed"] == 0,

        "test_untouched":
            previous["test_records_analyzed"] == 0,

        "test_selection_disabled":
            not previous["test_used_for_model_selection"],

        "no_final_model":
            not previous["final_model_selected"],

        "no_final_hyperparameters":
            not previous["final_hyperparameters_selected"],

        "no_permanent_models":
            previous["permanent_models_saved"] == 0,

        "protected_artifacts_unchanged":
            previous["protected_artifacts_unchanged"],

        "primary_metric":
            handover["primary_metric"] == "full_macro_f1",

        "secondary_metric":
            handover["secondary_metric"]
            == "full_balanced_accuracy",

        "availability_gate":
            handover["minimum_available_features"] == 1
    }

    print("\nPREVIOUS PHASE VERIFICATION")

    for name, condition in checks.items():

        require(
            condition,
            f"Previous phase check failed: {name}"
        )

        print("[PASS]", name)

    protected = {}

    for key in [

        "protected_artifact_sha256",

        "source_code_sha256",

        "strategy_report_sha256"
    ]:

        merge_registry(
            protected,
            handover[key]
        )

    merge_registry(
        protected,
        previous["output_report_sha256"]
    )

    merge_registry(
        protected,
        previous["source_code_sha256"]
    )

    merge_registry(
        protected,
        {
            relative_path(summary_path):
                sha256_file(summary_path),

            relative_path(handover_path):
                sha256_file(handover_path)
        }
    )

    count = verify_hash_registry(
        protected
    )

    print(
        "[PASS] Protected artifacts:",
        count
    )

    return (
        previous,
        handover,
        protected,
        len(checks)
    )


# ============================================================
# 4. BASELINE CONFIGURATION REGISTRY
# ============================================================

def build_baseline_registry():

    return {

        "E001": {

            "experiment_id": "E001",

            "family": "DUMMY",

            "model_name": "Dummy Classifier",

            "pipeline_id": "P03",

            "imbalance_strategy": "none",

            "diagnostic_only": True,

            "predictor_count": 125
        },

        "E002": {

            "experiment_id": "E002",

            "family": "LR",

            "model_name": "Missingness-only Logistic Regression",

            "pipeline_id": "P03",

            "imbalance_strategy": "none",

            "diagnostic_only": True,

            "predictor_count": 125
        },

        "E003": {

            "experiment_id": "E003",

            "family": "LR",

            "model_name": "Geometry-only Logistic Regression",

            "pipeline_id": "P09",

            "imbalance_strategy": "none",

            "diagnostic_only": False,

            "predictor_count": 125,

            "C": 1.0,

            "resolved_classifier_parameters": {

                "C": 1.0,

                "solver": "lbfgs",

                "max_iter": 3000,

                "tol": 1e-4,

                "random_state": 42,

                "fit_intercept": True,

                "class_weight": None
            }
        }
    }


# ============================================================
# 5. NORMALIZE HISTORICAL METRIC NAMES
# ============================================================

def normalize_metrics(row):

    row = dict(row)

    aliases = {

        "full_accuracy":
            "pooled_accuracy",

        "full_macro_f1":
            "pooled_macro_f1",

        "full_balanced_accuracy":
            "pooled_balanced_accuracy"
    }

    for canonical, alternative in aliases.items():

        if canonical not in row:

            if alternative in row:

                row[canonical] = row[alternative]

    return row


# ============================================================
# 6. MAIN IMPLEMENTATION
# ============================================================

def main():

    print("=" * 75)

    print(
        "PHASE 10.11: COMPREHENSIVE CV COMPARISON"
    )

    print("=" * 75)

    require(
        not SUMMARY_PATH.exists(),
        "Phase 10.11 summary already exists. "
        "Existing completed results will not be overwritten."
    )

    (
        previous,
        previous_handover,
        protected,
        previous_check_count
    ) = verify_previous_phase()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    class_names = previous_handover[
        "class_names"
    ]

    # --------------------------------------------------------
    # Load frozen training data only
    # --------------------------------------------------------

    loader = ModelReadyDatasetLoader(
        verify_integrity=True,
        require_registry=True
    )

    dataset = loader.load(
        task="asana",
        split="train"
    )

    engine = AsanaCVComparisonEngine(
        dataset=dataset,
        class_names=class_names
    )

    print(
        "[PASS] Frozen training dataset validated."
    )

    # --------------------------------------------------------
    # Consolidated historical comparison
    # --------------------------------------------------------

    consolidated_path = (

        PREVIOUS_DIR

        / "strategy_consolidated_comparison.csv"
    )

    consolidated = pd.read_csv(
        consolidated_path
    )

    require(

        len(consolidated)

        == 27 + previous["strategy_experiments"],

        "Unexpected consolidated experiment count."
    )

    require(
        consolidated["experiment_id"].is_unique,
        "Duplicate historical experiment IDs."
    )

    historical = {

        row["experiment_id"]:
            normalize_metrics(row)

        for row in consolidated.to_dict("records")
    }

    complete_registry = dict(

        previous_handover[
            "complete_classifier_registry"
        ]
    )

    require(

        set(complete_registry)
        == set(historical),

        "Historical registry mismatch."
    )

    # --------------------------------------------------------
    # Add baseline configurations
    # --------------------------------------------------------

    baseline_registry = (
        build_baseline_registry()
    )

    baseline_performance = previous_handover[
        "baseline_performance"
    ]

    for experiment_id, specification in (
        baseline_registry.items()
    ):

        historical[experiment_id] = (
            normalize_metrics({

                **baseline_performance[
                    experiment_id
                ],

                **specification
            })
        )

        complete_registry[experiment_id] = (
            specification
        )

    expected_experiments = (

        30 + previous["strategy_experiments"]
    )

    require(

        len(historical) == expected_experiments,

        "Unexpected total experiment count."
    )

    # --------------------------------------------------------
    # Reuse OOF predictions
    # --------------------------------------------------------

    summary_rows = []

    fold_frames = []

    fold_class_frames = []

    pooled_class_frames = []

    processed_ids = set()

    source_files = []

    print("\nINDEPENDENT CV PERFORMANCE VERIFICATION")

    for family, directory, prefix in SOURCE_REPORTS:

        if (

            family == "STRATEGY"

            and previous["strategy_experiments"] == 0
        ):

            continue

        source_path = (

            ASANA_REPORTS

            / directory

            / f"{prefix}_oof_predictions.csv"
        )

        require(
            source_path.is_file(),
            f"OOF report missing: {source_path}"
        )

        require(
            relative_path(source_path) in protected,
            f"OOF report not in protected registry: {source_path}"
        )

        source_files.append(
            relative_path(source_path)
        )

        source_frame = pd.read_csv(
            source_path
        )

        print(
            "\n[REUSE]",
            source_path.name
        )

        for experiment_id, experiment_frame in (
            source_frame.groupby(
                "experiment_id",
                sort=False
            )
        ):

            require(
                experiment_id in historical,
                f"Unknown experiment: {experiment_id}"
            )

            require(
                experiment_id not in processed_ids,
                f"Duplicate experiment: {experiment_id}"
            )

            historical_row = historical[
                experiment_id
            ]

            result = engine.evaluate_experiment(

                experiment_id,

                experiment_frame,

                historical_row
            )

            specification = complete_registry[
                experiment_id
            ]

            result_summary = {

                **historical_row,

                **result["summary"],

                "family":
                    specification["family"],

                "model_name":
                    specification["model_name"],

                "pipeline_id":
                    specification["pipeline_id"],

                "imbalance_strategy":
                    specification["imbalance_strategy"],

                "source_oof_path":
                    relative_path(source_path),

                "result_origin":

                    "baseline_reused"

                    if experiment_id.startswith("E")
                    and experiment_id in baseline_registry

                    else (

                        "strategy_reused"

                        if family == "STRATEGY"

                        else "historical_reused"
                    ),

                "additional_classifier_fits":
                    0
            }

            summary_rows.append(
                result_summary
            )

            fold_frames.append(
                result["fold_metrics"]
            )

            fold_class_frames.append(
                result["fold_per_class"]
            )

            pooled_class_frames.append(
                result["pooled_per_class"]
            )

            processed_ids.add(
                experiment_id
            )

        # Release each source prediction report.

        del source_frame

    require(

        processed_ids == set(historical),

        "Incomplete experiment reuse."
    )

    # --------------------------------------------------------
    # Consolidate independently verified metrics
    # --------------------------------------------------------

    comparison = rank_experiments(
        pd.DataFrame(summary_rows)
    )

    # Historical Phase 10.10 rank is superseded here.

    if "overall_rank" in comparison.columns:

        comparison = comparison.drop(
            columns=["overall_rank"]
        )

    comparison.insert(

        0,

        "overall_rank",

        np.arange(
            1,
            len(comparison) + 1
        )
    )

    fold_metrics = pd.concat(
        fold_frames,
        ignore_index=True
    )

    fold_per_class = pd.concat(
        fold_class_frames,
        ignore_index=True
    )

    pooled_per_class = pd.concat(
        pooled_class_frames,
        ignore_index=True
    )

    # --------------------------------------------------------
    # Eligible classifier ranking
    # --------------------------------------------------------

    eligible = comparison.loc[

        ~comparison["diagnostic_only"]

    ].copy().reset_index(drop=True)

    eligible.insert(

        0,

        "eligible_rank",

        np.arange(
            1,
            len(eligible) + 1
        )
    )

    require(

        len(eligible) == expected_experiments - 2,

        "Eligible experiment count mismatch."
    )

    # --------------------------------------------------------
    # Compare best configuration per classifier family
    # --------------------------------------------------------

    best_by_family = (

        eligible.drop_duplicates(

            subset=["family"],

            keep="first"

        ).reset_index(drop=True)
    )

    require(
        len(best_by_family) == 6,
        "Expected six eligible classifier families."
    )

    # --------------------------------------------------------
    # Baseline performance improvements
    # --------------------------------------------------------

    baseline_scores = {

        experiment_id:

            float(

                comparison.loc[

                    comparison["experiment_id"]
                    == experiment_id,

                    "cv_macro_f1_mean"

                ].iloc[0]
            )

        for experiment_id in [
            "E001", "E002", "E003"
        ]
    }

    baseline_comparison = eligible[[

        "experiment_id",

        "family",

        "cv_macro_f1_mean"

    ]].copy()

    for baseline_id, score in (
        baseline_scores.items()
    ):

        baseline_comparison[
            f"macro_f1_gain_over_{baseline_id}"
        ] = (

            baseline_comparison["cv_macro_f1_mean"]

            - score
        )

    # --------------------------------------------------------
    # Fold stability analysis
    # --------------------------------------------------------

    stability = eligible[[

        "experiment_id",

        "family",

        "cv_macro_f1_mean",

        "cv_macro_f1_std",

        "cv_macro_f1_min",

        "cv_macro_f1_max",

        "cv_macro_f1_range",

        "cv_macro_f1_cv_percentage"

    ]].sort_values(

        ["cv_macro_f1_std", "experiment_id"]
    )

    # --------------------------------------------------------
    # Paired comparison against best eligible configuration
    # --------------------------------------------------------

    best_id = eligible.iloc[0][
        "experiment_id"
    ]

    paired_comparison = build_paired_comparison(

        fold_metrics,

        eligible,

        best_id
    )

    # --------------------------------------------------------
    # Class-wise comparison
    # --------------------------------------------------------

    class_comparison = pooled_per_class.pivot(

        index="class_name",

        columns="experiment_id",

        values="f1"

    ).reindex(

        index=class_names,

        columns=eligible["experiment_id"]

    ).reset_index()

    # --------------------------------------------------------
    # Computational cost comparison
    # --------------------------------------------------------

    cost = eligible[[

        "experiment_id",

        "family",

        "predictor_count",

        "fit_time_seconds",

        "cv_macro_f1_mean"

    ]].copy()

    cost["fit_time_seconds"] = pd.to_numeric(

        cost["fit_time_seconds"],

        errors="raise"
    )

    require(

        np.isfinite(
            cost["fit_time_seconds"]
        ).all()

        and cost["fit_time_seconds"].ge(0).all(),

        "Invalid historical fitting time."
    )

    cost["mean_fit_time_per_fold_seconds"] = (

        cost["fit_time_seconds"] / 5
    )

    cost["additional_phase_10_11_fits"] = 0

    cost["additional_phase_10_11_fit_time_seconds"] = 0.0

    # --------------------------------------------------------
    # Provisional top-three shortlist
    # --------------------------------------------------------

    shortlist = eligible.head(
        SHORTLIST_SIZE
    ).copy()

    shortlist.insert(

        0,

        "shortlist_rank",

        np.arange(
            1,
            len(shortlist) + 1
        )
    )

    shortlist["validation_status"] = "pending"

    shortlist["final_model_selected"] = False

    shortlist_ids = shortlist[
        "experiment_id"
    ].tolist()

    shortlist_registry = {

        experiment_id:

            complete_registry[experiment_id]

        for experiment_id in shortlist_ids
    }

    # --------------------------------------------------------
    # Verify expected dimensions
    # --------------------------------------------------------

    expected_folds = (
        expected_experiments * 5
    )

    expected_fold_class = (
        expected_folds * 10
    )

    expected_pooled_class = (
        expected_experiments * 10
    )

    checks = {

        "complete_experiment_registry":

            len(comparison)
            == expected_experiments,

        "complete_fold_metrics":

            len(fold_metrics)
            == expected_folds,

        "complete_fold_per_class":

            len(fold_per_class)
            == expected_fold_class,

        "complete_pooled_per_class":

            len(pooled_per_class)
            == expected_pooled_class,

        "unique_fold_metrics":

            not fold_metrics.duplicated(
                ["experiment_id", "fold"]
            ).any(),

        "complete_eligible_ranking":

            len(eligible)
            == expected_experiments - 2,

        "diagnostic_exclusion":

            not eligible["experiment_id"].isin(
                ["E001", "E002"]
            ).any(),

        "geometry_baseline_eligible":

            "E003" in set(
                eligible["experiment_id"]
            ),

        "six_classifier_families":

            len(best_by_family) == 6,

        "complete_shortlist":

            len(shortlist) == SHORTLIST_SIZE,

        "unique_shortlist":

            shortlist["experiment_id"].is_unique,

        "complete_paired_comparison":

            len(paired_comparison) == len(eligible),

        "three_abstentions_per_experiment":

            comparison["abstained_records"].eq(3).all(),

        "complete_prediction_coverage":

            np.allclose(

                comparison["prediction_coverage"],

                4512 / 4515
            ),

        "no_additional_classifier_fits":

            comparison[
                "additional_classifier_fits"
            ].sum() == 0
    }

    print("\nREPORT VERIFICATION")

    for name, condition in checks.items():

        require(
            condition,
            f"Report check failed: {name}"
        )

        print("[PASS]", name)

    # --------------------------------------------------------
    # Protect existing source artifacts
    # --------------------------------------------------------

    protected_count = verify_hash_registry(
        protected
    )

    source_hashes = {

        relative_path(path):

            sha256_file(path)

        for path in [

            PROJECT_ROOT
            / "src/asana_cv_comparison_engine.py",

            PROJECT_ROOT
            / "src/compare_asana_cv_performance.py"
        ]
    }

    # --------------------------------------------------------
    # Save comparison reports
    # --------------------------------------------------------

    reports = {

        "cv_all_experiment_comparison.csv":
            comparison,

        "cv_eligible_model_ranking.csv":
            eligible,

        "cv_fold_metrics.csv":
            fold_metrics,

        "cv_fold_per_class.csv":
            fold_per_class,

        "cv_pooled_per_class.csv":
            pooled_per_class,

        "cv_best_by_family.csv":
            best_by_family,

        "cv_baseline_comparison.csv":
            baseline_comparison,

        "cv_stability_comparison.csv":
            stability,

        "cv_paired_fold_comparison.csv":
            paired_comparison,

        "cv_classwise_f1_comparison.csv":
            class_comparison,

        "cv_computational_cost.csv":
            cost,

        "cv_provisional_shortlist.csv":
            shortlist
    }

    output_hashes = {}

    for filename, frame in reports.items():

        save_csv(
            filename,
            frame,
            output_hashes
        )

    # --------------------------------------------------------
    # Save shortlist registry
    # --------------------------------------------------------

    shortlist_path = (

        OUTPUT_DIR

        / "asana_cv_shortlist_registry.json"
    )

    write_json(

        shortlist_path,

        {

            "source_phase": "10.11",

            "destination_phase": "10.12",

            "selection_status": "provisional",

            "shortlist_size": SHORTLIST_SIZE,

            "shortlisted_experiment_ids":
                shortlist_ids,

            "shortlisted_experiment_registry":
                shortlist_registry,

            "shortlisted_candidates":
                shortlist.to_dict("records"),

            "validation_required": True,

            "test_model_selection_allowed": False
        }
    )

    output_hashes[
        relative_path(shortlist_path)
    ] = sha256_file(shortlist_path)

    # --------------------------------------------------------
    # Save Phase 10.12 handover
    # --------------------------------------------------------

    handover = {

        "source_phase":
            "10.11",

        "destination_phase":
            "10.12",

        "task":
            "asana",

        "class_names":
            class_names,

        "class_count":
            10,

        "training_records":
            4515,

        "cv_folds":
            5,

        "cv_std_ddof":
            1,

        "primary_metric":
            "full_macro_f1",

        "secondary_metric":
            "full_balanced_accuracy",

        "minimum_available_features":
            1,

        "complete_classifier_registry":
            complete_registry,

        "diagnostic_only_experiments":
            ["E001", "E002"],

        "geometry_baseline_eligible":
            True,

        "shortlist_size":
            SHORTLIST_SIZE,

        "shortlisted_experiment_ids":
            shortlist_ids,

        "shortlisted_experiment_registry":
            shortlist_registry,

        "shortlisted_candidates":
            shortlist.to_dict("records"),

        "best_cv_candidate":
            eligible.iloc[0].to_dict(),

        "best_candidate_by_family":
            best_by_family.to_dict("records"),

        "baseline_performance":
            baseline_performance,

        "eligible_ranking_path":
            relative_path(
                OUTPUT_DIR
                / "cv_eligible_model_ranking.csv"
            ),

        "shortlist_registry_path":
            relative_path(shortlist_path),

        "source_oof_reports":
            source_files,

        "preserve_frozen_cv_assignments":
            True,

        "fit_preprocessing_on_training_only":
            True,

        "validation_required":
            True,

        "test_model_selection_allowed":
            False,

        "final_model_selected":
            False,

        "protected_artifact_sha256":
            protected,

        "source_code_sha256":
            source_hashes,

        "cv_comparison_report_sha256":
            dict(output_hashes),

        "cv_comparison_completed":
            True,

        "ready_for_phase_10_12":
            True
    }

    write_json(
        HANDOVER_PATH,
        handover
    )

    output_hashes[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(HANDOVER_PATH)

    # --------------------------------------------------------
    # Save final completion summary
    # --------------------------------------------------------

    summary = {

        "phase":
            "10.11",

        "phase_name":
            "Comprehensive CV Performance Comparison",

        "created_at_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "previous_phase_checks_total":
            previous_check_count,

        "previous_phase_checks_passed":
            previous_check_count,

        "report_checks_total":
            len(checks),

        "report_checks_passed":
            len(checks),

        "analysis_partition":
            "train",

        "training_records":
            4515,

        "asana_classes":
            10,

        "raw_predictors":
            250,

        "geometric_features":
            125,

        "availability_masks":
            125,

        "cv_folds":
            5,

        "cv_std_ddof":
            1,

        "baseline_experiments":
            3,

        "historical_experiments_reused":
            27,

        "strategy_experiments_reused":
            previous["strategy_experiments"],

        "total_experiments_compared":
            expected_experiments,

        "diagnostic_only_experiments":
            2,

        "eligible_experiments":
            len(eligible),

        "classifier_families":
            6,

        "oof_records_independently_verified":
            expected_experiments * 4515,

        "fold_metric_rows":
            len(fold_metrics),

        "fold_per_class_rows":
            len(fold_per_class),

        "pooled_per_class_rows":
            len(pooled_per_class),

        "best_by_family_rows":
            len(best_by_family),

        "paired_comparison_rows":
            len(paired_comparison),

        "shortlist_size":
            len(shortlist),

        "shortlisted_experiment_ids":
            shortlist_ids,

        "best_cv_candidate":
            eligible.iloc[0].to_dict(),

        "best_candidate_by_family":
            best_by_family.to_dict("records"),

        "shortlisted_candidates":
            shortlist.to_dict("records"),

        "additional_classifier_fits":
            0,

        "models_trained":
            0,

        "preprocessing_fits":
            0,

        "additional_fit_time_seconds":
            0.0,

        "zero_feature_training_records":
            3,

        "zero_feature_abstentions_per_experiment":
            3,

        "group_leakage":
            0,

        "independent_accuracy_verified":
            True,

        "independent_macro_f1_verified":
            True,

        "independent_balanced_accuracy_verified":
            True,

        "independent_coverage_verified":
            True,

        "independent_cv_metrics_verified":
            True,

        "frozen_cv_assignments_verified":
            True,

        "original_training_matrix_preserved":
            True,

        "original_targets_preserved":
            True,

        "original_similarity_groups_preserved":
            True,

        "original_cv_assignments_preserved":
            True,

        "original_availability_preserved":
            True,

        "validation_records_analyzed":
            0,

        "test_records_analyzed":
            0,

        "test_used_for_model_selection":
            False,

        "final_model_selected":
            False,

        "final_hyperparameters_selected":
            False,

        "permanent_models_saved":
            0,

        "primary_records_removed":
            0,

        "protected_artifacts_verified":
            protected_count,

        "protected_artifacts_unchanged":
            True,

        "csv_reports_generated":
            len(reports),

        "json_reports_generated":
            3,

        "source_code_sha256":
            source_hashes,

        "output_report_sha256":
            output_hashes,

        "cv_comparison_completed":
            True,

        "ready_for_phase_10_12":
            True
    }

    # Completion summary is written last.

    write_json(
        SUMMARY_PATH,
        summary
    )

    # --------------------------------------------------------
    # Terminal output
    # --------------------------------------------------------

    print("\nBEST CLASSIFIER PER FAMILY")

    print(

        best_by_family[[

            "family",

            "experiment_id",

            "pipeline_id",

            "cv_macro_f1_mean",

            "cv_macro_f1_std",

            "cv_balanced_accuracy_mean"

        ]].to_string(index=False)
    )

    print("\nPROVISIONAL VALIDATION SHORTLIST")

    print(

        shortlist[[

            "shortlist_rank",

            "experiment_id",

            "family",

            "pipeline_id",

            "imbalance_strategy",

            "cv_macro_f1_mean",

            "cv_macro_f1_std"

        ]].to_string(index=False)
    )

    print("\n" + "=" * 75)

    print("PHASE 10.11 COMPLETED SUCCESSFULLY")

    print(
        "Experiments compared:",
        expected_experiments
    )

    print(
        "Eligible experiments:",
        len(eligible)
    )

    print(
        "Additional classifier fits: 0"
    )

    print(
        "Protected artifacts:",
        protected_count
    )

    print(
        "Best CV candidate:",
        best_id
    )

    print(
        "Shortlisted candidates:",
        shortlist_ids
    )

    print(
        "READY FOR PHASE 10.12"
    )

    print("=" * 75)


if __name__ == "__main__":

    main()
