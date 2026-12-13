
"""
Phase 11.5: Global vs Asana-Conditioned Correctness.

Two conditioned candidates.
Three frozen folds.
Six planned classifier fits.
No global model retraining.
No validation or test analysis.
"""

import os

for variable in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import time
import json
import platform

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
import xgboost

from correctness_conditioning_engine import (
    CorrectnessConditioningEngine,
    SUPPORTED_ASANAS,
    REFERENCE_ONLY_ASANAS,
    CONDITIONING_FEATURE_NAMES,
    binary_metrics,
    run_synthetic_tests,
    fingerprint,
    sha256_file,
    require
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREVIOUS_DIR = PROJECT_ROOT / (
    "results/reports/correctness/classifier_comparison"
)

BASELINE_DIR = PROJECT_ROOT / (
    "results/reports/correctness/baseline"
)

REPORT_DIR = PROJECT_ROOT / (
    "results/reports/correctness/conditioning"
)

CHECKPOINT_DIR = PROJECT_ROOT / (
    "results/checkpoints/correctness/conditioning"
)

SUMMARY_PATH = REPORT_DIR / (
    "correctness_conditioning_summary.json"
)

HANDOVER_PATH = REPORT_DIR / (
    "correctness_conditioning_handover.json"
)

PREVIOUS_SUMMARY = PREVIOUS_DIR / (
    "correctness_classifier_comparison_summary.json"
)

PREVIOUS_HANDOVER = PREVIOUS_DIR / (
    "correctness_classifier_comparison_handover.json"
)

CHECKS = []


# ============================================================
# UTILITIES
# ============================================================

def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check_name": name,
        "status": "PASS" if passed else "FAIL"
    })

    print(
        "[PASS]" if passed else "[FAIL]",
        name,
        flush=True
    )

    require(passed, name)


def relative_path(path):

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


def read_json(path):

    with path.open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


def json_safe(value):

    if isinstance(value, dict):

        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            json_safe(item)
            for item in value
        ]

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, float):

        return value if np.isfinite(value) else None

    return value


def write_json(path, payload):

    temporary = path.with_suffix(
        ".tmp.json"
    )

    with temporary.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            json_safe(payload),
            file,
            indent=4,
            allow_nan=False
        )

    temporary.replace(path)


def save_csv(path, frame):

    temporary = path.with_suffix(
        ".tmp.csv"
    )

    frame.to_csv(
        temporary, index=False
    )

    temporary.replace(path)


def merge_registry(destination, source):

    for filename, digest in source.items():

        if filename in destination:

            require(
                destination[filename] == digest,
                f"Conflicting artifact hash: {filename}"
            )

        destination[filename] = digest


def verify_registry(registry):

    for filename, expected in registry.items():

        path = PROJECT_ROOT / filename

        require(
            path.is_file(),
            f"Missing protected artifact: {filename}"
        )

        require(
            sha256_file(path) == expected,
            f"Modified protected artifact: {filename}"
        )

    return len(registry)


# ============================================================
# VERIFY PHASE 11.4
# ============================================================

def verify_previous_phase():

    require(
        PREVIOUS_SUMMARY.is_file(),
        "Complete Phase 11.4 before Phase 11.5."
    )

    require(
        PREVIOUS_HANDOVER.is_file(),
        "Phase 11.4 handover is missing."
    )

    summary = read_json(PREVIOUS_SUMMARY)
    handover = read_json(PREVIOUS_HANDOVER)

    conditions = {
        "Correct previous phase":
            str(summary["phase"]) == "11.4",
        "Previous phase completed":
            summary["classifier_comparison_completed"],
        "Ready for Phase 11.5":
            summary["ready_for_phase_11_5"],
        "Correct handover destination":
            handover["destination_phase"] == "11.5",
        "Optimized roadmap preserved":
            summary["roadmap_version"]
            == "optimized_8_subphases",
        "Correct training cohort":
            summary["training_records"] == 4416,
        "Correct training groups":
            summary["training_similarity_groups"] == 3438,
        "Three frozen folds":
            summary["cv_folds"] == 3,
        "Seven eligible global candidates":
            summary["cumulative_eligible_experiments"] == 7,
        "Twenty-seven historical classifier fits":
            summary["cumulative_classifier_fits"] == 27,
        "Previous integrity checks passed":
            summary["integrity_checks_total"]
            == summary["integrity_checks_passed"],
        "Previous artifacts unchanged":
            summary["protected_artifacts_unchanged"],
        "Frozen assignments preserved":
            summary["frozen_cv_assignments_preserved"],
        "No previous validation analysis":
            summary["validation_records_analyzed"] == 0,
        "No previous test analysis":
            summary["test_records_analyzed"] == 0,
        "Correct target encoding":
            handover["target_encoding"]
            == {"Wrong": 0, "Right": 1},
        "Correct supported asanas":
            set(handover["supported_asanas"])
            == set(SUPPORTED_ASANAS),
        "Reference-only policy preserved":
            set(handover["reference_only_asanas"])
            == set(REFERENCE_ONLY_ASANAS)
    }

    for name, condition in conditions.items():

        check(name, condition)

    protected = {}

    for payload in [summary, handover]:

        for key in [
            "protected_artifact_sha256",
            "source_code_sha256",
            "output_report_sha256",
            "classifier_report_sha256",
            "checkpoint_sha256"
        ]:

            merge_registry(
                protected,
                payload.get(key, {})
            )

    merge_registry(
        protected,
        {
            relative_path(PREVIOUS_SUMMARY):
                sha256_file(PREVIOUS_SUMMARY),
            relative_path(PREVIOUS_HANDOVER):
                sha256_file(PREVIOUS_HANDOVER)
        }
    )

    check(
        "Historical protected artifacts verified",
        verify_registry(protected) == len(protected)
    )

    return summary, handover, protected


# ============================================================
# BUILD TWO CONDITIONED CONFIGURATIONS
# ============================================================

def build_conditioned_experiments(handover):

    candidates = handover[
        "conditioning_candidates"
    ]

    check(
        "Two shortlisted global candidates",
        len(candidates) == 2
    )

    check(
        "Distinct classifier families",
        len({
            item["classifier_family"]
            for item in candidates
        }) == 2
    )

    experiments = []

    for index, candidate in enumerate(
        candidates, start=1
    ):

        specification = dict(
            candidate["configuration"]
        )

        specification["parent_experiment_id"] = (
            candidate["experiment_id"]
        )

        specification["experiment_id"] = (
            f"CC{index:03d}"
        )

        specification["conditioning_mode"] = (
            "one_hot_asana"
        )

        specification["conditioning_source"] = (
            "ground_truth"
        )

        specification["conditioning_features"] = 8

        specification["diagnostic_only"] = False

        specification["imbalance_strategy"] = "none"

        experiments.append(specification)

    check(
        "Six planned classifier fits",
        len(experiments) * 3 == 6
    )

    return experiments


# ============================================================
# LOAD GLOBAL OOF PREDICTIONS
# ============================================================

def load_global_predictions():

    baseline = pd.read_csv(
        BASELINE_DIR / "baseline_oof_predictions.csv"
    )

    baseline = baseline.loc[
        baseline["experiment_id"] == "CB003"
    ]

    optimized = pd.read_csv(
        PREVIOUS_DIR / "classifier_oof_predictions.csv"
    )

    combined = pd.concat(
        [baseline, optimized],
        ignore_index=True
    )

    check(
        "Seven complete global OOF cohorts",
        len(combined) == 4416 * 7
    )

    check(
        "Unique global experiment-image predictions",
        not combined.duplicated(
            ["experiment_id", "sha256"]
        ).any()
    )

    return combined


# ============================================================
# MAIN
# ============================================================

def main():

    start = time.perf_counter()

    print("=" * 75)
    print("PHASE 11.5: CORRECTNESS CONDITIONING")
    print("=" * 75)

    require(
        not SUMMARY_PATH.exists(),
        "Phase 11.5 already completed."
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    previous, handover, protected = (
        verify_previous_phase()
    )

    synthetic_tests = run_synthetic_tests()

    experiments = build_conditioned_experiments(
        handover
    )

    source_paths = [
        PROJECT_ROOT
        / "src/correctness_conditioning_engine.py",
        PROJECT_ROOT
        / "src/compare_correctness_conditioning.py",
        PROJECT_ROOT
        / "src/train_correctness_classifiers.py",
        PROJECT_ROOT
        / "src/model_ready_dataset.py",
        PROJECT_ROOT
        / "src/model_preprocessing_pipeline.py"
    ]

    source_registry = {
        relative_path(path): sha256_file(path)
        for path in source_paths
    }

    merge_registry(
        protected, source_registry
    )

    execution_policy = {
        "phase": "11.5",
        "roadmap_version": "optimized_8_subphases",
        "experiments": experiments,
        "supported_asanas": list(SUPPORTED_ASANAS),
        "reference_only_asanas":
            list(REFERENCE_ONLY_ASANAS),
        "conditioning_feature_names":
            CONDITIONING_FEATURE_NAMES,
        "conditioning_source": "ground_truth",
        "conditioning_position":
            "after_fold_specific_preprocessing",
        "random_state": 42,
        "cv_folds": 3,
        "maximum_parallel_workers": 2,
        "planned_classifier_fits": 6,
        "global_retraining_allowed": False,
        "validation_evaluation_allowed": False,
        "test_evaluation_allowed": False,
        "software_environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__
        }
    }

    policy_path = REPORT_DIR / (
        "conditioning_execution_policy.json"
    )

    if policy_path.exists():

        check(
            "Existing execution policy compatible",
            read_json(policy_path) == execution_policy
        )

    else:

        write_json(
            policy_path, execution_policy
        )

    protected[relative_path(policy_path)] = (
        sha256_file(policy_path)
    )

    execution_signature = fingerprint({
        "policy": execution_policy,
        "protected_artifacts": protected
    })

    engine = CorrectnessConditioningEngine(
        checkpoint_dir=CHECKPOINT_DIR,
        execution_fingerprint=execution_signature
    )

    check(
        "Frozen training matrix verified",
        engine.X.shape == (4416, 250)
    )

    global_oof = load_global_predictions()

    global_ranking = pd.read_csv(
        PREVIOUS_DIR / "classifier_eligible_ranking.csv"
    )

    check(
        "Seven eligible global configurations",
        len(global_ranking) == 7
    )

    # Verify that historical predictions use the
    # exact same frozen records and fold assignments.

    reference = pd.DataFrame({
        "sha256": engine.metadata["sha256"],
        "fold": engine.folds,
        "actual_id": engine.y,
        "similarity_group_id": engine.groups,
        "asana_name": engine.asanas,
        "available_features": engine.available
    })

    for experiment_id, frame in global_oof.groupby(
        "experiment_id"
    ):

        alignment = frame.merge(
            reference,
            on="sha256",
            suffixes=("_global", "_frozen"),
            validate="one_to_one"
        )

        check(
            f"{experiment_id}: identical OOF cohort",
            len(alignment) == 4416
        )

        for column in [
            "fold",
            "actual_id",
            "similarity_group_id",
            "available_features"
        ]:

            check(
                f"{experiment_id}: {column} alignment",
                alignment[f"{column}_global"].eq(
                    alignment[f"{column}_frozen"]
                ).all()
            )

        if "asana_name_global" in alignment:

            check(
                f"{experiment_id}: asana alignment",
                alignment["asana_name_global"].eq(
                    alignment["asana_name_frozen"]
                ).all()
            )

    # --------------------------------------------------------
    # TRAIN TWO CONDITIONED CANDIDATES
    # --------------------------------------------------------

    results = []

    for specification in experiments:

        print("\n" + "-" * 75)

        print(
            specification["experiment_id"],
            "conditioned version of",
            specification["parent_experiment_id"]
        )

        results.append(
            engine.run_experiment(specification)
        )

    engine.clear_cache()

    conditioned = pd.DataFrame([
        result["comparison"]
        for result in results
    ])

    fold_metrics = pd.concat(
        [r["fold_metrics"] for r in results],
        ignore_index=True
    )

    oof = pd.concat(
        [r["oof_predictions"] for r in results],
        ignore_index=True
    )

    per_asana = pd.concat(
        [r["per_asana"] for r in results],
        ignore_index=True
    )

    # --------------------------------------------------------
    # PAIRED GLOBAL VS CONDITIONED COMPARISON
    # --------------------------------------------------------

    paired_folds = []
    paired_asanas = []
    paired_summary = []
    agreement_rows = []

    for specification in experiments:

        experiment_id = specification[
            "experiment_id"
        ]

        parent_id = specification[
            "parent_experiment_id"
        ]

        local = oof.loc[
            oof["experiment_id"] == experiment_id
        ]

        parent = global_oof.loc[
            global_oof["experiment_id"] == parent_id
        ]

        aligned = local.merge(
            parent[[
                "sha256",
                "predicted_id",
                "actual_id",
                "fold"
            ]],
            on="sha256",
            suffixes=("_conditioned", "_global"),
            validate="one_to_one"
        )

        check(
            f"{experiment_id}: paired cohort complete",
            len(aligned) == 4416
        )

        check(
            f"{experiment_id}: paired targets identical",
            aligned["actual_id_conditioned"].eq(
                aligned["actual_id_global"]
            ).all()
        )

        check(
            f"{experiment_id}: paired folds identical",
            aligned["fold_conditioned"].eq(
                aligned["fold_global"]
            ).all()
        )

        y = aligned[
            "actual_id_conditioned"
        ].to_numpy()

        pg = aligned[
            "predicted_id_global"
        ].to_numpy()

        pc = aligned[
            "predicted_id_conditioned"
        ].to_numpy()

        mg = binary_metrics(y, pg)
        mc = binary_metrics(y, pc)

        parent_row = global_ranking.loc[
            global_ranking["experiment_id"] == parent_id
        ].iloc[0]

        child_row = conditioned.loc[
            conditioned["experiment_id"] == experiment_id
        ].iloc[0]

        check(
            f"{experiment_id}: eight added predictors",
            int(child_row["predictor_count"])
            == int(parent_row["predictor_count"]) + 8
        )

        paired_summary.append({
            "conditioned_experiment_id": experiment_id,
            "global_experiment_id": parent_id,
            "classifier_family":
                specification["classifier_family"],
            "global_cv_macro_f1":
                parent_row["cv_macro_f1_mean"],
            "conditioned_cv_macro_f1":
                child_row["cv_macro_f1_mean"],
            "cv_macro_f1_gain":
                child_row["cv_macro_f1_mean"]
                - parent_row["cv_macro_f1_mean"],
            "global_oof_macro_f1": mg["macro_f1"],
            "conditioned_oof_macro_f1": mc["macro_f1"],
            "oof_macro_f1_gain":
                mc["macro_f1"] - mg["macro_f1"],
            "global_wrong_recall": mg["wrong_recall"],
            "conditioned_wrong_recall":
                mc["wrong_recall"],
            "global_false_acceptance_rate":
                mg["false_acceptance_rate"],
            "conditioned_false_acceptance_rate":
                mc["false_acceptance_rate"],
            "false_acceptance_change":
                mc["false_acceptance_rate"]
                - mg["false_acceptance_rate"],
            "global_predictors":
                int(parent_row["predictor_count"]),
            "conditioned_predictors":
                int(child_row["predictor_count"])
        })

        for fold in [1, 2, 3]:

            mask = aligned[
                "fold_conditioned"
            ].to_numpy() == fold

            global_metrics = binary_metrics(
                y[mask], pg[mask]
            )

            conditioned_metrics = binary_metrics(
                y[mask], pc[mask]
            )

            paired_folds.append({
                "conditioned_experiment_id": experiment_id,
                "global_experiment_id": parent_id,
                "fold": fold,
                "global_macro_f1":
                    global_metrics["macro_f1"],
                "conditioned_macro_f1":
                    conditioned_metrics["macro_f1"],
                "macro_f1_gain":
                    conditioned_metrics["macro_f1"]
                    - global_metrics["macro_f1"],
                "global_balanced_accuracy":
                    global_metrics["balanced_accuracy"],
                "conditioned_balanced_accuracy":
                    conditioned_metrics["balanced_accuracy"]
            })

        for asana in SUPPORTED_ASANAS:

            mask = aligned[
                "asana_name"
            ].to_numpy() == asana

            global_metrics = binary_metrics(
                y[mask], pg[mask]
            )

            conditioned_metrics = binary_metrics(
                y[mask], pc[mask]
            )

            paired_asanas.append({
                "conditioned_experiment_id": experiment_id,
                "global_experiment_id": parent_id,
                "asana_name": asana,
                "records": int(mask.sum()),
                "global_macro_f1":
                    global_metrics["macro_f1"],
                "conditioned_macro_f1":
                    conditioned_metrics["macro_f1"],
                "macro_f1_gain":
                    conditioned_metrics["macro_f1"]
                    - global_metrics["macro_f1"],
                "global_wrong_recall":
                    global_metrics["wrong_recall"],
                "conditioned_wrong_recall":
                    conditioned_metrics["wrong_recall"],
                "global_false_acceptance_rate":
                    global_metrics["false_acceptance_rate"],
                "conditioned_false_acceptance_rate":
                    conditioned_metrics["false_acceptance_rate"]
            })

        agreement_rows.append({
            "conditioned_experiment_id": experiment_id,
            "global_experiment_id": parent_id,
            "records": len(y),
            "prediction_agreement":
                float(np.mean(pg == pc)),
            "global_correct_conditioned_wrong":
                int(np.sum((pg == y) & (pc != y))),
            "global_wrong_conditioned_correct":
                int(np.sum((pg != y) & (pc == y))),
            "both_correct":
                int(np.sum((pg == y) & (pc == y))),
            "both_incorrect_or_abstained":
                int(np.sum((pg != y) & (pc != y)))
        })

    paired_summary = pd.DataFrame(paired_summary)
    paired_folds = pd.DataFrame(paired_folds)
    paired_asanas = pd.DataFrame(paired_asanas)
    agreement = pd.DataFrame(agreement_rows)

    # --------------------------------------------------------
    # FINAL CV RANKING
    # --------------------------------------------------------

    global_ranking = global_ranking.drop(
        columns=["eligible_rank"],
        errors="ignore"
    )

    global_ranking["conditioning_mode"] = "pooled"
    global_ranking["conditioning_source"] = "none"
    global_ranking["conditioning_features"] = 0

    conditioned["source_phase"] = "11.5"

    ranking = pd.concat(
        [global_ranking, conditioned],
        ignore_index=True,
        sort=False
    )

    ranking = ranking.sort_values(
        [
            "cv_macro_f1_mean",
            "cv_balanced_accuracy_mean",
            "cv_macro_f1_std",
            "experiment_id"
        ],
        ascending=[False, False, True, True]
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "overall_cv_rank",
        np.arange(1, len(ranking) + 1)
    )

    best_global = ranking.loc[
        ranking["conditioning_mode"] == "pooled"
    ].iloc[0].to_dict()

    best_conditioned = ranking.loc[
        ranking["conditioning_mode"] == "one_hot_asana"
    ].iloc[0].to_dict()

    best_overall = ranking.iloc[0].to_dict()

    # Retain the strongest global and conditioned
    # candidates for the next independent holdout stage.

    specifications = {
        item["experiment_id"]: item
        for item in (
            handover["baseline_experiment_registry"]
            + handover["classifier_experiment_registry"]
            + experiments
        )
    }

    shortlist = []

    for row in [best_global, best_conditioned]:

        experiment_id = row["experiment_id"]

        shortlist.append({
            "experiment_id": experiment_id,
            "conditioning_mode":
                row["conditioning_mode"],
            "configuration":
                specifications[experiment_id],
            "cv_macro_f1_mean":
                row["cv_macro_f1_mean"],
            "cv_balanced_accuracy_mean":
                row["cv_balanced_accuracy_mean"],
            "cv_macro_f1_std":
                row["cv_macro_f1_std"]
        })

    # --------------------------------------------------------
    # FINAL INTEGRITY CHECKS
    # --------------------------------------------------------

    computational = engine.computational_summary()

    conditions = {
        "Two conditioned configurations":
            len(conditioned) == 2,
        "Six completed CV folds":
            len(fold_metrics) == 6,
        "Complete conditioned OOF predictions":
            len(oof) == 8832,
        "Unique conditioned experiment-image predictions":
            not oof.duplicated(
                ["experiment_id", "sha256"]
            ).any(),
        "Exactly one OOF assignment":
            oof["assignment_count"].eq(1).all(),
        "Six total abstentions":
            int(oof["abstained"].sum()) == 6,
        "Six completed or resumed classifier fits":
            computational["classifier_fits_this_run"]
            + computational["checkpoints_reused"] == 6,
        "Preprocessing budget respected":
            computational["preprocessing_fits_this_run"]
            <= 6,
        "Six paired fold comparisons":
            len(paired_folds) == 6,
        "Sixteen paired asana comparisons":
            len(paired_asanas) == 16,
        "Sixteen conditioned per-asana reports":
            len(per_asana) == 16,
        "Nine eligible configurations":
            len(ranking) == 9,
        "Two holdout candidates":
            len(shortlist) == 2
    }

    for name, condition in conditions.items():

        check(name, condition)

    for experiment_id, frame in oof.groupby(
        "experiment_id"
    ):

        check(
            f"{experiment_id}: zero group leakage",
            frame.groupby("similarity_group_id")[
                "fold"
            ].nunique().max() == 1
        )

        check(
            f"{experiment_id}: correct abstention gating",
            np.array_equal(
                frame["abstained"].to_numpy(),
                frame["available_features"].eq(0)
                .to_numpy()
            )
        )

    check(
        "All protected artifacts remain unchanged",
        verify_registry(protected) == len(protected)
    )

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    reports = {
        "conditioned_model_comparison.csv":
            conditioned,
        "conditioned_fold_metrics.csv":
            fold_metrics,
        "conditioned_oof_predictions.csv":
            oof,
        "conditioned_per_asana_metrics.csv":
            per_asana,
        "global_vs_conditioned_comparison.csv":
            paired_summary,
        "global_vs_conditioned_paired_folds.csv":
            paired_folds,
        "global_vs_conditioned_per_asana.csv":
            paired_asanas,
        "conditioning_prediction_agreement.csv":
            agreement,
        "correctness_combined_cv_ranking.csv":
            ranking,
        "conditioning_computational_cost.csv":
            pd.DataFrame([computational]),
        "conditioning_integrity_checks.csv":
            pd.DataFrame(CHECKS)
    }

    output_registry = {
        relative_path(policy_path):
            sha256_file(policy_path)
    }

    for filename, frame in reports.items():

        path = REPORT_DIR / filename

        save_csv(path, frame)

        output_registry[
            relative_path(path)
        ] = sha256_file(path)

        print("[SAVED]", filename)

    checkpoint_registry = {}

    for specification in experiments:

        for fold in [1, 2, 3]:

            path = engine.checkpoint_path(
                specification["experiment_id"],
                fold
            )

            checkpoint_registry[
                relative_path(path)
            ] = sha256_file(path)

    registry_path = REPORT_DIR / (
        "correctness_conditioning_experiment_registry.json"
    )

    registry = {
        "phase": "11.5",
        "experiments": experiments,
        "conditioning_feature_names":
            CONDITIONING_FEATURE_NAMES,
        "supported_asanas": list(SUPPORTED_ASANAS),
        "conditioning_source": "ground_truth",
        "global_models_retrained": 0,
        "classifier_fits": 6,
        "checkpoint_sha256": checkpoint_registry
    }

    write_json(registry_path, registry)

    output_registry[
        relative_path(registry_path)
    ] = sha256_file(registry_path)

    # --------------------------------------------------------
    # PHASE 11.6 HANDOVER
    # --------------------------------------------------------

    next_handover = {
        "source_phase": "11.5",
        "destination_phase": "11.6",
        "destination_task":
            "correctness_holdout_validation",
        "roadmap_version": "optimized_8_subphases",
        "training_records": 4416,
        "validation_records_reserved": 955,
        "test_records_reserved": 915,
        "training_similarity_groups": 3438,
        "target_encoding": {"Wrong": 0, "Right": 1},
        "supported_asanas": list(SUPPORTED_ASANAS),
        "reference_only_asanas":
            list(REFERENCE_ONLY_ASANAS),
        "conditioning_feature_names":
            CONDITIONING_FEATURE_NAMES,
        "conditioning_source_cv": "ground_truth",
        "predicted_asana_validation_required": True,
        "unsupported_asana_prediction_abstention": True,
        "conditioning_engine_path":
            "src/correctness_conditioning_engine.py",
        "classifier_factory_path":
            "src/train_correctness_classifiers.py",
        "configuration_path":
            handover["configuration_path"],
        "configuration_sha256":
            handover["configuration_sha256"],
        "evaluation_policy":
            handover["evaluation_policy"],
        "computational_policy":
            handover["computational_policy"],
        "experiment_registry":
            list(specifications.values()),
        "best_global_candidate": best_global,
        "best_conditioned_candidate": best_conditioned,
        "best_overall_cv_candidate": best_overall,
        "validation_shortlist": shortlist,
        "protected_artifact_sha256": protected,
        "source_code_sha256": source_registry,
        "conditioning_report_sha256":
            dict(output_registry),
        "checkpoint_sha256": checkpoint_registry,
        "cumulative_classifier_fits": 33,
        "planned_holdout_classifier_fits": 2,
        "validation_records_analyzed": 0,
        "test_records_analyzed": 0,
        "test_model_selection_allowed": False,
        "conditioning_comparison_completed": True,
        "ready_for_phase_11_6": True
    }

    write_json(
        HANDOVER_PATH, next_handover
    )

    output_registry[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(HANDOVER_PATH)

    # --------------------------------------------------------
    # COMPLETION SUMMARY
    # --------------------------------------------------------

    summary = {
        "phase": "11.5",
        "phase_name":
            "Global vs Asana-Conditioned Correctness",
        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),
        "roadmap_version": "optimized_8_subphases",
        "training_records": 4416,
        "training_similarity_groups": 3438,
        "training_wrong_records": 2178,
        "training_right_records": 2238,
        "training_zero_feature_records": 3,
        "raw_predictors": 250,
        "conditioning_features": 8,
        "supported_correctness_asanas": 8,
        "reference_only_asanas": 2,
        "cv_folds": 3,
        "new_conditioned_experiments": 2,
        "global_eligible_experiments_reused": 7,
        "global_models_retrained": 0,
        "cumulative_experiments": 11,
        "cumulative_eligible_experiments": 9,
        "cumulative_diagnostic_experiments": 2,
        "classifier_fits": 6,
        "cumulative_classifier_fits": 33,
        **computational,
        "oof_predictions": len(oof),
        "oof_abstained_predictions":
            int(oof["abstained"].sum()),
        "oof_prediction_coverage_per_experiment":
            4413 / 4416,
        "oof_assignments_complete": True,
        "group_leakage": 0,
        "best_global_candidate_id":
            best_global["experiment_id"],
        "best_global_cv_macro_f1":
            best_global["cv_macro_f1_mean"],
        "best_conditioned_candidate_id":
            best_conditioned["experiment_id"],
        "best_conditioned_cv_macro_f1":
            best_conditioned["cv_macro_f1_mean"],
        "best_overall_cv_candidate_id":
            best_overall["experiment_id"],
        "best_overall_conditioning_mode":
            best_overall["conditioning_mode"],
        "best_overall_cv_macro_f1":
            best_overall["cv_macro_f1_mean"],
        "best_conditioned_minus_best_global_macro_f1":
            best_conditioned["cv_macro_f1_mean"]
            - best_global["cv_macro_f1_mean"],
        "conditioning_source": "ground_truth",
        "end_to_end_conditioning_validated": False,
        "validation_shortlist_ids": [
            item["experiment_id"]
            for item in shortlist
        ],
        "synthetic_tests_passed": synthetic_tests,
        "integrity_checks_total": len(CHECKS),
        "integrity_checks_passed": sum(
            item["status"] == "PASS"
            for item in CHECKS
        ),
        "protected_artifacts_verified": len(protected),
        "protected_artifacts_unchanged": True,
        "frozen_cv_assignments_preserved": True,
        "validation_records_analyzed": 0,
        "test_records_analyzed": 0,
        "test_used_for_model_selection": False,
        "final_models_serialized": 0,
        "final_model_frozen": False,
        "csv_reports_generated": len(reports),
        "json_reports_generated": 4,
        "fold_checkpoints_generated": 6,
        "source_code_sha256": source_registry,
        "output_report_sha256": output_registry,
        "checkpoint_sha256": checkpoint_registry,
        "wall_time_seconds_this_run":
            time.perf_counter() - start,
        "conditioning_comparison_completed": True,
        "ready_for_phase_11_6": True
    }

    # Write completion marker last.

    write_json(SUMMARY_PATH, summary)

    print("\nGLOBAL VS CONDITIONED COMPARISON")

    print(
        paired_summary.round(5).to_string(
            index=False
        )
    )

    print("\nCOMBINED CV RANKING")

    print(
        ranking[[
            "overall_cv_rank",
            "experiment_id",
            "classifier_family",
            "conditioning_mode",
            "cv_macro_f1_mean",
            "cv_balanced_accuracy_mean",
            "oof_wrong_recall",
            "oof_false_acceptance_rate"
        ]].round(5).to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("PHASE 11.5 COMPLETED SUCCESSFULLY")
    print("=" * 75)

    for key, value in summary.items():

        if not isinstance(value, dict):
            print(f"{key}: {value}")

    print("\nREADY FOR PHASE 11.6")


if __name__ == "__main__":

    main()
