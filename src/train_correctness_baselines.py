
"""
Phase 11.3: Correctness baseline model training.

Experiments:
CB001 - Dummy classifier using availability masks
CB002 - Logistic Regression using availability masks
CB003 - Logistic Regression using geometric features

Three frozen group-aware folds per experiment.
No validation or test evaluation.
"""

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import time

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from correctness_cv_engine import (

    PROJECT_ROOT,

    CorrectnessCVEngine,

    require,

    sha256_file,

    relative_path,

    read_json,

    write_json,

    save_csv,

    merge_registry,

    verify_hash_registry

)


REPORT_DIR = PROJECT_ROOT / (
    "results/reports/correctness/baseline"
)

CHECKPOINT_DIR = PROJECT_ROOT / (
    "results/checkpoints/correctness/baseline"
)

PREVIOUS_DIR = PROJECT_ROOT / (
    "results/reports/correctness/evaluation_engine"
)

PREVIOUS_SUMMARY = PREVIOUS_DIR / (
    "correctness_evaluation_engine_summary.json"
)

PREVIOUS_HANDOVER = PREVIOUS_DIR / (
    "correctness_evaluation_engine_handover.json"
)

SUMMARY_PATH = REPORT_DIR / (
    "correctness_baseline_summary.json"
)

HANDOVER_PATH = REPORT_DIR / (
    "correctness_baseline_handover.json"
)

REGISTRY_PATH = REPORT_DIR / (
    "correctness_baseline_experiment_registry.json"
)


# ============================================================
# BASELINE EXPERIMENT REGISTRY
# ============================================================

BASELINE_EXPERIMENTS = [

    {

        "experiment_id": "CB001",

        "classifier_family": "DUMMY",

        "classifier_name": "Dummy Classifier",

        "pipeline_id": "P03",

        "imbalance_strategy": "none",

        "diagnostic_only": True,

        "description":
            "Class-prior baseline using masks",

        "parameters": {

            "strategy": "most_frequent",

            "random_state": 42

        }

    },

    {

        "experiment_id": "CB002",

        "classifier_family": "LR",

        "classifier_name": "Logistic Regression",

        "pipeline_id": "P03",

        "imbalance_strategy": "none",

        "diagnostic_only": True,

        "description":
            "Availability-mask diagnostic",

        "parameters": {

            "C": 1.0,

            "solver": "lbfgs",

            "max_iter": 500,

            "tol": 0.001,

            "random_state": 42,

            "fit_intercept": True,

            "class_weight": None

        }

    },

    {

        "experiment_id": "CB003",

        "classifier_family": "LR",

        "classifier_name": "Logistic Regression",

        "pipeline_id": "P09",

        "imbalance_strategy": "none",

        "diagnostic_only": False,

        "description":
            "Geometric correctness baseline",

        "parameters": {

            "C": 1.0,

            "solver": "lbfgs",

            "max_iter": 500,

            "tol": 0.001,

            "random_state": 42,

            "fit_intercept": True,

            "class_weight": None

        }

    }

]


CHECKS = []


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


# ============================================================
# VERIFY PREVIOUS PHASE
# ============================================================

def verify_previous_phase():

    require(
        PREVIOUS_SUMMARY.is_file(),
        "Complete Phase 11.2 before baseline training."
    )

    require(
        PREVIOUS_HANDOVER.is_file(),
        "Phase 11.2 handover missing."
    )

    summary = read_json(
        PREVIOUS_SUMMARY
    )

    handover = read_json(
        PREVIOUS_HANDOVER
    )

    conditions = {

        "Previous phase identity":
            summary["phase"] == "11.2",

        "Evaluation engine validated":
            summary["evaluation_engine_validated"],

        "All previous checks passed":
            summary["integrity_checks_total"]
            == summary["integrity_checks_passed"],

        "Protected artifacts unchanged":
            summary["protected_artifacts_unchanged"],

        "Frozen CV assignments preserved":
            summary["frozen_cv_assignments_preserved"],

        "OOF collector validated":
            summary["oof_collection_validated"],

        "Correctness target encoding":
            handover["target_encoding"]
            == {"Wrong": 0, "Right": 1},

        "Correctness training records":
            handover["training_records"] == 4416,

        "Three frozen CV folds":
            handover["cv_folds"] == 3,

        "Correct handover destination":
            handover["destination_phase"] == "11.3",

        "Three baseline experiments":
            set(handover["baseline_experiment_ids"])
            == {"CB001", "CB002", "CB003"},

        "Nine planned baseline CV fits":
            handover["planned_baseline_cv_fits"] == 9,

        "No previous classifier training":
            summary["classifier_fits"] == 0,

        "No previous validation analysis":
            summary["validation_records_analyzed"] == 0,

        "No previous test analysis":
            summary["test_records_analyzed"] == 0,

        "Ready for Phase 11.3":
            summary["ready_for_phase_11_3"]

    }

    for name, condition in conditions.items():

        check(name, condition)

    protected = {}

    for registry in [

        handover["protected_artifact_sha256"],

        handover["source_code_sha256"],

        handover["evaluation_report_sha256"],

        summary["source_code_sha256"],

        summary["output_report_sha256"]

    ]:

        merge_registry(
            protected,
            registry
        )

    merge_registry(

        protected,

        {

            relative_path(PREVIOUS_SUMMARY):
                sha256_file(PREVIOUS_SUMMARY)

        }

    )

    config_path = PROJECT_ROOT / (
        handover["configuration_path"]
    )

    check(

        "Frozen configuration hash verified",

        sha256_file(config_path)
        == handover["configuration_sha256"]

    )

    configuration = read_json(
        config_path
    )

    # Check baseline IDs and pipelines against the
    # frozen registry where those fields are provided.

    registered = configuration["experiments"]

    if isinstance(registered, dict):

        registered = [

            {
                "experiment_id": key,
                **value
            }

            for key, value in registered.items()

            if isinstance(value, dict)

        ]

    registered_by_id = {

        row["experiment_id"]: row

        for row in registered

        if isinstance(row, dict)
        and "experiment_id" in row

    }

    for specification in BASELINE_EXPERIMENTS:

        experiment_id = specification[
            "experiment_id"
        ]

        check(

            f"{experiment_id}: registered experiment",

            experiment_id in registered_by_id

        )

        registered_spec = registered_by_id[
            experiment_id
        ]

        for field in [

            "pipeline_id",

            "imbalance_strategy",

            "diagnostic_only"

        ]:

            if field in registered_spec:

                check(

                    f"{experiment_id}: frozen {field}",

                    registered_spec[field]
                    == specification[field]

                )

        # Prevent a silent change to explicitly frozen
        # classifier hyperparameters.

        frozen_parameters = registered_spec.get(
            "parameters",
            registered_spec.get("hyperparameters")
        )

        if isinstance(frozen_parameters, dict):

            for key, value in frozen_parameters.items():

                if key in specification["parameters"]:

                    check(

                        f"{experiment_id}: frozen {key}",

                        specification["parameters"][key]
                        == value

                    )

    count = verify_hash_registry(
        protected
    )

    check(

        "Protected artifact registry verified",

        count == len(protected) and count > 0

    )

    return handover, protected


# ============================================================
# MAIN
# ============================================================

def main():

    start = time.perf_counter()

    print("=" * 75)

    print(
        "PHASE 11.3: CORRECTNESS BASELINE MODELS"
    )

    print("=" * 75)

    require(

        not SUMMARY_PATH.exists(),

        "Phase 11.3 already completed. "
        "Completed artifacts will not be overwritten."

    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    previous, protected = (
        verify_previous_phase()
    )

    source_paths = [

        PROJECT_ROOT
        / "src/correctness_cv_engine.py",

        PROJECT_ROOT
        / "src/train_correctness_baselines.py"

    ]

    source_registry = {

        relative_path(path):
            sha256_file(path)

        for path in source_paths

    }

    merge_registry(
        protected,
        source_registry
    )

    engine = CorrectnessCVEngine(

        checkpoint_dir=CHECKPOINT_DIR,

        protected_registry=protected

    )

    check(

        "Training dataset dimensions",

        engine.X.shape == (4416, 250)

    )

    check(

        "Correctness class distribution",

        np.bincount(
            engine.y
        ).tolist() == [2178, 2238]

    )

    check(

        "Frozen similarity group count",

        len(np.unique(engine.groups)) == 3438

    )

    check(

        "Three zero-feature records",

        int(np.sum(engine.available == 0)) == 3

    )

    # --------------------------------------------------------
    # TRAIN BASELINES
    # --------------------------------------------------------

    results = []

    for specification in BASELINE_EXPERIMENTS:

        print("\n" + "-" * 75)

        print(
            "EXPERIMENT:",
            specification["experiment_id"],
            specification["description"]
        )

        print("-" * 75)

        result = engine.run_experiment(
            specification
        )

        results.append(result)

    engine.clear_preprocessing_cache()

    # --------------------------------------------------------
    # CONSOLIDATE REPORTS
    # --------------------------------------------------------

    comparison = pd.DataFrame([

        result["comparison"]

        for result in results

    ])

    def combine(key):

        return pd.concat(

            [result[key] for result in results],

            ignore_index=True

        )

    fold_metrics = combine(
        "fold_metrics"
    )

    cv_aggregation = combine(
        "cv_aggregation"
    )

    oof_predictions = combine(
        "oof_predictions"
    )

    fold_per_asana = combine(
        "fold_per_asana"
    )

    fold_per_class = combine(
        "fold_per_class"
    )

    pooled_per_asana = combine(
        "pooled_per_asana"
    )

    pooled_per_class = combine(
        "pooled_per_class"
    )

    confusion_matrices = combine(
        "confusion_matrices"
    )

    # --------------------------------------------------------
    # FINAL INTEGRITY CHECKS
    # --------------------------------------------------------

    check(

        "Three completed experiments",

        len(comparison) == 3

    )

    check(

        "Nine completed CV folds",

        len(fold_metrics) == 9

    )

    check(

        "Unique experiment-fold combinations",

        not fold_metrics.duplicated(
            ["experiment_id", "fold"]
        ).any()

    )

    check(

        "Nine historical classifier fits",

        int(comparison["classifier_fits"].sum()) == 9

    )

    check(

        "Complete OOF predictions",

        len(oof_predictions) == 4416 * 3

    )

    check(

        "Unique experiment-image predictions",

        not oof_predictions.duplicated(
            ["experiment_id", "sha256"]
        ).any()

    )

    check(

        "One OOF assignment per record",

        oof_predictions[
            "assignment_count"
        ].eq(1).all()

    )

    check(

        "All baseline models use 125 predictors",

        comparison[
            "predictor_count"
        ].eq(125).all()

    )

    check(

        "Two diagnostic experiments",

        int(
            comparison["diagnostic_only"].sum()
        ) == 2

    )

    check(

        "One eligible geometric baseline",

        int(
            comparison["eligible_for_selection"].sum()
        ) == 1

    )

    check(

        "Complete per-asana OOF metrics",

        len(pooled_per_asana) == 3 * 8

    )

    check(

        "Complete per-class OOF metrics",

        len(pooled_per_class) == 3 * 2

    )

    check(

        "Complete confusion matrix cells",

        len(confusion_matrices) == 3 * 2 * 3

    )

    for experiment_id, frame in (
        oof_predictions.groupby("experiment_id")
    ):

        check(

            f"{experiment_id}: complete OOF cohort",

            len(frame) == 4416

        )

        check(

            f"{experiment_id}: three abstentions",

            int(frame["abstained"].sum()) == 3

        )

        check(

            f"{experiment_id}: zero-feature gating",

            np.array_equal(

                frame["abstained"].to_numpy(),

                frame["available_features"]
                .eq(0).to_numpy()

            )

        )

        matrix = confusion_matrices.loc[

            confusion_matrices["experiment_id"]
            == experiment_id

        ]

        check(

            f"{experiment_id}: matrix accounting",

            int(matrix["count"].sum()) == 4416

        )

    computational = (
        engine.computational_summary()
    )

    check(

        "Completed or resumed fold accounting",

        computational["classifier_fits_this_run"]

        + computational["checkpoints_reused"]

        == 9

    )

    check(

        "Preprocessing fit budget respected",

        computational["preprocessing_fits_this_run"]
        <= 6

    )

    check(

        "Protected artifacts remain unchanged",

        verify_hash_registry(protected)
        == len(protected)

    )

    # --------------------------------------------------------
    # BASELINE RANKING
    # --------------------------------------------------------

    comparison = comparison.sort_values(

        [

            "cv_macro_f1_mean",

            "cv_balanced_accuracy_mean",

            "cv_macro_f1_std",

            "experiment_id"

        ],

        ascending=[
            False,
            False,
            True,
            True
        ]

    ).reset_index(drop=True)

    comparison.insert(

        0,

        "diagnostic_comparison_rank",

        np.arange(1, len(comparison) + 1)

    )

    geometric_baseline = comparison.loc[

        comparison["experiment_id"] == "CB003"

    ].iloc[0].to_dict()

    mask_baseline = comparison.loc[

        comparison["experiment_id"] == "CB002"

    ].iloc[0].to_dict()

    dummy_baseline = comparison.loc[

        comparison["experiment_id"] == "CB001"

    ].iloc[0].to_dict()

    geometry_mask_gap = float(

        geometric_baseline["cv_macro_f1_mean"]

        - mask_baseline["cv_macro_f1_mean"]

    )

    geometry_dummy_gap = float(

        geometric_baseline["cv_macro_f1_mean"]

        - dummy_baseline["cv_macro_f1_mean"]

    )

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    reports = {

        "baseline_model_comparison.csv":
            comparison,

        "baseline_fold_metrics.csv":
            fold_metrics,

        "baseline_cv_aggregation.csv":
            cv_aggregation,

        "baseline_oof_predictions.csv":
            oof_predictions,

        "baseline_fold_per_asana.csv":
            fold_per_asana,

        "baseline_fold_per_class.csv":
            fold_per_class,

        "baseline_pooled_per_asana.csv":
            pooled_per_asana,

        "baseline_pooled_per_class.csv":
            pooled_per_class,

        "baseline_confusion_matrices.csv":
            confusion_matrices,

        "baseline_computational_cost.csv":

            pd.DataFrame([computational]),

        "baseline_integrity_checks.csv":

            pd.DataFrame(CHECKS)

    }

    output_registry = {}

    for filename, frame in reports.items():

        path = REPORT_DIR / filename

        save_csv(
            path,
            frame
        )

        output_registry[
            relative_path(path)
        ] = sha256_file(path)

        print("[SAVED]", filename)

    checkpoint_registry = {}

    for specification in BASELINE_EXPERIMENTS:

        for fold in [1, 2, 3]:

            path = engine.checkpoint_path(

                specification["experiment_id"],

                fold

            )

            require(
                path.is_file(),
                f"Missing completed checkpoint: {path}"
            )

            checkpoint_registry[
                relative_path(path)
            ] = sha256_file(path)

    # --------------------------------------------------------
    # SAVE EXPERIMENT REGISTRY
    # --------------------------------------------------------

    registry_payload = {

        "phase": "11.3",

        "task": "supervised_correctness",

        "experiments": BASELINE_EXPERIMENTS,

        "experiment_count": 3,

        "diagnostic_experiments": [
            "CB001",
            "CB002"
        ],

        "eligible_experiments": [
            "CB003"
        ],

        "cv_folds": 3,

        "classifier_fits": 9,

        "checkpoint_sha256":
            checkpoint_registry,

        "test_records_analyzed": 0

    }

    write_json(
        REGISTRY_PATH,
        registry_payload
    )

    output_registry[
        relative_path(REGISTRY_PATH)
    ] = sha256_file(REGISTRY_PATH)

    # --------------------------------------------------------
    # PHASE 11.4 HANDOVER
    # --------------------------------------------------------

    handover = {

        "source_phase": "11.3",

        "destination_phase": "11.4",

        "task": "supervised_correctness",

        "training_records": 4416,

        "training_similarity_groups": 3438,

        "validation_records_reserved": 955,

        "test_records_reserved": 915,

        "cv_folds": 3,

        "target_encoding": {
            "Wrong": 0,
            "Right": 1
        },

        "supported_asanas":
            previous["supported_asanas"],

        "reference_only_asanas":
            previous["reference_only_asanas"],

        "configuration_path":
            previous["configuration_path"],

        "configuration_sha256":
            previous["configuration_sha256"],

        "experiment_registry":
            previous["experiment_registry"],

        "baseline_experiment_registry":
            BASELINE_EXPERIMENTS,

        "evaluation_policy":
            previous["evaluation_policy"],

        "computational_policy":
            previous["computational_policy"],

        "evaluation_engine_path":
            "src/correctness_evaluation_engine.py",

        "cv_engine_path":
            "src/correctness_cv_engine.py",

        "geometric_baseline":
            geometric_baseline,

        "mask_baseline":
            mask_baseline,

        "dummy_baseline":
            dummy_baseline,

        "baseline_report_sha256":
            dict(output_registry),

        "checkpoint_sha256":
            checkpoint_registry,

        "protected_artifact_sha256":
            protected,

        "source_code_sha256":
            source_registry,

        "preserve_frozen_assignments": True,

        "maximum_parallel_workers": 2,

        "baseline_classifier_fits": 9,

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0,

        "baseline_training_completed": True,

        "ready_for_phase_11_4": True

    }

    write_json(
        HANDOVER_PATH,
        handover
    )

    output_registry[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(HANDOVER_PATH)

    # --------------------------------------------------------
    # COMPLETION SUMMARY
    # --------------------------------------------------------

    summary = {

        "phase": "11.3",

        "phase_name":
            "Correctness Baseline Model Training",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "training_records": 4416,

        "training_right_records": 2238,

        "training_wrong_records": 2178,

        "training_similarity_groups": 3438,

        "training_zero_feature_records": 3,

        "training_gate_eligible_records": 4413,

        "raw_predictors": 250,

        "transformed_predictors": 125,

        "cv_folds": 3,

        "experiments_completed": 3,

        "diagnostic_experiments": 2,

        "eligible_experiments": 1,

        "classifier_fits": 9,

        "completed_cv_folds": 9,

        **computational,

        "oof_predictions":
            len(oof_predictions),

        "oof_assignments_complete": True,

        "oof_abstained_predictions":
            int(
                oof_predictions["abstained"].sum()
            ),

        "oof_coverage_per_experiment":
            4413 / 4416,

        "group_leakage": 0,

        "geometric_baseline_id": "CB003",

        "geometric_baseline_cv_macro_f1":
            geometric_baseline["cv_macro_f1_mean"],

        "geometric_baseline_cv_macro_f1_std":
            geometric_baseline["cv_macro_f1_std"],

        "geometric_baseline_cv_balanced_accuracy":
            geometric_baseline[
                "cv_balanced_accuracy_mean"
            ],

        "geometric_baseline_oof_accuracy":
            geometric_baseline["oof_accuracy"],

        "geometric_baseline_oof_wrong_recall":
            geometric_baseline["oof_wrong_recall"],

        "geometric_baseline_oof_false_acceptance_rate":
            geometric_baseline[
                "oof_false_acceptance_rate"
            ],

        "dummy_baseline_cv_macro_f1":
            dummy_baseline["cv_macro_f1_mean"],

        "mask_baseline_cv_macro_f1":
            mask_baseline["cv_macro_f1_mean"],

        "geometry_minus_mask_cv_macro_f1":
            geometry_mask_gap,

        "geometry_minus_dummy_cv_macro_f1":
            geometry_dummy_gap,

        "integrity_checks_total":
            len(CHECKS),

        "integrity_checks_passed":
            sum(
                row["status"] == "PASS"
                for row in CHECKS
            ),

        "protected_artifacts_verified":
            len(protected),

        "protected_artifacts_unchanged": True,

        "frozen_cv_assignments_preserved": True,

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "final_models_serialized": 0,

        "final_model_frozen": False,

        "csv_reports_generated": len(reports),

        "json_reports_generated": 3,

        "fold_checkpoints_generated": 9,

        "source_code_sha256":
            source_registry,

        "output_report_sha256":
            output_registry,

        "checkpoint_sha256":
            checkpoint_registry,

        "wall_time_seconds_this_run":
            time.perf_counter() - start,

        "baseline_training_completed": True,

        "ready_for_phase_11_4": True

    }

    # Completion marker is always written last.

    write_json(
        SUMMARY_PATH,
        summary
    )

    print("\n" + "=" * 75)

    print(
        "PHASE 11.3 COMPLETED SUCCESSFULLY"
    )

    print("=" * 75)

    display_columns = [

        "experiment_id",

        "cv_macro_f1_mean",

        "cv_macro_f1_std",

        "cv_balanced_accuracy_mean",

        "oof_wrong_recall",

        "oof_false_acceptance_rate",

        "oof_prediction_coverage"

    ]

    print(

        comparison[display_columns]

        .round(5)

        .to_string(index=False)

    )

    print("\nCOMPLETION SUMMARY")

    for key, value in summary.items():

        if not isinstance(value, dict):

            print(f"{key}: {value}")

    print("\nREADY FOR PHASE 11.4")


if __name__ == "__main__":

    main()
