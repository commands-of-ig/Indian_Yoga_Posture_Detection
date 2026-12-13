
"""
Phase 11.4: Optimized Correctness Classifier Comparison.

Six configurations:
    Logistic Regression          : 2
    Extra Trees                  : 1
    Histogram Gradient Boosting  : 2
    XGBoost                      : 1

Total planned classifier fits: 18.
Frozen group-aware CV folds: 3.
Validation and test evaluation: prohibited.

Reuses the Phase 11.3 correctness CV engine.
"""

# ============================================================
# COMPUTATIONAL LIMITS
# ============================================================

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import time
import platform

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
import xgboost

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)

from xgboost import XGBClassifier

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


# ============================================================
# PATH CONFIGURATION
# ============================================================

RANDOM_STATE = 42
N_JOBS = 2
N_FOLDS = 3

BASELINE_DIR = PROJECT_ROOT / (
    "results/reports/correctness/baseline"
)

REPORT_DIR = PROJECT_ROOT / (
    "results/reports/correctness/classifier_comparison"
)

CHECKPOINT_DIR = PROJECT_ROOT / (
    "results/checkpoints/correctness/classifier_comparison"
)

PREVIOUS_SUMMARY = BASELINE_DIR / (
    "correctness_baseline_summary.json"
)

PREVIOUS_HANDOVER = BASELINE_DIR / (
    "correctness_baseline_handover.json"
)

SUMMARY_PATH = REPORT_DIR / (
    "correctness_classifier_comparison_summary.json"
)

HANDOVER_PATH = REPORT_DIR / (
    "correctness_classifier_comparison_handover.json"
)

REGISTRY_PATH = REPORT_DIR / (
    "correctness_classifier_experiment_registry.json"
)


# ============================================================
# OPTIMIZED EXPERIMENT CONFIGURATION
# ============================================================

LR_PARAMETERS = {

    "solver": "lbfgs",

    "max_iter": 500,

    "tol": 0.001,

    "random_state": RANDOM_STATE,

    "fit_intercept": True,

    "class_weight": None

}

HGB_PARAMETERS = {

    "loss": "log_loss",

    "learning_rate": 0.1,

    "max_iter": 100,

    "max_leaf_nodes": 15,

    "max_depth": None,

    "min_samples_leaf": 20,

    "l2_regularization": 1.0,

    "max_bins": 64,

    "early_stopping": False,

    "random_state": RANDOM_STATE

}

EXPERIMENTS = [

    # --------------------------------------------------------
    # LOGISTIC REGRESSION
    # --------------------------------------------------------

    {

        "experiment_id": "CL001",

        "classifier_family": "LR",

        "classifier_name": "Logistic Regression",

        "pipeline_id": "P09",

        "imbalance_strategy": "none",

        "diagnostic_only": False,

        "description":
            "Regularized geometry-only Logistic Regression",

        "parameters": {

            **LR_PARAMETERS,

            "C": 0.1

        }

    },

    {

        "experiment_id": "CL002",

        "classifier_family": "LR",

        "classifier_name": "Logistic Regression",

        "pipeline_id": "P05",

        "imbalance_strategy": "none",

        "diagnostic_only": False,

        "description":
            "Combined geometry and mask Logistic Regression",

        "parameters": {

            **LR_PARAMETERS,

            "C": 1.0

        }

    },

    # --------------------------------------------------------
    # EXTRA TREES
    # --------------------------------------------------------

    {

        "experiment_id": "CE001",

        "classifier_family": "ET",

        "classifier_name": "Extra Trees",

        "pipeline_id": "P04",

        "imbalance_strategy": "none",

        "diagnostic_only": False,

        "description":
            "Lightweight Extra Trees classifier",

        "parameters": {

            "n_estimators": 100,

            "max_depth": 15,

            "min_samples_split": 2,

            "min_samples_leaf": 3,

            "max_features": "sqrt",

            "criterion": "gini",

            "bootstrap": False,

            "class_weight": None,

            "random_state": RANDOM_STATE,

            "n_jobs": N_JOBS

        }

    },

    # --------------------------------------------------------
    # HISTOGRAM GRADIENT BOOSTING
    # --------------------------------------------------------

    {

        "experiment_id": "CH001",

        "classifier_family": "HGB",

        "classifier_name":
            "Histogram Gradient Boosting",

        "pipeline_id": "P02",

        "imbalance_strategy": "none",

        "diagnostic_only": False,

        "description":
            "Geometry-only HGB with native missing values",

        "parameters": dict(HGB_PARAMETERS)

    },

    {

        "experiment_id": "CH002",

        "classifier_family": "HGB",

        "classifier_name":
            "Histogram Gradient Boosting",

        "pipeline_id": "P01",

        "imbalance_strategy": "none",

        "diagnostic_only": False,

        "description":
            "Combined-feature HGB with native missing values",

        "parameters": dict(HGB_PARAMETERS)

    },

    # --------------------------------------------------------
    # XGBOOST
    # --------------------------------------------------------

    {

        "experiment_id": "CX001",

        "classifier_family": "XGB",

        "classifier_name": "XGBoost",

        "pipeline_id": "P01",

        "imbalance_strategy": "none",

        "diagnostic_only": False,

        "description":
            "Lightweight binary XGBoost classifier",

        "parameters": {

            "n_estimators": 100,

            "max_depth": 4,

            "learning_rate": 0.1,

            "subsample": 0.9,

            "colsample_bytree": 0.9,

            "min_child_weight": 1,

            "gamma": 0.0,

            "reg_alpha": 0.0,

            "reg_lambda": 1.0,

            "max_bin": 64,

            "tree_method": "hist",

            "device": "cpu",

            "objective": "binary:logistic",

            "eval_metric": "logloss",

            "random_state": RANDOM_STATE,

            "n_jobs": N_JOBS,

            "verbosity": 0

        }

    }

]


# ============================================================
# CLASSIFIER FACTORY
# ============================================================

def build_classifier(specification):

    family = specification["classifier_family"]

    parameters = dict(
        specification["parameters"]
    )

    if family == "LR":

        return LogisticRegression(
            **parameters
        )

    if family == "ET":

        return ExtraTreesClassifier(
            **parameters
        )

    if family == "HGB":

        return HistGradientBoostingClassifier(
            **parameters
        )

    if family == "XGB":

        return XGBClassifier(
            **parameters
        )

    raise ValueError(
        f"Unsupported classifier family: {family}"
    )


# ============================================================
# INTEGRITY CHECK UTILITIES
# ============================================================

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


def verify_previous_phase():

    require(

        PREVIOUS_SUMMARY.is_file(),

        "Complete Phase 11.3 before running Phase 11.4."

    )

    require(

        PREVIOUS_HANDOVER.is_file(),

        "Phase 11.3 handover is missing."

    )

    summary = read_json(
        PREVIOUS_SUMMARY
    )

    handover = read_json(
        PREVIOUS_HANDOVER
    )

    conditions = {

        "Correct previous phase":
            str(summary["phase"]) == "11.3",

        "Baseline training completed":
            summary["baseline_training_completed"],

        "Ready for Phase 11.4":
            summary["ready_for_phase_11_4"],

        "Correct handover destination":
            handover["destination_phase"] == "11.4",

        "Previous integrity checks passed":
            summary["integrity_checks_total"]
            == summary["integrity_checks_passed"],

        "Previous protected artifacts unchanged":
            summary["protected_artifacts_unchanged"],

        "Correct training record count":
            summary["training_records"] == 4416,

        "Correct training group count":
            summary["training_similarity_groups"] == 3438,

        "Correct target encoding":
            handover["target_encoding"]
            == {"Wrong": 0, "Right": 1},

        "Three frozen folds":
            summary["cv_folds"] == 3,

        "Nine completed baseline fits":
            summary["classifier_fits"] == 9,

        "Complete baseline OOF assignments":
            summary["oof_assignments_complete"],

        "No previous group leakage":
            summary["group_leakage"] == 0,

        "Frozen assignments preserved":
            summary["frozen_cv_assignments_preserved"],

        "Validation remains reserved":
            summary["validation_records_analyzed"] == 0,

        "Test remains reserved":
            summary["test_records_analyzed"] == 0

    }

    for name, condition in conditions.items():

        check(name, condition)

    protected = {}

    for registry in [

        handover["protected_artifact_sha256"],

        handover["source_code_sha256"],

        handover["baseline_report_sha256"],

        handover["checkpoint_sha256"],

        summary["output_report_sha256"],

        summary["source_code_sha256"],

        summary["checkpoint_sha256"]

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

    check(

        "Previous protected artifacts verified",

        verify_hash_registry(protected)
        == len(protected)

    )

    configuration_path = PROJECT_ROOT / (
        handover["configuration_path"]
    )

    check(

        "Original configuration remains unchanged",

        sha256_file(configuration_path)
        == handover["configuration_sha256"]

    )

    return summary, handover, protected


# ============================================================
# VERIFY OPTIMIZED EXPERIMENT PLAN
# ============================================================

def validate_experiment_plan():

    ids = [
        item["experiment_id"]
        for item in EXPERIMENTS
    ]

    check(

        "Six optimized experiments",

        len(EXPERIMENTS) == 6

    )

    check(

        "Unique experiment identifiers",

        len(set(ids)) == len(ids)

    )

    check(

        "Eighteen planned classifier fits",

        len(EXPERIMENTS) * N_FOLDS == 18

    )

    check(

        "No diagnostic-only experiments",

        all(
            not item["diagnostic_only"]
            for item in EXPERIMENTS
        )

    )

    check(

        "No unnecessary class resampling",

        all(
            item["imbalance_strategy"] == "none"
            for item in EXPERIMENTS
        )

    )

    for specification in EXPERIMENTS:

        classifier = build_classifier(
            specification
        )

        parameters = classifier.get_params()

        if "n_estimators" in parameters:

            check(

                f"{specification['experiment_id']}: tree budget",

                parameters["n_estimators"] <= 100

            )

        if specification["classifier_family"] == "HGB":

            check(

                f"{specification['experiment_id']}: iteration budget",

                parameters["max_iter"] <= 100

            )

        if specification["classifier_family"] in {"ET", "XGB"}:

            check(

                f"{specification['experiment_id']}: worker budget",

                parameters["n_jobs"] == N_JOBS

            )


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    start = time.perf_counter()

    print("=" * 75)

    print(
        "PHASE 11.4: OPTIMIZED CORRECTNESS CLASSIFIERS"
    )

    print("=" * 75)

    require(

        not SUMMARY_PATH.exists(),

        "Phase 11.4 already completed. "
        "Completed reports will not be overwritten."

    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    previous_summary, previous, protected = (
        verify_previous_phase()
    )

    validate_experiment_plan()

    # --------------------------------------------------------
    # SOURCE CODE INTEGRITY
    # --------------------------------------------------------

    source_paths = [

        PROJECT_ROOT
        / "src/train_correctness_classifiers.py",

        PROJECT_ROOT
        / "src/correctness_cv_engine.py",

        PROJECT_ROOT
        / "src/correctness_evaluation_engine.py"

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

    # Bind checkpoints to the current software environment
    # and the explicitly revised experiment configuration.

    execution_policy = {

        "phase": "11.4",

        "roadmap_version": "optimized_8_subphases",

        "random_state": RANDOM_STATE,

        "maximum_parallel_workers": N_JOBS,

        "cv_folds": N_FOLDS,

        "planned_classifier_fits": 18,

        "experiments": EXPERIMENTS,

        "software_environment": {

            "python": platform.python_version(),

            "numpy": np.__version__,

            "pandas": pd.__version__,

            "scikit_learn": sklearn.__version__,

            "xgboost": xgboost.__version__

        },

        "original_configuration_path":
            previous["configuration_path"],

        "original_configuration_sha256":
            previous["configuration_sha256"],

        "original_configuration_modified": False,

        "preserve_frozen_cv_assignments": True,

        "validation_evaluation_allowed": False,

        "test_evaluation_allowed": False

    }

    policy_path = REPORT_DIR / (
        "optimized_classifier_execution_policy.json"
    )

    if policy_path.exists():

        check(

            "Existing execution policy is compatible",

            read_json(policy_path) == execution_policy

        )

    else:

        write_json(
            policy_path,
            execution_policy
        )

    merge_registry(

        protected,

        {

            relative_path(policy_path):
                sha256_file(policy_path)

        }

    )

    # --------------------------------------------------------
    # REUSE PHASE 11.3 ENGINE
    # --------------------------------------------------------

    engine = CorrectnessCVEngine(

        checkpoint_dir=CHECKPOINT_DIR,

        protected_registry=protected,

        classifier_factory=build_classifier

    )

    check(

        "Correct frozen training dimensions",

        engine.X.shape == (4416, 250)

    )

    check(

        "Correct binary target distribution",

        np.bincount(engine.y).tolist()
        == [2178, 2238]

    )

    check(

        "Three zero-feature records",

        int(np.sum(engine.available == 0)) == 3

    )

    # --------------------------------------------------------
    # LOAD EXISTING BASELINE REPORTS
    # --------------------------------------------------------

    baseline_comparison = pd.read_csv(

        BASELINE_DIR
        / "baseline_model_comparison.csv"

    )

    baseline_oof = pd.read_csv(

        BASELINE_DIR
        / "baseline_oof_predictions.csv"

    )

    baseline_fold_metrics = pd.read_csv(

        BASELINE_DIR
        / "baseline_fold_metrics.csv"

    )

    baseline_per_asana = pd.read_csv(

        BASELINE_DIR
        / "baseline_pooled_per_asana.csv"

    )

    baseline_geometry = baseline_comparison.loc[

        baseline_comparison["experiment_id"] == "CB003"

    ].copy()

    check(

        "Existing geometric baseline available",

        len(baseline_geometry) == 1

    )

    baseline_reference = baseline_oof.loc[

        baseline_oof["experiment_id"] == "CB003"

    ].copy()

    check(

        "Existing baseline has complete OOF cohort",

        len(baseline_reference) == 4416

        and baseline_reference["sha256"].is_unique

    )

    frozen_reference = pd.DataFrame({

        "sha256":
            engine.metadata["sha256"].to_numpy(),

        "fold":
            engine.folds,

        "actual_id":
            engine.y,

        "similarity_group_id":
            engine.groups

    })

    identity_check = frozen_reference.merge(

        baseline_reference[

            [

                "sha256",

                "fold",

                "actual_id",

                "similarity_group_id"

            ]

        ],

        on="sha256",

        suffixes=("_frozen", "_baseline"),

        validate="one_to_one"

    )

    check(

        "Baseline and new experiments use identical records",

        len(identity_check) == 4416

    )

    for column in [

        "fold",

        "actual_id",

        "similarity_group_id"

    ]:

        check(

            f"Baseline frozen {column} alignment",

            identity_check[f"{column}_frozen"].eq(

                identity_check[f"{column}_baseline"]

            ).all()

        )

    # --------------------------------------------------------
    # TRAIN SIX OPTIMIZED CONFIGURATIONS
    # --------------------------------------------------------

    results = []

    for specification in EXPERIMENTS:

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
    # CONSOLIDATE RESULTS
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

    oof = combine(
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

    matrices = combine(
        "confusion_matrices"
    )

    # --------------------------------------------------------
    # INDEPENDENT METRIC RECONSTRUCTION
    # --------------------------------------------------------

    from sklearn.metrics import f1_score

    independent_rows = []

    for experiment_id, frame in oof.groupby(
        "experiment_id"
    ):

        y = frame["actual_id"].to_numpy()

        prediction = frame[
            "predicted_id"
        ].to_numpy()

        wrong = y == 0

        right = y == 1

        wrong_recall = float(

            np.sum(wrong & (prediction == 0))

            / np.sum(wrong)

        )

        right_recall = float(

            np.sum(right & (prediction == 1))

            / np.sum(right)

        )

        false_acceptance = float(

            np.sum(wrong & (prediction == 1))

            / np.sum(wrong)

        )

        independent_rows.append({

            "experiment_id": experiment_id,

            "oof_accuracy":
                float(np.mean(y == prediction)),

            "oof_macro_f1":
                float(f1_score(

                    y,

                    prediction,

                    labels=[0, 1],

                    average="macro",

                    zero_division=0

                )),

            "oof_balanced_accuracy":
                (wrong_recall + right_recall) / 2,

            "oof_wrong_recall":
                wrong_recall,

            "oof_right_recall":
                right_recall,

            "oof_false_acceptance_rate":
                false_acceptance,

            "oof_prediction_coverage":
                float(np.mean(prediction != -1))

        })

    independent = pd.DataFrame(
        independent_rows
    ).set_index("experiment_id")

    comparison = comparison.set_index(
        "experiment_id"
    )

    for metric in independent.columns:

        values = independent[metric].reindex(
            comparison.index
        )

        if metric in comparison.columns:

            check(

                f"Independent verification: {metric}",

                np.allclose(

                    comparison[metric].to_numpy(
                        dtype=float
                    ),

                    values.to_numpy(dtype=float),

                    atol=1e-10,

                    rtol=1e-8

                )

            )

        else:

            comparison[metric] = values

    comparison = comparison.reset_index()

    # --------------------------------------------------------
    # FINAL INTEGRITY CHECKS
    # --------------------------------------------------------

    check(

        "Six completed classifier configurations",

        len(comparison) == 6

    )

    check(

        "Eighteen completed CV folds",

        len(fold_metrics) == 18

    )

    check(

        "Unique experiment-fold combinations",

        not fold_metrics.duplicated(

            ["experiment_id", "fold"]

        ).any()

    )

    check(

        "Complete OOF prediction records",

        len(oof) == 4416 * 6

    )

    check(

        "Unique experiment-image predictions",

        not oof.duplicated(

            ["experiment_id", "sha256"]

        ).any()

    )

    check(

        "Exactly one OOF assignment per record",

        oof["assignment_count"].eq(1).all()

    )

    check(

        "Valid binary predictions and abstentions",

        oof["predicted_id"].isin(
            [-1, 0, 1]
        ).all()

    )

    check(

        "All experiments eligible for selection",

        comparison[
            "eligible_for_selection"
        ].eq(True).all()

    )

    check(

        "Complete per-asana metrics",

        len(pooled_per_asana) == 6 * 8

    )

    check(

        "Complete per-class metrics",

        len(pooled_per_class) == 6 * 2

    )

    check(

        "Complete confusion matrix accounting",

        len(matrices) == 6 * 2 * 3

    )

    expected_widths = {

        "CL001": 125,

        "CL002": 250,

        "CE001": 250,

        "CH001": 125,

        "CH002": 250,

        "CX001": 250

    }

    for experiment_id, frame in oof.groupby(
        "experiment_id"
    ):

        check(

            f"{experiment_id}: complete OOF cohort",

            len(frame) == 4416

        )

        check(

            f"{experiment_id}: exactly three abstentions",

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

        check(

            f"{experiment_id}: no group leakage",

            frame.groupby("similarity_group_id")[

                "fold"

            ].nunique().max() == 1

        )

        alignment = frame.merge(

            frozen_reference,

            on="sha256",

            suffixes=("_oof", "_frozen"),

            validate="one_to_one"

        )

        check(

            f"{experiment_id}: frozen fold alignment",

            len(alignment) == 4416

            and alignment["fold_oof"].eq(

                alignment["fold_frozen"]

            ).all()

            and alignment["actual_id_oof"].eq(

                alignment["actual_id_frozen"]

            ).all()

            and alignment["similarity_group_id_oof"].eq(

                alignment["similarity_group_id_frozen"]

            ).all()

        )

        model_row = comparison.loc[

            comparison["experiment_id"] == experiment_id

        ].iloc[0]

        check(

            f"{experiment_id}: expected feature width",

            int(model_row["predictor_count"])

            == expected_widths[experiment_id]

        )

        local_matrix = matrices.loc[

            matrices["experiment_id"] == experiment_id

        ]

        check(

            f"{experiment_id}: confusion matrix accounting",

            int(local_matrix["count"].sum()) == 4416

        )

    computational = engine.computational_summary()

    check(

        "Eighteen completed or resumed fits",

        computational["classifier_fits_this_run"]

        + computational["checkpoints_reused"]

        == 18

    )

    check(

        "Preprocessing fit budget respected",

        computational["preprocessing_fits_this_run"]
        <= 15

    )

    check(

        "All protected artifacts remain unchanged",

        verify_hash_registry(protected)
        == len(protected)

    )

    # --------------------------------------------------------
    # COMPARE WITH EXISTING BASELINE
    # --------------------------------------------------------

    baseline_f1 = float(

        baseline_geometry.iloc[0][
            "cv_macro_f1_mean"
        ]

    )

    comparison["source_phase"] = "11.4"

    comparison["conditioning_mode"] = "pooled"

    comparison["cv_macro_f1_gain_over_CB003"] = (

        comparison["cv_macro_f1_mean"]

        - baseline_f1

    )

    baseline_geometry["source_phase"] = "11.3"

    baseline_geometry["conditioning_mode"] = "pooled"

    baseline_geometry[
        "cv_macro_f1_gain_over_CB003"
    ] = 0.0

    all_comparison = pd.concat(

        [

            baseline_geometry,

            comparison

        ],

        ignore_index=True

    )

    ranking_columns = [

        "cv_macro_f1_mean",

        "cv_balanced_accuracy_mean",

        "cv_macro_f1_std",

        "experiment_id"

    ]

    ranking_order = [

        False,

        False,

        True,

        True

    ]

    comparison = comparison.sort_values(

        ranking_columns,

        ascending=ranking_order

    ).reset_index(drop=True)

    comparison.insert(

        0,

        "new_experiment_rank",

        np.arange(1, len(comparison) + 1)

    )

    all_comparison = all_comparison.sort_values(

        ranking_columns,

        ascending=ranking_order

    ).reset_index(drop=True)

    all_comparison.insert(

        0,

        "eligible_rank",

        np.arange(1, len(all_comparison) + 1)

    )

    best_candidate = all_comparison.iloc[
        0
    ].to_dict()

    best_new_candidate = comparison.iloc[
        0
    ].to_dict()

    # --------------------------------------------------------
    # PAIRED FOLD COMPARISON AGAINST CB003
    # --------------------------------------------------------

    baseline_folds = baseline_fold_metrics.loc[

        baseline_fold_metrics["experiment_id"]
        == "CB003",

        [

            "fold",

            "full_macro_f1",

            "full_balanced_accuracy"

        ]

    ].rename(columns={

        "full_macro_f1":
            "baseline_macro_f1",

        "full_balanced_accuracy":
            "baseline_balanced_accuracy"

    })

    paired = fold_metrics.merge(

        baseline_folds,

        on="fold",

        validate="many_to_one"

    )

    paired["macro_f1_difference"] = (

        paired["full_macro_f1"]

        - paired["baseline_macro_f1"]

    )

    paired["balanced_accuracy_difference"] = (

        paired["full_balanced_accuracy"]

        - paired["baseline_balanced_accuracy"]

    )

    check(

        "Complete paired fold comparison",

        len(paired) == 18

    )

    # --------------------------------------------------------
    # HGB GEOMETRY VERSUS COMBINED FEATURES
    # --------------------------------------------------------

    hgb_geometry = comparison.loc[

        comparison["experiment_id"] == "CH001"

    ].iloc[0]

    hgb_combined = comparison.loc[

        comparison["experiment_id"] == "CH002"

    ].iloc[0]

    representation_comparison = pd.DataFrame([{

        "geometry_experiment": "CH001",

        "combined_experiment": "CH002",

        "geometry_predictors": 125,

        "combined_predictors": 250,

        "geometry_cv_macro_f1":
            hgb_geometry["cv_macro_f1_mean"],

        "combined_cv_macro_f1":
            hgb_combined["cv_macro_f1_mean"],

        "combined_minus_geometry_macro_f1":

            hgb_combined["cv_macro_f1_mean"]

            - hgb_geometry["cv_macro_f1_mean"],

        "geometry_false_acceptance_rate":
            hgb_geometry["oof_false_acceptance_rate"],

        "combined_false_acceptance_rate":
            hgb_combined["oof_false_acceptance_rate"]

    }])

    # --------------------------------------------------------
    # SELECT CANDIDATES FOR PHASE 11.5
    # --------------------------------------------------------

    baseline_registry = read_json(

        BASELINE_DIR
        / "correctness_baseline_experiment_registry.json"

    )

    all_specifications = {

        specification["experiment_id"]:
            specification

        for specification in (

            baseline_registry["experiments"]

            + EXPERIMENTS

        )

    }

    # Keep at most two candidates from distinct families.
    # This limits the next conditioned comparison cost.

    conditioning_candidates = []

    used_families = set()

    for row in all_comparison.to_dict("records"):

        family = row["classifier_family"]

        if family in used_families:

            continue

        experiment_id = row["experiment_id"]

        conditioning_candidates.append({

            "experiment_id": experiment_id,

            "classifier_family": family,

            "configuration":
                all_specifications[experiment_id],

            "cv_macro_f1_mean":
                row["cv_macro_f1_mean"],

            "cv_balanced_accuracy_mean":
                row["cv_balanced_accuracy_mean"]

        })

        used_families.add(family)

        if len(conditioning_candidates) == 2:

            break

    check(

        "Two conditioning candidates selected",

        len(conditioning_candidates) == 2

    )

    check(

        "Conditioning candidates have distinct families",

        len(used_families) == 2

    )

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    reports = {

        "classifier_model_comparison.csv":
            comparison,

        "classifier_eligible_ranking.csv":
            all_comparison,

        "classifier_fold_metrics.csv":
            fold_metrics,

        "classifier_cv_aggregation.csv":
            cv_aggregation,

        "classifier_oof_predictions.csv":
            oof,

        "classifier_fold_per_asana.csv":
            fold_per_asana,

        "classifier_fold_per_class.csv":
            fold_per_class,

        "classifier_pooled_per_asana.csv":
            pooled_per_asana,

        "classifier_pooled_per_class.csv":
            pooled_per_class,

        "classifier_confusion_matrices.csv":
            matrices,

        "classifier_paired_baseline_comparison.csv":
            paired,

        "classifier_representation_comparison.csv":
            representation_comparison,

        "classifier_computational_cost.csv":
            pd.DataFrame([computational]),

        "classifier_integrity_checks.csv":
            pd.DataFrame(CHECKS)

    }

    output_registry = {

        relative_path(policy_path):
            sha256_file(policy_path)

    }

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

    # --------------------------------------------------------
    # CHECKPOINT REGISTRY
    # --------------------------------------------------------

    checkpoint_registry = {}

    for specification in EXPERIMENTS:

        for fold in [1, 2, 3]:

            path = engine.checkpoint_path(

                specification["experiment_id"],

                fold

            )

            require(

                path.is_file(),

                f"Missing checkpoint: {path}"

            )

            checkpoint_registry[

                relative_path(path)

            ] = sha256_file(path)

    # --------------------------------------------------------
    # SAVE EXPERIMENT REGISTRY
    # --------------------------------------------------------

    registry = {

        "phase": "11.4",

        "roadmap_version": "optimized_8_subphases",

        "task": "supervised_correctness",

        "conditioning_mode": "pooled",

        "experiments": EXPERIMENTS,

        "experiment_count": 6,

        "eligible_experiment_count": 6,

        "cv_folds": 3,

        "classifier_fits": 18,

        "baseline_reused": "CB003",

        "baseline_retrained": False,

        "conditioning_candidates":
            conditioning_candidates,

        "checkpoint_sha256":
            checkpoint_registry,

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0

    }

    write_json(
        REGISTRY_PATH,
        registry
    )

    output_registry[
        relative_path(REGISTRY_PATH)
    ] = sha256_file(REGISTRY_PATH)

    # --------------------------------------------------------
    # PHASE 11.5 HANDOVER
    # --------------------------------------------------------

    handover = {

        "source_phase": "11.4",

        "destination_phase": "11.5",

        "destination_task":
            "global_vs_asana_conditioned_correctness",

        "roadmap_version":
            "optimized_8_subphases",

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

        "optimized_execution_policy_path":
            relative_path(policy_path),

        "optimized_execution_policy_sha256":
            sha256_file(policy_path),

        "baseline_experiment_registry":
            baseline_registry["experiments"],

        "classifier_experiment_registry":
            EXPERIMENTS,

        "conditioning_candidates":
            conditioning_candidates,

        "best_pooled_candidate":
            best_candidate,

        "best_new_candidate":
            best_new_candidate,

        "geometric_baseline":
            previous["geometric_baseline"],

        "evaluation_policy":
            previous["evaluation_policy"],

        "computational_policy":
            previous["computational_policy"],

        "classifier_factory_path":
            "src/train_correctness_classifiers.py",

        "cv_engine_path":
            "src/correctness_cv_engine.py",

        "evaluation_engine_path":
            "src/correctness_evaluation_engine.py",

        "classifier_report_sha256":
            dict(output_registry),

        "checkpoint_sha256":
            checkpoint_registry,

        "protected_artifact_sha256":
            protected,

        "source_code_sha256":
            source_registry,

        "preserve_frozen_assignments": True,

        "maximum_parallel_workers": 2,

        "new_classifier_fits": 18,

        "cumulative_classifier_fits": 27,

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0,

        "classifier_comparison_completed": True,

        "ready_for_phase_11_5": True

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

        "phase": "11.4",

        "phase_name":
            "Optimized Correctness Classifier Comparison",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "roadmap_version":
            "optimized_8_subphases",

        "training_records": 4416,

        "training_right_records": 2238,

        "training_wrong_records": 2178,

        "training_similarity_groups": 3438,

        "training_zero_feature_records": 3,

        "training_gate_eligible_records": 4413,

        "raw_predictors": 250,

        "cv_folds": 3,

        "new_experiments_completed": 6,

        "previous_experiments_reused": 3,

        "cumulative_experiments_completed": 9,

        "cumulative_eligible_experiments": 7,

        "cumulative_diagnostic_experiments": 2,

        "classifier_fits": 18,

        "cumulative_classifier_fits": 27,

        "completed_cv_folds": 18,

        **computational,

        "oof_predictions": len(oof),

        "oof_assignments_complete": True,

        "oof_abstained_predictions":
            int(oof["abstained"].sum()),

        "oof_coverage_per_experiment":
            4413 / 4416,

        "group_leakage": 0,

        "baseline_id": "CB003",

        "baseline_retrained": False,

        "baseline_cv_macro_f1": baseline_f1,

        "best_pooled_candidate_id":
            best_candidate["experiment_id"],

        "best_pooled_classifier_family":
            best_candidate["classifier_family"],

        "best_pooled_pipeline_id":
            best_candidate["pipeline_id"],

        "best_pooled_cv_macro_f1":
            best_candidate["cv_macro_f1_mean"],

        "best_pooled_cv_macro_f1_std":
            best_candidate["cv_macro_f1_std"],

        "best_pooled_cv_balanced_accuracy":
            best_candidate["cv_balanced_accuracy_mean"],

        "best_pooled_oof_wrong_recall":
            best_candidate["oof_wrong_recall"],

        "best_pooled_oof_false_acceptance_rate":
            best_candidate["oof_false_acceptance_rate"],

        "best_pooled_oof_prediction_coverage":
            best_candidate["oof_prediction_coverage"],

        "best_pooled_gain_over_baseline":

            best_candidate["cv_macro_f1_mean"]

            - baseline_f1,

        "best_new_candidate_id":
            best_new_candidate["experiment_id"],

        "conditioning_candidate_ids": [

            item["experiment_id"]

            for item in conditioning_candidates

        ],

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

        "original_configuration_modified": False,

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "final_models_serialized": 0,

        "final_model_frozen": False,

        "csv_reports_generated": len(reports),

        "json_reports_generated": 4,

        "fold_checkpoints_generated": 18,

        "source_code_sha256":
            source_registry,

        "output_report_sha256":
            output_registry,

        "checkpoint_sha256":
            checkpoint_registry,

        "wall_time_seconds_this_run":
            time.perf_counter() - start,

        "classifier_comparison_completed": True,

        "ready_for_phase_11_5": True

    }

    # Completion marker written last.

    write_json(
        SUMMARY_PATH,
        summary
    )

    print("\n" + "=" * 75)

    print("PHASE 11.4 COMPLETED SUCCESSFULLY")

    print("=" * 75)

    display_columns = [

        "eligible_rank",

        "experiment_id",

        "classifier_family",

        "pipeline_id",

        "cv_macro_f1_mean",

        "cv_balanced_accuracy_mean",

        "oof_wrong_recall",

        "oof_false_acceptance_rate"

    ]

    print(

        all_comparison[display_columns]

        .round(5)

        .to_string(index=False)

    )

    print("\nCOMPLETION SUMMARY")

    for key, value in summary.items():

        if not isinstance(value, dict):

            print(f"{key}: {value}")

    print("\nREADY FOR PHASE 11.5")


if __name__ == "__main__":

    main()
