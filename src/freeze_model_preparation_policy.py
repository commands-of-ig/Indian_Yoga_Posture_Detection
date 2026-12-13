
"""
Phase 9.13 - Final Model Preparation Policy Freezing

Freeze validated experimental policies without
selecting or training final machine learning models.
"""

import json
import hashlib
import platform

from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError

import numpy as np
import pandas as pd

from config import PROJECT_ROOT, REPORTS_DIR

from frozen_feature_schema import FrozenFeatureSchema

from model_ready_dataset import (
    ASANA_CLASSES,
    SUPPORTED_CORRECTNESS_ASANAS,
    REFERENCE_ONLY_ASANAS
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42

PREVIOUS_SUMMARY = (
    REPORTS_DIR
    / "preprocessing_leakage_validation_summary.json"
)

PREVIOUS_HANDOVER = (
    REPORTS_DIR
    / "preprocessing_leakage_handover.json"
)

POLICY_PATH = (
    REPORTS_DIR
    / "final_model_preparation_policy.json"
)

SUMMARY_PATH = (
    REPORTS_DIR
    / "model_preparation_policy_freeze_summary.json"
)

CHECKS_PATH = (
    REPORTS_DIR
    / "model_preparation_policy_checks.csv"
)

INVENTORY_PATH = (
    REPORTS_DIR
    / "model_preparation_protected_inventory.csv"
)

METRICS_PATH = (
    REPORTS_DIR
    / "model_evaluation_policy.csv"
)

HANDOVER_PATH = (
    REPORTS_DIR
    / "model_preparation_freeze_handover.json"
)


# ============================================================
# 2. UTILITIES
# ============================================================

def require(condition, message):

    if not bool(condition):

        raise RuntimeError(message)


def read_json(path):

    require(
        path.is_file(),
        f"Missing prerequisite: {path}"
    )

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def write_json(path, content):

    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            content,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def sha256_file(path):

    require(
        path.is_file(),
        f"Missing artifact: {path}"
    )

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def relative_path(path):

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


def record_check(rows, category, name, passed):

    passed = bool(passed)

    rows.append({
        "category": category,
        "check": name,
        "passed": passed
    })

    require(
        passed,
        f"Policy validation failed: {name}"
    )

    print(f"[PASS] {name}")


# ============================================================
# 3. PREVIOUS PHASE VALIDATION
# ============================================================

def verify_previous_phase(rows):

    previous = read_json(PREVIOUS_SUMMARY)

    handover = read_json(PREVIOUS_HANDOVER)

    checks = {
        "correct_source_phase":
            previous["phase"] == "9.12",

        "leakage_validation_completed":
            previous["data_leakage_validation_completed"],

        "ready_for_policy_freezing":
            previous["ready_for_phase_9_13"],

        "previous_checks_complete":
            previous["previous_phase_checks_passed"]
            == previous["previous_phase_checks_total"],

        "historical_summaries_complete":
            previous["historical_phase_9_summaries_verified"]
            == 11,

        "six_base_tasks":
            previous["base_tasks_verified"] == 6,

        "eighteen_base_partitions":
            previous["base_task_partitions_verified"] == 18,

        "ten_primary_cv_scopes":
            previous["primary_cv_scopes_verified"] == 10,

        "correct_raw_predictor_count":
            previous["raw_predictors"] == 250,

        "correct_geometric_feature_count":
            previous["geometric_features"] == 125,

        "correct_mask_count":
            previous["availability_masks"] == 125,

        "twelve_candidate_pipelines":
            previous["candidate_pipelines"] == 12,

        "three_imbalance_strategies":
            previous["candidate_imbalance_strategies"] == 3,

        "structural_checks_complete":
            previous["structural_checks_passed"]
            == previous["structural_checks_total"] > 0,

        "synthetic_checks_complete":
            previous["synthetic_checks_passed"]
            == previous["synthetic_checks_total"] > 0,

        "pipeline_experiments_complete":
            previous["pipeline_experiments_passed"]
            == previous["expected_pipeline_experiments"] > 0,

        "resampling_experiments_complete":
            previous["resampling_experiments_passed"]
            == previous["expected_resampling_experiments"] > 0,

        "zero_exact_duplicate_leakage":
            previous["cross_partition_hash_leakage"] == 0,

        "zero_partition_group_leakage":
            previous["cross_partition_group_leakage"] == 0,

        "zero_cv_group_leakage":
            previous["cross_validation_group_leakage"] == 0,

        "zero_resampling_group_leakage":
            previous["resampling_group_leakage"] == 0,

        "identity_columns_excluded":
            previous["identity_columns_excluded"],

        "target_columns_excluded":
            previous["target_columns_excluded"],

        "imputation_verified":
            previous["independent_imputation_statistics_verified"],

        "scaling_verified":
            previous["independent_scaling_statistics_verified"],

        "heldout_state_invariance":
            previous["heldout_transform_state_invariance_verified"],

        "pipeline_reproducibility":
            previous["pipeline_refit_reproducibility_verified"],

        "serialization_verified":
            previous["pipeline_serialization_verified"],

        "availability_masks_preserved":
            previous["availability_mask_integrity_verified"],

        "single_record_compatibility":
            previous["single_record_preprocessing_verified"],

        "reference_classifier_protection":
            previous["reference_classifier_protection_verified"],

        "protected_artifacts_unchanged":
            previous["protected_artifacts_unchanged"],

        "frozen_implementations_unchanged":
            previous["frozen_implementations_unchanged"],

        "no_test_based_selection":
            not previous["test_used_for_model_selection"],

        "no_test_threshold_tuning":
            not previous["test_used_for_threshold_tuning"],

        "no_permanent_preprocessing":
            previous["permanent_transformed_datasets_saved"] == 0,

        "no_permanent_pipeline_fitting":
            previous["permanent_fitted_pipelines_saved"] == 0,

        "no_records_removed":
            previous["primary_records_removed"] == 0,

        "no_models_trained":
            previous["models_trained"] == 0,

        "no_final_pipeline_selected":
            not previous["final_pipeline_selected"],

        "handover_destination_correct":
            handover["destination_phase"] == "9.13",

        "handover_ready":
            handover["ready_for_phase_9_13"]
    }

    for name, passed in checks.items():

        record_check(
            rows,
            "previous_phase",
            name,
            passed
        )

    return previous, handover


# ============================================================
# 4. INDEPENDENT AUDIT REPORT RECONCILIATION
# ============================================================

def reconcile_audit_reports(previous, rows):

    structural = pd.read_csv(
        REPORTS_DIR
        / "preprocessing_leakage_structural_checks.csv"
    )

    synthetic = pd.read_csv(
        REPORTS_DIR
        / "preprocessing_leakage_synthetic_checks.csv"
    )

    pipelines = pd.read_csv(
        REPORTS_DIR
        / "preprocessing_leakage_pipeline_checks.csv"
    )

    resampling = pd.read_csv(
        REPORTS_DIR
        / "preprocessing_leakage_resampling_checks.csv"
    )

    inventory = pd.read_csv(
        REPORTS_DIR
        / "preprocessing_leakage_artifact_inventory.csv"
    )

    checks = {
        "structural_report_count":
            len(structural)
            == previous["structural_checks_total"],

        "structural_report_all_passed":
            structural["passed"].eq(True).all(),

        "synthetic_report_count":
            len(synthetic)
            == previous["synthetic_checks_total"],

        "synthetic_report_all_passed":
            synthetic["passed"].eq(True).all(),

        "pipeline_report_count":
            len(pipelines)
            == previous["expected_pipeline_experiments"],

        "pipeline_report_all_passed":
            pipelines["verification_passed"].eq(True).all(),

        "pipeline_ids_complete":
            pipelines["pipeline_id"].nunique() == 12,

        "pipeline_experiments_unique":
            not pipelines.duplicated([
                "task",
                "analysis_scope",
                "fold",
                "pipeline_id"
            ]).any(),

        "pipeline_state_invariance":
            pipelines["heldout_state_unchanged"]
            .eq(True).all(),

        "resampling_report_count":
            len(resampling)
            == previous["expected_resampling_experiments"],

        "resampling_report_all_passed":
            resampling["verification_passed"]
            .eq(True).all(),

        "imbalance_strategies_complete":
            resampling["imbalance_strategy"].nunique() == 3,

        "resampling_experiments_unique":
            not resampling.duplicated([
                "task",
                "analysis_scope",
                "fold",
                "imbalance_strategy"
            ]).any(),

        "resampling_group_isolation":
            resampling["group_leakage"].eq(0).all(),

        "historical_inventory_count":
            len(inventory)
            == previous["protected_artifacts_verified"],

        "historical_inventory_all_passed":
            inventory["verification_passed"]
            .eq(True).all()
    }

    for name, passed in checks.items():

        record_check(
            rows,
            "audit_reconciliation",
            name,
            passed
        )

    return pipelines, resampling


# ============================================================
# 5. HISTORICAL INTEGRITY REGISTRY
# ============================================================

def build_protected_registry(previous, handover):

    registry = {}

    def register(name, expected):

        if name in registry:

            require(
                registry[name] == expected,
                f"Conflicting artifact hash: {name}"
            )

        registry[name] = expected

    for name, expected in handover[
        "protected_artifact_sha256"
    ].items():

        register(name, expected)

    for name, expected in previous[
        "output_report_sha256"
    ].items():

        register(name, expected)

    for name, expected in handover[
        "audit_report_sha256"
    ].items():

        register(name, expected)

    # Explicitly protect Phase 9.11 dataset artifacts.

    for path_key, hash_key in [
        (
            "dataset_loader_module",
            "dataset_loader_sha256"
        ),
        (
            "dataset_registry_path",
            "dataset_registry_sha256"
        ),
        (
            "target_encoding_path",
            "target_encoding_sha256"
        )
    ]:

        register(
            handover[path_key],
            handover[hash_key]
        )

    # Current integrity baselines for new modules
    # and the immediately preceding summary.

    new_sources = [
        PREVIOUS_SUMMARY,
        PREVIOUS_HANDOVER,
        PROJECT_ROOT
        / "src"
        / "validate_preprocessing_leakage.py",
        PROJECT_ROOT
        / "src"
        / "freeze_model_preparation_policy.py",
        PROJECT_ROOT
        / "src"
        / "frozen_model_preparation_policy.py"
    ]

    for path in new_sources:

        register(
            relative_path(path),
            sha256_file(path)
        )

    inventory = []

    for name, expected in sorted(registry.items()):

        path = PROJECT_ROOT / name

        actual = sha256_file(path)

        require(
            actual == expected,
            f"Protected artifact changed: {name}"
        )

        inventory.append({
            "artifact_path": name,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "size_bytes": path.stat().st_size,
            "verification_passed": True
        })

    return registry, pd.DataFrame(inventory)


# ============================================================
# 6. SOFTWARE ENVIRONMENT
# ============================================================

def get_environment():

    packages = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "joblib",
        "xgboost",
        "matplotlib",
        "seaborn"
    ]

    environment = {
        "python": platform.python_version()
    }

    for package in packages:

        try:

            environment[package] = version(package)

        except PackageNotFoundError:

            environment[package] = "not_installed"

    return environment


# ============================================================
# 7. EVALUATION METRIC POLICY
# ============================================================

def build_evaluation_metrics():

    rows = []

    common_metrics = [
        ("macro_f1", "primary", "maximize"),
        ("balanced_accuracy", "secondary", "maximize"),
        ("accuracy", "supporting", "maximize"),
        ("weighted_f1", "supporting", "maximize"),
        ("macro_precision", "supporting", "maximize"),
        ("macro_recall", "supporting", "maximize"),
        ("per_class_precision", "mandatory", "report"),
        ("per_class_recall", "mandatory", "report"),
        ("per_class_f1", "mandatory", "report"),
        ("confusion_matrix", "mandatory", "report"),
        ("prediction_coverage", "mandatory", "report")
    ]

    correctness_metrics = [
        ("wrong_recall", "safety_related", "maximize"),
        ("wrong_precision", "mandatory", "report"),
        ("right_recall", "mandatory", "report"),
        ("false_acceptance_rate", "safety_related", "minimize"),
        ("roc_auc", "conditional", "maximize"),
        ("wrong_average_precision", "conditional", "maximize")
    ]

    for task in (
        "asana",
        "supervised_correctness"
    ):

        metrics = common_metrics.copy()

        if task == "supervised_correctness":

            metrics.extend(correctness_metrics)

        for metric, priority, direction in metrics:

            rows.append({
                "task": task,
                "metric": metric,
                "priority": priority,
                "optimization_direction": direction
            })

    return pd.DataFrame(rows)


# ============================================================
# 8. BUILD FROZEN POLICY
# ============================================================

def build_policy(schema, handover, registry):

    names = list(schema.predictor_names)

    feature_indices = [
        names.index(name)
        for name in schema.feature_names
    ]

    mask_indices = [
        names.index(name)
        for name in schema.mask_names
    ]

    common_evaluation = {
        "primary_metric": "macro_f1",
        "secondary_metric": "balanced_accuracy",
        "additional_metrics": [
            "accuracy",
            "weighted_f1",
            "macro_precision",
            "macro_recall",
            "per_class_precision",
            "per_class_recall",
            "per_class_f1",
            "confusion_matrix",
            "prediction_coverage"
        ],
        "report_cv_mean": True,
        "report_cv_standard_deviation": True,
        "report_fold_level_results": True,
        "report_class_support": True,
        "report_prediction_coverage": True,
        "report_abstention_counts": True,
        "report_selective_and_end_to_end_metrics": True,
        "zero_division_policy": 0
    }

    return {
        "policy_version": "1.0",
        "phase": "9.13",
        "policy_status": "frozen",
        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,

        "predictor_policy": {
            "geometric_features": 125,
            "availability_masks": 125,
            "raw_predictors": 250,
            "predictor_names": names,
            "feature_names":
                list(schema.feature_names),
            "mask_names":
                list(schema.mask_names),
            "feature_indices": feature_indices,
            "mask_indices": mask_indices,
            "predictor_dtype": "float64",
            "preserve_frozen_order": True,
            "exclude_identity_columns": True,
            "exclude_target_columns": True,
            "exclude_similarity_group_columns": True,
            "preserve_original_nan_values": True
        },

        "preprocessing_policy": {
            "candidate_pipeline_ids":
                handover["candidate_pipeline_ids"],
            "permitted_missing_value_strategies": [
                "native",
                "median",
                "mean"
            ],
            "permitted_scaling_strategies": [
                "none",
                "standard",
                "minmax",
                "robust"
            ],
            "permitted_predictor_modes": [
                "geometry",
                "masks",
                "combined"
            ],
            "fit_on_training_only": True,
            "fit_inside_each_cv_fitting_fold": True,
            "transform_heldout_without_refitting": True,
            "scale_availability_masks": False,
            "impute_availability_masks": False,
            "preserve_original_datasets": True,
            "final_pipeline_selected": False,
            "final_preprocessing_parameters_fitted": False
        },

        "feature_selection_policy": {
            "candidate_selection_methods_only": True,
            "fit_inside_cv_fitting_folds": True,
            "use_heldout_labels_for_selection": False,
            "use_full_training_rankings_inside_cv": False,
            "use_test_for_selection": False,
            "permanent_feature_removal": False,
            "final_feature_subset_selected": False
        },

        "imbalance_policy": {
            "candidate_strategies":
                handover["candidate_imbalance_strategies"],
            "apply_to_fitting_records_only": True,
            "preserve_evaluation_distribution": True,
            "preserve_source_traceability": True,
            "random_state": RANDOM_STATE,
            "final_strategy_selected": False
        },

        "cross_validation_policy": {
            "formal_fold_counts":
                handover["formal_cv_fold_counts"],
            "formal_cv_scopes": 10,
            "group_column": "similarity_group_id",
            "preserve_existing_fold_assignments": True,
            "require_zero_group_overlap": True,
            "require_zero_hash_overlap": True,
            "require_class_coverage": True,
            "use_training_partition_only": True,
            "random_state": RANDOM_STATE
        },

        "target_policy": {
            "asana_classes":
                list(ASANA_CLASSES),
            "supported_correctness_asanas":
                list(SUPPORTED_CORRECTNESS_ASANAS),
            "reference_only_asanas":
                list(REFERENCE_ONLY_ASANAS),
            "binary_labels": ["Right", "Wrong"],
            "preserve_existing_target_encoding": True,
            "target_encoding_path":
                handover["target_encoding_path"],
            "target_encoding_sha256":
                handover["target_encoding_sha256"],
            "reference_binary_training_allowed": False,
            "unsupported_correctness_behavior":
                "correctness_unavailable"
        },

        "evaluation_policy": {
            "asana": dict(common_evaluation),
            "supervised_correctness": {
                **common_evaluation,
                "wrong_class_label": "Wrong",
                "additional_correctness_metrics": [
                    "wrong_recall",
                    "wrong_precision",
                    "right_recall",
                    "false_acceptance_rate",
                    "roc_auc",
                    "wrong_average_precision"
                ],
                "false_acceptance_rate_definition":
                    "actual Wrong predicted Right divided "
                    "by all actual Wrong records",
                "report_false_acceptance_among_accepted_predictions":
                    True,
                "report_per_asana_metrics": True,
                "require_probability_scores_for_auc": True
            }
        },

        "model_selection_policy": {
            "primary_ranking_metric":
                "mean_cv_macro_f1",
            "first_tie_breaker":
                "mean_cv_balanced_accuracy",
            "second_tie_breaker":
                "lower_cv_macro_f1_standard_deviation",
            "final_tie_breaker":
                "deterministic_candidate_identifier",
            "compare_candidates_on_same_cv_folds": True,
            "evaluate_shortlisted_candidates_on_validation": True,
            "freeze_model_before_test_evaluation": True,
            "use_test_for_model_selection": False,
            "use_test_for_threshold_tuning": False,
            "final_model_selected": False,
            "final_hyperparameters_selected": False
        },

        "inference_policy": {
            "raw_input_predictors": 250,
            "minimum_available_features": 1,
            "zero_feature_behavior":
                "abstain_no_geometric_features",
            "minimum_gate_guarantees_reliability": False,
            "final_feature_availability_threshold_selected": False,
            "final_confidence_threshold_selected": False,
            "evaluate_thresholds_without_test_data": True,
            "require_prediction_coverage_reporting": True,
            "unknown_or_unsupported_posture_behavior":
                "abstain_or_report_unavailable",
            "allow_unvalidated_medical_claims": False
        },

        "dataset_policy": {
            "dataset_loader_module":
                handover["dataset_loader_module"],
            "dataset_registry_path":
                handover["dataset_registry_path"],
            "dataset_registry_sha256":
                handover["dataset_registry_sha256"],
            "primary_records_preserved": 6920,
            "preserve_original_split_assignments": True,
            "preserve_similarity_groups": True,
            "merge_recovered_landmarks": False,
            "permanent_record_deletion_allowed": False,
            "independent_participant_validation_required": True
        },

        "test_protection_policy": {
            "allow_structural_integrity_checks": True,
            "allow_test_preprocessing_fitting": False,
            "allow_test_feature_selection": False,
            "allow_test_hyperparameter_tuning": False,
            "allow_test_threshold_tuning": False,
            "allow_test_model_selection": False,
            "final_evaluation_after_model_freeze_only": True
        },

        "limitations": {
            "independent_participant_validation_completed":
                False,
            "anatomical_accuracy_established":
                False,
            "clinical_validation_completed":
                False,
            "webcam_prediction_accuracy_established":
                False,
            "similarity_grouping_guarantees_subject_independence":
                False
        },

        "software_environment":
            get_environment(),

        "protected_artifact_sha256":
            registry,

        "model_preparation_policy_frozen": True,
        "final_model_selected": False,
        "models_trained": 0,
        "ready_for_phase_9_14": True
    }


# ============================================================
# 9. VALIDATE POLICY CONTENT
# ============================================================

def validate_policy(policy, schema, rows):

    predictor = policy["predictor_policy"]

    targets = policy["target_policy"]

    checks = {
        "predictor_order_preserved":
            predictor["predictor_names"]
            == list(schema.predictor_names),

        "unique_predictors":
            len(set(predictor["predictor_names"])) == 250,

        "geometry_indices_complete":
            len(predictor["feature_indices"]) == 125,

        "mask_indices_complete":
            len(predictor["mask_indices"]) == 125,

        "geometry_mask_indices_disjoint":
            not set(predictor["feature_indices"])
            .intersection(predictor["mask_indices"]),

        "ten_unique_asana_classes":
            len(set(targets["asana_classes"])) == 10,

        "eight_supported_correctness_asanas":
            len(set(
                targets["supported_correctness_asanas"]
            )) == 8,

        "two_reference_only_asanas":
            len(set(targets["reference_only_asanas"])) == 2,

        "correctness_reference_disjoint":
            not set(
                targets["supported_correctness_asanas"]
            ).intersection(
                targets["reference_only_asanas"]
            ),

        "all_asanas_accounted_for":
            set(targets["supported_correctness_asanas"])
            | set(targets["reference_only_asanas"])
            == set(targets["asana_classes"]),

        "reference_binary_training_disabled":
            not targets["reference_binary_training_allowed"],

        "zero_feature_abstention":
            policy["inference_policy"][
                "zero_feature_behavior"
            ] == "abstain_no_geometric_features",

        "minimum_gate_not_reliability_guarantee":
            not policy["inference_policy"][
                "minimum_gate_guarantees_reliability"
            ],

        "macro_f1_primary_for_asana":
            policy["evaluation_policy"]["asana"][
                "primary_metric"
            ] == "macro_f1",

        "macro_f1_primary_for_correctness":
            policy["evaluation_policy"][
                "supervised_correctness"
            ]["primary_metric"] == "macro_f1",

        "training_only_preprocessing":
            policy["preprocessing_policy"][
                "fit_inside_each_cv_fitting_fold"
            ],

        "training_only_feature_selection":
            policy["feature_selection_policy"][
                "fit_inside_cv_fitting_folds"
            ],

        "training_only_resampling":
            policy["imbalance_policy"][
                "apply_to_fitting_records_only"
            ],

        "test_model_selection_disabled":
            not policy["test_protection_policy"][
                "allow_test_model_selection"
            ],

        "test_threshold_tuning_disabled":
            not policy["test_protection_policy"][
                "allow_test_threshold_tuning"
            ],

        "no_final_model_selected":
            not policy["final_model_selected"]
    }

    for name, passed in checks.items():

        record_check(
            rows,
            "frozen_policy",
            name,
            passed
        )


# ============================================================
# 10. SYNTHETIC INFERENCE GATE VALIDATION
# ============================================================

def validate_inference_gate(policy, rows):

    feature_indices = policy[
        "predictor_policy"
    ]["feature_indices"]

    mask_indices = policy[
        "predictor_policy"
    ]["mask_indices"]

    X = np.zeros((4, 250), dtype=np.float64)

    X[:, feature_indices] = np.nan

    # Record 0: no available geometry.
    # Record 1: one available feature.
    # Record 2: fifty available features.
    # Record 3: all features available.

    for row, count in enumerate([0, 1, 50, 125]):

        X[row, feature_indices[:count]] = 10.0

        X[row, mask_indices[:count]] = 1

    counts = X[:, mask_indices].sum(
        axis=1
    ).astype(int)

    gate = counts >= policy[
        "inference_policy"
    ]["minimum_available_features"]

    record_check(
        rows,
        "synthetic_inference",
        "synthetic_feature_counts_correct",
        np.array_equal(counts, [0, 1, 50, 125])
    )

    record_check(
        rows,
        "synthetic_inference",
        "zero_feature_gate_rejects_empty_input",
        not gate[0]
    )

    record_check(
        rows,
        "synthetic_inference",
        "nonzero_inputs_pass_minimum_gate",
        np.array_equal(
            gate,
            [False, True, True, True]
        )
    )

    record_check(
        rows,
        "synthetic_inference",
        "synthetic_geometry_mask_consistency",
        np.array_equal(
            np.isfinite(X[:, feature_indices]),
            X[:, mask_indices].astype(bool)
        )
    )

    return X


# ============================================================
# 11. SAVE CSV REPORTS
# ============================================================

def save_report(path, frame):

    require(
        len(frame) > 0,
        f"Empty report: {path.name}"
    )

    frame.to_csv(path, index=False)

    restored = pd.read_csv(path)

    require(
        len(restored) == len(frame)
        and list(restored.columns) == list(frame.columns),
        f"Report serialization failure: {path.name}"
    )

    return sha256_file(path)


# ============================================================
# 12. MAIN IMPLEMENTATION
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 9.13: FINAL POLICY FREEZING")
    print("=" * 70)

    # Prevent accidental replacement of an existing
    # successfully frozen policy.

    require(
        not POLICY_PATH.exists()
        and not SUMMARY_PATH.exists()
        and not HANDOVER_PATH.exists(),
        "Freeze artifacts already exist. "
        "Do not overwrite a frozen policy automatically."
    )

    rows = []

    previous, handover = verify_previous_phase(rows)

    pipelines, resampling = reconcile_audit_reports(
        previous,
        rows
    )

    registry, inventory = build_protected_registry(
        previous,
        handover
    )

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    record_check(
        rows,
        "artifact_integrity",
        "all_historical_artifacts_verified",
        inventory["verification_passed"].all()
    )

    record_check(
        rows,
        "candidate_configuration",
        "pipeline_ids_match_validated_experiments",
        set(handover["candidate_pipeline_ids"])
        == set(pipelines["pipeline_id"])
    )

    record_check(
        rows,
        "candidate_configuration",
        "imbalance_strategies_match_validated_experiments",
        set(handover["candidate_imbalance_strategies"])
        == set(resampling["imbalance_strategy"])
    )

    record_check(
        rows,
        "candidate_configuration",
        "cv_fold_counts_preserved",
        handover["formal_cv_fold_counts"]
        == previous["formal_cv_fold_counts"]
    )

    policy = build_policy(
        schema,
        handover,
        registry
    )

    validate_policy(
        policy,
        schema,
        rows
    )

    synthetic_X = validate_inference_gate(
        policy,
        rows
    )

    metrics = build_evaluation_metrics()

    record_check(
        rows,
        "evaluation_policy",
        "one_primary_metric_per_task",
        metrics[
            metrics["priority"] == "primary"
        ].groupby("task").size().eq(1).all()
    )

    # Recheck all protected artifacts before writing.

    for name, expected in registry.items():

        require(
            sha256_file(PROJECT_ROOT / name) == expected,
            f"Protected artifact changed: {name}"
        )

    schema.verify_implementation_files()

    checks = pd.DataFrame(rows)

    require(
        checks["passed"].all(),
        "Mandatory policy validation failed."
    )

    output_hashes = {}

    for path, frame in {
        CHECKS_PATH: checks,
        INVENTORY_PATH: inventory,
        METRICS_PATH: metrics
    }.items():

        output_hashes[
            relative_path(path)
        ] = save_report(path, frame)

    # ========================================================
    # 13. FREEZE POLICY
    # ========================================================

    write_json(POLICY_PATH, policy)

    require(
        read_json(POLICY_PATH) == policy,
        "Frozen policy serialization failed."
    )

    policy_hash = sha256_file(POLICY_PATH)

    output_hashes[
        relative_path(POLICY_PATH)
    ] = policy_hash

    # ========================================================
    # 14. COMPLETION SUMMARY
    # ========================================================

    summary = {
        "phase": "9.13",
        "phase_name":
            "Final Model Preparation Policy Freezing",
        "source_phase": "9.12",
        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),
        "policy_version": "1.0",
        "policy_status": "frozen",
        "policy_path":
            relative_path(POLICY_PATH),
        "policy_sha256":
            policy_hash,
        "policy_checks_total":
            len(checks),
        "policy_checks_passed":
            int(checks["passed"].sum()),
        "protected_artifacts_verified":
            len(registry),
        "geometric_features": 125,
        "availability_masks": 125,
        "raw_predictors": 250,
        "primary_records_preserved": 6920,
        "candidate_pipelines": 12,
        "candidate_imbalance_strategies": 3,
        "primary_cv_scopes": 10,
        "formal_cv_fold_counts":
            handover["formal_cv_fold_counts"],
        "asana_classes": 10,
        "supported_correctness_asanas": 8,
        "reference_only_asanas": 2,
        "evaluation_metric_rows":
            len(metrics),
        "primary_selection_metric":
            "macro_f1",
        "secondary_selection_metric":
            "balanced_accuracy",
        "predictor_policy_frozen": True,
        "preprocessing_candidate_policy_frozen": True,
        "feature_selection_policy_frozen": True,
        "imbalance_candidate_policy_frozen": True,
        "cross_validation_policy_frozen": True,
        "target_encoding_policy_frozen": True,
        "evaluation_policy_frozen": True,
        "test_protection_policy_frozen": True,
        "zero_feature_abstention_policy_frozen": True,
        "minimum_available_features": 1,
        "final_reliability_threshold_selected": False,
        "final_confidence_threshold_selected": False,
        "final_pipeline_selected": False,
        "final_feature_subset_selected": False,
        "final_imbalance_strategy_selected": False,
        "final_model_selected": False,
        "final_hyperparameters_selected": False,
        "final_preprocessing_parameters_fitted": False,
        "test_used_for_model_selection": False,
        "test_used_for_threshold_tuning": False,
        "protected_artifacts_unchanged": True,
        "frozen_implementations_unchanged": True,
        "primary_records_removed": 0,
        "models_trained": 0,
        "independent_participant_validation_completed": False,
        "clinical_validation_completed": False,
        "csv_reports_generated": 3,
        "output_report_sha256": output_hashes,
        "model_preparation_policy_frozen": True,
        "policy_loader_validation_passed": False,
        "ready_for_phase_9_14": False,
        "ready_for_direct_model_fitting": False
    }

    # Temporary completion state needed by the loader.
    # Readiness remains false until loader tests pass.

    write_json(SUMMARY_PATH, summary)

    # ========================================================
    # 15. VALIDATE REUSABLE POLICY LOADER
    # ========================================================

    from frozen_model_preparation_policy import (
        FrozenModelPreparationPolicy
    )

    loader = FrozenModelPreparationPolicy(
        verify_artifacts=True
    )

    require(
        np.array_equal(
            loader.available_feature_counts(synthetic_X),
            [0, 1, 50, 125]
        ),
        "Policy loader feature count failure."
    )

    require(
        np.array_equal(
            loader.minimum_inference_eligibility(
                synthetic_X
            ),
            [False, True, True, True]
        ),
        "Policy loader inference gate failure."
    )

    for pipeline_id in loader.pipeline_ids:

        loader.validate_pipeline_id(pipeline_id)

    for strategy in loader.imbalance_strategies:

        loader.validate_imbalance_strategy(strategy)

    for asana in loader.supported_correctness_asanas:

        loader.validate_correctness_asana(asana)

    for asana in loader.reference_only_asanas:

        rejected = False

        try:

            loader.validate_correctness_asana(asana)

        except RuntimeError:

            rejected = True

        require(
            rejected,
            f"Reference-only asana accepted: {asana}"
        )

    invalid_pipeline_rejected = False

    try:

        loader.validate_pipeline_id(
            "UNAPPROVED_PIPELINE"
        )

    except RuntimeError:

        invalid_pipeline_rejected = True

    require(
        invalid_pipeline_rejected,
        "Unapproved pipeline was accepted."
    )

    print("[PASS] Reusable policy loader")
    print("[PASS] Minimum inference eligibility")
    print("[PASS] Reference-only protection")
    print("[PASS] Candidate pipeline protection")

    # ========================================================
    # 16. PHASE 9.14 HANDOVER
    # ========================================================

    next_handover = {
        "source_phase": "9.13",
        "destination_phase": "9.14",
        "policy_path":
            relative_path(POLICY_PATH),
        "policy_sha256":
            policy_hash,
        "policy_loader_module":
            "src/frozen_model_preparation_policy.py",
        "policy_loader_class":
            "FrozenModelPreparationPolicy",
        "policy_loader_sha256":
            sha256_file(
                PROJECT_ROOT
                / "src"
                / "frozen_model_preparation_policy.py"
            ),
        "dataset_loader_module":
            handover["dataset_loader_module"],
        "dataset_registry_path":
            handover["dataset_registry_path"],
        "dataset_registry_sha256":
            handover["dataset_registry_sha256"],
        "target_encoding_path":
            handover["target_encoding_path"],
        "target_encoding_sha256":
            handover["target_encoding_sha256"],
        "candidate_pipeline_ids":
            handover["candidate_pipeline_ids"],
        "candidate_imbalance_strategies":
            handover["candidate_imbalance_strategies"],
        "formal_cv_fold_counts":
            handover["formal_cv_fold_counts"],
        "primary_tasks": [
            "asana",
            "supervised_correctness"
        ],
        "asana_classes":
            list(ASANA_CLASSES),
        "supported_correctness_asanas":
            list(SUPPORTED_CORRECTNESS_ASANAS),
        "reference_only_asanas":
            list(REFERENCE_ONLY_ASANAS),
        "primary_selection_metric":
            "macro_f1",
        "secondary_selection_metric":
            "balanced_accuracy",
        "protected_artifact_sha256":
            registry,
        "freeze_report_sha256":
            output_hashes.copy(),
        "zero_feature_abstention_required": True,
        "policy_loader_validation_passed": True,
        "model_preparation_policy_frozen": True,
        "final_model_selected": False,
        "ready_for_phase_9_14": True,
        "ready_for_direct_model_fitting": False
    }

    write_json(HANDOVER_PATH, next_handover)

    output_hashes[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(HANDOVER_PATH)

    # Final integrity verification.

    loader.verify_protected_artifacts()

    summary["policy_loader_validation_passed"] = True

    summary["ready_for_phase_9_14"] = True

    summary["output_report_sha256"] = output_hashes

    write_json(SUMMARY_PATH, summary)

    require(
        read_json(SUMMARY_PATH) == summary,
        "Final summary serialization failure."
    )

    print("\n" + "=" * 70)

    print(json.dumps(summary, indent=4))

    print("=" * 70)
    print("PHASE 9.13 COMPLETED SUCCESSFULLY")
    print("MODEL PREPARATION POLICY FROZEN")
    print("READY FOR PHASE 9.14")


if __name__ == "__main__":

    main()
