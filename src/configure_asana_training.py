
"""
Phase 10.1 - Model Training Handover
and Experiment Configuration.

No classifiers are fitted.
Validation and test data are not loaded for analysis.
"""

import json
import hashlib
import platform
import inspect

from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import pandas as pd

from sklearn.base import clone

from asana_training_config import (
    PROJECT_ROOT,
    RANDOM_STATE,
    N_JOBS,
    N_CLASSES,
    N_CV_FOLDS,
    N_RAW_PREDICTORS,
    N_GEOMETRIC_FEATURES,
    N_AVAILABILITY_MASKS,
    EXPECTED_TRAINING_RECORDS,
    EXPECTED_VALIDATION_RECORDS,
    EXPECTED_TEST_RECORDS,
    EXPECTED_TRAINING_GROUPS,
    ASANA_CLASSES,
    CLASSIFIER_REGISTRY,
    EXPERIMENT_POLICY,
    EVALUATION_METRICS,
    IMBALANCE_STRATEGIES,
    PRIMARY_METRIC,
    SECONDARY_METRIC,
    PHASE_9_SUMMARY_PATH,
    PHASE_9_HANDOVER_PATH,
    EXPERIMENT_CONFIGURATION_PATH,
    CLASSIFIER_REGISTRY_PATH,
    EXPERIMENT_PLAN_PATH,
    INTEGRITY_CHECKS_PATH,
    CONFIGURATION_SUMMARY_PATH,
    CONFIGURATION_HANDOVER_PATH,
    build_classifier,
    create_training_directories
)

from frozen_feature_schema import FrozenFeatureSchema

from frozen_model_preparation_policy import (
    FrozenModelPreparationPolicy
)

from model_ready_dataset import (
    ModelReadyDatasetLoader
)

from model_preprocessing_pipeline import (
    get_candidate_pipeline_registry,
    build_preprocessing_pipeline
)


# ============================================================
# 1. UTILITY FUNCTIONS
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
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def write_json(path, content):

    temporary = path.with_suffix(
        ".json.tmp"
    )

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
        f"Missing protected file: {path}"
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


def check(rows, category, name, condition):

    passed = bool(condition)

    rows.append({
        "category": category,
        "check": name,
        "passed": passed
    })

    require(
        passed,
        f"Verification failed: {name}"
    )

    print(f"[PASS] {name}")


# ============================================================
# 2. VERIFY PHASE 9 COMPLETION
# ============================================================

def verify_previous_phase(rows):

    summary = read_json(
        PHASE_9_SUMMARY_PATH
    )

    handover = read_json(
        PHASE_9_HANDOVER_PATH
    )

    conditions = {

        "phase_9_14_summary_present":
            summary["phase"] == "9.14",

        "all_completion_checks_passed":
            summary["completion_checks_passed"]
            == summary["completion_checks_total"]
            == 121,

        "historical_summaries_verified":
            summary[
                "historical_phase_summaries_verified"
            ] == 13,

        "protected_artifact_count_correct":
            summary["protected_artifacts_verified"]
            == 274,

        "model_preparation_completed":
            summary["model_preparation_completed"],

        "model_preparation_policy_frozen":
            summary["model_preparation_policy_frozen"],

        "phase_10_ready":
            summary["ready_for_phase_10"],

        "controlled_training_ready":
            summary[
                "ready_for_controlled_model_training"
            ],

        "handover_destination_correct":
            handover["destination_phase"] == "10",

        "handover_ready":
            handover["ready_for_phase_10"],

        "no_previous_classifier_training":
            summary["models_trained"] == 0,

        "no_final_model_selected":
            not summary["final_model_selected"],

        "no_test_model_selection":
            not summary["test_used_for_model_selection"],

        "no_test_threshold_tuning":
            not summary["test_used_for_threshold_tuning"],

        "final_test_not_yet_allowed":
            not summary["ready_for_final_test_evaluation"],

        "correct_raw_predictor_count":
            summary["raw_predictors"]
            == N_RAW_PREDICTORS,

        "correct_asana_class_count":
            summary["asana_classes"]
            == N_CLASSES,

        "correct_cv_fold_count":
            summary["formal_cv_fold_counts"]["asana"]
            == N_CV_FOLDS,

        "correct_primary_metric":
            summary["primary_selection_metric"]
            == PRIMARY_METRIC,

        "correct_secondary_metric":
            summary["secondary_selection_metric"]
            == SECONDARY_METRIC
    }

    for name, condition in conditions.items():

        check(
            rows,
            "phase_9_handover",
            name,
            condition
        )

    return summary, handover


# ============================================================
# 3. PROTECTED ARTIFACT VERIFICATION
# ============================================================

def build_protected_registry(
    summary,
    handover
):

    registry = {}

    def register(name, expected):

        if name in registry:

            require(
                registry[name] == expected,
                f"Conflicting artifact hash: {name}"
            )

        registry[name] = expected

    for source in [
        handover["protected_artifact_sha256"],
        handover["completion_report_sha256"],
        summary["output_report_sha256"]
    ]:

        for name, expected in source.items():

            register(
                name,
                expected
            )

    register(
        relative_path(PHASE_9_SUMMARY_PATH),
        sha256_file(PHASE_9_SUMMARY_PATH)
    )

    return registry


def verify_protected_registry(registry):

    for name, expected in registry.items():

        path = PROJECT_ROOT / name

        actual = sha256_file(path)

        require(
            actual == expected,
            f"Protected artifact changed: {name}"
        )

    return len(registry)


# ============================================================
# 4. VERIFY FROZEN FEATURE AND TRAINING POLICIES
# ============================================================

def verify_frozen_interfaces(
    handover,
    rows
):

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    policy = FrozenModelPreparationPolicy(
        verify_artifacts=True
    )

    pipeline_registry = (
        get_candidate_pipeline_registry()
    )

    conditions = {

        "frozen_geometric_features_correct":
            schema.feature_count
            == N_GEOMETRIC_FEATURES,

        "frozen_predictor_count_correct":
            schema.predictor_count
            == N_RAW_PREDICTORS,

        "frozen_predictor_order_preserved":
            list(schema.predictor_names)
            == handover["predictor_names"],

        "frozen_asana_classes_preserved":
            set(policy.asana_classes)
            == set(ASANA_CLASSES),

        "frozen_cv_folds_preserved":
            policy.cv_fold_counts["asana"]
            == N_CV_FOLDS,

        "candidate_pipeline_count_correct":
            len(pipeline_registry) == 12,

        "candidate_pipeline_ids_preserved":
            set(pipeline_registry)
            == set(handover["candidate_pipeline_ids"]),

        "candidate_imbalance_strategies_preserved":
            set(IMBALANCE_STRATEGIES)
            == set(
                handover[
                    "candidate_imbalance_strategies"
                ]
            ),

        "test_selection_disabled":
            not policy.policy[
                "test_protection_policy"
            ]["allow_test_model_selection"],

        "test_threshold_tuning_disabled":
            not policy.policy[
                "test_protection_policy"
            ]["allow_test_threshold_tuning"]
    }

    for name, condition in conditions.items():

        check(
            rows,
            "frozen_interfaces",
            name,
            condition
        )

    return schema, policy, pipeline_registry


# ============================================================
# 5. VERIFY TRAINING DATASET
# ============================================================

def verify_training_dataset(
    schema,
    policy,
    rows
):

    loader = ModelReadyDatasetLoader(
        verify_integrity=True,
        require_registry=True
    )

    dataset = loader.load(
        task="asana",
        split="train"
    )

    X = dataset["X"]

    y = np.asarray(
        dataset["y"]
    )

    groups = np.asarray(
        dataset["groups"]
    )

    metadata = dataset["metadata"]

    folds = np.asarray(
        dataset["folds"]
    )

    conditions = {

        "training_matrix_shape_correct":
            X.shape == (
                EXPECTED_TRAINING_RECORDS,
                N_RAW_PREDICTORS
            ),

        "training_predictor_dtype_correct":
            X.dtype == np.float64,

        "training_target_dtype_correct":
            np.issubdtype(
                y.dtype,
                np.integer
            ),

        "training_rows_aligned":
            len(X)
            == len(y)
            == len(groups)
            == len(metadata)
            == len(folds),

        "training_partition_only":
            metadata["split"].eq("train").all(),

        "all_encoded_classes_present":
            set(y.tolist())
            == set(range(N_CLASSES)),

        "all_asana_labels_present":
            set(metadata["asana_name"])
            == set(ASANA_CLASSES),

        "training_group_count_correct":
            len(np.unique(groups))
            == EXPECTED_TRAINING_GROUPS,

        "training_hashes_unique":
            metadata["sha256"].is_unique,

        "predictor_names_correct":
            list(dataset["predictor_names"])
            == list(schema.predictor_names),

        "all_five_cv_folds_present":
            set(folds.tolist())
            == set(range(1, N_CV_FOLDS + 1))
    }

    for name, condition in conditions.items():

        check(
            rows,
            "training_dataset",
            name,
            condition
        )

    policy.validate_raw_predictors(X)

    check(
        rows,
        "training_dataset",
        "geometry_mask_integrity_verified",
        True
    )

    available_counts = (
        policy.available_feature_counts(X)
    )

    check(
        rows,
        "training_dataset",
        "zero_feature_record_count_correct",
        int((available_counts == 0).sum()) == 3
    )

    check(
        rows,
        "training_dataset",
        "minimum_gate_eligible_records_correct",
        int((available_counts > 0).sum()) == 4512
    )

    decoded = dataset["encoder"].decode(y)

    check(
        rows,
        "training_dataset",
        "target_encoding_reversible",
        np.array_equal(
            decoded,
            metadata["asana_name"].to_numpy()
        )
    )

    # Verify every frozen cross-validation fold.

    fold_details = []

    evaluation_counts = np.zeros(
        len(X),
        dtype=np.int64
    )

    for fold in range(
        1,
        N_CV_FOLDS + 1
    ):

        fit_indices = np.flatnonzero(
            folds != fold
        )

        eval_indices = np.flatnonzero(
            folds == fold
        )

        fit_groups = set(
            groups[fit_indices]
        )

        eval_groups = set(
            groups[eval_indices]
        )

        overlap = (
            fit_groups & eval_groups
        )

        evaluation_counts[
            eval_indices
        ] += 1

        check(
            rows,
            "cross_validation",
            f"fold_{fold}_group_disjoint",
            len(overlap) == 0
        )

        check(
            rows,
            "cross_validation",
            f"fold_{fold}_all_fitting_classes_present",
            len(np.unique(y[fit_indices]))
            == N_CLASSES
        )

        check(
            rows,
            "cross_validation",
            f"fold_{fold}_all_evaluation_classes_present",
            len(np.unique(y[eval_indices]))
            == N_CLASSES
        )

        fold_details.append({

            "fold": fold,

            "fitting_records":
                int(len(fit_indices)),

            "evaluation_records":
                int(len(eval_indices)),

            "fitting_groups":
                len(fit_groups),

            "evaluation_groups":
                len(eval_groups),

            "group_leakage":
                len(overlap)
        })

    check(
        rows,
        "cross_validation",
        "each_training_record_evaluated_once",
        np.all(evaluation_counts == 1)
    )

    return dataset, fold_details


# ============================================================
# 6. CLASSIFIER COMPATIBILITY
# ============================================================

def pipeline_is_compatible(
    model_id,
    pipeline_config
):

    requires_native_nan = bool(
        pipeline_config[
            "requires_native_nan_support"
        ]
    )

    native_nan_enabled = (
        CLASSIFIER_REGISTRY[
            model_id
        ]["native_nan_enabled"]
    )

    if (
        requires_native_nan
        and not native_nan_enabled
    ):

        return False

    return True


def verify_classifiers(
    pipeline_registry,
    schema,
    rows
):

    registry_rows = []

    for model_id, configuration in (
        CLASSIFIER_REGISTRY.items()
    ):

        estimator = build_classifier(
            model_id
        )

        cloned = clone(estimator)

        check(
            rows,
            "classifier_registry",
            f"{model_id}_constructor_and_clone_valid",
            type(estimator) is type(cloned)
        )

        supports_sample_weight = (
            "sample_weight"
            in inspect.signature(
                estimator.fit
            ).parameters
        )

        check(
            rows,
            "classifier_registry",
            f"{model_id}_sample_weight_supported",
            supports_sample_weight
        )

        default_pipeline = configuration[
            "default_pipeline"
        ]

        check(
            rows,
            "classifier_registry",
            f"{model_id}_default_pipeline_compatible",
            pipeline_is_compatible(
                model_id,
                pipeline_registry[
                    default_pipeline
                ]
            )
        )

        transformer = (
            build_preprocessing_pipeline(
                default_pipeline,
                schema=schema
            )
        )

        check(
            rows,
            "classifier_registry",
            f"{model_id}_preprocessing_constructor_valid",
            transformer is not None
        )

        registry_rows.append({

            "model_id": model_id,

            "classifier":
                configuration["name"],

            "family":
                configuration["family"],

            "default_pipeline":
                default_pipeline,

            "default_imbalance":
                configuration[
                    "default_imbalance"
                ],

            "native_nan_enabled":
                configuration[
                    "native_nan_enabled"
                ],

            "scaling_recommended":
                configuration[
                    "scaling_recommended"
                ],

            "sample_weight_supported":
                supports_sample_weight,

            "predict_proba_available":
                hasattr(
                    estimator,
                    "predict_proba"
                ),

            "decision_function_available":
                hasattr(
                    estimator,
                    "decision_function"
                ),

            "training_phase":
                configuration["training_phase"],

            "parameters_json":
                json.dumps(
                    configuration["parameters"]
                ),

            "constructor_verified": True,

            "classifier_fitted": False
        })

    return pd.DataFrame(
        registry_rows
    )


# ============================================================
# 7. BUILD STAGED EXPERIMENT PLAN
# ============================================================

def build_experiment_plan(
    pipeline_registry
):

    experiments = []

    def add_experiment(
        experiment_id,
        phase,
        model_id,
        pipeline_id,
        imbalance_strategy,
        purpose
    ):

        require(
            pipeline_is_compatible(
                model_id,
                pipeline_registry[pipeline_id]
            ),
            f"Incompatible experiment: {experiment_id}"
        )

        experiments.append({

            "experiment_id":
                experiment_id,

            "phase": phase,

            "model_id": model_id,

            "classifier":
                CLASSIFIER_REGISTRY[
                    model_id
                ]["name"],

            "pipeline_id":
                pipeline_id,

            "representation":
                pipeline_registry[
                    pipeline_id
                ]["representation"],

            "imbalance_strategy":
                imbalance_strategy,

            "cv_folds":
                N_CV_FOLDS,

            "purpose":
                purpose,

            "status":
                "pending"
        })

    # Majority-class baseline.

    add_experiment(
        "E001",
        "10.3",
        "M01",
        "P03",
        "none",
        "majority_class_baseline"
    )

    # Missingness-only baseline.

    add_experiment(
        "E002",
        "10.3",
        "M02",
        "P03",
        "none",
        "missingness_only_baseline"
    )

    # Geometry-only baseline.

    add_experiment(
        "E003",
        "10.3",
        "M02",
        "P09",
        "none",
        "geometry_only_baseline"
    )

    # Default classifier experiments.

    for index, model_id in enumerate(
        [
            "M02",
            "M03",
            "M04",
            "M05",
            "M06",
            "M07"
        ],
        start=4
    ):

        configuration = (
            CLASSIFIER_REGISTRY[model_id]
        )

        add_experiment(
            f"E{index:03d}",
            configuration["training_phase"],
            model_id,
            configuration["default_pipeline"],
            configuration["default_imbalance"],
            "initial_classifier_comparison"
        )

    return pd.DataFrame(
        experiments
    )


# ============================================================
# 8. MAIN IMPLEMENTATION
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 10.1: ASANA TRAINING CONFIGURATION"
    )

    print("=" * 70)

    create_training_directories()

    require(
        not CONFIGURATION_SUMMARY_PATH.exists(),
        "Phase 10.1 completion summary already exists. "
        "Do not overwrite a completed configuration."
    )

    rows = []

    previous, handover = (
        verify_previous_phase(rows)
    )

    protected_registry = (
        build_protected_registry(
            previous,
            handover
        )
    )

    protected_count = (
        verify_protected_registry(
            protected_registry
        )
    )

    check(
        rows,
        "artifact_integrity",
        "all_protected_artifacts_verified",
        protected_count
        >= previous[
            "protected_artifacts_verified"
        ]
    )

    schema, policy, pipelines = (
        verify_frozen_interfaces(
            handover,
            rows
        )
    )

    dataset, fold_details = (
        verify_training_dataset(
            schema,
            policy,
            rows
        )
    )

    classifier_frame = (
        verify_classifiers(
            pipelines,
            schema,
            rows
        )
    )

    experiment_frame = (
        build_experiment_plan(
            pipelines
        )
    )

    check(
        rows,
        "experiment_plan",
        "all_seven_classifier_candidates_configured",
        len(classifier_frame) == 7
    )

    check(
        rows,
        "experiment_plan",
        "initial_nine_experiments_configured",
        len(experiment_frame) == 9
    )

    check(
        rows,
        "experiment_plan",
        "experiment_identifiers_unique",
        experiment_frame[
            "experiment_id"
        ].is_unique
    )

    check(
        rows,
        "experiment_plan",
        "all_experiments_use_frozen_folds",
        experiment_frame[
            "cv_folds"
        ].eq(N_CV_FOLDS).all()
    )

    check(
        rows,
        "experiment_plan",
        "all_experiments_pending",
        experiment_frame[
            "status"
        ].eq("pending").all()
    )

    environment = {

        "python":
            platform.python_version(),

        "numpy":
            version("numpy"),

        "pandas":
            version("pandas"),

        "scikit-learn":
            version("scikit-learn"),

        "xgboost":
            version("xgboost"),

        "joblib":
            version("joblib")
    }

    check(
        rows,
        "software_environment",
        "required_classifier_packages_available",
        all(environment.values())
    )

    # Establish source-code integrity baselines.

    source_hashes = {}

    for filename in [
        "asana_training_config.py",
        "configure_asana_training.py"
    ]:

        path = (
            PROJECT_ROOT
            / "src"
            / filename
        )

        source_hashes[
            relative_path(path)
        ] = sha256_file(path)

    # Confirm that earlier protected files remain unchanged.

    final_count = (
        verify_protected_registry(
            protected_registry
        )
    )

    check(
        rows,
        "artifact_integrity",
        "protected_artifacts_unchanged",
        final_count == protected_count
    )

    schema.verify_implementation_files()

    check(
        rows,
        "artifact_integrity",
        "frozen_feature_implementations_unchanged",
        True
    )

    # ========================================================
    # 9. SAVE EXPERIMENT CONFIGURATION
    # ========================================================

    configuration = {

        "configuration_version": "1.0",

        "source_phase": "10.1",

        "task": "asana",

        "created_at_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "random_state":
            RANDOM_STATE,

        "maximum_parallel_workers":
            N_JOBS,

        "training_records":
            EXPECTED_TRAINING_RECORDS,

        "validation_records":
            EXPECTED_VALIDATION_RECORDS,

        "test_records":
            EXPECTED_TEST_RECORDS,

        "training_groups":
            EXPECTED_TRAINING_GROUPS,

        "number_of_classes":
            N_CLASSES,

        "asana_classes":
            ASANA_CLASSES,

        "target_encoding":
            dataset["encoder"].to_dict(),

        "geometric_features":
            N_GEOMETRIC_FEATURES,

        "availability_masks":
            N_AVAILABILITY_MASKS,

        "raw_predictors":
            N_RAW_PREDICTORS,

        "predictor_names":
            list(schema.predictor_names),

        "cv_folds":
            N_CV_FOLDS,

        "cv_fold_details":
            fold_details,

        "classifier_registry":
            CLASSIFIER_REGISTRY,

        "candidate_pipeline_registry":
            pipelines,

        "candidate_imbalance_strategies":
            IMBALANCE_STRATEGIES,

        "evaluation_metrics":
            EVALUATION_METRICS,

        "experiment_policy":
            EXPERIMENT_POLICY,

        "initial_experiments":
            experiment_frame.to_dict(
                orient="records"
            ),

        "phase_10_10_strategy":
            "staged_preprocessing_and_imbalance_comparison",

        "phase_10_10_candidates_selected": False,

        "software_environment":
            environment,

        "source_code_sha256":
            source_hashes,

        "protected_artifact_sha256":
            protected_registry
    }

    write_json(
        EXPERIMENT_CONFIGURATION_PATH,
        configuration
    )

    classifier_frame.to_csv(
        CLASSIFIER_REGISTRY_PATH,
        index=False
    )

    experiment_frame.to_csv(
        EXPERIMENT_PLAN_PATH,
        index=False
    )

    checks_frame = pd.DataFrame(rows)

    checks_frame.to_csv(
        INTEGRITY_CHECKS_PATH,
        index=False
    )

    output_hashes = {}

    for path in [
        EXPERIMENT_CONFIGURATION_PATH,
        CLASSIFIER_REGISTRY_PATH,
        EXPERIMENT_PLAN_PATH,
        INTEGRITY_CHECKS_PATH
    ]:

        output_hashes[
            relative_path(path)
        ] = sha256_file(path)

    # ========================================================
    # 10. PHASE 10.2 HANDOVER
    # ========================================================

    next_handover = {

        "source_phase": "10.1",

        "destination_phase": "10.2",

        "task": "asana",

        "experiment_configuration_path":
            relative_path(
                EXPERIMENT_CONFIGURATION_PATH
            ),

        "experiment_configuration_sha256":
            sha256_file(
                EXPERIMENT_CONFIGURATION_PATH
            ),

        "classifier_registry_path":
            relative_path(
                CLASSIFIER_REGISTRY_PATH
            ),

        "experiment_plan_path":
            relative_path(
                EXPERIMENT_PLAN_PATH
            ),

        "classifier_factory_module":
            "src/asana_training_config.py",

        "classifier_factory_function":
            "build_classifier",

        "dataset_loader_module":
            "src/model_ready_dataset.py",

        "preprocessing_module":
            "src/model_preprocessing_pipeline.py",

        "classifier_ids":
            list(CLASSIFIER_REGISTRY),

        "candidate_pipeline_ids":
            list(pipelines),

        "candidate_imbalance_strategies":
            IMBALANCE_STRATEGIES,

        "cv_folds":
            N_CV_FOLDS,

        "primary_metric":
            PRIMARY_METRIC,

        "secondary_metric":
            SECONDARY_METRIC,

        "evaluation_metrics":
            EVALUATION_METRICS,

        "initial_experiments":
            len(experiment_frame),

        "initial_classifier_fits_planned":
            len(experiment_frame)
            * N_CV_FOLDS,

        "source_code_sha256":
            source_hashes,

        "configuration_artifact_sha256":
            output_hashes.copy(),

        "fit_preprocessing_inside_cv_folds": True,

        "apply_imbalance_inside_cv_folds": True,

        "preserve_heldout_distribution": True,

        "test_for_model_selection_allowed": False,

        "models_trained": 0,

        "ready_for_phase_10_2": True
    }

    write_json(
        CONFIGURATION_HANDOVER_PATH,
        next_handover
    )

    output_hashes[
        relative_path(
            CONFIGURATION_HANDOVER_PATH
        )
    ] = sha256_file(
        CONFIGURATION_HANDOVER_PATH
    )

    # ========================================================
    # 11. FINAL CONFIGURATION SUMMARY
    # ========================================================

    summary = {

        "phase": "10.1",

        "phase_name":
            "Model Training Handover and "
            "Experiment Configuration",

        "created_at_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "previous_phase": "9.14",

        "previous_phase_verified": True,

        "checks_total":
            len(checks_frame),

        "checks_passed":
            int(
                checks_frame["passed"].sum()
            ),

        "historical_protected_artifacts":
            previous[
                "protected_artifacts_verified"
            ],

        "protected_artifacts_verified":
            protected_count,

        "protected_artifacts_unchanged": True,

        "frozen_implementations_unchanged": True,

        "training_records":
            EXPECTED_TRAINING_RECORDS,

        "validation_records":
            EXPECTED_VALIDATION_RECORDS,

        "test_records":
            EXPECTED_TEST_RECORDS,

        "training_groups":
            EXPECTED_TRAINING_GROUPS,

        "asana_classes":
            N_CLASSES,

        "geometric_features":
            N_GEOMETRIC_FEATURES,

        "availability_masks":
            N_AVAILABILITY_MASKS,

        "raw_predictors":
            N_RAW_PREDICTORS,

        "cv_folds":
            N_CV_FOLDS,

        "cv_fold_details":
            fold_details,

        "cross_validation_group_leakage": 0,

        "all_cv_folds_retain_classes": True,

        "classifier_candidates":
            len(classifier_frame),

        "classifier_constructors_verified":
            len(classifier_frame),

        "candidate_pipelines":
            len(pipelines),

        "candidate_imbalance_strategies":
            len(IMBALANCE_STRATEGIES),

        "initial_experiments_planned":
            len(experiment_frame),

        "initial_classifier_fits_planned":
            len(experiment_frame)
            * N_CV_FOLDS,

        "primary_metric":
            PRIMARY_METRIC,

        "secondary_metric":
            SECONDARY_METRIC,

        "zero_feature_records": 3,

        "minimum_gate_eligible_records": 4512,

        "training_dataset_verified": True,

        "target_encoding_verified": True,

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "preprocessing_parameters_fitted": False,

        "models_trained": 0,

        "primary_records_removed": 0,

        "final_model_selected": False,

        "final_pipeline_selected": False,

        "software_environment":
            environment,

        "csv_reports_generated": 3,

        "source_code_sha256":
            source_hashes,

        "output_report_sha256":
            output_hashes,

        "asana_training_configuration_completed": True,

        "ready_for_phase_10_2": True,

        "ready_for_baseline_training": False
    }

    write_json(
        CONFIGURATION_SUMMARY_PATH,
        summary
    )

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("=" * 70)

    print(
        "PHASE 10.1 COMPLETED SUCCESSFULLY"
    )

    print(
        "READY FOR PHASE 10.2: "
        "CLASSIFICATION EVALUATION ENGINE"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()
