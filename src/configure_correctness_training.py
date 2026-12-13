
"""
Phase 11.1: Correctness training configuration.

Verifies Phase 10 completion, checks protected artifacts,
loads only correctness training data, validates frozen
CV assignments and generates the experiment registry.

No classifier or preprocessing fitting is performed.
"""

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import json
import hashlib

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from correctness_training_config import *

from model_ready_dataset import ModelReadyDatasetLoader

from model_preprocessing_pipeline import (
    get_candidate_pipeline_registry
)


CHECKS = []


# ============================================================
# UTILITIES
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    print(
        "[PASS]" if passed else "[FAIL]",
        name,
        flush=True
    )

    require(passed, name)


def relative_path(path):

    return path.resolve().relative_to(
        PROJECT_ROOT.resolve()
    ).as_posix()


def sha256_file(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


def read_json(path):

    require(
        path.is_file(),
        f"Required JSON missing: {path}"
    )

    with path.open("r", encoding="utf-8") as file:

        return json.load(file)


def write_json(path, payload):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            payload,
            file,
            indent=4,
            allow_nan=False
        )

    temporary.replace(path)


def save_csv(path, frame):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(
        temporary,
        index=False
    )

    temporary.replace(path)


def merge_registry(destination, source):

    for filename, expected_hash in source.items():

        filename = filename.replace("\\", "/")

        if filename in destination:

            require(
                destination[filename] == expected_hash,
                f"Conflicting artifact hash: {filename}"
            )

        destination[filename] = expected_hash


def verify_registry(registry):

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


# ============================================================
# VERIFY PHASE 10 HANDOVER
# ============================================================

def verify_previous_phase():

    summary = read_json(
        ASANA_COMPLETION_SUMMARY
    )

    handover = read_json(
        CORRECTNESS_HANDOVER
    )

    policy = read_json(
        CORRECTNESS_POLICY
    )

    conditions = {

        "Phase 10.14 completion summary":
            summary["phase"] == "10.14",

        "Phase 10 completed":
            summary["phase10_completed"],

        "All fourteen subphases completed":
            summary["phase10_subphases_completed"] == 14,

        "Previous integrity checks passed":
            summary["integrity_checks_passed"]
            == summary["integrity_checks_total"],

        "Previous protected artifacts unchanged":
            summary["protected_artifacts_unchanged"],

        "Asana candidate SC001":
            summary["selected_candidate_id"] == "SC001",

        "Asana model reload verified":
            summary["model_reload_verified"],

        "Historical predictions reproduced":
            summary["historical_predictions_reproduced"] == 975,

        "Serialization predictions reproduced":
            summary["serialization_predictions_reproduced"] == 975,

        "Previous test data not analyzed":
            summary["test_records_analyzed"] == 0,

        "No previous test model selection":
            not summary["test_used_for_model_selection"],

        "Correctness prerequisites verified":
            summary["correctness_training_prerequisites_verified"],

        "Correctness training record count":
            summary["correctness_training_records_verified"]
            == EXPECTED_TRAINING_RECORDS,

        "No previous correctness model fitting":
            summary["correctness_models_trained"] == 0,

        "Correctness validation untouched":
            summary["correctness_validation_records_analyzed"] == 0,

        "Correctness test untouched":
            summary["correctness_test_records_analyzed"] == 0,

        "Ready for Phase 11":
            summary["ready_for_phase_11"],

        "Ready for Phase 11.1":
            summary["ready_for_phase_11_1"],

        "Correct destination phase":
            handover["destination_phase"] == "11.1",

        "Correct destination task":
            handover["destination_task"] == TASK_NAME,

        "Correctness target encoding":
            policy["target_encoding"] == TARGET_ENCODING,

        "Correctness supported asanas":
            set(policy["supported_asanas"])
            == set(SUPPORTED_ASANAS),

        "Reference-only asanas":
            set(policy["reference_only_asanas"])
            == set(REFERENCE_ONLY_ASANAS),

        "Frozen correctness CV folds":
            policy["cross_validation"]["folds"] == N_CV_FOLDS,

        "Frozen CV preservation":
            policy["cross_validation"]["preserve_frozen_assignments"],

        "Shared per-asana fold assignments":
            policy["cross_validation"]["shared_per_asana_fold_assignments"],

        "Training-only preprocessing":
            policy["preprocessing"]["fit_inside_cv_folds"],

        "Minimum feature availability":
            policy["preprocessing"]["minimum_available_features"]
            == MINIMUM_AVAILABLE_FEATURES,

        "No permanent resampling":
            not policy["preprocessing"]["permanent_resampling_allowed"],

        "No test-based selection":
            not policy["evaluation"]["test_model_selection_allowed"],

        "Reference assessment not validated":
            not policy["reference_assessment_validated"]

    }

    for name, condition in conditions.items():

        check(name, condition)

    protected = {}

    for source in [

        summary.get("source_code_sha256", {}),

        summary.get("output_report_sha256", {}),

        summary.get("model_artifact_sha256", {}),

        handover.get("protected_artifact_sha256", {}),

        handover.get("completion_report_sha256", {}),

        handover.get("source_code_sha256", {})

    ]:

        merge_registry(
            protected,
            source
        )

    protected[
        relative_path(ASANA_COMPLETION_SUMMARY)
    ] = sha256_file(
        ASANA_COMPLETION_SUMMARY
    )

    verified_count = verify_registry(
        protected
    )

    check(
        "Previous artifact hash registry verified",
        verified_count > 0
    )

    print(
        "Protected artifacts verified:",
        verified_count
    )

    return summary, handover, policy, protected


# ============================================================
# VERIFY TRAINING DATASET
# ============================================================

def verify_training_dataset(loader):

    dataset = loader.load(
        TASK_NAME,
        split="train"
    )

    X = np.asarray(
        dataset["X"]
    )

    y = np.asarray(
        dataset["y"]
    )

    groups = np.asarray(
        dataset["groups"]
    )

    folds = np.asarray(
        dataset["folds"]
    )

    metadata = dataset["metadata"].copy()

    available = np.asarray(
        dataset["available_features"]
    )

    check(
        "Correctness training matrix dimensions",
        X.shape == (
            EXPECTED_TRAINING_RECORDS,
            N_RAW_PREDICTORS
        )
    )

    check(
        "Correctness target dimensions",
        y.shape == (
            EXPECTED_TRAINING_RECORDS,
        )
    )

    check(
        "Correctness group dimensions",
        groups.shape == y.shape
    )

    check(
        "Correctness fold dimensions",
        folds.shape == y.shape
    )

    check(
        "Correctness metadata dimensions",
        len(metadata) == EXPECTED_TRAINING_RECORDS
    )

    check(
        "Correctness availability dimensions",
        available.shape == y.shape
    )

    check(
        "Correctness target encoding",
        dataset["encoder"].label_to_id
        == TARGET_ENCODING
    )

    check(
        "Correctness target values",
        set(np.unique(y)) == {0, 1}
    )

    check(
        "Correctness Right records",
        int(np.sum(y == 1))
        == EXPECTED_RIGHT_RECORDS
    )

    check(
        "Correctness Wrong records",
        int(np.sum(y == 0))
        == EXPECTED_WRONG_RECORDS
    )

    check(
        "Correctness training similarity groups",
        len(np.unique(groups))
        == EXPECTED_TRAINING_GROUPS
    )

    check(
        "No missing similarity groups",
        not pd.isna(groups).any()
    )

    check(
        "Unique training record identities",
        metadata["sha256"].is_unique
    )

    check(
        "Only training records loaded",
        metadata["split"].eq("train").all()
    )

    check(
        "All supported correctness asanas present",
        set(metadata["asana_name"])
        == set(SUPPORTED_ASANAS)
    )

    check(
        "Reference-only asanas excluded",
        not metadata["asana_name"]
        .isin(REFERENCE_ONLY_ASANAS)
        .any()
    )

    geometry = X[:, :N_GEOMETRIC_FEATURES]

    masks = X[:, N_GEOMETRIC_FEATURES:]

    check(
        "Availability masks are binary",
        np.isin(masks, [0, 1]).all()
    )

    check(
        "No infinite geometric features",
        not np.isinf(geometry).any()
    )

    check(
        "Geometric availability consistent with masks",
        np.array_equal(
            np.isfinite(geometry),
            masks.astype(bool)
        )
    )

    check(
        "Feature availability counts reproduced",
        np.array_equal(
            masks.sum(axis=1),
            available
        )
    )

    zero_records = int(
        np.sum(available == 0)
    )

    check(
        "Expected zero-feature training records",
        zero_records == EXPECTED_ZERO_FEATURE_RECORDS
    )

    check(
        "Correctness gate-eligible records",
        int(
            np.sum(
                available >= MINIMUM_AVAILABLE_FEATURES
            )
        ) == 4413
    )

    check(
        "Frozen three-fold assignments",
        set(np.unique(folds)) == {1, 2, 3}
    )

    # Independently verify that the same similarity
    # group never appears in different held-out folds.

    group_frame = pd.DataFrame({

        "group": groups,

        "fold": folds

    })

    check(
        "Each similarity group belongs to one fold",
        group_frame.groupby("group")["fold"]
        .nunique()
        .eq(1)
        .all()
    )

    fold_rows = []

    asana_fold_rows = []

    assignments = np.zeros(
        len(y),
        dtype=int
    )

    asana_names = metadata[
        "asana_name"
    ].to_numpy()

    for fold in range(1, N_CV_FOLDS + 1):

        fit_mask = folds != fold

        eval_mask = folds == fold

        fit_groups = set(
            groups[fit_mask]
        )

        eval_groups = set(
            groups[eval_mask]
        )

        overlap = len(
            fit_groups.intersection(eval_groups)
        )

        check(
            f"Fold {fold}: zero group leakage",
            overlap == 0
        )

        check(
            f"Fold {fold}: both fitting classes",
            set(y[fit_mask]) == {0, 1}
        )

        check(
            f"Fold {fold}: both evaluation classes",
            set(y[eval_mask]) == {0, 1}
        )

        assignments[eval_mask] += 1

        fold_rows.append({

            "fold": fold,

            "fit_records": int(fit_mask.sum()),

            "evaluation_records": int(eval_mask.sum()),

            "fit_groups": len(fit_groups),

            "evaluation_groups": len(eval_groups),

            "fit_wrong": int(
                np.sum(fit_mask & (y == 0))
            ),

            "fit_right": int(
                np.sum(fit_mask & (y == 1))
            ),

            "evaluation_wrong": int(
                np.sum(eval_mask & (y == 0))
            ),

            "evaluation_right": int(
                np.sum(eval_mask & (y == 1))
            ),

            "group_leakage": overlap

        })

        for asana in SUPPORTED_ASANAS:

            asana_mask = asana_names == asana

            local_fit = fit_mask & asana_mask

            local_eval = eval_mask & asana_mask

            fit_wrong = int(
                np.sum(local_fit & (y == 0))
            )

            fit_right = int(
                np.sum(local_fit & (y == 1))
            )

            eval_wrong = int(
                np.sum(local_eval & (y == 0))
            )

            eval_right = int(
                np.sum(local_eval & (y == 1))
            )

            asana_fold_rows.append({

                "asana_name": asana,

                "fold": fold,

                "fit_wrong": fit_wrong,

                "fit_right": fit_right,

                "evaluation_wrong": eval_wrong,

                "evaluation_right": eval_right,

                "both_classes_in_fit":
                    fit_wrong > 0 and fit_right > 0,

                "both_classes_in_evaluation":
                    eval_wrong > 0 and eval_right > 0

            })

    check(
        "Every training record evaluated exactly once",
        np.all(assignments == 1)
    )

    class_rows = []

    for asana in SUPPORTED_ASANAS:

        mask = asana_names == asana

        wrong = int(
            np.sum(mask & (y == 0))
        )

        right = int(
            np.sum(mask & (y == 1))
        )

        check(
            f"{asana}: both correctness classes available",
            wrong > 0 and right > 0
        )

        class_rows.append({

            "asana_name": asana,

            "wrong_records": wrong,

            "right_records": right,

            "total_records": wrong + right,

            "similarity_groups": len(
                np.unique(groups[mask])
            ),

            "zero_feature_records": int(
                np.sum(mask & (available == 0))
            ),

            "mean_available_features": float(
                available[mask].mean()
            ),

            "class_imbalance_ratio":
                max(wrong, right) / min(wrong, right)

        })

    class_frame = pd.DataFrame(
        class_rows
    )

    fold_frame = pd.DataFrame(
        fold_rows
    )

    asana_fold_frame = pd.DataFrame(
        asana_fold_rows
    )

    check(
        "Correctness class accounting complete",
        int(class_frame["total_records"].sum())
        == EXPECTED_TRAINING_RECORDS
    )

    check(
        "Complete per-asana fold diagnostics",
        len(asana_fold_frame)
        == len(SUPPORTED_ASANAS) * N_CV_FOLDS
    )

    # A missing class in a local fold is recorded rather
    # than silently changing frozen CV assignments.

    local_fold_coverage = bool(

        asana_fold_frame["both_classes_in_fit"].all()

        and

        asana_fold_frame["both_classes_in_evaluation"].all()

    )

    return {

        "class_distribution": class_frame,

        "fold_distribution": fold_frame,

        "asana_fold_distribution": asana_fold_frame,

        "local_fold_class_coverage_complete":
            local_fold_coverage,

        "training_records": len(y),

        "training_groups": len(np.unique(groups)),

        "zero_feature_records": zero_records,

        "gate_eligible_records": int(
            np.sum(available >= MINIMUM_AVAILABLE_FEATURES)
        ),

        "available_geometric_values": int(
            masks.sum()
        ),

        "missing_geometric_values": int(
            masks.size - masks.sum()
        ),

        "availability_percentage": float(
            masks.mean() * 100
        )

    }


# ============================================================
# VERIFY EXPERIMENT REGISTRY
# ============================================================

def verify_experiments():

    pipelines = get_candidate_pipeline_registry()

    identifiers = [
        item["experiment_id"]
        for item in EXPERIMENTS
    ]

    check(
        "Unique correctness experiment identifiers",
        len(identifiers) == len(set(identifiers))
    )

    check(
        "Fifteen planned global experiments",
        len(EXPERIMENTS) == 15
    )

    check(
        "Seven classifier registry entries",
        len(CLASSIFIER_REGISTRY) == 7
    )

    rows = []

    for item in EXPERIMENTS:

        experiment_id = item["experiment_id"]

        family = item["family"]

        pipeline_id = item["pipeline_id"]

        check(
            f"{experiment_id}: valid classifier",
            family in CLASSIFIER_REGISTRY
        )

        check(
            f"{experiment_id}: valid pipeline",
            pipeline_id in pipelines
        )

        pipeline = pipelines[pipeline_id]

        native_nan = pipeline[
            "requires_native_nan_support"
        ]

        check(
            f"{experiment_id}: compatible missing-value strategy",
            not native_nan
            or CLASSIFIER_REGISTRY[family]["native_nan_support"]
        )

        check(
            f"{experiment_id}: frozen fold count",
            item["cv_folds"] == N_CV_FOLDS
        )

        check(
            f"{experiment_id}: controlled imbalance strategy",
            item["imbalance_strategy"]
            in {"none", "balanced_weights"}
        )

        rows.append({

            "experiment_id": experiment_id,

            "phase": item["phase"],

            "family": family,

            "classifier_name":
                CLASSIFIER_REGISTRY[family]["name"],

            "pipeline_id": pipeline_id,

            "imbalance_strategy":
                item["imbalance_strategy"],

            "diagnostic_only":
                item["diagnostic_only"],

            "eligible_for_selection":
                not item["diagnostic_only"],

            "scope": item["scope"],

            "cv_folds": item["cv_folds"],

            "expected_classifier_fits":
                item["expected_classifier_fits"],

            "parameters_json": json.dumps(
                item["parameters"],
                sort_keys=True
            )

        })

    frame = pd.DataFrame(rows)

    check(
        "Two diagnostic-only experiments",
        int(frame["diagnostic_only"].sum()) == 2
    )

    check(
        "Thirteen eligible global experiments",
        int(frame["eligible_for_selection"].sum()) == 13
    )

    check(
        "Forty-five planned global CV fits",
        int(frame["expected_classifier_fits"].sum()) == 45
    )

    check(
        "Maximum two computational workers",
        N_JOBS == 2
    )

    return frame


# ============================================================
# MAIN CONFIGURATION WORKFLOW
# ============================================================

def main():

    print("=" * 75)

    print(
        "PHASE 11.1: CORRECTNESS TRAINING CONFIGURATION"
    )

    print("=" * 75)

    require(
        not SUMMARY_PATH.exists(),
        "Phase 11.1 already completed. "
        "Completed artifacts will not be overwritten."
    )

    for directory in [

        CONFIG_DIR,

        REPORT_DIR,

        MODEL_DIR,

        FIGURE_DIR

    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    previous, handover, policy, protected = (
        verify_previous_phase()
    )

    previous_checks = len(CHECKS)

    print("\nLOADING FROZEN CORRECTNESS TRAINING DATA")

    loader = ModelReadyDatasetLoader(
        verify_integrity=True,
        require_registry=True
    )

    dataset_info = verify_training_dataset(
        loader
    )

    print("\nVERIFYING CONTROLLED EXPERIMENT REGISTRY")

    experiment_frame = verify_experiments()

    configuration = get_experiment_configuration()

    configuration[
        "local_fold_class_coverage_complete"
    ] = dataset_info[
        "local_fold_class_coverage_complete"
    ]

    configuration[
        "source_phase10_summary_sha256"
    ] = sha256_file(
        ASANA_COMPLETION_SUMMARY
    )

    configuration[
        "source_correctness_policy_sha256"
    ] = sha256_file(
        CORRECTNESS_POLICY
    )

    # Protect the exact training inputs and frozen folds.

    training_dir = (

        PROJECT_ROOT

        / "data/model_preparation/separated"

        / TASK_NAME

        / "train"

    )

    training_files = [

        training_dir / "X.npy",

        training_dir / "y.csv",

        training_dir / "groups.csv",

        training_dir / "metadata.csv",

        PROJECT_ROOT
        / "data/model_preparation/cross_validation"
        / "correctness_fold_assignments.csv"

    ]

    for path in training_files:

        check(
            f"Frozen input exists: {relative_path(path)}",
            path.is_file()
        )

        merge_registry(

            protected,

            {
                relative_path(path):
                    sha256_file(path)
            }

        )

    source_paths = [

        PROJECT_ROOT
        / "src/correctness_training_config.py",

        PROJECT_ROOT
        / "src/configure_correctness_training.py",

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
        protected,
        source_registry
    )

    check(
        "Protected artifacts unchanged before report generation",
        verify_registry(protected) == len(protected)
    )

    print("\nGENERATING CONFIGURATION REPORTS")

    output_registry = {}

    classifier_frame = pd.DataFrame([

        {
            "family": family,
            **specification
        }

        for family, specification
        in CLASSIFIER_REGISTRY.items()

    ])

    reports = {

        "correctness_classifier_registry.csv":
            classifier_frame,

        "correctness_experiment_plan.csv":
            experiment_frame,

        "correctness_training_class_distribution.csv":
            dataset_info["class_distribution"],

        "correctness_training_fold_distribution.csv":
            dataset_info["fold_distribution"],

        "correctness_asana_fold_distribution.csv":
            dataset_info["asana_fold_distribution"]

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

    write_json(
        CONFIG_PATH,
        configuration
    )

    output_registry[
        relative_path(CONFIG_PATH)
    ] = sha256_file(
        CONFIG_PATH
    )

    check(
        "Experiment configuration saved",
        CONFIG_PATH.is_file()
    )

    check(
        "No reported fold group leakage",
        dataset_info["fold_distribution"]
        ["group_leakage"].eq(0).all()
    )

    check(
        "Protected artifacts unchanged after configuration",
        verify_registry(protected) == len(protected)
    )

    integrity_path = (

        REPORT_DIR

        / "correctness_training_integrity_checks.csv"

    )

    save_csv(
        integrity_path,
        pd.DataFrame(CHECKS)
    )

    output_registry[
        relative_path(integrity_path)
    ] = sha256_file(
        integrity_path
    )

    handover_payload = {

        "source_phase": "11.1",

        "destination_phase": "11.2",

        "task": TASK_NAME,

        "class_names": CLASS_NAMES,

        "target_encoding": TARGET_ENCODING,

        "supported_asanas": SUPPORTED_ASANAS,

        "reference_only_asanas": REFERENCE_ONLY_ASANAS,

        "training_records": EXPECTED_TRAINING_RECORDS,

        "validation_records_reserved":
            EXPECTED_VALIDATION_RECORDS,

        "test_records_reserved":
            EXPECTED_TEST_RECORDS,

        "training_groups": EXPECTED_TRAINING_GROUPS,

        "cv_folds": N_CV_FOLDS,

        "raw_predictors": N_RAW_PREDICTORS,

        "minimum_available_features":
            MINIMUM_AVAILABLE_FEATURES,

        "configuration_path":
            relative_path(CONFIG_PATH),

        "configuration_sha256":
            sha256_file(CONFIG_PATH),

        "experiment_registry": EXPERIMENTS,

        "evaluation_policy": EVALUATION_POLICY,

        "computational_policy": COMPUTATIONAL_POLICY,

        "local_fold_class_coverage_complete":
            dataset_info[
                "local_fold_class_coverage_complete"
            ],

        "protected_artifact_sha256": protected,

        "source_code_sha256": source_registry,

        "configuration_report_sha256":
            dict(output_registry),

        "asana_candidate_id":
            previous["selected_candidate_id"],

        "asana_model_path":
            previous["model_path"],

        "asana_model_sha256":
            previous["model_sha256"],

        "test_model_selection_allowed": False,

        "correctness_models_trained": 0,

        "training_configuration_completed": True,

        "ready_for_phase_11_2": True

    }

    write_json(
        HANDOVER_PATH,
        handover_payload
    )

    output_registry[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(
        HANDOVER_PATH
    )

    summary = {

        "phase": "11.1",

        "phase_name":
            "Correctness Training Configuration",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "previous_phase_checks_passed":
            previous_checks,

        "integrity_checks_total":
            len(CHECKS),

        "integrity_checks_passed":
            sum(
                item["status"] == "PASS"
                for item in CHECKS
            ),

        "training_records":
            EXPECTED_TRAINING_RECORDS,

        "validation_records_reserved":
            EXPECTED_VALIDATION_RECORDS,

        "test_records_reserved":
            EXPECTED_TEST_RECORDS,

        "training_right_records":
            EXPECTED_RIGHT_RECORDS,

        "training_wrong_records":
            EXPECTED_WRONG_RECORDS,

        "training_class_imbalance_ratio":
            EXPECTED_RIGHT_RECORDS
            / EXPECTED_WRONG_RECORDS,

        "training_similarity_groups":
            EXPECTED_TRAINING_GROUPS,

        "correctness_classes": N_CLASSES,

        "supported_correctness_asanas":
            len(SUPPORTED_ASANAS),

        "reference_only_asanas":
            len(REFERENCE_ONLY_ASANAS),

        "raw_predictors": N_RAW_PREDICTORS,

        "geometric_features": N_GEOMETRIC_FEATURES,

        "availability_masks": N_AVAILABILITY_MASKS,

        "available_geometric_values":
            dataset_info["available_geometric_values"],

        "missing_geometric_values":
            dataset_info["missing_geometric_values"],

        "availability_percentage":
            dataset_info["availability_percentage"],

        "zero_feature_training_records":
            dataset_info["zero_feature_records"],

        "gate_eligible_training_records":
            dataset_info["gate_eligible_records"],

        "cv_folds": N_CV_FOLDS,

        "group_leakage": 0,

        "frozen_cv_assignments_preserved": True,

        "local_fold_class_coverage_complete":
            dataset_info[
                "local_fold_class_coverage_complete"
            ],

        "classifier_registry_entries":
            len(CLASSIFIER_REGISTRY),

        "planned_global_experiments":
            len(EXPERIMENTS),

        "diagnostic_only_experiments": 2,

        "eligible_global_experiments": 13,

        "planned_global_cv_fits": 45,

        "additional_conditioned_fits_deferred": True,

        "classifier_fits": 0,

        "preprocessing_fits": 0,

        "models_trained": 0,

        "maximum_parallel_workers": N_JOBS,

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "primary_records_removed": 0,

        "protected_artifacts_verified":
            len(protected),

        "protected_artifacts_unchanged": True,

        "csv_reports_generated": 6,

        "json_reports_generated": 3,

        "source_code_sha256": source_registry,

        "output_report_sha256": output_registry,

        "training_configuration_completed": True,

        "ready_for_phase_11_2": True

    }

    # Completion marker is deliberately written last.

    write_json(
        SUMMARY_PATH,
        summary
    )

    print("\n" + "=" * 75)

    print("PHASE 11.1 COMPLETED SUCCESSFULLY")

    print("=" * 75)

    for key, value in summary.items():

        if not isinstance(value, dict):

            print(f"{key}: {value}")

    print("\nConfiguration:", CONFIG_PATH)

    print("Summary:", SUMMARY_PATH)

    print("Handover:", HANDOVER_PATH)

    print("\nREADY FOR PHASE 11.2")


if __name__ == "__main__":

    main()
