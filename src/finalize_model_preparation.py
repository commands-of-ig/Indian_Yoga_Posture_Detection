
"""
Phase 9.14 - Model Preparation Completion
and Model Training Handover.

Verify historical artifacts, frozen policies,
training dataset readiness and test protection.

No machine learning classifier is trained.
No original dataset is modified.
"""

import json
import hashlib
import platform
from pathlib import Path

from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError

import numpy as np
import pandas as pd

from config import PROJECT_ROOT, REPORTS_DIR, DATA_DIR

from frozen_feature_schema import FrozenFeatureSchema

from frozen_model_preparation_policy import (
    FrozenModelPreparationPolicy
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42

FREEZE_SUMMARY_PATH = (
    REPORTS_DIR
    / "model_preparation_policy_freeze_summary.json"
)

FREEZE_HANDOVER_PATH = (
    REPORTS_DIR
    / "model_preparation_freeze_handover.json"
)

COMPLETION_SUMMARY_PATH = (
    REPORTS_DIR
    / "model_preparation_completion_summary.json"
)

COMPLETION_REPORT_PATH = (
    REPORTS_DIR
    / "model_preparation_completion_report.md"
)

CHECKS_PATH = (
    REPORTS_DIR
    / "model_preparation_completion_checks.csv"
)

INVENTORY_PATH = (
    REPORTS_DIR
    / "model_preparation_artifact_inventory.csv"
)

HISTORY_PATH = (
    REPORTS_DIR
    / "model_preparation_phase_history.csv"
)

TRAINING_HANDOVER_PATH = (
    REPORTS_DIR
    / "model_training_handover.json"
)

SEPARATED_DATA_DIR = (
    DATA_DIR
    / "model_preparation"
    / "separated"
)

PRIMARY_TASKS = [
    "asana",
    "supervised_correctness"
]

EXPECTED_SPLIT_COUNTS = {
    "asana": {
        "train": 4515,
        "validation": 975,
        "test": 939
    },
    "supervised_correctness": {
        "train": 4416,
        "validation": 955,
        "test": 915
    }
}

PHASE_NAMES = {
    "9.1": "Model preparation handover and input verification",
    "9.2": "Predictor and target variable separation",
    "9.3": "Missing value and zero-feature record analysis",
    "9.4": "Missing value handling strategies",
    "9.5": "Feature scaling and standardization",
    "9.6": "Feature importance and relevance analysis",
    "9.7": "Feature redundancy and selection strategies",
    "9.8": "Class imbalance handling",
    "9.9": "Group-aware cross-validation configuration",
    "9.10": "Machine learning preprocessing pipelines",
    "9.11": "Model-ready dataset preparation",
    "9.12": "Data leakage and preprocessing validation",
    "9.13": "Final model preparation policy freezing"
}


# ============================================================
# 2. UTILITY FUNCTIONS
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
        f"Completion check failed: {name}"
    )

    print(f"[PASS] {name}")


def save_csv(path, frame):

    require(
        len(frame) > 0,
        f"Empty report: {path.name}"
    )

    frame.to_csv(path, index=False)

    restored = pd.read_csv(path)

    require(
        len(restored) == len(frame)
        and list(restored.columns) == list(frame.columns),
        f"CSV serialization failure: {path.name}"
    )

    return sha256_file(path)


# ============================================================
# 3. VERIFY PHASE 9.13
# ============================================================

def verify_freeze_phase(rows):

    summary = read_json(FREEZE_SUMMARY_PATH)

    handover = read_json(FREEZE_HANDOVER_PATH)

    checks = {
        "correct_source_phase":
            summary["phase"] == "9.13",

        "policy_status_frozen":
            summary["policy_status"] == "frozen",

        "policy_checks_complete":
            summary["policy_checks_passed"]
            == summary["policy_checks_total"] > 0,

        "primary_records_preserved":
            summary["primary_records_preserved"] == 6920,

        "correct_geometric_feature_count":
            summary["geometric_features"] == 125,

        "correct_availability_mask_count":
            summary["availability_masks"] == 125,

        "correct_raw_predictor_count":
            summary["raw_predictors"] == 250,

        "candidate_pipelines_complete":
            summary["candidate_pipelines"] == 12,

        "imbalance_strategies_complete":
            summary["candidate_imbalance_strategies"] == 3,

        "primary_cv_scopes_complete":
            summary["primary_cv_scopes"] == 10,

        "asana_classes_complete":
            summary["asana_classes"] == 10,

        "correctness_asanas_complete":
            summary["supported_correctness_asanas"] == 8,

        "reference_only_asanas_complete":
            summary["reference_only_asanas"] == 2,

        "predictor_policy_frozen":
            summary["predictor_policy_frozen"],

        "preprocessing_policy_frozen":
            summary["preprocessing_candidate_policy_frozen"],

        "feature_selection_policy_frozen":
            summary["feature_selection_policy_frozen"],

        "imbalance_policy_frozen":
            summary["imbalance_candidate_policy_frozen"],

        "cross_validation_policy_frozen":
            summary["cross_validation_policy_frozen"],

        "target_encoding_policy_frozen":
            summary["target_encoding_policy_frozen"],

        "evaluation_policy_frozen":
            summary["evaluation_policy_frozen"],

        "test_protection_policy_frozen":
            summary["test_protection_policy_frozen"],

        "zero_feature_abstention_frozen":
            summary["zero_feature_abstention_policy_frozen"],

        "minimum_inference_gate_correct":
            summary["minimum_available_features"] == 1,

        "macro_f1_primary_metric":
            summary["primary_selection_metric"] == "macro_f1",

        "balanced_accuracy_secondary_metric":
            summary["secondary_selection_metric"]
            == "balanced_accuracy",

        "no_final_model_selected":
            not summary["final_model_selected"],

        "no_final_pipeline_selected":
            not summary["final_pipeline_selected"],

        "no_final_feature_subset_selected":
            not summary["final_feature_subset_selected"],

        "no_final_imbalance_strategy_selected":
            not summary["final_imbalance_strategy_selected"],

        "no_final_preprocessing_parameters_fitted":
            not summary["final_preprocessing_parameters_fitted"],

        "no_final_hyperparameters_selected":
            not summary["final_hyperparameters_selected"],

        "no_test_based_model_selection":
            not summary["test_used_for_model_selection"],

        "no_test_based_threshold_tuning":
            not summary["test_used_for_threshold_tuning"],

        "protected_artifacts_unchanged":
            summary["protected_artifacts_unchanged"],

        "frozen_implementations_unchanged":
            summary["frozen_implementations_unchanged"],

        "no_primary_records_removed":
            summary["primary_records_removed"] == 0,

        "no_classifiers_trained":
            summary["models_trained"] == 0,

        "policy_loader_validated":
            summary["policy_loader_validation_passed"],

        "policy_freezing_completed":
            summary["model_preparation_policy_frozen"],

        "previous_phase_ready":
            summary["ready_for_phase_9_14"],

        "handover_destination_correct":
            handover["destination_phase"] == "9.14",

        "handover_ready":
            handover["ready_for_phase_9_14"],

        "handover_policy_hash_matches":
            handover["policy_sha256"]
            == summary["policy_sha256"]
    }

    for name, passed in checks.items():

        record_check(
            rows,
            "phase_9_13",
            name,
            passed
        )

    return summary, handover


# ============================================================
# 4. BUILD COMPLETE PROTECTED ARTIFACT REGISTRY
# ============================================================

def build_registry(summary, handover, loader):

    registry = {}

    def register(name, expected):

        if name in registry:

            require(
                registry[name] == expected,
                f"Conflicting historical hash: {name}"
            )

        registry[name] = expected

    for source in [
        loader.policy["protected_artifact_sha256"],
        handover["protected_artifact_sha256"],
        handover["freeze_report_sha256"],
        summary["output_report_sha256"]
    ]:

        for name, expected in source.items():

            register(name, expected)

    for path_key, hash_key in [
        ("policy_path", "policy_sha256"),
        ("policy_loader_module", "policy_loader_sha256"),
        ("dataset_registry_path", "dataset_registry_sha256"),
        ("target_encoding_path", "target_encoding_sha256")
    ]:

        register(
            handover[path_key],
            handover[hash_key]
        )

    # Establish current integrity baselines for
    # the immediately preceding summary and this script.

    for path in [
        FREEZE_SUMMARY_PATH,
        FREEZE_HANDOVER_PATH,
        PROJECT_ROOT
        / "src"
        / "finalize_model_preparation.py"
    ]:

        register(
            relative_path(path),
            sha256_file(path)
        )

    return registry


def verify_registry(registry):

    rows = []

    for name, expected in sorted(registry.items()):

        path = PROJECT_ROOT / name

        actual = sha256_file(path)

        require(
            actual == expected,
            f"Protected artifact changed: {name}"
        )

        rows.append({
            "artifact_path": name,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "size_bytes": path.stat().st_size,
            "extension": path.suffix,
            "verification_passed": True
        })

    return pd.DataFrame(rows)


# ============================================================
# 5. VERIFY ALL HISTORICAL PHASE SUMMARIES
# ============================================================

def verify_phase_history(registry, rows):

    history = []

    summaries = {}

    # Discover summaries using protected JSON artifacts.
    # Avoid assuming unverified intermediate filenames.

    for name in registry:

        path = PROJECT_ROOT / name

        if path.suffix.lower() != ".json":

            continue

        if "summary" not in path.stem.lower():

            continue

        if path.parent != REPORTS_DIR:

            continue

        content = read_json(path)

        if not isinstance(content, dict):

            continue

        phase = str(content.get("phase", ""))

        if phase not in PHASE_NAMES:

            continue

        require(
            phase not in summaries,
            f"Multiple protected summaries found for {phase}"
        )

        summaries[phase] = (
            path,
            content
        )

    for phase, phase_name in PHASE_NAMES.items():

        require(
            phase in summaries,
            f"Protected historical summary missing: {phase}"
        )

        path, content = summaries[phase]

        # Verify every reported output hash where available.

        output_hashes = {}

        for key in [
            "output_report_sha256",
            "output_file_sha256"
        ]:

            values = content.get(key, {})

            if isinstance(values, dict):

                output_hashes.update(values)

        for name, expected in output_hashes.items():

            require(
                sha256_file(PROJECT_ROOT / name)
                == expected,
                f"Historical report changed: {name}"
            )

        # Reconcile available paired check counters.

        paired_checks = 0

        for key, value in content.items():

            if not key.endswith("_passed"):

                continue

            if type(value) is not int:

                continue

            total_key = (
                key[:-len("_passed")] + "_total"
            )

            if total_key in content:

                total = content[total_key]

                if type(total) is int:

                    require(
                        value == total,
                        f"Historical check failure: "
                        f"{phase} / {key}"
                    )

                    paired_checks += 1

        # Verify important historical safety flags
        # whenever those fields are present.

        for key in [
            "test_used_for_model_selection",
            "test_used_for_feature_selection",
            "test_used_for_threshold_tuning"
        ]:

            if key in content:

                require(
                    content[key] is False,
                    f"Test protection violation: {phase}/{key}"
                )

        if "models_trained" in content:

            require(
                content["models_trained"] == 0,
                f"Unexpected classifier training: {phase}"
            )

        if "primary_records_removed" in content:

            require(
                content["primary_records_removed"] == 0,
                f"Unexpected primary record removal: {phase}"
            )

        history.append({
            "phase": phase,
            "phase_name": phase_name,
            "summary_path": relative_path(path),
            "summary_sha256": sha256_file(path),
            "paired_check_counters_verified": paired_checks,
            "output_hashes_verified": len(output_hashes),
            "summary_integrity_verified": True
        })

        print(
            f"[PASS] Historical summary: "
            f"Phase {phase}"
        )

    record_check(
        rows,
        "phase_history",
        "all_thirteen_historical_summaries_verified",
        len(history) == 13
    )

    return pd.DataFrame(history)


# ============================================================
# 6. VERIFY FROZEN POLICY AND INTERFACES
# ============================================================

def verify_policy_interfaces(
    loader,
    handover,
    rows
):

    policy = loader.policy

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    checks = {
        "frozen_feature_order_preserved":
            loader.predictor_names
            == list(schema.predictor_names),

        "geometric_features_complete":
            len(loader.feature_indices) == 125,

        "availability_masks_complete":
            len(loader.mask_indices) == 125,

        "raw_predictor_indices_complete":
            set(loader.feature_indices)
            | set(loader.mask_indices)
            == set(range(250)),

        "predictor_indices_disjoint":
            set(loader.feature_indices)
            .isdisjoint(loader.mask_indices),

        "candidate_pipeline_ids_preserved":
            set(loader.pipeline_ids)
            == set(handover["candidate_pipeline_ids"]),

        "candidate_imbalance_strategies_preserved":
            set(loader.imbalance_strategies)
            == set(
                handover["candidate_imbalance_strategies"]
            ),

        "formal_cv_configuration_preserved":
            loader.cv_fold_counts
            == handover["formal_cv_fold_counts"],

        "asana_class_configuration_preserved":
            set(loader.asana_classes)
            == set(handover["asana_classes"]),

        "correctness_class_configuration_preserved":
            set(loader.supported_correctness_asanas)
            == set(
                handover["supported_correctness_asanas"]
            ),

        "reference_only_configuration_preserved":
            set(loader.reference_only_asanas)
            == {"Sarvangasana", "Viparita Karani"},

        "reference_binary_training_disabled":
            not policy["target_policy"][
                "reference_binary_training_allowed"
            ],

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

        "test_based_model_selection_disabled":
            not policy["test_protection_policy"][
                "allow_test_model_selection"
            ],

        "test_based_threshold_tuning_disabled":
            not policy["test_protection_policy"][
                "allow_test_threshold_tuning"
            ],

        "test_based_preprocessing_fitting_disabled":
            not policy["test_protection_policy"][
                "allow_test_preprocessing_fitting"
            ]
    }

    for name, passed in checks.items():

        record_check(
            rows,
            "frozen_policy",
            name,
            passed
        )

    # Verify the registry and target encoding files.

    registry_path = (
        PROJECT_ROOT
        / handover["dataset_registry_path"]
    )

    encoding_path = (
        PROJECT_ROOT
        / handover["target_encoding_path"]
    )

    record_check(
        rows,
        "model_interfaces",
        "model_ready_registry_hash_verified",
        sha256_file(registry_path)
        == handover["dataset_registry_sha256"]
    )

    record_check(
        rows,
        "model_interfaces",
        "target_encoding_hash_verified",
        sha256_file(encoding_path)
        == handover["target_encoding_sha256"]
    )

    for module in [
        handover["dataset_loader_module"],
        "src/model_preprocessing_pipeline.py",
        "src/feature_extraction_adapter.py",
        "src/frozen_model_preparation_policy.py"
    ]:

        record_check(
            rows,
            "model_interfaces",
            f"module_exists_{Path(module).stem}",
            (PROJECT_ROOT / module).is_file()
        )

    # Confirm the modules can be imported.
    # This does not fit a preprocessing pipeline.

    import model_ready_dataset
    import model_preprocessing_pipeline

    record_check(
        rows,
        "model_interfaces",
        "model_ready_dataset_import_successful",
        model_ready_dataset is not None
    )

    record_check(
        rows,
        "model_interfaces",
        "preprocessing_pipeline_import_successful",
        model_preprocessing_pipeline is not None
    )


# ============================================================
# 7. VERIFY PRIMARY TRAINING DATASETS
# ============================================================

def verify_training_datasets(loader, rows):

    task_summary = {}

    for task in PRIMARY_TASKS:

        print(f"\nVerifying training task: {task}")

        directory = (
            SEPARATED_DATA_DIR
            / task
            / "train"
        )

        X = np.load(
            directory / "X.npy",
            allow_pickle=False
        )

        y = pd.read_csv(
            directory / "y.csv",
            keep_default_na=False
        )

        groups = pd.read_csv(
            directory / "groups.csv",
            keep_default_na=False
        )

        metadata = pd.read_csv(
            directory / "metadata.csv",
            keep_default_na=False
        )

        expected = EXPECTED_SPLIT_COUNTS[
            task
        ]["train"]

        record_check(
            rows,
            "training_data",
            f"{task}_training_shape_correct",
            X.shape == (expected, 250)
        )

        record_check(
            rows,
            "training_data",
            f"{task}_float64_predictors",
            X.dtype == np.float64
        )

        record_check(
            rows,
            "training_data",
            f"{task}_row_counts_aligned",
            len(X)
            == len(y)
            == len(groups)
            == len(metadata)
        )

        for name, frame in [
            ("targets", y),
            ("groups", groups),
            ("metadata", metadata)
        ]:

            record_check(
                rows,
                "training_data",
                f"{task}_{name}_row_indices_aligned",
                np.array_equal(
                    frame["row_index"].to_numpy(),
                    np.arange(expected)
                )
            )

        record_check(
            rows,
            "training_data",
            f"{task}_training_partition_only",
            metadata["split"].eq("train").all()
        )

        record_check(
            rows,
            "training_data",
            f"{task}_unique_image_hashes",
            metadata["sha256"].is_unique
        )

        record_check(
            rows,
            "training_data",
            f"{task}_group_alignment",
            np.array_equal(
                groups["similarity_group_id"]
                .astype(str).to_numpy(),
                metadata["similarity_group_id"]
                .astype(str).to_numpy()
            )
        )

        record_check(
            rows,
            "training_data",
            f"{task}_nonempty_group_identifiers",
            groups["similarity_group_id"]
            .astype(str).str.strip().ne("").all()
        )

        target_column = (
            "asana_name"
            if task == "asana"
            else "correctness"
        )

        record_check(
            rows,
            "training_data",
            f"{task}_target_alignment",
            np.array_equal(
                y["target"].astype(str).to_numpy(),
                metadata[target_column]
                .astype(str).to_numpy()
            )
        )

        loader.validate_raw_predictors(X)

        record_check(
            rows,
            "training_data",
            f"{task}_geometry_mask_integrity",
            True
        )

        counts = loader.available_feature_counts(X)

        eligible = (
            loader.minimum_inference_eligibility(X)
        )

        class_counts = (
            y["target"].value_counts().sort_index()
        )

        if task == "asana":

            expected_classes = set(
                loader.asana_classes
            )

        else:

            expected_classes = {"Right", "Wrong"}

            record_check(
                rows,
                "training_data",
                "correctness_supported_asanas_only",
                set(metadata["asana_name"])
                == set(
                    loader.supported_correctness_asanas
                )
            )

            for asana in loader.supported_correctness_asanas:

                subset = metadata[
                    metadata["asana_name"] == asana
                ]

                record_check(
                    rows,
                    "training_data",
                    f"binary_labels_present_{asana}",
                    set(subset["correctness"])
                    == {"Right", "Wrong"}
                )

        record_check(
            rows,
            "training_data",
            f"{task}_target_class_coverage",
            set(class_counts.index)
            == expected_classes
        )

        record_check(
            rows,
            "training_data",
            f"{task}_zero_feature_gate_correct",
            np.array_equal(
                eligible,
                counts > 0
            )
        )

        available = int(counts.sum())

        possible = len(X) * 125

        task_summary[task] = {
            "split_distribution":
                EXPECTED_SPLIT_COUNTS[task],

            "training_records":
                int(len(X)),

            "raw_predictors":
                int(X.shape[1]),

            "target_classes":
                int(len(class_counts)),

            "class_distribution": {
                str(label): int(count)
                for label, count
                in class_counts.items()
            },

            "unique_training_groups":
                int(
                    groups["similarity_group_id"]
                    .nunique()
                ),

            "available_measurements":
                available,

            "missing_measurements":
                int(possible - available),

            "feature_availability_percentage":
                float(available / possible * 100),

            "zero_feature_records":
                int((counts == 0).sum()),

            "complete_feature_records":
                int((counts == 125).sum()),

            "minimum_gate_eligible_records":
                int(eligible.sum()),

            "class_imbalance_ratio":
                float(
                    class_counts.max()
                    / class_counts.min()
                ),

            "training_dataset_verified":
                True
        }

    return task_summary


# ============================================================
# 8. SYNTHETIC INFERENCE VALIDATION
# ============================================================

def verify_inference_policy(loader, rows):

    X = np.zeros(
        (4, 250),
        dtype=np.float64
    )

    X[:, loader.feature_indices] = np.nan

    expected_counts = [
        0,
        1,
        75,
        125
    ]

    for row, count in enumerate(expected_counts):

        X[
            row,
            loader.feature_indices[:count]
        ] = 30.0

        X[
            row,
            loader.mask_indices[:count]
        ] = 1

    record_check(
        rows,
        "inference",
        "synthetic_available_feature_counts",
        np.array_equal(
            loader.available_feature_counts(X),
            expected_counts
        )
    )

    record_check(
        rows,
        "inference",
        "zero_feature_abstention_verified",
        np.array_equal(
            loader.minimum_inference_eligibility(X),
            [False, True, True, True]
        )
    )

    invalid_X = X.copy()

    invalid_X[
        0,
        loader.feature_indices[0]
    ] = 10.0

    rejected = False

    try:

        loader.validate_raw_predictors(invalid_X)

    except RuntimeError:

        rejected = True

    record_check(
        rows,
        "inference",
        "inconsistent_geometry_mask_rejected",
        rejected
    )

    for asana in loader.reference_only_asanas:

        rejected = False

        try:

            loader.validate_correctness_asana(asana)

        except RuntimeError:

            rejected = True

        record_check(
            rows,
            "inference",
            f"unsupported_binary_classifier_rejected_{asana}",
            rejected
        )


# ============================================================
# 9. SOFTWARE ENVIRONMENT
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
# 10. GENERATE TECHNICAL COMPLETION REPORT
# ============================================================

def build_completion_report(
    loader,
    history,
    inventory,
    checks,
    task_summary
):

    lines = [
        "# Phase 9 - Model Preparation Completion Report",
        "",
        "## Project",
        "",
        "Indian Yoga Posture Detection to Improve Human "
        "Health Using Machine Learning and Data Science",
        "",
        "## Completion Status",
        "",
        f"- Historical summaries verified: {len(history)}/13",
        f"- Mandatory completion checks: {len(checks)}",
        f"- Protected artifacts verified: {len(inventory)}",
        "- Geometric features: 125",
        "- Availability masks: 125",
        "- Raw candidate predictors: 250",
        "- Primary feature records preserved: 6920",
        "- Candidate preprocessing pipelines: 12",
        "- Candidate imbalance strategies: 3",
        "- Primary model CV scopes: 10",
        "",
        "## Historical Subphases",
        "",
        "| Phase | Description | Integrity |",
        "|---|---|---|"
    ]

    for row in history.itertuples(index=False):

        lines.append(
            f"| {row.phase} | "
            f"{row.phase_name} | Verified |"
        )

    lines.extend([
        "",
        "## Primary Model Datasets",
        "",
        "| Task | Train | Validation | Test |",
        "|---|---:|---:|---:|"
    ])

    for task, details in task_summary.items():

        split = details["split_distribution"]

        lines.append(
            f"| {task} | "
            f"{split['train']} | "
            f"{split['validation']} | "
            f"{split['test']} |"
        )

    lines.extend([
        "",
        "## Training Feature Availability",
        "",
        "| Task | Availability | Zero-feature records |",
        "|---|---:|---:|"
    ])

    for task, details in task_summary.items():

        lines.append(
            f"| {task} | "
            f"{details['feature_availability_percentage']:.4f}% | "
            f"{details['zero_feature_records']} |"
        )

    lines.extend([
        "",
        "## Frozen Experimental Policies",
        "",
        "- Fit preprocessing inside each CV fitting fold.",
        "- Fit feature selection inside fitting folds only.",
        "- Apply imbalance handling to fitting records only.",
        "- Preserve availability masks and original datasets.",
        "- Preserve original group-aware fold assignments.",
        "- Use Macro F1 as the primary ranking metric.",
        "- Use balanced accuracy as the secondary metric.",
        "- Never use test data for model or threshold selection.",
        "- Abstain when no geometric features are available.",
        "",
        "## Supported Asanas",
        ""
    ])

    for asana in loader.asana_classes:

        support = (
            "Recognition and supervised correctness"
            if asana in loader.supported_correctness_asanas
            else "Recognition; binary correctness unavailable"
        )

        lines.append(
            f"- {asana}: {support}"
        )

    lines.extend([
        "",
        "## Limitations",
        "",
        "- Similarity groups do not guarantee subject independence.",
        "- Independent participant validation remains necessary.",
        "- Landmark detection is not proof of anatomical accuracy.",
        "- Clinical effectiveness has not been established.",
        "- Real-time webcam prediction accuracy is unverified.",
        "- The minimum inference gate is not a reliability guarantee.",
        "- No winning classifier or preprocessing pipeline has "
        "been selected.",
        "",
        "## Training Handover",
        "",
        "Phase 10 may begin controlled asana classifier "
        "experimentation using the frozen preparation policy.",
        "",
        "Final test evaluation remains prohibited until "
        "model and threshold selection are complete.",
        "",
        "No classifier was trained by this completion script."
    ])

    return "\n".join(lines) + "\n"


# ============================================================
# 11. BUILD MODEL TRAINING HANDOVER
# ============================================================

def build_training_handover(
    loader,
    previous_handover,
    task_summary,
    registry,
    output_hashes
):

    return {
        "handover_version": "1.0",

        "source_phase": "9.14",

        "destination_phase": "10",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "random_state": RANDOM_STATE,

        "primary_tasks": PRIMARY_TASKS,

        "primary_feature_records": 6920,

        "geometric_features": 125,

        "availability_masks": 125,

        "raw_predictors": 250,

        "predictor_names":
            list(loader.predictor_names),

        "feature_indices":
            list(loader.feature_indices),

        "mask_indices":
            list(loader.mask_indices),

        "asana_classes":
            list(loader.asana_classes),

        "supported_correctness_asanas":
            list(loader.supported_correctness_asanas),

        "reference_only_asanas":
            list(loader.reference_only_asanas),

        "candidate_pipeline_ids":
            list(loader.pipeline_ids),

        "candidate_imbalance_strategies":
            list(loader.imbalance_strategies),

        "formal_cv_fold_counts":
            loader.cv_fold_counts,

        "policy_path":
            previous_handover["policy_path"],

        "policy_sha256":
            previous_handover["policy_sha256"],

        "policy_loader_module":
            previous_handover["policy_loader_module"],

        "policy_loader_class":
            "FrozenModelPreparationPolicy",

        "policy_loader_sha256":
            previous_handover["policy_loader_sha256"],

        "dataset_loader_module":
            previous_handover["dataset_loader_module"],

        "dataset_registry_path":
            previous_handover["dataset_registry_path"],

        "dataset_registry_sha256":
            previous_handover["dataset_registry_sha256"],

        "target_encoding_path":
            previous_handover["target_encoding_path"],

        "target_encoding_sha256":
            previous_handover["target_encoding_sha256"],

        "preprocessing_pipeline_module":
            "src/model_preprocessing_pipeline.py",

        "feature_extraction_adapter":
            "src/feature_extraction_adapter.py",

        "task_summary":
            task_summary,

        "phase_10_training_configuration": {

            "task": "asana",

            "target_column": "asana_name",

            "number_of_classes": 10,

            "training_records":
                task_summary["asana"]["training_records"],

            "training_data_directory":
                "data/model_preparation/separated/asana/train",

            "recommended_classifier_candidates": [
                "DummyClassifier",
                "LogisticRegression",
                "RandomForestClassifier",
                "ExtraTreesClassifier",
                "SVC",
                "HistGradientBoostingClassifier",
                "XGBClassifier"
            ],

            "classifier_candidates_are_final": False,

            "primary_metric": "macro_f1",

            "secondary_metric": "balanced_accuracy",

            "use_frozen_group_aware_cv": True,

            "compare_on_identical_folds": True,

            "fit_preprocessing_inside_folds": True,

            "fit_feature_selection_inside_folds": True,

            "apply_imbalance_handling_inside_folds": True,

            "evaluate_only_compatible_configurations": True,

            "include_dummy_baseline": True,

            "include_mask_only_baseline": True,

            "include_geometry_only_baseline": True,

            "include_combined_predictor_baseline": True,

            "report_fold_level_metrics": True,

            "report_per_class_metrics": True,

            "report_prediction_coverage": True,

            "use_validation_for_shortlisted_models": True,

            "use_test_for_candidate_comparison": False,

            "final_classifier_selected": False
        },

        "phase_11_training_configuration": {

            "task": "supervised_correctness",

            "target_column": "correctness",

            "conditioning_column": "asana_name",

            "supported_asanas":
                list(loader.supported_correctness_asanas),

            "binary_labels": ["Right", "Wrong"],

            "training_records":
                task_summary[
                    "supervised_correctness"
                ]["training_records"],

            "evaluate_conditioned_correctness": True,

            "evaluate_per_asana_correctness": True,

            "reference_binary_training_allowed": False,

            "primary_metric": "macro_f1",

            "report_wrong_posture_recall": True,

            "report_false_acceptance_rate": True,

            "final_classifier_selected": False
        },

        "inference_policy":
            loader.policy["inference_policy"],

        "evaluation_policy":
            loader.policy["evaluation_policy"],

        "model_selection_policy":
            loader.policy["model_selection_policy"],

        "test_protection_policy":
            loader.policy["test_protection_policy"],

        "protected_artifact_sha256":
            registry,

        "completion_report_sha256":
            output_hashes.copy(),

        "model_preparation_completed": True,

        "model_preparation_policy_frozen": True,

        "final_model_selected": False,

        "final_pipeline_selected": False,

        "final_preprocessing_parameters_fitted": False,

        "final_hyperparameters_selected": False,

        "final_confidence_threshold_selected": False,

        "independent_participant_validation_completed":
            False,

        "clinical_validation_completed": False,

        "models_trained": 0,

        "ready_for_phase_10": True,

        "ready_for_controlled_model_training": True,

        "ready_for_final_test_evaluation": False,

        "ready_for_real_time_posture_feedback": False
    }


# ============================================================
# 12. MAIN IMPLEMENTATION
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 9.14: MODEL PREPARATION COMPLETION")
    print("=" * 70)

    require(
        not COMPLETION_SUMMARY_PATH.exists()
        and not TRAINING_HANDOVER_PATH.exists(),
        "Completion artifacts already exist. "
        "Do not overwrite a successful handover."
    )

    checks = []

    previous, previous_handover = (
        verify_freeze_phase(checks)
    )

    loader = FrozenModelPreparationPolicy(
        verify_artifacts=True
    )

    record_check(
        checks,
        "artifact_integrity",
        "frozen_policy_loader_initialized",
        True
    )

    registry = build_registry(
        previous,
        previous_handover,
        loader
    )

    inventory = verify_registry(registry)

    record_check(
        checks,
        "artifact_integrity",
        "complete_protected_registry_verified",
        inventory["verification_passed"].all()
    )

    history = verify_phase_history(
        registry,
        checks
    )

    verify_policy_interfaces(
        loader,
        previous_handover,
        checks
    )

    task_summary = verify_training_datasets(
        loader,
        checks
    )

    verify_inference_policy(
        loader,
        checks
    )

    environment = get_environment()

    for package in [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "joblib"
    ]:

        record_check(
            checks,
            "software_environment",
            f"required_package_{package}_available",
            environment[package] != "not_installed"
        )

    # Verify that no protected source was modified
    # during the completion process.

    final_inventory = verify_registry(registry)

    record_check(
        checks,
        "artifact_integrity",
        "protected_artifacts_unchanged",
        inventory.equals(final_inventory)
    )

    loader.schema.verify_implementation_files()

    record_check(
        checks,
        "artifact_integrity",
        "frozen_feature_implementations_unchanged",
        True
    )

    check_frame = pd.DataFrame(checks)

    require(
        check_frame["passed"].all(),
        "Mandatory completion checks failed."
    )

    # ========================================================
    # 13. SAVE COMPLETION REPORTS
    # ========================================================

    output_hashes = {}

    for path, frame in {
        CHECKS_PATH: check_frame,
        INVENTORY_PATH: inventory,
        HISTORY_PATH: history
    }.items():

        output_hashes[
            relative_path(path)
        ] = save_csv(path, frame)

    report = build_completion_report(
        loader,
        history,
        inventory,
        check_frame,
        task_summary
    )

    COMPLETION_REPORT_PATH.write_text(
        report,
        encoding="utf-8"
    )

    output_hashes[
        relative_path(COMPLETION_REPORT_PATH)
    ] = sha256_file(COMPLETION_REPORT_PATH)

    # ========================================================
    # 14. GENERATE PHASE 10 HANDOVER
    # ========================================================

    handover = build_training_handover(
        loader,
        previous_handover,
        task_summary,
        registry,
        output_hashes
    )

    write_json(
        TRAINING_HANDOVER_PATH,
        handover
    )

    require(
        read_json(TRAINING_HANDOVER_PATH)
        == handover,
        "Training handover serialization failed."
    )

    output_hashes[
        relative_path(TRAINING_HANDOVER_PATH)
    ] = sha256_file(TRAINING_HANDOVER_PATH)

    # ========================================================
    # 15. FINAL COMPLETION SUMMARY
    # ========================================================

    summary = {
        "phase": "9.14",

        "phase_name":
            "Model Preparation Completion and "
            "Model Training Handover",

        "source_phase": "9.13",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "historical_phase_summaries_verified":
            len(history),

        "historical_subphases_completed": 13,

        "total_phase_9_subphases": 14,

        "completion_checks_total":
            len(check_frame),

        "completion_checks_passed":
            int(check_frame["passed"].sum()),

        "protected_artifacts_verified":
            len(inventory),

        "protected_artifact_total_bytes":
            int(inventory["size_bytes"].sum()),

        "primary_records_preserved": 6920,

        "geometric_features": 125,

        "availability_masks": 125,

        "raw_predictors": 250,

        "primary_tasks": PRIMARY_TASKS,

        "primary_training_datasets_verified": 2,

        "candidate_pipelines": 12,

        "candidate_imbalance_strategies": 3,

        "primary_cv_scopes": 10,

        "formal_cv_fold_counts":
            loader.cv_fold_counts,

        "asana_classes": 10,

        "supported_correctness_asanas": 8,

        "reference_only_asanas": 2,

        "task_summary": task_summary,

        "primary_selection_metric": "macro_f1",

        "secondary_selection_metric":
            "balanced_accuracy",

        "model_preparation_policy_frozen": True,

        "frozen_policy_loader_verified": True,

        "model_ready_registry_hash_verified": True,

        "target_encoding_hash_verified": True,

        "preprocessing_module_import_verified": True,

        "training_predictor_target_alignment_verified":
            True,

        "training_predictor_group_alignment_verified":
            True,

        "training_geometry_mask_integrity_verified":
            True,

        "training_target_class_coverage_verified":
            True,

        "zero_feature_abstention_verified": True,

        "reference_binary_training_disabled": True,

        "original_split_assignments_preserved": True,

        "original_similarity_groups_preserved": True,

        "protected_artifacts_unchanged": True,

        "frozen_implementations_unchanged": True,

        "validation_records_analyzed_by_this_script": 0,

        "test_records_analyzed_by_this_script": 0,

        "validation_test_integrity_checks_only": True,

        "test_used_for_model_selection": False,

        "test_used_for_feature_selection": False,

        "test_used_for_threshold_tuning": False,

        "final_model_selected": False,

        "final_pipeline_selected": False,

        "final_feature_subset_selected": False,

        "final_imbalance_strategy_selected": False,

        "final_hyperparameters_selected": False,

        "final_preprocessing_parameters_fitted": False,

        "final_confidence_threshold_selected": False,

        "primary_records_removed": 0,

        "models_trained": 0,

        "independent_participant_validation_completed":
            False,

        "anatomical_accuracy_established": False,

        "clinical_validation_completed": False,

        "software_environment": environment,

        "csv_reports_generated": 3,

        "technical_completion_report_generated": True,

        "model_training_handover_generated": True,

        "output_report_sha256": output_hashes,

        "model_preparation_completed": True,

        "ready_for_phase_10": True,

        "ready_for_controlled_model_training": True,

        "ready_for_final_test_evaluation": False,

        "ready_for_real_time_posture_feedback": False
    }

    write_json(
        COMPLETION_SUMMARY_PATH,
        summary
    )

    require(
        read_json(COMPLETION_SUMMARY_PATH)
        == summary,
        "Completion summary serialization failed."
    )

    print("\n" + "=" * 70)

    print(json.dumps(summary, indent=4))

    print("=" * 70)
    print("PHASE 9.14 COMPLETED SUCCESSFULLY")
    print("PHASE 9 MODEL PREPARATION COMPLETED")
    print("READY FOR PHASE 10: ASANA MODEL TRAINING")
    print("=" * 70)


if __name__ == "__main__":

    main()
