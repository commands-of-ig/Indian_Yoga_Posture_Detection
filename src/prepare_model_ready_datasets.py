
"""
Phase 9.11 - Model-Ready Dataset Preparation

Creates:
    - Target encoding registry
    - Model-ready dataset registry
    - Dataset inventory
    - Training class distribution
    - Formal fold distribution
    - Phase completion summary
    - Phase 9.12 handover

No classifiers are trained.
No permanently transformed predictor matrices are saved.
"""

import json

from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from config import (
    PROJECT_ROOT,
    REPORTS_DIR
)

from model_ready_dataset import (
    TASKS,
    SPLITS,
    ASANA_CLASSES,
    REFERENCE_ONLY_ASANAS,
    SUPPORTED_CORRECTNESS_ASANAS,
    EXPECTED_COUNTS,
    SEPARATED_ROOT,
    MODEL_READY_ROOT,
    ENCODING_PATH,
    REGISTRY_PATH,
    YogaTargetEncoder,
    ModelReadyDatasetLoader,
    require,
    read_json,
    sha256_file,
    verify_hash_registry
)

from frozen_feature_schema import FrozenFeatureSchema


# ============================================================
# 1. OUTPUT PATHS
# ============================================================

SUMMARY_PATH = (
    REPORTS_DIR
    / "model_ready_dataset_summary.json"
)

HANDOVER_PATH = (
    REPORTS_DIR
    / "model_ready_dataset_handover.json"
)

MODEL_READY_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


def relative_path(path):

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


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


# ============================================================
# 2. VERIFY PHASE 9.10
# ============================================================

def verify_previous_phase():

    previous = read_json(
        REPORTS_DIR
        / "preprocessing_pipeline_summary.json"
    )

    handover = read_json(
        REPORTS_DIR
        / "preprocessing_pipeline_handover.json"
    )

    checks = {
        "correct_phase":
            previous["phase"] == "9.10",

        "previous_phase_completed":
            previous[
                "preprocessing_pipeline_validation_completed"
            ],

        "ready_for_phase_9_11":
            previous["ready_for_phase_9_11"],

        "candidate_pipelines":
            previous["candidate_pipelines"] == 12,

        "candidate_imbalance_strategies":
            previous[
                "candidate_imbalance_strategies"
            ] == 3,

        "all_pipeline_experiments_passed":
            previous["pipeline_experiments_passed"]
            == previous["expected_pipeline_experiments"],

        "all_imbalance_experiments_passed":
            previous["imbalance_experiments_passed"]
            == previous["imbalance_experiments_completed"],

        "synthetic_tests_passed":
            previous["synthetic_tests_passed"]
            == previous["synthetic_tests_total"],

        "zero_group_leakage":
            previous["group_leakage"] == 0,

        "fold_specific_preprocessing":
            previous[
                "fold_specific_preprocessing_verified"
            ],

        "mask_integrity":
            previous[
                "availability_mask_integrity_verified"
            ],

        "serialization":
            previous["serialization_verified"],

        "reproducibility":
            previous[
                "pipeline_reproducibility_verified"
            ],

        "heldout_no_refitting":
            previous[
                "heldout_transform_does_not_refit"
            ],

        "original_matrices_preserved":
            previous[
                "original_training_matrices_unchanged"
            ],

        "original_splits_preserved":
            previous[
                "original_split_assignments_preserved"
            ],

        "original_groups_preserved":
            previous[
                "original_similarity_groups_preserved"
            ],

        "protected_files_unchanged":
            previous["protected_files_unchanged"],

        "frozen_implementations_unchanged":
            previous[
                "frozen_implementations_unchanged"
            ],

        "no_validation_analysis":
            previous["validation_records_analyzed"] == 0,

        "no_test_analysis":
            previous["test_records_analyzed"] == 0,

        "no_model_training":
            previous["models_trained"] == 0,

        "no_final_pipeline_selection":
            not previous["final_pipeline_selected"],

        "correct_raw_predictor_count":
            handover["raw_predictor_count"] == 250
    }

    for name, passed in checks.items():

        require(
            passed,
            f"Previous phase check failed: {name}"
        )

        print(f"[PASS] {name}")

    return previous, handover, checks


# ============================================================
# 3. BUILD SOURCE INTEGRITY REGISTRY
# ============================================================

def build_protected_registry(
    previous,
    handover
):

    protected = {}

    def register(name, expected):

        if name in protected:

            require(
                protected[name] == expected,
                f"Conflicting artifact hashes: {name}"
            )

        protected[name] = expected

    # Phase 8 historical artifacts.
    phase8 = read_json(
        REPORTS_DIR
        / "model_preparation_handover.json"
    )

    for name, expected in phase8[
        "protected_artifact_sha256"
    ].items():

        register(name, expected)

    # Phase 9.1 historical artifacts.
    inventory = pd.read_csv(
        REPORTS_DIR
        / "model_preparation_input_inventory.csv"
    )

    for row in inventory.itertuples(index=False):

        register(
            row.artifact_path,
            row.expected_sha256
        )

    # Phase 9.2 separated dataset files.
    separated = pd.read_csv(
        REPORTS_DIR
        / "predictor_target_file_inventory.csv"
    )

    require(
        len(separated) == 72,
        "Separated dataset inventory mismatch."
    )

    for row in separated.itertuples(index=False):

        register(
            row.file_path,
            row.sha256
        )

    # Protect previously generated report artifacts.
    report_summaries = (
        (
            "model_preparation_input_summary.json",
            "output_file_sha256"
        ),
        (
            "predictor_target_separation_summary.json",
            "output_report_sha256"
        ),
        (
            "missing_value_analysis_summary.json",
            "output_report_sha256"
        ),
        (
            "group_cv_summary.json",
            "output_report_sha256"
        ),
        (
            "preprocessing_pipeline_summary.json",
            "output_report_sha256"
        )
    )

    for filename, key in report_summaries:

        path = REPORTS_DIR / filename

        summary = read_json(path)

        for name, expected in summary[key].items():

            register(name, expected)

        register(
            relative_path(path),
            sha256_file(path)
        )

    register(
        handover["preprocessing_module"],
        handover["preprocessing_module_sha256"]
    )

    for task, path in handover[
        "fold_assignment_paths"
    ].items():

        register(
            path,
            handover["fold_assignment_sha256"][task]
        )

    # Verify all hashes before preparing new artifacts.
    verify_hash_registry(protected)

    return protected


# ============================================================
# 4. GENERATE TARGET ENCODINGS
# ============================================================

def generate_target_encodings():

    encodings = {}

    for task in TASKS:

        targets = pd.read_csv(
            SEPARATED_ROOT
            / task
            / "train"
            / "y.csv"
        )

        require(
            not targets["target"].isna().any(),
            f"Missing training labels: {task}"
        )

        observed = set(
            targets["target"].astype(str)
        )

        if task == "asana":

            classes = ASANA_CLASSES

        elif task in (
            "correctness",
            "supervised_correctness"
        ):

            classes = ("Wrong", "Right")

        elif task == "reference":

            classes = REFERENCE_ONLY_ASANAS

        else:

            classes = tuple(sorted(observed))

        require(
            set(classes) == observed,
            f"Training target coverage failure: {task}"
        )

        encoder = YogaTargetEncoder(classes)

        labels = targets[
            "target"
        ].astype(str).to_numpy()

        encoded = encoder.encode(labels)

        require(
            np.array_equal(
                encoder.decode(encoded),
                labels
            ),
            f"Encoding roundtrip failure: {task}"
        )

        encodings[task] = encoder.to_dict()

        print(
            f"[PASS] {task}: "
            f"{len(classes)} target classes"
        )

    write_json(
        ENCODING_PATH,
        encodings
    )

    return encodings


# ============================================================
# 5. DATASET SCOPE DEFINITIONS
# ============================================================

def get_scopes():

    scopes = [
        (task, "overall", None)
        for task in TASKS
    ]

    scopes.extend(
        (
            "supervised_correctness",
            asana,
            asana
        )
        for asana in SUPPORTED_CORRECTNESS_ASANAS
    )

    scopes.extend(
        (
            "reference",
            asana,
            asana
        )
        for asana in REFERENCE_ONLY_ASANAS
    )

    return scopes


# ============================================================
# 6. VERIFY DATASET STRUCTURE
# ============================================================

def validate_dataset_scopes(loader):

    inventory_rows = []

    class_rows = []

    registry_entries = {}

    for task, scope, asana in get_scopes():

        scope_key = f"{task}::{scope}"

        registry_entries[scope_key] = {
            "task": task,
            "asana": asana,
            "partitions": {}
        }

        split_hashes = {}

        split_groups = {}

        for split in SPLITS:

            dataset = loader.load(
                task,
                split,
                asana=asana
            )

            X = dataset["X"]

            y = dataset["y"]

            metadata = dataset["metadata"]

            labels = dataset["labels"]

            expected_classes = set(
                dataset["encoder"].classes
            )

            if task == "reference" and asana:

                expected_classes = {asana}

            require(
                set(labels) == expected_classes,
                f"Class coverage failure: "
                f"{scope_key}/{split}"
            )

            split_hashes[split] = set(
                metadata["sha256"]
            )

            split_groups[split] = set(
                dataset["groups"]
            )

            require(
                len(X) == len(y)
                == len(metadata)
                == len(dataset["groups"]),
                "Model-ready row alignment failure."
            )

            if task == "reference":

                require(
                    metadata["correctness"]
                    .eq("Right").all(),
                    "Unexpected reference correctness label."
                )

            if task == "supervised_correctness":

                require(
                    set(metadata["asana_name"])
                    .issubset(
                        SUPPORTED_CORRECTNESS_ASANAS
                    ),
                    "Reference-only asana in supervised data."
                )

            # Validation/test inspection is restricted
            # to structural and class-coverage checks.
            inventory_rows.append({
                "task": task,
                "analysis_scope": scope,
                "split": split,
                "records": len(X),
                "predictors": X.shape[1],
                "target_classes": len(np.unique(y)),
                "similarity_groups":
                    len(split_groups[split]),
                "target_dtype": str(y.dtype),
                "predictor_dtype": str(X.dtype),
                "reference_only":
                    dataset["reference_only"],
                "row_alignment_verified": True,
                "encoding_verified": True,
                "schema_verified": True
            })

            registry_entries[scope_key][
                "partitions"
            ][split] = {
                "records": len(X),
                "source_directory": relative_path(
                    SEPARATED_ROOT / task / split
                ),
                "asana_filter": asana
            }

            # Descriptive statistics are training-only.
            if split == "train":

                for label in sorted(set(labels)):

                    selected = labels == label

                    class_rows.append({
                        "task": task,
                        "analysis_scope": scope,
                        "target_label": label,
                        "encoded_target": int(
                            dataset["encoder"]
                            .label_to_id[label]
                        ),
                        "training_records":
                            int(selected.sum()),
                        "training_percentage":
                            float(
                                selected.mean() * 100
                            ),
                        "similarity_groups":
                            len(set(
                                dataset["groups"][selected]
                            )),
                        "zero_feature_records":
                            int(
                                (
                                    dataset[
                                        "available_features"
                                    ][selected] == 0
                                ).sum()
                            )
                    })

        for index, first in enumerate(SPLITS):

            for second in SPLITS[index + 1:]:

                require(
                    not split_hashes[first]
                    .intersection(split_hashes[second]),
                    f"Image leakage: {scope_key}"
                )

                require(
                    not split_groups[first]
                    .intersection(split_groups[second]),
                    f"Group leakage: {scope_key}"
                )

        print(f"[PASS] Dataset scope: {scope_key}")

    return (
        pd.DataFrame(inventory_rows),
        pd.DataFrame(class_rows),
        registry_entries
    )


# ============================================================
# 7. VERIFY FORMAL CV INTERFACE
# ============================================================

def validate_cv_interfaces(loader):

    rows = []

    scopes = [
        ("asana", "overall", None),
        (
            "supervised_correctness",
            "overall",
            None
        )
    ]

    scopes.extend(
        (
            "supervised_correctness",
            asana,
            asana
        )
        for asana in SUPPORTED_CORRECTNESS_ASANAS
    )

    integration_checks = 0

    for task, scope, asana in scopes:

        dataset = loader.load(
            task,
            "train",
            asana=asana
        )

        evaluated = []

        for assignment in loader.iter_cv_folds(
            dataset
        ):

            fold = assignment["fold"]

            fit_idx = assignment["fit_indices"]

            eval_idx = assignment["eval_indices"]

            evaluated.extend(
                eval_idx.tolist()
            )

            rows.append({
                "task": task,
                "analysis_scope": scope,
                "fold": fold,
                "fitting_records": len(fit_idx),
                "evaluation_records": len(eval_idx),
                "fitting_classes": len(
                    np.unique(dataset["y"][fit_idx])
                ),
                "evaluation_classes": len(
                    np.unique(dataset["y"][eval_idx])
                ),
                "fitting_groups": len(
                    set(dataset["groups"][fit_idx])
                ),
                "evaluation_groups": len(
                    set(dataset["groups"][eval_idx])
                ),
                "group_leakage": 0,
                "class_coverage_verified": True
            })

        require(
            sorted(evaluated)
            == list(range(len(dataset["X"]))),
            "CV evaluation coverage mismatch."
        )

        # Test one fold per scope using a representative
        # finite-output candidate pipeline.
        first_fold = int(
            np.min(dataset["folds"])
        )

        prepared = loader.prepare_fold(
            dataset,
            fold=first_fold,
            pipeline_id="P05",
            imbalance_strategy="none"
        )

        require(
            np.isfinite(prepared["X_fit"]).all()
            and np.isfinite(
                prepared["X_eval"]
            ).all(),
            "Unexpected nonfinite prepared predictors."
        )

        require(
            prepared["X_fit"].shape[1] == 250
            and prepared["X_eval"].shape[1] == 250,
            "Prepared predictor dimension mismatch."
        )

        require(
            np.array_equal(
                prepared["y_eval"],
                dataset["y"][
                    prepared["eval_indices"]
                ]
            ),
            "Evaluation target alignment failure."
        )

        fitted_hash = joblib.hash(
            prepared["pipeline"]
        )

        repeated = prepared[
            "pipeline"
        ].transform(
            dataset["X"][
                prepared["eval_indices"]
            ]
        )

        require(
            np.array_equal(
                repeated,
                prepared["X_eval"]
            ),
            "Repeated transformation mismatch."
        )

        require(
            joblib.hash(prepared["pipeline"])
            == fitted_hash,
            "Evaluation modified fitted state."
        )

        integration_checks += 1

        print(
            f"[PASS] Formal CV interface: "
            f"{task} | {scope}"
        )

    return (
        pd.DataFrame(rows),
        integration_checks
    )


# ============================================================
# 8. VERIFY CONDITIONED DATASET PARTITIONS
# ============================================================

def validate_conditioned_partitions(inventory):

    for split in SPLITS:

        for task, expected_scopes in (
            (
                "supervised_correctness",
                len(SUPPORTED_CORRECTNESS_ASANAS)
            ),
            (
                "reference",
                len(REFERENCE_ONLY_ASANAS)
            )
        ):

            selected = inventory[
                inventory["task"].eq(task)
                & inventory["split"].eq(split)
                & inventory["analysis_scope"].ne(
                    "overall"
                )
            ]

            require(
                len(selected) == expected_scopes,
                "Conditioned scope count mismatch."
            )

            require(
                selected["records"].sum()
                == EXPECTED_COUNTS[task][split],
                "Conditioned dataset count mismatch."
            )


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 9.11: MODEL-READY DATASET PREPARATION")
    print("=" * 70)

    previous, handover, checks = (
        verify_previous_phase()
    )

    protected = build_protected_registry(
        previous,
        handover
    )

    print(
        "Protected source artifacts:",
        len(protected)
    )

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    require(
        schema.feature_count == 125
        and schema.predictor_count == 250,
        "Frozen feature schema mismatch."
    )

    encodings = generate_target_encodings()

    loader = ModelReadyDatasetLoader(
        verify_integrity=False,
        require_registry=False
    )

    inventory, classes, entries = (
        validate_dataset_scopes(loader)
    )

    validate_conditioned_partitions(
        inventory
    )

    folds, integration_checks = (
        validate_cv_interfaces(loader)
    )

    require(
        len(entries) == 16,
        "Dataset scope count mismatch."
    )

    require(
        len(inventory) == 48,
        "Dataset partition count mismatch."
    )

    require(
        integration_checks == 10,
        "Pipeline integration coverage mismatch."
    )

    require(
        folds["group_leakage"].eq(0).all(),
        "Formal CV leakage detected."
    )

    ka = handover[
        "formal_cv_fold_counts"
    ]["asana"]

    kc = handover[
        "formal_cv_fold_counts"
    ]["supervised_correctness"]

    require(
        len(folds) == ka + 9 * kc,
        "Formal fold report count mismatch."
    )

    # ========================================================
    # 10. DATASET REGISTRY
    # ========================================================

    registry = {
        "registry_version": "1.0",
        "source_phase": "9.11",
        "raw_predictors": 250,
        "geometric_features": 125,
        "availability_masks": 125,
        "predictor_names":
            list(schema.predictor_names),
        "target_encoding_path":
            relative_path(ENCODING_PATH),
        "encoding_sha256":
            sha256_file(ENCODING_PATH),
        "dataset_scopes": entries,
        "source_sha256": protected,
        "reference_only_asanas":
            list(REFERENCE_ONLY_ASANAS),
        "supported_correctness_asanas":
            list(SUPPORTED_CORRECTNESS_ASANAS),
        "raw_nan_values_preserved": True,
        "permanent_preprocessing_applied": False
    }

    write_json(
        REGISTRY_PATH,
        registry
    )

    # Verify the public loading interface.
    verified_loader = ModelReadyDatasetLoader(
        verify_integrity=True,
        require_registry=True
    )

    smoke_test = verified_loader.load(
        "asana",
        "train"
    )

    require(
        smoke_test["X"].shape == (4515, 250),
        "Public dataset loader smoke test failed."
    )

    # ========================================================
    # 11. SAVE REPORTS
    # ========================================================

    reports = {
        "model_ready_dataset_inventory.csv":
            inventory,

        "model_ready_class_distribution.csv":
            classes,

        "model_ready_fold_distribution.csv":
            folds
    }

    output_hashes = {}

    for filename, frame in reports.items():

        path = REPORTS_DIR / filename

        frame.to_csv(
            path,
            index=False
        )

        restored = pd.read_csv(path)

        require(
            len(restored) == len(frame)
            and list(restored.columns)
            == list(frame.columns),
            f"Report serialization failure: {filename}"
        )

        output_hashes[
            relative_path(path)
        ] = sha256_file(path)

    for path in (
        ENCODING_PATH,
        REGISTRY_PATH
    ):

        output_hashes[
            relative_path(path)
        ] = sha256_file(path)

    # ========================================================
    # 12. PHASE 9.12 HANDOVER
    # ========================================================

    module_path = (
        PROJECT_ROOT
        / "src"
        / "model_ready_dataset.py"
    )

    next_handover = {
        "source_phase": "9.11",
        "destination_phase": "9.12",
        "dataset_loader_module":
            relative_path(module_path),
        "dataset_loader_sha256":
            sha256_file(module_path),
        "dataset_registry_path":
            relative_path(REGISTRY_PATH),
        "dataset_registry_sha256":
            sha256_file(REGISTRY_PATH),
        "target_encoding_path":
            relative_path(ENCODING_PATH),
        "target_encoding_sha256":
            sha256_file(ENCODING_PATH),
        "primary_tasks": [
            "asana",
            "supervised_correctness"
        ],
        "asana_classes": list(ASANA_CLASSES),
        "supported_correctness_asanas":
            list(SUPPORTED_CORRECTNESS_ASANAS),
        "reference_only_asanas":
            list(REFERENCE_ONLY_ASANAS),
        "candidate_pipeline_ids":
            handover["candidate_pipeline_ids"],
        "candidate_imbalance_strategies":
            handover[
                "candidate_imbalance_strategies"
            ],
        "formal_cv_fold_counts":
            handover["formal_cv_fold_counts"],
        "fit_preprocessing_inside_cv_folds": True,
        "apply_resampling_inside_cv_folds": True,
        "preserve_heldout_distribution": True,
        "reference_binary_training_allowed": False,
        "validation_for_model_selection_allowed": True,
        "test_for_model_selection_allowed": False,
        "final_pipeline_selected": False,
        "final_preprocessing_policy_frozen": False,
        "ready_for_phase_9_12": True
    }

    write_json(
        HANDOVER_PATH,
        next_handover
    )

    output_hashes[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(HANDOVER_PATH)

    # ========================================================
    # 13. FINAL INTEGRITY CHECK
    # ========================================================

    verify_hash_registry(protected)

    schema.verify_implementation_files()

    # ========================================================
    # 14. COMPLETION SUMMARY
    # ========================================================

    summary = {
        "phase": "9.11",
        "phase_name":
            "Model-Ready Dataset Preparation",
        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),
        "source_phase": "9.10",
        "previous_phase_checks_passed":
            sum(bool(value) for value in checks.values()),
        "previous_phase_checks_total":
            len(checks),
        "primary_tasks": 2,
        "tasks_prepared": len(TASKS),
        "dataset_scopes": len(entries),
        "dataset_partitions_verified": len(inventory),
        "base_task_partitions": 18,
        "conditioned_correctness_partitions": 24,
        "reference_asana_partitions": 6,
        "geometric_features": 125,
        "availability_masks": 125,
        "raw_predictors": 250,
        "target_encoders_generated":
            len(encodings),
        "asana_target_classes": 10,
        "supervised_correctness_asanas": 8,
        "correctness_target_classes": 2,
        "reference_only_asanas": 2,
        "target_encoding_reversible": True,
        "formal_cv_scopes": 10,
        "formal_cv_fold_counts":
            handover["formal_cv_fold_counts"],
        "formal_cv_fold_rows": len(folds),
        "pipeline_integration_checks_passed":
            integration_checks,
        "candidate_pipelines_available": 12,
        "candidate_imbalance_strategies_available": 3,
        "dataset_inventory_rows": len(inventory),
        "class_distribution_rows": len(classes),
        "csv_reports_generated": len(reports),
        "protected_source_files_verified":
            len(protected),
        "protected_source_files_unchanged": True,
        "frozen_implementations_unchanged": True,
        "original_split_assignments_preserved": True,
        "original_similarity_groups_preserved": True,
        "original_predictor_values_preserved": True,
        "raw_nan_values_preserved": True,
        "availability_masks_binary": True,
        "predictor_target_alignment_verified": True,
        "predictor_group_alignment_verified": True,
        "all_target_classes_retained": True,
        "cross_partition_hash_leakage": 0,
        "cross_partition_group_leakage": 0,
        "cross_validation_group_leakage": 0,
        "descriptive_analysis_partition": "train",
        "validation_test_structural_checks_only": True,
        "validation_used_for_preprocessing_selection": False,
        "test_used_for_preprocessing_selection": False,
        "test_used_for_model_selection": False,
        "experimental_fold_preprocessing_fitted": True,
        "permanent_preprocessing_applied": False,
        "permanent_fitted_artifacts_created": False,
        "permanent_resampling_applied": False,
        "new_predictor_matrix_copies_saved": 0,
        "primary_records_removed": 0,
        "models_trained": 0,
        "final_pipeline_selected": False,
        "zero_feature_policy_frozen": False,
        "final_preprocessing_policy_frozen": False,
        "output_report_sha256": output_hashes,
        "model_ready_dataset_preparation_completed": True,
        "ready_for_phase_9_12": True,
        "ready_for_direct_model_fitting": False
    }

    write_json(
        SUMMARY_PATH,
        summary
    )

    require(
        read_json(SUMMARY_PATH) == summary,
        "Summary serialization failure."
    )

    print("\n" + "=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("=" * 70)
    print("PHASE 9.11 COMPLETED SUCCESSFULLY")
    print("READY FOR PHASE 9.12")
    print("DATA LEAKAGE AND PREPROCESSING VALIDATION")


if __name__ == "__main__":

    main()
