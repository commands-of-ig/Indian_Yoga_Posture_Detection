
"""
Phase 9.9 - Group-Aware Cross-Validation Configuration

Training-only fold configuration.

No preprocessing fitting.
No classifier training.
No validation/test model selection.
"""

import json
import hashlib

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn

from config import (
    PROJECT_ROOT,
    DATA_DIR,
    REPORTS_DIR
)

from frozen_feature_schema import FrozenFeatureSchema

from group_cross_validation_engine import (
    GroupCrossValidationEngine
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_ROOT = (
    DATA_DIR / "model_preparation" / "separated"
)

OUTPUT_ROOT = (
    DATA_DIR / "model_preparation" / "cross_validation"
)

SUMMARY_PATH = (
    REPORTS_DIR / "group_cv_summary.json"
)

HANDOVER_PATH = (
    REPORTS_DIR / "group_cv_handover.json"
)

CANDIDATE_FOLDS = (3, 4, 5)

RANDOM_STATE = 42

SEED_TRIALS = 20

TASKS = (
    "asana",
    "supervised_correctness"
)

EXPECTED_COUNTS = {

    "asana": 4515,

    "supervised_correctness": 4416
}

REFERENCE_ONLY_ASANAS = {

    "Sarvangasana",

    "Viparita Karani"
}

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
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
        f"Missing JSON: {path}"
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


# ============================================================
# 3. VERIFY PHASE 9.8
# ============================================================

def verify_previous_phase():

    summary = read_json(

        REPORTS_DIR / "class_imbalance_summary.json"
    )

    handover = read_json(

        REPORTS_DIR / "class_imbalance_handover.json"
    )

    checks = {

        "previous_phase":

            summary["phase"] == "9.8",

        "previous_phase_completed":

            summary["class_imbalance_analysis_completed"],

        "ready_for_phase_9_9":

            summary["ready_for_phase_9_9"],

        "training_only":

            summary["analysis_partition"] == "train",

        "asana_records":

            summary["asana_training_records"] == 4515,

        "correctness_records":

            summary[
                "supervised_correctness_training_records"
            ] == 4416,

        "predictors":

            summary["candidate_predictors"] == 250,

        "strategies":

            summary["candidate_imbalance_strategies"] == 9,

        "experiments":

            summary["imbalance_strategy_experiments"] == 270,

        "synthetic_tests":

            summary["synthetic_tests_passed"]

            == summary["synthetic_tests_total"] == 28,

        "no_group_leakage":

            summary["group_leakage"] == 0,

        "no_permanent_resampling":

            not summary["permanent_resampling_applied"],

        "no_records_removed":

            summary["primary_records_removed"] == 0,

        "no_validation_analysis":

            summary["validation_records_analyzed"] == 0,

        "no_test_analysis":

            summary["test_records_analyzed"] == 0,

        "no_models_trained":

            summary["models_trained"] == 0,

        "protected_files_unchanged":

            summary["protected_files_unchanged"],

        "frozen_implementations_unchanged":

            summary["frozen_implementations_unchanged"],

        "fold_specific_weighting":

            handover["apply_weighting_inside_cv_folds"],

        "fold_specific_resampling":

            handover["apply_resampling_inside_cv_folds"],

        "heldout_distribution_preserved":

            handover["preserve_original_heldout_distribution"],

        "formal_cv_required":

            handover["formal_group_aware_cv_required"]
    }

    for name, passed in checks.items():

        require(
            passed,
            f"Previous phase check failed: {name}"
        )

        print(f"[PASS] {name}")

    return summary, handover, checks


# ============================================================
# 4. VERIFY PROTECTED ARTIFACTS
# ============================================================

def verify_protected_artifacts():

    protected = {}

    def register(name, expected):

        if name in protected:

            require(

                protected[name] == expected,

                f"Conflicting artifact hashes: {name}"
            )

        protected[name] = expected

    summary_names = [

        "model_preparation_input_summary.json",

        "predictor_target_separation_summary.json",

        "missing_value_analysis_summary.json",

        "missing_value_strategy_summary.json",

        "feature_scaling_summary.json",

        "feature_relevance_summary.json",

        "feature_selection_summary.json",

        "class_imbalance_summary.json"
    ]

    summaries = {}

    for filename in summary_names:

        path = REPORTS_DIR / filename

        content = read_json(path)

        summaries[filename] = content

        register(
            relative_path(path),
            sha256_file(path)
        )

        for key in [

            "output_report_sha256",

            "output_file_sha256"
        ]:

            for name, expected in content.get(
                key, {}
            ).items():

                register(name, expected)

    historical = pd.read_csv(

        REPORTS_DIR
        / "model_preparation_input_inventory.csv"
    )

    require(
        len(historical) == 106,
        "Historical inventory mismatch."
    )

    for row in historical.itertuples(index=False):

        require(

            row.expected_sha256 == row.actual_sha256,

            "Historical hash mismatch."
        )

        register(
            row.artifact_path,
            row.expected_sha256
        )

    separated = pd.read_csv(

        REPORTS_DIR
        / "predictor_target_file_inventory.csv"
    )

    require(
        len(separated) == 72,
        "Separated inventory mismatch."
    )

    require(
        separated["file_path"].is_unique,
        "Duplicate separated file paths."
    )

    for row in separated.itertuples(index=False):

        register(
            row.file_path,
            row.sha256
        )

    register(

        "results/reports/"
        "feature_engineering_completion_summary.json",

        summaries[
            "model_preparation_input_summary.json"
        ]["completion_summary_current_sha256"]
    )

    engine_specs = [

        (
            "src/missing_value_transformer.py",
            "missing_value_strategy_summary.json",
            "missing_value_transformer_sha256"
        ),

        (
            "src/feature_scaling_transformer.py",
            "feature_scaling_summary.json",
            "feature_scaling_transformer_sha256"
        ),

        (
            "src/feature_relevance_engine.py",
            "feature_relevance_summary.json",
            "feature_relevance_engine_sha256"
        ),

        (
            "src/feature_selection_engine.py",
            "feature_selection_summary.json",
            "feature_selection_engine_sha256"
        ),

        (
            "src/class_imbalance_engine.py",
            "class_imbalance_summary.json",
            "class_imbalance_engine_sha256"
        )
    ]

    for name, summary_name, key in engine_specs:

        register(
            name,
            summaries[summary_name][key]
        )

    previous_handover = read_json(

        REPORTS_DIR / "class_imbalance_handover.json"
    )

    register(

        previous_handover[
            "experimental_fold_assignment_path"
        ],

        previous_handover[
            "experimental_fold_assignment_sha256"
        ]
    )

    for name, expected in protected.items():

        require(

            sha256_file(PROJECT_ROOT / name) == expected,

            f"Protected artifact changed: {name}"
        )

    print(
        "Protected artifacts verified:",
        len(protected)
    )

    return protected


# ============================================================
# 5. SYNTHETIC VALIDATION
# ============================================================

def run_synthetic_tests(engine):

    tests = []

    def check(name, condition):

        passed = bool(condition)

        tests.append({

            "test_name": name,

            "passed": passed
        })

        require(
            passed,
            f"Synthetic test failed: {name}"
        )

        print(f"[PASS] {name}")

    y = np.repeat(
        ["A", "B", "C"],
        60
    )

    groups = np.repeat(

        [f"group_{i}" for i in range(30)],

        6
    )

    availability = engine.class_group_availability(
        y,
        groups
    )

    check(
        "class_count",
        len(availability) == 3
    )

    check(
        "class_record_counts",
        availability["records"].eq(60).all()
    )

    check(
        "class_group_counts",
        availability["unique_groups"].eq(10).all()
    )

    check(

        "five_fold_feasibility",

        engine.check_feasibility(
            y, groups, 5
        )["theoretically_feasible"]
    )

    check(

        "eleven_fold_infeasibility",

        not engine.check_feasibility(
            y, groups, 11
        )["theoretically_feasible"]
    )

    assignments = engine.generate_assignments(
        y, groups, 5
    )

    check(
        "all_records_assigned",
        len(assignments) == len(y)
    )

    check(
        "valid_fold_identifiers",
        set(assignments) == {1, 2, 3, 4, 5}
    )

    repeated = engine.generate_assignments(
        y, groups, 5
    )

    check(
        "deterministic_assignments",
        np.array_equal(assignments, repeated)
    )

    result = engine.evaluate_assignments(
        y, groups, assignments, 5
    )

    check(
        "zero_group_leakage",
        result["group_leakage"] == 0
    )

    check(
        "group_assignment_integrity",
        result["group_assignment_valid"]
    )

    check(
        "fold_report_coverage",
        len(result["fold_distribution"]) == 5
    )

    check(
        "class_report_coverage",
        len(result["class_distribution"]) == 15
    )

    seen = []

    for fold in range(1, 6):

        fit_idx, eval_idx = engine.get_fold_indices(
            assignments,
            fold
        )

        require(

            len(np.intersect1d(fit_idx, eval_idx)) == 0,

            "Synthetic row overlap."
        )

        require(

            len(fit_idx) + len(eval_idx) == len(y),

            "Incomplete fold coverage."
        )

        seen.extend(eval_idx.tolist())

    check(
        "each_record_evaluated_once",
        sorted(seen) == list(range(len(y)))
    )

    # Deliberately split one similarity group.
    corrupted = assignments.copy()

    corrupted[0] = (
        2 if corrupted[0] == 1 else 1
    )

    invalid = engine.evaluate_assignments(
        y, groups, corrupted, 5
    )

    check(
        "intentional_leakage_detected",
        invalid["group_leakage"] > 0
    )

    check(
        "invalid_group_assignment_rejected",
        not invalid["structurally_valid"]
    )

    # Deliberately create a missing-class fold.
    missing_class = np.repeat(
        [1, 2, 3],
        60
    )

    missing_result = engine.evaluate_assignments(
        y, groups, missing_class, 3
    )

    check(
        "missing_class_detected",
        not missing_result["all_classes_present"]
    )

    check(
        "missing_class_configuration_rejected",
        not missing_result["configuration_acceptable"]
    )

    candidates = [

        engine.evaluate_candidate(

            y,
            groups,
            k,
            seed_trials=20
        )

        for k in CANDIDATE_FOLDS
    ]

    check(
        "candidate_configuration_coverage",
        len(candidates) == 3
    )

    selected = engine.select_configuration(
        candidates
    )

    check(
        "selected_configuration_acceptable",
        selected["configuration_acceptable"]
    )

    check(
        "largest_acceptable_fold_count",

        selected["n_splits"] == max(

            candidate["n_splits"]

            for candidate in candidates

            if candidate["configuration_acceptable"]
        )
    )

    selected_repeat = engine.generate_assignments(

        y,
        groups,
        selected["n_splits"],
        seed=selected["seed"]
    )

    check(
        "selected_seed_reproducibility",

        np.array_equal(

            selected_repeat,

            selected["assignments"]
        )
    )

    try:

        engine.validate_inputs(
            ["A", "B"],
            ["group_1"]
        )

        rejected = False

    except ValueError:

        rejected = True

    check(
        "misaligned_inputs_rejected",
        rejected
    )

    try:

        engine.validate_inputs(
            ["A", None],
            ["g1", "g2"]
        )

        rejected = False

    except ValueError:

        rejected = True

    check(
        "missing_target_rejected",
        rejected
    )

    try:

        engine.validate_inputs(
            ["A", "B"],
            ["g1", None]
        )

        rejected = False

    except ValueError:

        rejected = True

    check(
        "missing_group_rejected",
        rejected
    )

    return pd.DataFrame(tests)


# ============================================================
# 6. LOAD TRAINING LABELS AND GROUPS
# ============================================================

def load_training_task(task):

    directory = INPUT_ROOT / task / "train"

    targets = pd.read_csv(directory / "y.csv")

    groups = pd.read_csv(directory / "groups.csv")

    metadata = pd.read_csv(directory / "metadata.csv")

    expected = EXPECTED_COUNTS[task]

    for frame in [targets, groups, metadata]:

        require(

            len(frame) == expected,

            f"Incorrect training count: {task}"
        )

        require(

            np.array_equal(

                frame["row_index"].to_numpy(),

                np.arange(expected)
            ),

            f"Row alignment mismatch: {task}"
        )

    require(

        metadata["split"].eq("train").all(),

        "Nontraining records detected."
    )

    require(

        metadata["sha256"].notna().all()

        and metadata["sha256"].is_unique,

        "Invalid source image hashes."
    )

    require(

        targets["target"].notna().all()

        and targets["task_class"].notna().all()

        and groups["similarity_group_id"].notna().all(),

        "Missing targets or groups."
    )

    require(

        np.array_equal(

            groups["similarity_group_id"].astype(str),

            metadata["similarity_group_id"].astype(str)
        ),

        "Group metadata mismatch."
    )

    require(

        np.array_equal(

            targets["task_class"].astype(str),

            metadata["task_class"].astype(str)
        ),

        "Task class metadata mismatch."
    )

    y = targets["target"].astype(str).to_numpy()

    group_values = (

        groups["similarity_group_id"]

        .astype(str)

        .to_numpy()
    )

    scopes = {

        "overall": np.ones(
            expected,
            dtype=bool
        )
    }

    if task == "asana":

        require(
            len(np.unique(y)) == 10,
            "Expected ten asana classes."
        )

        require(

            np.array_equal(

                y,

                metadata["asana_name"]
                .astype(str).to_numpy()
            ),

            "Asana target mismatch."
        )

        stratification_labels = y.copy()

    else:

        require(

            set(y) == {"Right", "Wrong"},

            "Incorrect correctness labels."
        )

        require(

            np.array_equal(

                y,

                metadata["correctness"]
                .astype(str).to_numpy()
            ),

            "Correctness target mismatch."
        )

        asanas = (

            metadata["asana_name"]

            .astype(str)

            .to_numpy()
        )

        require(

            len(np.unique(asanas)) == 8

            and not set(asanas).intersection(
                REFERENCE_ONLY_ASANAS
            ),

            "Invalid supervised asana coverage."
        )

        for asana in sorted(np.unique(asanas)):

            mask = asanas == asana

            require(

                set(y[mask]) == {"Right", "Wrong"},

                f"Missing correctness class: {asana}"
            )

            scopes[asana] = mask

        stratification_labels = (

            targets["task_class"]

            .astype(str)

            .to_numpy()
        )

        require(

            len(np.unique(stratification_labels)) == 16,

            "Expected sixteen combined classes."
        )

    return {

        "targets": targets,

        "metadata": metadata,

        "y": y,

        "groups": group_values,

        "stratification_labels":
            stratification_labels,

        "scopes": scopes
    }


# ============================================================
# 7. ANALYZE CV CANDIDATES
# ============================================================

def analyze_task(engine, task, data):

    candidates = []

    candidate_rows = []

    fold_rows = []

    class_rows = []

    # Use combined labels for correctness stratification.
    # Per-asana scopes therefore use shared assignments.
    for k in CANDIDATE_FOLDS:

        candidate = engine.evaluate_candidate(

            data["stratification_labels"],

            data["groups"],

            n_splits=k,

            scopes=data["scopes"],

            seed_trials=SEED_TRIALS
        )

        candidates.append(candidate)

        candidate_rows.append({

            "task": task,

            "configuration": f"CV{k:02d}",

            "n_splits": k,

            "selected_seed": candidate.get("seed"),

            "theoretically_feasible":

                candidate["theoretically_feasible"],

            "structurally_valid":

                candidate["structurally_valid"],

            "configuration_acceptable":

                candidate["configuration_acceptable"],

            "seed_trials_executed":

                candidate["seed_trials_executed"],

            "maximum_class_deviation":

                candidate.get("maximum_class_deviation"),

            "maximum_size_deviation":

                candidate.get("maximum_size_deviation"),

            "failure_reason":

                candidate["failure_reason"]
        })

        if "assignments" not in candidate:

            print(
                f"[INFEASIBLE] {task} | {k} folds"
            )

            continue

        assignments = candidate["assignments"]

        # Report actual prediction labels for each scope.
        for scope, mask in data["scopes"].items():

            result = engine.evaluate_assignments(

                data["y"][mask],

                data["groups"][mask],

                assignments[mask],

                k
            )

            for row in result[
                "fold_distribution"
            ].to_dict("records"):

                fold_rows.append({

                    "task": task,

                    "analysis_scope": scope,

                    "n_splits": k,

                    "seed": candidate["seed"],

                    **row
                })

            for row in result[
                "class_distribution"
            ].to_dict("records"):

                class_rows.append({

                    "task": task,

                    "analysis_scope": scope,

                    "n_splits": k,

                    "seed": candidate["seed"],

                    **row
                })

        print(

            f"[ANALYZED] {task} | {k} folds | "

            f"acceptable={candidate['configuration_acceptable']}"
        )

    return (

        candidates,

        candidate_rows,

        fold_rows,

        class_rows
    )


# ============================================================
# 8. SAVE SELECTED FOLD ASSIGNMENTS
# ============================================================

def save_assignments(engine, task, data, selected):

    assignments = selected["assignments"]

    repeated = engine.generate_assignments(

        data["stratification_labels"],

        data["groups"],

        selected["n_splits"],

        seed=selected["seed"]
    )

    require(

        np.array_equal(assignments, repeated),

        "Selected fold reproducibility failure."
    )

    metadata = data["metadata"]

    frame = pd.DataFrame({

        "row_index": metadata["row_index"],

        "sha256": metadata["sha256"],

        "similarity_group_id": data["groups"],

        "target": data["y"],

        "task_class":

            data["targets"]["task_class"],

        "asana_name": metadata["asana_name"],

        "split": "train",

        "heldout_fold": assignments,

        "n_splits": selected["n_splits"],

        "random_state": selected["seed"]
    })

    require(

        frame.groupby(
            "similarity_group_id"
        )["heldout_fold"]

        .nunique().eq(1).all(),

        "Selected fold group leakage."
    )

    filename = (

        "asana_fold_assignments.csv"

        if task == "asana"

        else "correctness_fold_assignments.csv"
    )

    path = OUTPUT_ROOT / filename

    frame.to_csv(path, index=False)

    reloaded = pd.read_csv(path)

    require(

        frame.astype(str).equals(
            reloaded.astype(str)
        ),

        "Fold assignment serialization mismatch."
    )

    return path, frame


# ============================================================
# 9. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print("PHASE 9.9: GROUP-AWARE CROSS-VALIDATION")

    print("=" * 70)

    previous, previous_handover, checks = (

        verify_previous_phase()
    )

    protected = verify_protected_artifacts()

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    require(

        schema.feature_count == 125

        and schema.predictor_count == 250,

        "Frozen feature schema mismatch."
    )

    engine = GroupCrossValidationEngine(

        random_state=RANDOM_STATE,

        candidate_folds=CANDIDATE_FOLDS,

        maximum_class_deviation=0.20,

        maximum_size_deviation=0.10
    )

    synthetic = run_synthetic_tests(engine)

    require(

        len(synthetic) == 24

        and synthetic["passed"].all(),

        "Synthetic validation failed."
    )

    candidate_rows = []

    fold_rows = []

    class_rows = []

    task_results = {}

    for task in TASKS:

        data = load_training_task(task)

        candidates, c_rows, f_rows, cl_rows = (

            analyze_task(
                engine,
                task,
                data
            )
        )

        candidate_rows.extend(c_rows)

        fold_rows.extend(f_rows)

        class_rows.extend(cl_rows)

        task_results[task] = {

            "data": data,

            "candidates": candidates
        }

    comparison = pd.DataFrame(candidate_rows)

    fold_distribution = pd.DataFrame(fold_rows)

    class_distribution = pd.DataFrame(class_rows)

    require(

        len(comparison) == 6,

        "Candidate configuration coverage mismatch."
    )

    # Save diagnostics before attempting final selection.
    # If no candidate is acceptable, these remain available.
    diagnostic_reports = {

        "group_cv_candidate_comparison.csv":
            comparison,

        "group_cv_fold_distribution.csv":
            fold_distribution,

        "group_cv_class_distribution.csv":
            class_distribution,

        "group_cv_synthetic_tests.csv":
            synthetic
    }

    output_hashes = {}

    for filename, frame in diagnostic_reports.items():

        path = REPORTS_DIR / filename

        frame.to_csv(path, index=False)

        output_hashes[
            relative_path(path)
        ] = sha256_file(path)

    # ========================================================
    # 10. SELECT ACCEPTABLE CONFIGURATIONS
    # ========================================================

    selected_results = {}

    for task in TASKS:

        selected_results[task] = (

            engine.select_configuration(

                task_results[task]["candidates"]
            )
        )

    selected_rows = []

    selected_summary = {}

    assignment_paths = {}

    for task in TASKS:

        selected = selected_results[task]

        data = task_results[task]["data"]

        path, frame = save_assignments(

            engine,

            task,

            data,

            selected
        )

        output_hashes[
            relative_path(path)
        ] = sha256_file(path)

        assignment_paths[task] = relative_path(path)

        selected_summary[task] = {

            "n_splits": selected["n_splits"],

            "random_state": selected["seed"],

            "training_records": len(frame),

            "similarity_groups": int(

                frame["similarity_group_id"].nunique()
            ),

            "maximum_class_deviation":

                selected["maximum_class_deviation"],

            "maximum_size_deviation":

                selected["maximum_size_deviation"],

            "group_leakage": 0,

            "all_classes_present": True,

            "reproducibility_verified": True,

            "assignment_path": relative_path(path)
        }

        for scope, mask in data["scopes"].items():

            result = engine.evaluate_assignments(

                data["y"][mask],

                data["groups"][mask],

                selected["assignments"][mask],

                selected["n_splits"]
            )

            require(

                result["configuration_acceptable"],

                f"Selected scope failed: {task} | {scope}"
            )

            selected_rows.append({

                "task": task,

                "analysis_scope": scope,

                "n_splits": selected["n_splits"],

                "random_state": selected["seed"],

                "records": int(mask.sum()),

                "classes": result["classes"],

                "similarity_groups":
                    result["similarity_groups"],

                "maximum_class_deviation":

                    result["maximum_class_deviation"],

                "maximum_size_deviation":

                    result["maximum_size_deviation"],

                "group_leakage": 0,

                "configuration_acceptable": True
            })

        print(

            f"[SELECTED] {task} | "

            f"{selected['n_splits']} folds | "

            f"seed={selected['seed']}"
        )

    selected_frame = pd.DataFrame(selected_rows)

    require(

        len(selected_frame) == 10,

        "Selected scope coverage mismatch."
    )

    selected_path = (

        REPORTS_DIR
        / "group_cv_selected_configuration.csv"
    )

    selected_frame.to_csv(
        selected_path,
        index=False
    )

    output_hashes[
        relative_path(selected_path)
    ] = sha256_file(selected_path)

    # ========================================================
    # 11. PREPARE PHASE 9.10 HANDOVER
    # ========================================================

    engine_path = (

        PROJECT_ROOT
        / "src"
        / "group_cross_validation_engine.py"
    )

    engine_hash = sha256_file(engine_path)

    handover = {

        "source_phase": "9.9",

        "destination_phase": "9.10",

        "cv_engine": relative_path(engine_path),

        "cv_engine_sha256": engine_hash,

        "selected_configurations":
            selected_summary,

        "fold_assignment_paths":
            assignment_paths,

        "fold_assignment_sha256": {

            task: output_hashes[path]

            for task, path in assignment_paths.items()
        },

        "splitter": "StratifiedGroupKFold",

        "group_column": "similarity_group_id",

        "fold_column": "heldout_fold",

        "asana_stratification_column": "target",

        "correctness_stratification_column":
            "task_class",

        "correctness_conditioning_column":
            "asana_name",

        "per_asana_correctness_folds_shared":
            True,

        "cross_task_fold_alignment_guaranteed":
            False,

        "fit_imputation_inside_cv_folds":
            True,

        "fit_scaling_inside_cv_folds":
            True,

        "fit_feature_selection_inside_cv_folds":
            True,

        "apply_weighting_inside_cv_folds":
            True,

        "apply_resampling_inside_cv_folds":
            True,

        "preserve_heldout_distribution":
            True,

        "preserve_original_validation_partition":
            True,

        "preserve_original_test_partition":
            True,

        "all_features_baseline_required":
            True,

        "mask_only_baseline_required":
            True,

        "geometry_only_baseline_required":
            True,

        "geometry_plus_masks_required":
            True,

        "reference_only_asanas":

            sorted(REFERENCE_ONLY_ASANAS),

        "independent_participant_validation_required":
            True,

        "cv_configuration_selected":
            True,

        "final_preprocessing_policy_frozen":
            False,

        "ready_for_phase_9_10":
            True
    }

    write_json(HANDOVER_PATH, handover)

    output_hashes[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(HANDOVER_PATH)

    # ========================================================
    # 12. VERIFY PROTECTED INPUTS
    # ========================================================

    for name, expected in protected.items():

        require(

            sha256_file(PROJECT_ROOT / name) == expected,

            f"Protected artifact modified: {name}"
        )

    schema.verify_implementation_files()

    # ========================================================
    # 13. FINAL SUMMARY
    # ========================================================

    summary = {

        "phase": "9.9",

        "phase_name":
            "Group-Aware Cross-Validation Configuration",

        "created_at_utc":

            datetime.now(timezone.utc).isoformat(),

        "source_phase": "9.8",

        "previous_phase_checks_passed":

            sum(bool(value) for value in checks.values()),

        "previous_phase_checks_total":
            len(checks),

        "analysis_partition": "train",

        "primary_tasks_analyzed": 2,

        "asana_training_records": 4515,

        "supervised_correctness_training_records": 4416,

        "total_task_training_records": 8931,

        "task_datasets_overlap": True,

        "geometric_features": 125,

        "availability_masks": 125,

        "candidate_predictors": 250,

        "candidate_fold_counts": [3, 4, 5],

        "candidate_configurations": len(comparison),

        "acceptable_candidate_configurations":

            int(
                comparison["configuration_acceptable"].sum()
            ),

        "seed_trials_per_feasible_candidate":
            SEED_TRIALS,

        "total_seed_trials_executed":

            int(comparison["seed_trials_executed"].sum()),

        "maximum_allowed_class_deviation": 0.20,

        "maximum_allowed_size_deviation": 0.10,

        "selected_configurations":
            selected_summary,

        "selected_analysis_scopes":
            len(selected_frame),

        "fold_assignment_files_generated": 2,

        "fold_assignment_records": 8931,

        "candidate_comparison_rows":
            len(comparison),

        "fold_distribution_rows":
            len(fold_distribution),

        "class_distribution_rows":
            len(class_distribution),

        "synthetic_tests_total":
            len(synthetic),

        "synthetic_tests_passed":

            int(synthetic["passed"].sum()),

        "group_leakage": 0,

        "all_selected_folds_retain_classes":
            True,

        "fold_reproducibility_verified":
            True,

        "per_asana_correctness_folds_shared":
            True,

        "cross_task_fold_alignment_guaranteed":
            False,

        "original_split_assignments_preserved":
            True,

        "original_similarity_groups_preserved":
            True,

        "original_experimental_folds_preserved":
            True,

        "geometric_feature_values_loaded":
            False,

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0,

        "primary_records_removed": 0,

        "preprocessing_parameters_fitted": False,

        "resampling_applied": False,

        "models_trained": 0,

        "protected_files_verified":
            len(protected),

        "protected_files_unchanged":
            True,

        "frozen_implementations_unchanged":
            True,

        "scikit_learn_version":
            sklearn.__version__,

        "csv_reports_generated": 5,

        "group_cv_engine_sha256":
            engine_hash,

        "output_report_sha256":
            output_hashes,

        "group_cv_configuration_completed":
            True,

        "cv_configuration_selected":
            True,

        "ready_for_phase_9_10":
            True,

        "ready_for_direct_model_fitting":
            False
    }

    write_json(SUMMARY_PATH, summary)

    require(

        read_json(SUMMARY_PATH) == summary,

        "Summary serialization failure."
    )

    print("\n" + "=" * 70)

    print(json.dumps(summary, indent=4))

    print("=" * 70)

    print("PHASE 9.9 COMPLETED SUCCESSFULLY")

    print("READY FOR PHASE 9.10")

    print("MACHINE LEARNING PREPROCESSING PIPELINES")


if __name__ == "__main__":

    main()
