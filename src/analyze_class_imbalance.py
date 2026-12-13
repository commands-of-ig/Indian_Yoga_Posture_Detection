
"""
Phase 9.8 - Class Imbalance Handling

Training-only, group-aware candidate strategy analysis.

No classifier training.
No permanent dataset resampling.
No validation or test analysis.
"""

import json
import hashlib

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import (
    PROJECT_ROOT,
    DATA_DIR,
    REPORTS_DIR
)

from frozen_feature_schema import (
    FrozenFeatureSchema
)

from class_imbalance_engine import (
    ClassImbalanceEngine
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_ROOT = (

    DATA_DIR

    / "model_preparation"

    / "separated"
)

PREVIOUS_SUMMARY_PATH = (

    REPORTS_DIR

    / "feature_selection_summary.json"
)

PREVIOUS_HANDOVER_PATH = (

    REPORTS_DIR

    / "feature_selection_handover.json"
)

FOLD_PATH = (

    REPORTS_DIR

    / "missing_value_fold_assignments.csv"
)

SUMMARY_PATH = (

    REPORTS_DIR

    / "class_imbalance_summary.json"
)

HANDOVER_PATH = (

    REPORTS_DIR

    / "class_imbalance_handover.json"
)

TASKS = [

    "asana",

    "supervised_correctness"
]

EXPECTED_COUNTS = {

    "asana": 4515,

    "supervised_correctness": 4416
}

REFERENCE_ONLY_ASANAS = {

    "Sarvangasana",

    "Viparita Karani"
}

RANDOM_STATE = 42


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

        f"Missing artifact: {path}"
    )

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(

            lambda: file.read(
                1024 * 1024
            ),

            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def relative_path(path):

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


# ============================================================
# 3. VERIFY PHASE 9.7
# ============================================================

def verify_previous_phase():

    summary = read_json(
        PREVIOUS_SUMMARY_PATH
    )

    handover = read_json(
        PREVIOUS_HANDOVER_PATH
    )

    checks = {

        "correct_previous_phase":

            summary["phase"] == "9.7",

        "previous_phase_completed":

            summary[
                "feature_selection_analysis_completed"
            ],

        "ready_for_phase_9_8":

            summary["ready_for_phase_9_8"],

        "geometric_features":

            summary["geometric_features"] == 125,

        "availability_masks":

            summary["availability_masks"] == 125,

        "candidate_predictors":

            summary["candidate_predictors"] == 250,

        "training_only_analysis":

            summary["analysis_partition"] == "train",

        "selection_experiment_coverage":

            summary["selection_experiments"] == 4140,

        "synthetic_tests_passed":

            summary["synthetic_tests_passed"] == 24,

        "group_leakage_zero":

            summary["group_leakage"] == 0,

        "feature_mask_pairing":

            summary["feature_mask_pairing_preserved"],

        "baseline_preserved":

            summary["all_features_baseline_preserved"],

        "no_final_feature_selection":

            not summary[
                "final_feature_subset_selected"
            ],

        "no_features_removed":

            summary["features_removed"] == 0,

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

        "fold_specific_selection_required":

            handover[
                "refit_selector_inside_each_cv_fold"
            ],

        "class_imbalance_analysis_required":

            handover[
                "class_imbalance_analysis_required"
            ]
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

                f"Conflicting hashes: {name}"
            )

        protected[name] = expected

    summary_names = [

        "model_preparation_input_summary.json",

        "predictor_target_separation_summary.json",

        "missing_value_analysis_summary.json",

        "missing_value_strategy_summary.json",

        "feature_scaling_summary.json",

        "feature_relevance_summary.json",

        "feature_selection_summary.json"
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

            for name, expected in (

                content.get(key, {}).items()
            ):

                register(
                    name,
                    expected
                )

    historical = pd.read_csv(

        REPORTS_DIR

        / "model_preparation_input_inventory.csv"
    )

    require(

        len(historical) == 106,

        "Historical inventory mismatch."
    )

    for row in historical.itertuples(
        index=False
    ):

        require(

            row.expected_sha256
            == row.actual_sha256,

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

        "Duplicate separated paths."
    )

    for row in separated.itertuples(
        index=False
    ):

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
        )
    ]

    for name, summary_name, key in engine_specs:

        register(

            name,

            summaries[summary_name][key]
        )

    handover = read_json(
        PREVIOUS_HANDOVER_PATH
    )

    register(

        relative_path(FOLD_PATH),

        handover[
            "experimental_fold_assignment_sha256"
        ]
    )

    for name, expected in protected.items():

        require(

            sha256_file(
                PROJECT_ROOT / name
            ) == expected,

            f"Protected artifact changed: {name}"
        )

    print(

        "Protected artifacts verified:",

        len(protected)
    )

    return protected


# ============================================================
# 5. LOAD FROZEN SCHEMA
# ============================================================

def load_schema():

    schema = FrozenFeatureSchema(

        verify_implementations=True
    )

    names = list(
        schema.predictor_names
    )

    feature_indices = [

        names.index(name)

        for name in schema.feature_names
    ]

    mask_indices = [

        names.index(name)

        for name in schema.mask_names
    ]

    require(

        len(names) == 250

        and len(feature_indices) == 125

        and len(mask_indices) == 125,

        "Frozen schema mismatch."
    )

    return (

        schema,

        feature_indices,

        mask_indices
    )


# ============================================================
# 6. FEATURE-MASK VALIDATION
# ============================================================

def validate_matrix(
    X,
    feature_indices,
    mask_indices
):

    require(

        X.ndim == 2

        and X.shape[1] == 250,

        "Incorrect predictor dimensions."
    )

    geometry = X[:, feature_indices]

    masks = X[:, mask_indices]

    require(

        not np.isinf(geometry).any(),

        "Infinite geometric values."
    )

    require(

        np.isin(masks, [0, 1]).all(),

        "Nonbinary availability masks."
    )

    require(

        np.array_equal(

            np.isfinite(geometry),

            masks.astype(bool)
        ),

        "Feature-mask inconsistency."
    )


# ============================================================
# 7. SYNTHETIC VALIDATION
# ============================================================

def run_synthetic_tests(
    feature_indices,
    mask_indices
):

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

    engine = ClassImbalanceEngine(
        random_state=42
    )

    y = np.array(

        ["A"] * 80

        + ["B"] * 15

        + ["C"] * 5
    )

    groups = np.array([

        f"group_{i // 5}"

        for i in range(100)
    ])

    rng = np.random.default_rng(42)

    geometry = rng.normal(
        size=(100, 125)
    )

    geometry[::3, 0] = np.nan

    X = np.empty(
        (100, 250),
        dtype=np.float64
    )

    X[:, feature_indices] = geometry

    X[:, mask_indices] = (

        np.isfinite(geometry)

        .astype(np.float64)
    )

    original = X.copy()

    results = {

        strategy: engine.apply_strategy(

            y,

            groups,

            strategy
        )

        for strategy in engine.STRATEGIES
    }

    # Tests 1-5.

    check(

        "original_distribution_preserved",

        results["B01"]["resulting_records"] == 100
    )

    check(

        "original_weights_equal_one",

        np.allclose(

            results["B01"]["sample_weights"],

            1.0
        )
    )

    check(

        "original_imbalance_ratio",

        np.isclose(

            results["B01"][
                "original_imbalance_ratio"
            ],

            16.0
        )
    )

    check(

        "balanced_class_weight_mass",

        np.isclose(

            results["B02"][
                "weighted_imbalance_ratio"
            ],

            1.0
        )
    )

    check(

        "minority_class_higher_weight",

        results["B02"]["sample_weights"][-1]

        > results["B02"]["sample_weights"][0]
    )

    # Tests 6-10.

    check(

        "square_root_weighting_moderate",

        1 < results["B03"][
            "weighted_imbalance_ratio"
        ] < 16
    )

    group_weights = (
        results["B04"]["sample_weights"]
    )

    group_masses = [

        group_weights[
            groups == group
        ].sum()

        for group in np.unique(groups)
    ]

    check(

        "equal_group_weight_mass",

        np.allclose(

            group_masses,

            group_masses[0]
        )
    )

    unequal_groups = np.array(

        ["large_group"] * 90

        + [f"small_{i}" for i in range(10)]
    )

    unequal_weights = (
        engine.calculate_group_weights(
            unequal_groups
        )
    )

    check(

        "large_group_downweighted",

        unequal_weights[0]

        < unequal_weights[-1]
    )

    check(

        "combined_group_class_balance",

        np.isclose(

            results["B05"][
                "weighted_imbalance_ratio"
            ],

            1.0
        )
    )

    check(

        "partial_oversampling_count",

        results["B06"][
            "resulting_records"
        ] == 171
    )

    # Tests 11-15.

    check(

        "full_oversampling_count",

        results["B07"][
            "resulting_records"
        ] == 240
    )

    check(

        "full_oversampling_balance",

        results["B07"][
            "resulting_imbalance_ratio"
        ] == 1.0
    )

    check(

        "oversampling_preserves_sources",

        results["B07"][
            "unique_source_records"
        ] == 100
    )

    check(

        "partial_undersampling_count",

        results["B08"][
            "resulting_records"
        ] == 58
    )

    check(

        "full_undersampling_count",

        results["B09"][
            "resulting_records"
        ] == 15
    )

    # Tests 16-20.

    check(

        "full_undersampling_balance",

        results["B09"][
            "resulting_imbalance_ratio"
        ] == 1.0
    )

    check(

        "undersampling_no_duplicates",

        results["B09"][
            "duplicate_records"
        ] == 0
    )

    check(

        "all_strategies_preserve_classes",

        all(

            set(y[result["selected_indices"]])

            == set(y)

            for result in results.values()
        )
    )

    check(

        "all_weights_positive_finite",

        all(

            np.isfinite(
                result["sample_weights"]
            ).all()

            and (

                result["sample_weights"] > 0

            ).all()

            for result in results.values()
        )
    )

    check(

        "all_weights_mean_one",

        all(

            np.isclose(

                result["mean_sample_weight"],

                1.0
            )

            for result in results.values()
        )
    )

    # Tests 21-25.

    repeated = engine.apply_strategy(

        y,

        groups,

        "B07"
    )

    check(

        "oversampling_reproducible",

        np.array_equal(

            repeated["selected_indices"],

            results["B07"]["selected_indices"]
        )
    )

    materialized = engine.materialize(

        X,

        y,

        groups,

        results["B07"]
    )

    validate_matrix(

        materialized["X"],

        feature_indices,

        mask_indices
    )

    check(

        "resampled_feature_mask_consistency",

        True
    )

    check(

        "resampled_feature_values_preserved",

        np.array_equal(

            materialized["X"],

            X[
                results["B07"][
                    "selected_indices"
                ]
            ],

            equal_nan=True
        )
    )

    check(

        "original_matrix_unchanged",

        np.array_equal(

            X,

            original,

            equal_nan=True
        )
    )

    check(

        "source_effective_sample_size_valid",

        all(

            result[
                "source_effective_sample_size"
            ]

            <= result[
                "unique_source_records"
            ] + 1e-8

            for result in results.values()
        )
    )

    # Tests 26-28.

    check(

        "all_strategy_indices_valid",

        all(

            (

                result["selected_indices"] >= 0

            ).all()

            and (

                result["selected_indices"] < len(y)

            ).all()

            for result in results.values()
        )
    )

    check(

        "resampled_groups_preserved",

        np.array_equal(

            materialized["groups"],

            groups[
                materialized["source_indices"]
            ]
        )
    )

    check(

        "resampled_targets_preserved",

        np.array_equal(

            materialized["y"],

            y[
                materialized["source_indices"]
            ]
        )
    )

    return pd.DataFrame(tests)


# ============================================================
# 8. LOAD TRAINING DATA
# ============================================================

def load_training_task(task, assignments):

    directory = (

        INPUT_ROOT

        / task

        / "train"
    )

    X = np.load(

        directory / "X.npy",

        allow_pickle=False
    )

    targets = pd.read_csv(
        directory / "y.csv"
    )

    groups = pd.read_csv(
        directory / "groups.csv"
    )

    metadata = pd.read_csv(
        directory / "metadata.csv"
    )

    expected = EXPECTED_COUNTS[task]

    require(

        X.shape == (expected, 250),

        f"Invalid training shape: {task}"
    )

    for frame in [

        targets,

        groups,

        metadata
    ]:

        require(

            len(frame) == expected,

            "Training record count mismatch."
        )

        require(

            np.array_equal(

                frame["row_index"].to_numpy(),

                np.arange(expected)
            ),

            "Training row alignment failure."
        )

    require(

        metadata["split"].eq("train").all(),

        "Nontraining records detected."
    )

    require(

        metadata["sha256"].is_unique,

        "Duplicate source hashes."
    )

    require(

        targets["target"].notna().all(),

        "Missing target labels."
    )

    require(

        groups["similarity_group_id"]
        .notna().all(),

        "Missing similarity groups."
    )

    y = targets["target"].astype(
        str
    ).to_numpy()

    group_values = groups[
        "similarity_group_id"
    ].astype(str).to_numpy()

    require(

        np.array_equal(

            group_values,

            metadata["similarity_group_id"]
            .astype(str).to_numpy()
        ),

        "Metadata group mismatch."
    )

    fold_data = (

        assignments[
            assignments["task"].eq(task)
        ]

        .sort_values("row_index")

        .reset_index(drop=True)
    )

    require(

        len(fold_data) == expected,

        "Fold assignment count mismatch."
    )

    require(

        np.array_equal(

            fold_data["row_index"].to_numpy(),

            np.arange(expected)
        ),

        "Fold row alignment mismatch."
    )

    for column, values in [

        ("target", y),

        ("similarity_group_id", group_values),

        ("sha256", metadata["sha256"]),

        ("task_class", targets["task_class"])
    ]:

        require(

            np.array_equal(

                fold_data[column]
                .astype(str).to_numpy(),

                np.asarray(values).astype(str)
            ),

            f"Fold metadata mismatch: {column}"
        )

    folds = fold_data[
        "heldout_fold"
    ].to_numpy()

    require(

        set(folds) == {1, 2, 3},

        "Unexpected experimental folds."
    )

    require(

        fold_data.groupby(
            "similarity_group_id"
        )["heldout_fold"]

        .nunique()

        .eq(1)

        .all(),

        "Similarity group fold leakage."
    )

    return (

        X,

        y,

        group_values,

        metadata,

        folds
    )


# ============================================================
# 9. DEFINE ANALYSIS SCOPES
# ============================================================

def build_scopes(task, y, metadata):

    scopes = {

        "overall": np.ones(

            len(y),

            dtype=bool
        )
    }

    if task == "asana":

        require(

            len(np.unique(y)) == 10,

            "Expected ten asana classes."
        )

    else:

        require(

            set(y) == {"Right", "Wrong"},

            "Unexpected correctness labels."
        )

        asanas = sorted(

            metadata["asana_name"]

            .astype(str)

            .unique()
        )

        require(

            len(asanas) == 8

            and not set(asanas).intersection(
                REFERENCE_ONLY_ASANAS
            ),

            "Incorrect correctness asana coverage."
        )

        for asana in asanas:

            scopes[asana] = (

                metadata["asana_name"]

                .astype(str)

                .to_numpy()

                == asana
            )

    return scopes


# ============================================================
# 10. ANALYZE CLASS IMBALANCE
# ============================================================

def analyze_task(
    task,
    assignments,
    feature_indices,
    mask_indices
):

    X, y, groups, metadata, folds = (
        load_training_task(
            task,
            assignments
        )
    )

    validate_matrix(

        X,

        feature_indices,

        mask_indices
    )

    original = X.copy()

    engine = ClassImbalanceEngine(

        random_state=RANDOM_STATE
    )

    scopes = build_scopes(

        task,

        y,

        metadata
    )

    distribution_rows = []

    weight_rows = []

    experiment_rows = []

    resampling_rows = []

    for scope, scope_mask in scopes.items():

        scope_y = y[scope_mask]

        scope_groups = groups[scope_mask]

        classes = np.unique(scope_y)

        distribution = engine.class_distribution(
            scope_y
        )

        # Full-training descriptive analysis only.
        for label in classes:

            class_mask = scope_y == label

            distribution_rows.append({

                "task": task,

                "analysis_scope": scope,

                "class_label": str(label),

                "records": int(
                    class_mask.sum()
                ),

                "percentage":

                    100 * class_mask.mean(),

                "similarity_groups":

                    len(np.unique(

                        scope_groups[class_mask]
                    )),

                "scope_records": len(scope_y),

                "imbalance_ratio":

                    engine.imbalance_ratio(scope_y)
            })

        # Only fitting-fold data is used below.
        for fold in [1, 2, 3]:

            fit_mask = (

                scope_mask

                & (folds != fold)
            )

            heldout_mask = (

                scope_mask

                & (folds == fold)
            )

            require(

                fit_mask.any()

                and heldout_mask.any(),

                f"Empty fold: {task} | {scope}"
            )

            X_fit = X[fit_mask]

            y_fit = y[fit_mask]

            groups_fit = groups[fit_mask]

            heldout_groups = groups[
                heldout_mask
            ]

            require(

                set(y_fit) == set(scope_y),

                f"Missing fitting class: {scope}"
            )

            require(

                not set(groups_fit).intersection(
                    heldout_groups
                ),

                "Fitting-heldout group leakage."
            )

            for strategy_id in engine.STRATEGIES:

                result = engine.apply_strategy(

                    y_fit,

                    groups_fit,

                    strategy_id
                )

                indices = result[
                    "selected_indices"
                ]

                weights = result[
                    "sample_weights"
                ]

                resampled = engine.materialize(

                    X_fit,

                    y_fit,

                    groups_fit,

                    result
                )

                validate_matrix(

                    resampled["X"],

                    feature_indices,

                    mask_indices
                )

                require(

                    np.array_equal(

                        resampled["X"],

                        X_fit[indices],

                        equal_nan=True
                    ),

                    "Resampled feature values changed."
                )

                require(

                    np.array_equal(

                        resampled["y"],

                        y_fit[indices]
                    ),

                    "Resampled target mismatch."
                )

                require(

                    not set(

                        resampled["groups"]

                    ).intersection(
                        heldout_groups
                    ),

                    "Resampling introduced leakage."
                )

                require(

                    set(resampled["y"])

                    == set(y_fit),

                    "Resampling lost a class."
                )

                experiment = {

                    "task": task,

                    "analysis_scope": scope,

                    "fold": fold,

                    "heldout_records":

                        int(heldout_mask.sum()),

                    "group_leakage": 0,

                    "feature_mask_consistency": True,

                    **{

                        key: value

                        for key, value in result.items()

                        if key not in {

                            "selected_indices",

                            "sample_weights",

                            "original_class_distribution",

                            "resulting_class_distribution",

                            "class_weight_mass"
                        }
                    }
                }

                experiment_rows.append(
                    experiment
                )

                for label in classes:

                    original_count = int(

                        (y_fit == label).sum()
                    )

                    selected_mask = (

                        resampled["y"] == label
                    )

                    resulting_count = int(

                        selected_mask.sum()
                    )

                    class_weights = weights[
                        selected_mask
                    ]

                    weight_rows.append({

                        "task": task,

                        "analysis_scope": scope,

                        "fold": fold,

                        "strategy_id": strategy_id,

                        "class_label": str(label),

                        "minimum_weight":

                            float(class_weights.min()),

                        "maximum_weight":

                            float(class_weights.max()),

                        "mean_weight":

                            float(class_weights.mean()),

                        "total_weight_mass":

                            float(class_weights.sum()),

                        "weighted_percentage":

                            100 * class_weights.sum()

                            / weights.sum()
                    })

                    resampling_rows.append({

                        "task": task,

                        "analysis_scope": scope,

                        "fold": fold,

                        "strategy_id": strategy_id,

                        "class_label": str(label),

                        "original_records":

                            original_count,

                        "resulting_records":

                            resulting_count,

                        "record_change":

                            resulting_count
                            - original_count,

                        "unique_source_records":

                            len(np.unique(

                                indices[selected_mask]
                            )),

                        "resulting_similarity_groups":

                            len(np.unique(

                                resampled["groups"][
                                    selected_mask
                                ]
                            )),

                        "resulting_percentage":

                            100 * resulting_count

                            / len(indices)
                    })

                # Do not save duplicate matrices.
                del resampled

            print(

                f"[PASS] {task} | "

                f"{scope} | fold {fold} | "

                "9 imbalance strategies"
            )

    require(

        np.array_equal(

            X,

            original,

            equal_nan=True
        ),

        "Original training matrix modified."
    )

    return (

        pd.DataFrame(distribution_rows),

        pd.DataFrame(weight_rows),

        pd.DataFrame(experiment_rows),

        pd.DataFrame(resampling_rows)
    )


# ============================================================
# 11. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 9.8: CLASS IMBALANCE HANDLING"
    )

    print("=" * 70)

    previous, handover, checks = (
        verify_previous_phase()
    )

    protected = verify_protected_artifacts()

    (

        schema,

        feature_indices,

        mask_indices

    ) = load_schema()

    synthetic = run_synthetic_tests(

        feature_indices,

        mask_indices
    )

    assignments = pd.read_csv(
        FOLD_PATH
    )

    require(

        len(assignments) == 8931,

        "Incorrect fold assignment coverage."
    )

    task_results = []

    for task in TASKS:

        task_results.append(

            analyze_task(

                task,

                assignments,

                feature_indices,

                mask_indices
            )
        )

    distribution = pd.concat(

        [result[0] for result in task_results],

        ignore_index=True
    )

    weights = pd.concat(

        [result[1] for result in task_results],

        ignore_index=True
    )

    experiments = pd.concat(

        [result[2] for result in task_results],

        ignore_index=True
    )

    resampling = pd.concat(

        [result[3] for result in task_results],

        ignore_index=True
    )

    # ========================================================
    # 12. VERIFY EXPERIMENT COVERAGE
    # ========================================================

    require(

        len(distribution) == 28,

        "Incorrect class distribution coverage."
    )

    require(

        len(experiments) == 270,

        "Incorrect strategy experiment coverage."
    )

    require(

        len(weights) == 756,

        "Incorrect weight analysis coverage."
    )

    require(

        len(resampling) == 756,

        "Incorrect resampling distribution coverage."
    )

    require(

        len(synthetic) == 28

        and synthetic["passed"].all(),

        "Synthetic validation failure."
    )

    keys = [

        "task",

        "analysis_scope",

        "fold",

        "strategy_id"
    ]

    require(

        not experiments.duplicated(keys).any(),

        "Duplicate experiment configurations."
    )

    require(

        not weights.duplicated(

            keys + ["class_label"]

        ).any(),

        "Duplicate weight analysis rows."
    )

    require(

        not resampling.duplicated(

            keys + ["class_label"]

        ).any(),

        "Duplicate resampling analysis rows."
    )

    require(

        experiments["group_leakage"].eq(0).all(),

        "Group leakage detected."
    )

    require(

        experiments[
            "feature_mask_consistency"
        ].all(),

        "Feature-mask validation failure."
    )

    baseline = experiments[

        experiments["strategy_id"].eq("B01")
    ]

    require(

        len(baseline) == 30,

        "Baseline experiment coverage mismatch."
    )

    require(

        baseline["original_records"]

        .eq(baseline["resulting_records"])

        .all(),

        "Baseline record counts changed."
    )

    fully_resampled = experiments[

        experiments["strategy_id"].isin(

            ["B07", "B09"]
        )
    ]

    require(

        np.allclose(

            fully_resampled[
                "resulting_imbalance_ratio"
            ],

            1.0
        ),

        "Full resampling balance failure."
    )

    fully_weighted = experiments[

        experiments["strategy_id"].isin(

            ["B02", "B05"]
        )
    ]

    require(

        np.allclose(

            fully_weighted[
                "weighted_imbalance_ratio"
            ],

            1.0
        ),

        "Class weighting balance failure."
    )

    # ========================================================
    # 13. SAVE CSV REPORTS
    # ========================================================

    reports = {

        "class_imbalance_distribution.csv":
            distribution,

        "class_weight_analysis.csv":
            weights,

        "class_imbalance_experiments.csv":
            experiments,

        "class_resampling_distribution.csv":
            resampling,

        "class_imbalance_synthetic_tests.csv":
            synthetic
    }

    output_hashes = {}

    for filename, frame in reports.items():

        path = REPORTS_DIR / filename

        frame.to_csv(

            path,

            index=False
        )

        reloaded = pd.read_csv(path)

        require(

            reloaded.shape == frame.shape,

            f"Report serialization failed: {filename}"
        )

        output_hashes[
            relative_path(path)
        ] = sha256_file(path)

    # ========================================================
    # 14. CREATE PHASE 9.9 HANDOVER
    # ========================================================

    engine_path = (

        PROJECT_ROOT

        / "src"

        / "class_imbalance_engine.py"
    )

    engine_hash = sha256_file(
        engine_path
    )

    next_handover = {

        "source_phase": "9.8",

        "destination_phase": "9.9",

        "imbalance_engine":

            relative_path(engine_path),

        "imbalance_engine_sha256":

            engine_hash,

        "candidate_strategies":

            ClassImbalanceEngine.STRATEGIES,

        "partial_resampling_strength": 0.5,

        "full_resampling_strength": 1.0,

        "random_state": RANDOM_STATE,

        "experimental_fold_assignment_path":

            relative_path(FOLD_PATH),

        "experimental_fold_assignment_sha256":

            sha256_file(FOLD_PATH),

        "apply_weighting_inside_cv_folds":

            True,

        "apply_resampling_inside_cv_folds":

            True,

        "preserve_original_heldout_distribution":

            True,

        "preserve_original_validation_distribution":

            True,

        "preserve_original_test_distribution":

            True,

        "all_features_baseline_required":

            True,

        "unweighted_baseline_required":

            True,

        "preserve_feature_mask_consistency":

            True,

        "preserve_source_group_identity":

            True,

        "standard_smote_enabled":

            False,

        "synthetic_geometric_samples_enabled":

            False,

        "reference_only_asanas":

            sorted(REFERENCE_ONLY_ASANAS),

        "reference_only_asanas_for_binary_training":

            False,

        "final_imbalance_strategy_selected":

            False,

        "imbalance_policy_frozen":

            False,

        "formal_group_aware_cv_required":

            True,

        "ready_for_phase_9_9":

            True
    }

    write_json(

        HANDOVER_PATH,

        next_handover
    )

    output_hashes[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(HANDOVER_PATH)

    # ========================================================
    # 15. VERIFY PROTECTED INPUTS
    # ========================================================

    for name, expected in protected.items():

        require(

            sha256_file(
                PROJECT_ROOT / name
            ) == expected,

            f"Protected artifact modified: {name}"
        )

    schema.verify_implementation_files()

    # ========================================================
    # 16. BUILD STRATEGY SUMMARY
    # ========================================================

    strategy_summary = {}

    for strategy_id in (
        ClassImbalanceEngine.STRATEGIES
    ):

        subset = experiments[

            experiments["strategy_id"].eq(
                strategy_id
            )
        ]

        strategy_summary[strategy_id] = {

            "strategy_name":

                ClassImbalanceEngine.STRATEGIES[
                    strategy_id
                ],

            "experiments":

                len(subset),

            "mean_original_imbalance_ratio":

                float(

                    subset[
                        "original_imbalance_ratio"
                    ].mean()
                ),

            "mean_resulting_imbalance_ratio":

                float(

                    subset[
                        "resulting_imbalance_ratio"
                    ].mean()
                ),

            "mean_weighted_imbalance_ratio":

                float(

                    subset[
                        "weighted_imbalance_ratio"
                    ].mean()
                ),

            "mean_group_retention_percentage":

                float(

                    subset[
                        "similarity_group_retention_percentage"
                    ].mean()
                ),

            "mean_source_effective_sample_size":

                float(

                    subset[
                        "source_effective_sample_size"
                    ].mean()
                ),

            "total_duplicate_occurrences":

                int(

                    subset[
                        "duplicate_records"
                    ].sum()
                ),

            "total_excluded_source_occurrences":

                int(

                    subset[
                        "excluded_source_records"
                    ].sum()
                )
        }

    # ========================================================
    # 17. FINAL SUMMARY
    # ========================================================

    summary = {

        "phase": "9.8",

        "phase_name": "Class Imbalance Handling",

        "created_at_utc":

            datetime.now(
                timezone.utc
            ).isoformat(),

        "source_phase": "9.7",

        "previous_phase_checks_passed":

            sum(bool(v) for v in checks.values()),

        "previous_phase_checks_total":

            len(checks),

        "analysis_partition": "train",

        "primary_tasks_analyzed": 2,

        "asana_training_records": 4515,

        "supervised_correctness_training_records": 4416,

        "asana_classes": 10,

        "supervised_correctness_asanas": 8,

        "geometric_features": 125,

        "availability_masks": 125,

        "candidate_predictors": 250,

        "analysis_scopes": 10,

        "experimental_folds": 3,

        "fitting_fold_analyses": 30,

        "candidate_imbalance_strategies": 9,

        "imbalance_strategy_experiments":

            len(experiments),

        "baseline_experiments":

            len(baseline),

        "class_distribution_rows":

            len(distribution),

        "class_weight_analysis_rows":

            len(weights),

        "resampling_distribution_rows":

            len(resampling),

        "synthetic_tests_total":

            len(synthetic),

        "synthetic_tests_passed":

            int(synthetic["passed"].sum()),

        "strategy_summary":

            strategy_summary,

        "class_distribution_analysis_completed":

            True,

        "balanced_class_weighting_validated":

            True,

        "square_root_weighting_validated":

            True,

        "similarity_group_weighting_validated":

            True,

        "combined_group_class_weighting_validated":

            True,

        "random_oversampling_validated":

            True,

        "random_undersampling_validated":

            True,

        "source_effective_sample_size_calculated":

            True,

        "feature_mask_consistency_preserved":

            True,

        "all_target_classes_retained":

            True,

        "source_group_identity_preserved":

            True,

        "original_dataset_distribution_preserved":

            True,

        "candidate_resampling_evaluated":

            True,

        "permanent_resampling_applied":

            False,

        "standard_smote_applied":

            False,

        "synthetic_geometric_records_generated":

            0,

        "group_leakage":

            0,

        "primary_records_removed":

            0,

        "validation_records_analyzed":

            0,

        "test_records_analyzed":

            0,

        "models_trained":

            0,

        "final_imbalance_strategy_selected":

            False,

        "imbalance_policy_frozen":

            False,

        "protected_files_verified":

            len(protected),

        "protected_files_unchanged":

            True,

        "frozen_implementations_unchanged":

            True,

        "csv_reports_generated":

            5,

        "output_report_sha256":

            output_hashes,

        "class_imbalance_engine_sha256":

            engine_hash,

        "class_imbalance_analysis_completed":

            True,

        "ready_for_phase_9_9":

            True,

        "ready_for_direct_model_fitting":

            False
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

    print("PHASE 9.8 FINAL SUMMARY")

    print("=" * 70)

    print(

        json.dumps(

            summary,

            indent=4
        )
    )

    print("\nPHASE 9.8 COMPLETED SUCCESSFULLY")

    print("READY FOR PHASE 9.9")

    print("GROUP-AWARE CROSS-VALIDATION CONFIGURATION")


if __name__ == "__main__":

    main()
