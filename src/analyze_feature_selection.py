
"""
Phase 9.7 - Feature Redundancy and Selection Strategies

Training-only feature selection experiments.

No final feature subset selection.
No model training.
No original dataset modification.
"""

import json
import hashlib

from itertools import combinations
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

from feature_selection_engine import (
    FeatureSelectionEngine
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
    / "feature_relevance_summary.json"
)

PREVIOUS_HANDOVER_PATH = (
    REPORTS_DIR
    / "feature_relevance_handover.json"
)

FOLD_PATH = (
    REPORTS_DIR
    / "missing_value_fold_assignments.csv"
)

SUMMARY_PATH = (
    REPORTS_DIR
    / "feature_selection_summary.json"
)

HANDOVER_PATH = (
    REPORTS_DIR
    / "feature_selection_handover.json"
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

K_VALUES = [
    25, 50, 75, 100, 125
]

CORRELATION_THRESHOLDS = [
    0.90, 0.95, 0.98
]

METHODS = [
    "anova",
    "mutual_information",
    "consensus"
]

MODES = [
    "geometry",
    "masks",
    "paired"
]

MIN_PAIR_SAMPLES = 100

RANDOM_STATE = 42


# ============================================================
# 2. UTILITIES
# ============================================================

def require(condition, message):

    if not condition:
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
# 3. VERIFY PHASE 9.6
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
            summary["phase"] == "9.6",

        "previous_phase_completed":
            summary[
                "feature_relevance_analysis_completed"
            ],

        "ready_for_phase_9_7":
            summary["ready_for_phase_9_7"],

        "geometric_feature_count":
            summary["geometric_features"] == 125,

        "availability_mask_count":
            summary["availability_masks"] == 125,

        "candidate_predictor_count":
            summary["candidate_predictors"] == 250,

        "training_only_analysis":
            summary["analysis_partition"] == "train",

        "fold_score_coverage":
            summary["fold_score_rows"] == 7500,

        "aggregated_ranking_coverage":
            summary["aggregated_ranking_rows"] == 2500,

        "synthetic_tests_passed":
            summary["synthetic_tests_passed"] == 20,

        "no_group_leakage":
            summary["group_leakage"] == 0,

        "no_previous_selection":
            not summary["feature_selection_applied"],

        "no_features_removed":
            summary["features_removed"] == 0,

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
                "refit_feature_selection_inside_cv_folds"
            ],

        "aggregate_rankings_not_reused":
            not handover[
                "use_aggregate_rankings_directly_for_cv"
            ]
    }

    for name, passed in checks.items():

        require(
            bool(passed),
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

    def register_report(path):

        content = read_json(path)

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

                register(name, expected)

        return content

    summary_names = [

        "model_preparation_input_summary.json",

        "predictor_target_separation_summary.json",

        "missing_value_analysis_summary.json",

        "missing_value_strategy_summary.json",

        "feature_scaling_summary.json",

        "feature_relevance_summary.json"
    ]

    summaries = {}

    for name in summary_names:

        summaries[name] = register_report(
            REPORTS_DIR / name
        )

    historical = pd.read_csv(

        REPORTS_DIR
        / "model_preparation_input_inventory.csv"
    )

    require(
        len(historical) == 106,
        "Historical inventory count mismatch."
    )

    for row in historical.itertuples(
        index=False
    ):

        require(
            row.expected_sha256
            == row.actual_sha256,
            "Historical inventory mismatch."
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
        "Separated inventory count mismatch."
    )

    require(
        separated["file_path"].is_unique,
        "Duplicate separated artifact paths."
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

    register(

        "src/missing_value_transformer.py",

        summaries[
            "missing_value_strategy_summary.json"
        ]["missing_value_transformer_sha256"]
    )

    register(

        "src/feature_scaling_transformer.py",

        summaries[
            "feature_scaling_summary.json"
        ]["feature_scaling_transformer_sha256"]
    )

    register(

        "src/feature_relevance_engine.py",

        summaries[
            "feature_relevance_summary.json"
        ]["feature_relevance_engine_sha256"]
    )

    scaling_handover = read_json(

        REPORTS_DIR
        / "feature_scaling_handover.json"
    )

    register(

        relative_path(FOLD_PATH),

        scaling_handover[
            "experimental_fold_assignment_sha256"
        ]
    )

    for name, expected in protected.items():

        require(

            sha256_file(PROJECT_ROOT / name)
            == expected,

            f"Protected artifact changed: {name}"
        )

    print(
        "Protected artifacts verified:",
        len(protected)
    )

    return protected


# ============================================================
# 5. LOAD FROZEN FEATURE SCHEMA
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
        len(names) == 250,
        "Incorrect predictor count."
    )

    feature_schema = pd.read_csv(

        REPORTS_DIR
        / "final_feature_schema.csv"
    )

    pairs = dict(zip(

        feature_schema["feature_name"],

        feature_schema["availability_mask_name"]
    ))

    require(

        all(

            pairs[names[feature]]
            == names[mask]

            for feature, mask in zip(
                feature_indices,
                mask_indices
            )
        ),

        "Frozen feature-mask pairing mismatch."
    )

    return (
        schema,
        names,
        feature_indices,
        mask_indices
    )


# ============================================================
# 6. SYNTHETIC VALIDATION
# ============================================================

def run_synthetic_tests(
    names,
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

    rng = np.random.default_rng(42)

    y = np.repeat(
        ["A", "B"],
        100
    )

    geometry = rng.normal(
        size=(200, 125)
    )

    # Strong class-discriminating feature.
    geometry[:, 0] = (

        np.repeat([0.0, 10.0], 100)

        + rng.normal(0, 0.1, 200)
    )

    # Perfect positive correlation.
    geometry[:, 1] = geometry[:, 0] * 2

    # Perfect negative correlation.
    geometry[:, 2] = -geometry[:, 0]

    # Constant feature.
    geometry[:, 3] = 1.0

    # Entirely missing feature.
    geometry[:, 4] = np.nan

    # Near-constant feature.
    geometry[:, 5] = 1.0
    geometry[0, 5] = 2.0

    # Missing observations.
    geometry[:120, 6] = np.nan

    # Class-associated missingness.
    geometry[:100, 7] = np.nan

    X = np.empty(
        (200, 250),
        dtype=np.float64
    )

    X[:, feature_indices] = geometry

    X[:, mask_indices] = (
        np.isfinite(geometry)
        .astype(np.float64)
    )

    original = X.copy()

    engine = FeatureSelectionEngine(

        names,

        feature_indices,

        mask_indices,

        min_pair_samples=100
    )

    engine.fit(X, y)

    variance = (
        engine.variance_report_
        .set_index("predictor_index")
    )

    # Tests 1-4.

    check(

        "variance_report_coverage",

        len(variance) == 250
    )

    check(

        "constant_feature_detected",

        variance.loc[
            feature_indices[3],
            "constant_feature"
        ]
    )

    check(

        "all_missing_feature_detected",

        variance.loc[
            feature_indices[4],
            "all_missing"
        ]
    )

    check(

        "near_constant_feature_detected",

        variance.loc[
            feature_indices[5],
            "near_constant_feature"
        ]
    )

    # Tests 5-8.

    correlations = (
        engine.correlation_report_
    )

    check(

        "correlation_pair_count",

        len(correlations) == 7750
    )

    def find_pair(a, b):

        return correlations[

            correlations[
                "feature_index_a"
            ].eq(feature_indices[a])

            & correlations[
                "feature_index_b"
            ].eq(feature_indices[b])

        ].iloc[0]

    positive = find_pair(0, 1)

    negative = find_pair(0, 2)

    insufficient = find_pair(0, 6)

    check(

        "positive_correlation_detected",

        np.isclose(
            positive["pearson_correlation"],
            1.0
        )
    )

    check(

        "negative_correlation_detected",

        np.isclose(
            negative["pearson_correlation"],
            -1.0
        )
    )

    check(

        "insufficient_pair_support_detected",

        not insufficient["sufficient_support"]
    )

    # Tests 9-12.

    unpruned = engine.select(

        k=25,

        method="anova",

        mode="geometry"
    )

    pruned = engine.select(

        k=25,

        method="anova",

        mode="geometry",

        correlation_threshold=0.95
    )

    check(

        "top_k_limit_preserved",

        unpruned[
            "selected_predictor_count"
        ] <= 25
    )

    check(

        "constant_feature_excluded",

        feature_indices[3]

        not in unpruned["selected_indices"]
    )

    check(

        "all_missing_feature_excluded",

        feature_indices[4]

        not in unpruned["selected_indices"]
    )

    check(

        "correlated_features_pruned",

        len(

            set(pruned["selected_indices"])

            & set(feature_indices[:3])

        ) <= 1
    )

    # Tests 13-16.

    paired = engine.select(

        k=25,

        method="consensus",

        mode="paired"
    )

    mask_only = engine.select(

        k=25,

        method="mutual_information",

        mode="masks"
    )

    check(

        "paired_predictor_count",

        paired["selected_predictor_count"]

        == 2 * paired["selected_base_count"]
    )

    selected = set(
        paired["selected_indices"]
    )

    check(

        "feature_mask_pairing_preserved",

        all(

            (feature in selected)
            == (mask in selected)

            for feature, mask in zip(

                feature_indices,

                mask_indices
            )
        )
    )

    check(

        "mask_only_selection_valid",

        set(
            mask_only["selected_indices"]
        ).issubset(mask_indices)
    )

    check(

        "frozen_predictor_order_preserved",

        paired["selected_indices"]

        == sorted(
            paired["selected_indices"]
        )
    )

    # Tests 17-20.

    transformed = engine.transform(

        X,

        paired["selected_indices"]
    )

    check(

        "transform_dimensions_correct",

        transformed.shape == (

            len(X),

            paired["selected_predictor_count"]
        )
    )

    check(

        "transform_values_preserved",

        np.array_equal(

            transformed,

            X[:, paired["selected_indices"]],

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

        "all_features_baseline_preserved",

        engine.baseline(
            "paired"
        )["selected_predictor_count"] == 250
    )

    # Tests 21-24.

    check(

        "geometry_baseline_preserved",

        engine.baseline(
            "geometry"
        )["selected_predictor_count"] == 125
    )

    check(

        "mask_baseline_preserved",

        engine.baseline(
            "masks"
        )["selected_predictor_count"] == 125
    )

    check(

        "identical_subset_stability",

        engine.jaccard_similarity(

            [1, 2, 3],

            [1, 2, 3]

        ) == 1.0
    )

    check(

        "disjoint_subset_stability",

        engine.jaccard_similarity(

            [1, 2],

            [3, 4]

        ) == 0.0
    )

    return pd.DataFrame(tests)


# ============================================================
# 7. LOAD TRAINING TASK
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

        f"Incorrect matrix shape: {task}"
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

            "Training row alignment mismatch."
        )

    require(

        metadata["split"].eq("train").all(),

        "Nontraining records detected."
    )

    require(

        metadata["sha256"].is_unique,

        "Duplicate training hashes."
    )

    require(

        targets["target"].notna().all(),

        "Missing targets."
    )

    require(

        groups["similarity_group_id"]
        .notna().all(),

        "Missing similarity groups."
    )

    require(

        np.array_equal(

            groups["similarity_group_id"]
            .astype(str).to_numpy(),

            metadata["similarity_group_id"]
            .astype(str).to_numpy()
        ),

        "Metadata group alignment failure."
    )

    fold_data = (

        assignments[
            assignments["task"] == task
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

        "Fold row index mismatch."
    )

    for column, values in [

        ("sha256", metadata["sha256"]),

        (
            "similarity_group_id",
            groups["similarity_group_id"]
        ),

        ("target", targets["target"]),

        ("task_class", targets["task_class"])
    ]:

        require(

            np.array_equal(

                fold_data[column]
                .astype(str).to_numpy(),

                values.astype(str).to_numpy()
            ),

            f"Fold alignment failure: {column}"
        )

    folds = fold_data[
        "heldout_fold"
    ].to_numpy()

    require(

        set(folds) == {1, 2, 3},

        "Incorrect experimental folds."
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

        targets["target"]
        .astype(str).to_numpy(),

        groups["similarity_group_id"]
        .astype(str).to_numpy(),

        metadata,

        folds
    )


# ============================================================
# 8. EXPERIMENT CONFIGURATIONS
# ============================================================

def build_configurations():

    configurations = []

    # Three unfiltered baselines.
    for mode in MODES:

        configurations.append({

            "method": "baseline",

            "mode": mode,

            "k": 125,

            "threshold": None
        })

    # 45 unpruned Top-K configurations.
    for method in METHODS:

        for mode in MODES:

            for k in K_VALUES:

                configurations.append({

                    "method": method,

                    "mode": mode,

                    "k": k,

                    "threshold": None
                })

    # 90 correlation-pruned configurations.
    for method in METHODS:

        for mode in [
            "geometry",
            "paired"
        ]:

            for k in K_VALUES:

                for threshold in (
                    CORRELATION_THRESHOLDS
                ):

                    configurations.append({

                        "method": method,

                        "mode": mode,

                        "k": k,

                        "threshold": threshold
                    })

    require(

        len(configurations) == 138,

        "Configuration count mismatch."
    )

    return configurations


def configuration_id(configuration):

    threshold = configuration[
        "threshold"
    ]

    threshold_name = (

        "none"

        if threshold is None

        else f"{threshold:.2f}"
    )

    return (

        f"{configuration['method']}__"

        f"{configuration['mode']}__"

        f"k{configuration['k']}__"

        f"corr{threshold_name}"
    )


# ============================================================
# 9. ANALYZE TASK AND FITTING FOLDS
# ============================================================

def analyze_task(
    task,
    assignments,
    names,
    feature_indices,
    mask_indices,
    configurations
):

    (
        X,
        y,
        groups,
        metadata,
        folds
    ) = load_training_task(
        task,
        assignments
    )

    original = X.copy()

    scopes = {

        "overall": np.ones(
            len(X),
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
            "Incorrect correctness labels."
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

            "Incorrect supported asana classes."
        )

        for asana in asanas:

            scopes[asana] = (

                metadata["asana_name"]
                .astype(str).to_numpy()

                == asana
            )

    correlation_reports = []

    variance_reports = []

    experiments = []

    membership = []

    subset_registry = {}

    for scope, scope_mask in scopes.items():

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

                f"Empty fold: {scope}"
            )

            require(

                not set(
                    groups[fit_mask]
                ).intersection(
                    groups[heldout_mask]
                ),

                "Group leakage detected."
            )

            X_fit = X[fit_mask]

            y_fit = y[fit_mask]

            require(

                set(y_fit)
                == set(y[scope_mask]),

                f"Missing fitting class: {scope}"
            )

            engine = FeatureSelectionEngine(

                names,

                feature_indices,

                mask_indices,

                min_pair_samples=MIN_PAIR_SAMPLES,

                random_state=RANDOM_STATE
            )

            # Only fitting data and fitting labels
            # are passed to the selector.

            engine.fit(
                X_fit,
                y_fit
            )

            correlations = (
                engine.correlation_report_.copy()
            )

            correlations["task"] = task

            correlations["analysis_scope"] = scope

            correlations["fold"] = fold

            correlation_reports.append(
                correlations
            )

            variance = (
                engine.variance_report_.copy()
            )

            variance["task"] = task

            variance["analysis_scope"] = scope

            variance["fold"] = fold

            variance_reports.append(
                variance
            )

            for configuration in configurations:

                method = configuration["method"]

                mode = configuration["mode"]

                identifier = configuration_id(
                    configuration
                )

                if method == "baseline":

                    result = engine.baseline(
                        mode
                    )

                else:

                    result = engine.select(

                        k=configuration["k"],

                        method=method,

                        mode=mode,

                        correlation_threshold=
                            configuration["threshold"]
                    )

                indices = result[
                    "selected_indices"
                ]

                require(

                    indices == sorted(set(indices)),

                    "Invalid selected predictor order."
                )

                require(

                    len(indices) <= 250,

                    "Too many selected predictors."
                )

                selected_set = set(indices)

                if mode == "paired":

                    require(

                        all(

                            (feature in selected_set)

                            == (mask in selected_set)

                            for feature, mask in zip(

                                feature_indices,

                                mask_indices
                            )
                        ),

                        "Feature-mask pairing failure."
                    )

                elif mode == "geometry":

                    require(

                        selected_set.issubset(
                            feature_indices
                        ),

                        "Mask included in geometry mode."
                    )

                else:

                    require(

                        selected_set.issubset(
                            mask_indices
                        ),

                        "Geometry included in mask mode."
                    )

                # Check transform behavior using
                # fitting data only.

                if indices:

                    transformed = engine.transform(

                        X_fit[:5],

                        indices
                    )

                    require(

                        np.array_equal(

                            transformed,

                            X_fit[:5, indices],

                            equal_nan=True
                        ),

                        "Transform verification failed."
                    )

                row = {

                    "task": task,

                    "analysis_scope": scope,

                    "fold": fold,

                    "configuration_id": identifier,

                    "fit_records": len(X_fit),

                    "heldout_records":
                        int(heldout_mask.sum()),

                    "fit_similarity_groups":
                        len(np.unique(
                            groups[fit_mask]
                        )),

                    **{

                        key: value

                        for key, value in result.items()

                        if key not in {

                            "selected_indices",

                            "selected_names"
                        }
                    },

                    "predictor_reduction_percentage":

                        100 * (
                            1 - len(indices) / 250
                        )
                }

                experiments.append(row)

                for index in indices:

                    membership.append({

                        "task": task,

                        "analysis_scope": scope,

                        "fold": fold,

                        "configuration_id": identifier,

                        "predictor_index": index,

                        "predictor_name": names[index],

                        "predictor_type":

                            "geometric_feature"

                            if index in feature_indices

                            else "availability_mask"
                    })

                key = (
                    task,
                    scope,
                    identifier
                )

                subset_registry.setdefault(
                    key,
                    {}
                )[fold] = indices

            print(

                f"[PASS] {task} | "

                f"{scope} | fold {fold} | "

                f"{len(configurations)} configurations"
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

        pd.concat(
            correlation_reports,
            ignore_index=True
        ),

        pd.concat(
            variance_reports,
            ignore_index=True
        ),

        pd.DataFrame(experiments),

        pd.DataFrame(membership),

        subset_registry
    )


# ============================================================
# 10. SUBSET STABILITY
# ============================================================

def analyze_stability(registry):

    rows = []

    for key, fold_subsets in registry.items():

        task, scope, identifier = key

        require(

            set(fold_subsets) == {1, 2, 3},

            "Incomplete subset stability coverage."
        )

        similarities = []

        for a, b in combinations(
            [1, 2, 3],
            2
        ):

            similarity = (

                FeatureSelectionEngine
                .jaccard_similarity(

                    fold_subsets[a],

                    fold_subsets[b]
                )
            )

            similarities.append(similarity)

        valid = [

            value

            for value in similarities

            if np.isfinite(value)
        ]

        rows.append({

            "task": task,

            "analysis_scope": scope,

            "configuration_id": identifier,

            "jaccard_fold_1_2":
                similarities[0],

            "jaccard_fold_1_3":
                similarities[1],

            "jaccard_fold_2_3":
                similarities[2],

            "valid_fold_comparisons":
                len(valid),

            "mean_jaccard_similarity":

                float(np.mean(valid))

                if valid

                else np.nan,

            "minimum_jaccard_similarity":

                float(min(valid))

                if valid

                else np.nan,

            "mean_selected_predictors":

                float(np.mean([

                    len(indices)

                    for indices in
                    fold_subsets.values()
                ]))
        })

    return pd.DataFrame(rows)


# ============================================================
# 11. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 9.7: "
        "FEATURE REDUNDANCY AND SELECTION STRATEGIES"
    )

    print("=" * 70)

    previous, previous_handover, checks = (
        verify_previous_phase()
    )

    protected = verify_protected_artifacts()

    (
        schema,
        names,
        feature_indices,
        mask_indices
    ) = load_schema()

    synthetic = run_synthetic_tests(

        names,

        feature_indices,

        mask_indices
    )

    assignments = pd.read_csv(
        FOLD_PATH
    )

    require(

        len(assignments) == 8931,

        "Experimental fold assignment mismatch."
    )

    configurations = build_configurations()

    all_correlations = []

    all_variances = []

    all_experiments = []

    all_membership = []

    registry = {}

    for task in TASKS:

        (
            correlations,
            variances,
            experiments,
            membership,
            task_registry
        ) = analyze_task(

            task,

            assignments,

            names,

            feature_indices,

            mask_indices,

            configurations
        )

        all_correlations.append(
            correlations
        )

        all_variances.append(
            variances
        )

        all_experiments.append(
            experiments
        )

        all_membership.append(
            membership
        )

        registry.update(
            task_registry
        )

    correlations = pd.concat(

        all_correlations,

        ignore_index=True
    )

    variances = pd.concat(

        all_variances,

        ignore_index=True
    )

    experiments = pd.concat(

        all_experiments,

        ignore_index=True
    )

    membership = pd.concat(

        all_membership,

        ignore_index=True
    )

    stability = analyze_stability(
        registry
    )

    # ========================================================
    # 12. EXPERIMENT COVERAGE VALIDATION
    # ========================================================

    require(

        len(correlations) == 232500,

        "Incorrect correlation pair coverage."
    )

    require(

        len(variances) == 7500,

        "Incorrect variance report coverage."
    )

    require(

        len(experiments) == 4140,

        "Incorrect experiment coverage."
    )

    require(

        len(stability) == 1380,

        "Incorrect stability report coverage."
    )

    require(

        len(synthetic) == 24

        and synthetic["passed"].all(),

        "Synthetic validation failed."
    )

    keys = [

        "task",

        "analysis_scope",

        "fold",

        "configuration_id"
    ]

    require(

        not experiments.duplicated(
            keys
        ).any(),

        "Duplicate experiment configurations."
    )

    require(

        not membership.duplicated(

            keys + ["predictor_index"]

        ).any(),

        "Duplicate subset membership."
    )

    counts = (

        membership.groupby(keys)

        .size()

        .rename("membership_count")

        .reset_index()
    )

    comparison = experiments.merge(

        counts,

        on=keys,

        how="left",

        validate="one_to_one"
    )

    require(

        comparison["membership_count"]

        .fillna(0)

        .eq(
            comparison[
                "selected_predictor_count"
            ]
        )

        .all(),

        "Subset membership count mismatch."
    )

    baselines = experiments[

        experiments["method"].eq(
            "baseline"
        )
    ]

    require(

        len(baselines) == 90,

        "Baseline coverage mismatch."
    )

    require(

        baselines.loc[

            baselines["mode"].eq("paired"),

            "selected_predictor_count"

        ].eq(250).all(),

        "All-features baseline modified."
    )

    # ========================================================
    # 13. SAVE REPORTS
    # ========================================================

    reports = {

        "feature_redundancy_pairs.csv":
            correlations,

        "feature_variance_analysis.csv":
            variances,

        "feature_selection_experiments.csv":
            experiments,

        "feature_selection_membership.csv":
            membership,

        "feature_selection_stability.csv":
            stability,

        "feature_selection_synthetic_tests.csv":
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

            f"Serialized report mismatch: {filename}"
        )

        output_hashes[
            relative_path(path)
        ] = sha256_file(path)

    # ========================================================
    # 14. CREATE HANDOVER
    # ========================================================

    engine_hash = sha256_file(

        PROJECT_ROOT

        / "src"

        / "feature_selection_engine.py"
    )

    handover = {

        "source_phase": "9.7",

        "destination_phase": "9.8",

        "selection_engine":
            "src/feature_selection_engine.py",

        "selection_engine_sha256":
            engine_hash,

        "candidate_feature_counts":
            K_VALUES,

        "correlation_thresholds":
            CORRELATION_THRESHOLDS,

        "minimum_pairwise_observations":
            MIN_PAIR_SAMPLES,

        "selection_methods":
            METHODS,

        "predictor_modes":
            MODES,

        "feature_indices":
            feature_indices,

        "mask_indices":
            mask_indices,

        "experimental_fold_assignment_path":
            relative_path(FOLD_PATH),

        "experimental_fold_assignment_sha256":
            sha256_file(FOLD_PATH),

        "candidate_subsets_for_research_only":
            True,

        "all_features_baseline_required":
            True,

        "geometry_only_baseline_required":
            True,

        "mask_only_baseline_required":
            True,

        "preserve_feature_mask_pairing":
            True,

        "refit_selector_inside_each_cv_fold":
            True,

        "reuse_global_rankings_for_cv":
            False,

        "final_feature_subset_selected":
            False,

        "final_correlation_threshold_selected":
            False,

        "final_feature_count_selected":
            False,

        "feature_selection_policy_frozen":
            False,

        "class_imbalance_analysis_required":
            True,

        "ready_for_phase_9_8":
            True
    }

    write_json(
        HANDOVER_PATH,
        handover
    )

    output_hashes[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(HANDOVER_PATH)

    # ========================================================
    # 15. VERIFY PROTECTED INPUTS
    # ========================================================

    for name, expected in protected.items():

        require(

            sha256_file(PROJECT_ROOT / name)
            == expected,

            f"Protected artifact modified: {name}"
        )

    schema.verify_implementation_files()

    # ========================================================
    # 16. FINAL SUMMARY
    # ========================================================

    redundant_counts = {}

    for threshold in CORRELATION_THRESHOLDS:

        redundant_counts[str(threshold)] = int(

            (

                correlations["sufficient_support"]

                & correlations[
                    "max_absolute_correlation"
                ].ge(threshold)

            ).sum()
        )

    summary = {

        "phase": "9.7",

        "phase_name":
            "Feature Redundancy and Selection Strategies",

        "created_at_utc":

            datetime.now(
                timezone.utc
            ).isoformat(),

        "source_phase": "9.6",

        "previous_phase_checks_passed":

            sum(
                bool(value)
                for value in checks.values()
            ),

        "previous_phase_checks_total":
            len(checks),

        "analysis_partition": "train",

        "primary_tasks_analyzed": 2,

        "asana_classes": 10,

        "supervised_correctness_asanas": 8,

        "geometric_features": 125,

        "availability_masks": 125,

        "candidate_predictors": 250,

        "analysis_scopes": 10,

        "experimental_folds": 3,

        "fitting_fold_analyses": 30,

        "candidate_feature_counts":
            K_VALUES,

        "correlation_thresholds":
            CORRELATION_THRESHOLDS,

        "minimum_pairwise_observations":
            MIN_PAIR_SAMPLES,

        "correlation_pair_rows":
            len(correlations),

        "variance_report_rows":
            len(variances),

        "configurations_per_fold":
            len(configurations),

        "selection_experiments":
            len(experiments),

        "baseline_experiments":
            len(baselines),

        "subset_membership_rows":
            len(membership),

        "stability_report_rows":
            len(stability),

        "constant_predictor_occurrences":

            int(
                variances[
                    "constant_feature"
                ].sum()
            ),

        "near_constant_predictor_occurrences":

            int(
                variances[
                    "near_constant_feature"
                ].sum()
            ),

        "all_missing_predictor_occurrences":

            int(
                variances[
                    "all_missing"
                ].sum()
            ),

        "redundant_pair_occurrences":
            redundant_counts,

        "requested_k_reached_experiments":

            int(
                experiments[
                    "requested_k_reached"
                ].sum()
            ),

        "empty_subset_experiments":

            int(
                experiments[
                    "empty_subset"
                ].sum()
            ),

        "synthetic_tests_total":
            len(synthetic),

        "synthetic_tests_passed":

            int(
                synthetic["passed"].sum()
            ),

        "pearson_analysis_completed":
            True,

        "spearman_analysis_completed":
            True,

        "variance_analysis_completed":
            True,

        "fold_specific_relevance_refitted":
            True,

        "aggregate_relevance_rankings_reused":
            False,

        "candidate_feature_selection_evaluated":
            True,

        "feature_mask_pairing_preserved":
            True,

        "all_features_baseline_preserved":
            True,

        "original_predictor_order_preserved":
            True,

        "group_leakage": 0,

        "imputation_applied": False,

        "feature_scaling_applied": False,

        "feature_selection_applied":
            False,

        "final_feature_subset_selected":
            False,

        "feature_selection_policy_frozen":
            False,

        "features_removed": 0,

        "primary_records_removed": 0,

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0,

        "models_trained": 0,

        "protected_files_verified":
            len(protected),

        "protected_files_unchanged":
            True,

        "frozen_implementations_unchanged":
            True,

        "csv_reports_generated": 6,

        "output_report_sha256":
            output_hashes,

        "feature_selection_engine_sha256":
            engine_hash,

        "feature_selection_analysis_completed":
            True,

        "ready_for_phase_9_8":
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

    print("PHASE 9.7 FINAL SUMMARY")

    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nPHASE 9.7 COMPLETED SUCCESSFULLY")

    print("READY FOR PHASE 9.8")

    print("CLASS IMBALANCE HANDLING")


if __name__ == "__main__":

    main()
