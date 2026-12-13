
"""
Phase 9.6 - Feature Importance and Relevance Analysis

Training-only statistical relevance analysis.

No classifier training.
No permanent feature selection.
No validation or test exploration.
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

from feature_relevance_engine import (
    FeatureRelevanceEngine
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

    / "feature_scaling_summary.json"
)

FOLD_PATH = (

    REPORTS_DIR

    / "missing_value_fold_assignments.csv"
)

SUMMARY_PATH = (

    REPORTS_DIR

    / "feature_relevance_summary.json"
)

FOLD_SCORE_PATH = (

    REPORTS_DIR

    / "feature_relevance_fold_scores.csv"
)

RANKING_PATH = (

    REPORTS_DIR

    / "feature_relevance_rankings.csv"
)

CLASS_STATISTICS_PATH = (

    REPORTS_DIR

    / "feature_relevance_class_statistics.csv"
)

FAMILY_PATH = (

    REPORTS_DIR

    / "feature_relevance_family_summary.csv"
)

SYNTHETIC_PATH = (

    REPORTS_DIR

    / "feature_relevance_synthetic_tests.csv"
)

HANDOVER_PATH = (

    REPORTS_DIR

    / "feature_relevance_handover.json"
)

PRIMARY_TASKS = [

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

MIN_CLASS_SAMPLES = 10

MIN_TOTAL_SAMPLES = 30


# ============================================================
# 2. GENERAL UTILITIES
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
        f"Missing file: {path}"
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
# 3. VERIFY PHASE 9.5
# ============================================================

def verify_previous_phase():

    summary = read_json(
        PREVIOUS_SUMMARY_PATH
    )

    checks = {

        "correct_previous_phase":
            summary["phase"] == "9.5",

        "feature_scaling_completed":
            summary["feature_scaling_completed"],

        "ready_for_phase_9_6":
            summary["ready_for_phase_9_6"],

        "all_scaling_experiments_passed":
            summary["scaling_experiments_passed"]
            == 150,

        "all_synthetic_tests_passed":
            summary["synthetic_tests_passed"]
            == 30,

        "correct_geometric_feature_count":
            summary["geometric_features"] == 125,

        "correct_predictor_count":
            summary["candidate_predictors"] == 250,

        "training_only_analysis":
            summary["analysis_partition"] == "train",

        "experimental_folds_reused":
            summary["experimental_folds_reused"],

        "zero_group_leakage":
            summary["group_leakage"] == 0,

        "availability_masks_not_scaled":
            not summary["availability_masks_scaled"],

        "no_final_scaling_strategy":
            not summary[
                "final_scaling_strategy_selected"
            ],

        "no_previous_feature_selection":
            not summary["feature_selection_applied"],

        "no_validation_analysis":
            summary["validation_records_analyzed"] == 0,

        "no_test_analysis":
            summary["test_records_analyzed"] == 0,

        "no_previous_model_training":
            summary["models_trained"] == 0,

        "protected_files_unchanged":
            summary["protected_files_unchanged"],

        "frozen_implementations_unchanged":
            summary["frozen_implementations_unchanged"]
    }

    for name, passed in checks.items():

        require(
            bool(passed),
            f"Previous phase check failed: {name}"
        )

        print(f"[PASS] {name}")

    return summary, checks


# ============================================================
# 4. PROTECTED ARTIFACT VERIFICATION
# ============================================================

def verify_protected_artifacts(previous):

    protected = {}

    def register(name, expected):

        if name in protected:

            require(
                protected[name] == expected,
                f"Conflicting hashes: {name}"
            )

        protected[name] = expected

    def register_hashes(hashes):

        for name, expected in hashes.items():

            register(name, expected)

    register_hashes(
        previous["output_report_sha256"]
    )

    register(

        "src/feature_scaling_transformer.py",

        previous[
            "feature_scaling_transformer_sha256"
        ]
    )

    previous_summaries = [

        "model_preparation_input_summary.json",

        "predictor_target_separation_summary.json",

        "missing_value_analysis_summary.json",

        "missing_value_strategy_summary.json",

        "feature_scaling_summary.json"
    ]

    for name in previous_summaries:

        path = REPORTS_DIR / name

        content = read_json(path)

        register(

            relative_path(path),

            sha256_file(path)
        )

        for key in [

            "output_report_sha256",

            "output_file_sha256"
        ]:

            register_hashes(
                content.get(key, {})
            )

    strategy_summary = read_json(

        REPORTS_DIR

        / "missing_value_strategy_summary.json"
    )

    register(

        "src/missing_value_transformer.py",

        strategy_summary[
            "missing_value_transformer_sha256"
        ]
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

    historical = pd.read_csv(

        REPORTS_DIR

        / "model_preparation_input_inventory.csv"
    )

    require(
        len(historical) == 106,
        "Incorrect historical inventory count."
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

    input_summary = read_json(

        REPORTS_DIR

        / "model_preparation_input_summary.json"
    )

    register(

        "results/reports/"
        "feature_engineering_completion_summary.json",

        input_summary[
            "completion_summary_current_sha256"
        ]
    )

    separated = pd.read_csv(

        REPORTS_DIR

        / "predictor_target_file_inventory.csv"
    )

    require(
        len(separated) == 72,
        "Incorrect separated dataset inventory."
    )

    require(
        separated["file_path"].is_unique,
        "Duplicate separated file paths."
    )

    for row in separated.itertuples(
        index=False
    ):

        register(

            row.file_path,

            row.sha256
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
# 5. LOAD FROZEN PREDICTOR SCHEMA
# ============================================================

def load_schema():

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    predictor_names = list(
        schema.predictor_names
    )

    feature_indices = [

        predictor_names.index(name)

        for name in schema.feature_names
    ]

    mask_indices = [

        predictor_names.index(name)

        for name in schema.mask_names
    ]

    require(

        len(feature_indices) == 125

        and len(mask_indices) == 125

        and len(predictor_names) == 250,

        "Incorrect frozen predictor dimensions."
    )

    feature_schema = pd.read_csv(

        REPORTS_DIR

        / "final_feature_schema.csv"
    )

    required_columns = {

        "feature_name",

        "availability_mask_name",

        "feature_family"
    }

    require(

        required_columns.issubset(
            feature_schema.columns
        ),

        "Frozen feature schema columns missing."
    )

    require(

        len(feature_schema) == 125,

        "Incorrect frozen feature schema size."
    )

    family_mapping = {}

    for row in feature_schema.itertuples(
        index=False
    ):

        family_mapping[
            row.feature_name
        ] = row.feature_family

        family_mapping[
            row.availability_mask_name
        ] = row.feature_family

    require(

        set(family_mapping)
        == set(predictor_names),

        "Feature family mapping mismatch."
    )

    return (

        schema,

        predictor_names,

        feature_indices,

        mask_indices,

        family_mapping
    )


# ============================================================
# 6. SYNTHETIC TESTS
# ============================================================

def run_synthetic_tests(engine):

    results = []

    def check(name, condition):

        passed = bool(condition)

        results.append({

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

    informative = np.concatenate([

        rng.normal(0, 0.2, 100),

        rng.normal(5, 0.2, 100)
    ])

    noise = rng.normal(
        0,
        1,
        200
    )

    constant = np.ones(200)

    informative_result = (
        engine.calculate_relevance(
            informative,
            y
        )
    )

    noise_result = (
        engine.calculate_relevance(
            noise,
            y
        )
    )

    constant_result = (
        engine.calculate_relevance(
            constant,
            y
        )
    )

    # 1-3: Informative feature detection.

    check(

        "informative_feature_eligible",

        informative_result["eligible"]
    )

    check(

        "informative_anova_exceeds_noise",

        informative_result["anova_f_score"]
        > noise_result["anova_f_score"]
    )

    check(

        "informative_mi_exceeds_noise",

        informative_result["mutual_information"]
        > noise_result["mutual_information"]
    )

    # 4-5: Constant features.

    check(

        "constant_anova_zero",

        constant_result["anova_f_score"] == 0
    )

    check(

        "constant_mi_zero",

        constant_result["mutual_information"] == 0
    )

    # 6-7: Missing value handling.

    partial = informative.copy()

    partial[::5] = np.nan

    partial_result = (
        engine.calculate_relevance(
            partial,
            y
        )
    )

    check(

        "observed_only_feature_count",

        partial_result["observed_records"] == 160
    )

    check(

        "missing_feature_count",

        partial_result["missing_records"] == 40
    )

    # 8: Completely missing feature.

    empty_result = (
        engine.calculate_relevance(

            np.full(200, np.nan),

            y
        )
    )

    check(

        "all_missing_feature_ineligible",

        not empty_result["eligible"]
    )

    # 9: Missing target class.

    missing_class = informative.copy()

    missing_class[100:] = np.nan

    check(

        "missing_class_ineligible",

        not engine.calculate_relevance(

            missing_class,

            y

        )["eligible"]
    )

    # 10: Insufficient class support.

    insufficient = informative.copy()

    insufficient[109:] = np.nan

    check(

        "insufficient_class_support_rejected",

        not engine.calculate_relevance(

            insufficient,

            y

        )["eligible"]
    )

    # 11: Binary availability mask.

    binary = np.repeat(
        [0, 1],
        100
    )

    binary_result = (
        engine.calculate_relevance(

            binary,

            y,

            discrete=True
        )
    )

    check(

        "binary_mask_information_detected",

        binary_result["mutual_information"] > 0.6
    )

    # 12: Constant availability mask.

    check(

        "constant_mask_information_zero",

        engine.calculate_relevance(

            constant,

            y,

            discrete=True

        )["mutual_information"] == 0
    )

    # 13: Reproducible MI.

    repeated = engine.calculate_relevance(

        informative,

        y
    )

    check(

        "mutual_information_reproducible",

        repeated["mutual_information"]

        == informative_result["mutual_information"]
    )

    # 14: Nonbinary masks rejected.

    rejected = False

    try:

        engine.calculate_relevance(

            np.full(200, 0.5),

            y,

            discrete=True
        )

    except ValueError:

        rejected = True

    check(

        "nonbinary_masks_rejected",

        rejected
    )

    # 15: Infinite measurements rejected.

    invalid = informative.copy()

    invalid[0] = np.inf

    rejected = False

    try:

        engine.calculate_relevance(
            invalid,
            y
        )

    except ValueError:

        rejected = True

    check(

        "infinite_values_rejected",

        rejected
    )

    # 16: Input array unchanged.

    original = partial.copy()

    engine.calculate_relevance(
        partial,
        y
    )

    check(

        "original_values_preserved",

        np.array_equal(

            original,

            partial,

            equal_nan=True
        )
    )

    # 17: Target alignment.

    rejected = False

    try:

        engine.calculate_relevance(

            informative,

            y[:-1]
        )

    except ValueError:

        rejected = True

    check(

        "target_alignment_verified",

        rejected
    )

    # 18: Single target class.

    check(

        "single_class_ineligible",

        not engine.calculate_relevance(

            informative,

            np.repeat("A", 200)

        )["eligible"]
    )

    # 19-20: Ranking stability.

    synthetic_folds = pd.DataFrame([

        {

            "task": "synthetic",

            "analysis_scope": "overall",

            "predictor_index": feature,

            "predictor_name": f"feature_{feature}",

            "predictor_type": "geometric_feature",

            "feature_family": "synthetic",

            "fold": fold,

            "eligible": (
                feature == 0 or fold != 3
            ),

            "anova_rank": 1.0,

            "mi_rank": 1.0,

            "normalized_rank": 0.0,

            "mutual_information": 0.5,

            "availability_percentage": 100.0
        }

        for feature in [0, 1]

        for fold in [1, 2, 3]
    ])

    ranking = engine.aggregate_rankings(
        synthetic_folds
    )

    check(

        "stable_feature_ranked",

        ranking.loc[

            ranking["predictor_index"] == 0,

            "ranking_eligible"

        ].iloc[0]
    )

    check(

        "unstable_feature_not_ranked",

        ranking.loc[

            ranking["predictor_index"] == 1,

            "final_rank"

        ].isna().all()
    )

    return pd.DataFrame(results)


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

        f"Incorrect training shape: {task}"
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

        "Missing target labels."
    )

    require(

        groups["similarity_group_id"].notna().all(),

        "Missing similarity groups."
    )

    group_vector = (

        groups["similarity_group_id"]

        .astype(str)

        .to_numpy()
    )

    require(

        np.array_equal(

            group_vector,

            metadata["similarity_group_id"]
            .astype(str).to_numpy()
        ),

        "Metadata group mismatch."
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

        "Incorrect fold assignment count."
    )

    require(

        np.array_equal(

            fold_data["row_index"].to_numpy(),

            np.arange(expected)
        ),

        "Fold row index mismatch."
    )

    for column, expected_values in [

        (
            "sha256",
            metadata["sha256"]
        ),

        (
            "similarity_group_id",
            groups["similarity_group_id"]
        ),

        (
            "target",
            targets["target"]
        ),

        (
            "task_class",
            targets["task_class"]
        )
    ]:

        require(

            np.array_equal(

                fold_data[column]
                .astype(str).to_numpy(),

                expected_values
                .astype(str).to_numpy()
            ),

            f"Fold alignment mismatch: {column}"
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

    y = targets[
        "target"
    ].astype(str).to_numpy()

    return (

        X,

        y,

        group_vector,

        metadata,

        folds
    )


# ============================================================
# 8. ANALYZE FEATURE RELEVANCE
# ============================================================

def analyze_task(

    task,

    engine,

    predictor_names,

    feature_indices,

    mask_indices,

    family_mapping,

    assignments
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

    geometry = X[:, feature_indices]

    masks = X[:, mask_indices]

    require(

        np.isin(masks, [0, 1]).all(),

        "Invalid availability masks."
    )

    require(

        np.array_equal(

            np.isfinite(geometry),

            masks.astype(bool)
        ),

        "Geometry-mask consistency failure."
    )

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

            len(asanas) == 8,

            "Expected eight supported asanas."
        )

        require(

            not set(asanas).intersection(
                REFERENCE_ONLY_ASANAS
            ),

            "Reference-only asana detected."
        )

        for asana in asanas:

            scopes[asana] = (

                metadata["asana_name"]

                .astype(str)

                .to_numpy()

                == asana
            )

    score_reports = []

    class_reports = []

    for scope, scope_mask in scopes.items():

        for fold in [1, 2, 3]:

            fit_mask = (

                (folds != fold)

                & scope_mask
            )

            heldout_mask = (

                (folds == fold)

                & scope_mask
            )

            require(

                fit_mask.any(),

                f"Empty fitting fold: {scope}"
            )

            require(

                heldout_mask.any(),

                f"Empty held-out fold: {scope}"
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

            scores = engine.score_matrix(

                X_fit,

                y_fit,

                predictor_names,

                feature_indices,

                mask_indices
            )

            scores["task"] = task

            scores["analysis_scope"] = scope

            scores["fold"] = fold

            scores["fit_records"] = len(X_fit)

            scores["heldout_records"] = int(
                heldout_mask.sum()
            )

            scores["fit_similarity_groups"] = len(

                np.unique(
                    groups[fit_mask]
                )
            )

            scores["feature_family"] = (

                scores["predictor_name"]

                .map(family_mapping)
            )

            require(

                scores["feature_family"]
                .notna().all(),

                "Missing feature family."
            )

            score_reports.append(scores)

            print(

                f"[PASS] {task} | "

                f"{scope} | fold {fold} | "

                f"eligible predictors: "

                f"{int(scores['eligible'].sum())}/250"
            )

        # Full-training descriptive statistics.
        # These are research reports, not fitted
        # feature-selection parameters.

        class_statistics = (

            engine.class_statistics(

                X[scope_mask],

                y[scope_mask],

                predictor_names,

                feature_indices
            )
        )

        class_statistics["task"] = task

        class_statistics[
            "analysis_scope"
        ] = scope

        class_statistics[
            "feature_family"
        ] = (

            class_statistics["predictor_name"]

            .map(family_mapping)
        )

        class_reports.append(
            class_statistics
        )

    require(

        np.array_equal(

            X,

            original,

            equal_nan=True
        ),

        "Original predictor matrix changed."
    )

    return (

        pd.concat(
            score_reports,
            ignore_index=True
        ),

        pd.concat(
            class_reports,
            ignore_index=True
        )
    )


# ============================================================
# 9. FEATURE FAMILY SUMMARY
# ============================================================

def summarize_families(rankings):

    report = rankings.copy()

    report["top_20"] = (

        report["final_rank"].notna()

        & report["final_rank"].le(20)
    )

    family_summary = (

        report.groupby([

            "task",

            "analysis_scope",

            "predictor_type",

            "feature_family"

        ], as_index=False)

        .agg(

            candidate_predictors=(
                "predictor_name",
                "size"
            ),

            stable_predictors=(
                "ranking_eligible",
                "sum"
            ),

            top_20_predictors=(
                "top_20",
                "sum"
            ),

            mean_availability_percentage=(
                "mean_availability_percentage",
                "mean"
            )
        )
    )

    family_summary[
        "stable_predictor_percentage"
    ] = (

        100

        * family_summary["stable_predictors"]

        / family_summary["candidate_predictors"]
    )

    return family_summary


# ============================================================
# 10. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 9.6: "
        "FEATURE IMPORTANCE AND RELEVANCE ANALYSIS"
    )

    print("=" * 70)

    previous, checks = (
        verify_previous_phase()
    )

    protected = (
        verify_protected_artifacts(previous)
    )

    (

        schema,

        predictor_names,

        feature_indices,

        mask_indices,

        family_mapping

    ) = load_schema()

    engine = FeatureRelevanceEngine(

        min_samples_per_class=MIN_CLASS_SAMPLES,

        min_total_samples=MIN_TOTAL_SAMPLES,

        random_state=RANDOM_STATE
    )

    synthetic = run_synthetic_tests(
        engine
    )

    assignments = pd.read_csv(
        FOLD_PATH
    )

    require(

        len(assignments) == 8931,

        "Incorrect experimental fold count."
    )

    all_scores = []

    all_classes = []

    for task in PRIMARY_TASKS:

        scores, classes = analyze_task(

            task,

            engine,

            predictor_names,

            feature_indices,

            mask_indices,

            family_mapping,

            assignments
        )

        all_scores.append(scores)

        all_classes.append(classes)

    fold_scores = pd.concat(

        all_scores,

        ignore_index=True
    )

    class_statistics = pd.concat(

        all_classes,

        ignore_index=True
    )

    rankings = engine.aggregate_rankings(
        fold_scores
    )

    family_summary = summarize_families(
        rankings
    )

    # ========================================================
    # 11. VERIFY EXPERIMENT COVERAGE
    # ========================================================

    require(

        len(fold_scores) == 7500,

        "Incorrect fold-score count."
    )

    require(

        len(rankings) == 2500,

        "Incorrect aggregated ranking count."
    )

    require(

        len(class_statistics) == 3500,

        "Incorrect class statistics count."
    )

    require(

        len(synthetic) == 20

        and synthetic["passed"].all(),

        "Synthetic validation failed."
    )

    coverage = (

        fold_scores.groupby([

            "task",

            "analysis_scope",

            "fold"

        ]).size()
    )

    require(

        len(coverage) == 30

        and coverage.eq(250).all(),

        "Incomplete experiment coverage."
    )

    require(

        not fold_scores.duplicated([

            "task",

            "analysis_scope",

            "fold",

            "predictor_index"

        ]).any(),

        "Duplicate relevance score rows."
    )

    require(

        rankings["evaluated_folds"]
        .eq(3).all(),

        "Incomplete fold ranking coverage."
    )

    require(

        rankings.loc[

            ~rankings["ranking_eligible"],

            "final_rank"

        ].isna().all(),

        "Ineligible feature incorrectly ranked."
    )

    # ========================================================
    # 12. SAVE REPORTS
    # ========================================================

    reports = {

        FOLD_SCORE_PATH:
            fold_scores,

        RANKING_PATH:
            rankings,

        CLASS_STATISTICS_PATH:
            class_statistics,

        FAMILY_PATH:
            family_summary,

        SYNTHETIC_PATH:
            synthetic
    }

    output_hashes = {}

    for path, frame in reports.items():

        frame.to_csv(
            path,
            index=False
        )

        reloaded = pd.read_csv(path)

        require(

            reloaded.shape == frame.shape,

            f"Serialized report mismatch: {path.name}"
        )

        output_hashes[

            relative_path(path)

        ] = sha256_file(path)

    # ========================================================
    # 13. TOP FEATURE SUMMARIES
    # ========================================================

    top_features = {}

    for task in PRIMARY_TASKS:

        top_features[task] = {}

        for predictor_type in [

            "geometric_feature",

            "availability_mask"
        ]:

            selected = rankings[

                (rankings["task"] == task)

                &

                (rankings["analysis_scope"] == "overall")

                &

                (rankings["predictor_type"]
                 == predictor_type)

                &

                rankings["ranking_eligible"]

            ].sort_values([

                "final_rank",

                "predictor_index"

            ]).head(10)

            top_features[task][predictor_type] = (

                selected["predictor_name"]

                .tolist()
            )

    # ========================================================
    # 14. PHASE 9.7 HANDOVER
    # ========================================================

    handover = {

        "source_phase": "9.6",

        "destination_phase": "9.7",

        "ranking_report":
            relative_path(RANKING_PATH),

        "fold_score_report":
            relative_path(FOLD_SCORE_PATH),

        "relevance_engine":
            "src/feature_relevance_engine.py",

        "relevance_engine_sha256":
            sha256_file(

                PROJECT_ROOT

                / "src"

                / "feature_relevance_engine.py"
            ),

        "feature_indices":
            feature_indices,

        "mask_indices":
            mask_indices,

        "ranking_methods": [

            "anova_f_score",

            "mutual_information"
        ],

        "minimum_samples_per_class":
            MIN_CLASS_SAMPLES,

        "minimum_total_samples":
            MIN_TOTAL_SAMPLES,

        "candidate_feature_counts": [

            25,

            50,

            75,

            100,

            125
        ],

        "rank_geometry_and_masks_separately":
            True,

        "observed_geometry_only":
            True,

        "preserve_missingness_information":
            True,

        "all_features_baseline_required":
            True,

        "mask_only_baseline_required":
            True,

        "geometry_only_baseline_required":
            True,

        "geometry_plus_masks_baseline_required":
            True,

        "global_correctness_analysis_exploratory":
            True,

        "per_asana_correctness_analysis_available":
            True,

        "aggregate_rankings_for_research_only":
            True,

        "refit_feature_selection_inside_cv_folds":
            True,

        "use_aggregate_rankings_directly_for_cv":
            False,

        "feature_selection_applied":
            False,

        "final_feature_subset_selected":
            False,

        "ready_for_phase_9_7":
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
    # 15. FINAL INPUT INTEGRITY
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

    summary = {

        "phase": "9.6",

        "phase_name":
            "Feature Importance and Relevance Analysis",

        "created_at_utc":

            datetime.now(
                timezone.utc
            ).isoformat(),

        "source_phase": "9.5",

        "previous_phase_checks_passed":
            sum(bool(v) for v in checks.values()),

        "previous_phase_checks_total":
            len(checks),

        "analysis_partition": "train",

        "primary_tasks":
            PRIMARY_TASKS,

        "primary_tasks_analyzed": 2,

        "asana_classes": 10,

        "supervised_correctness_asanas": 8,

        "reference_only_asanas":
            sorted(REFERENCE_ONLY_ASANAS),

        "geometric_features": 125,

        "availability_masks": 125,

        "candidate_predictors": 250,

        "ranking_methods": 2,

        "experimental_folds": 3,

        "experimental_folds_reused": True,

        "analysis_scopes": 10,

        "fold_analysis_experiments": 30,

        "fold_score_rows":
            len(fold_scores),

        "aggregated_ranking_rows":
            len(rankings),

        "class_statistics_rows":
            len(class_statistics),

        "family_summary_rows":
            len(family_summary),

        "eligible_fold_score_rows":

            int(
                fold_scores["eligible"].sum()
            ),

        "ineligible_fold_score_rows":

            int(
                (~fold_scores["eligible"]).sum()
            ),

        "stable_ranking_rows":

            int(
                rankings["ranking_eligible"].sum()
            ),

        "synthetic_tests_total":
            len(synthetic),

        "synthetic_tests_passed":

            int(
                synthetic["passed"].sum()
            ),

        "minimum_samples_per_class":
            MIN_CLASS_SAMPLES,

        "minimum_total_samples":
            MIN_TOTAL_SAMPLES,

        "top_features":
            top_features,

        "anova_analysis_completed": True,

        "mutual_information_analysis_completed":
            True,

        "availability_mask_analysis_completed":
            True,

        "per_asana_correctness_analysis_completed":
            True,

        "fold_ranking_stability_analyzed":
            True,

        "observed_geometry_only":
            True,

        "group_leakage": 0,

        "imputation_applied": False,

        "feature_scaling_applied": False,

        "feature_selection_applied": False,

        "final_feature_subset_selected": False,

        "features_removed": 0,

        "primary_records_removed": 0,

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0,

        "models_trained": 0,

        "original_training_matrices_unchanged":
            True,

        "protected_files_verified":
            len(protected),

        "protected_files_unchanged":
            True,

        "frozen_implementations_unchanged":
            True,

        "csv_reports_generated": 5,

        "output_report_sha256":
            output_hashes,

        "feature_relevance_engine_sha256":

            handover[
                "relevance_engine_sha256"
            ],

        "feature_relevance_analysis_completed":
            True,

        "ready_for_phase_9_7":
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

        "Summary serialization mismatch."
    )

    print("\n" + "=" * 70)

    print("PHASE 9.6 FINAL SUMMARY")

    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nPHASE 9.6 COMPLETED SUCCESSFULLY")

    print("READY FOR PHASE 9.7")

    print("FEATURE REDUNDANCY AND SELECTION STRATEGIES")


if __name__ == "__main__":

    main()
