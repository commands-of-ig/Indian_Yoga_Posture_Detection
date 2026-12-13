
"""
Phase 9.4 - Missing Value Handling Strategies

Training-only experimental preprocessing.

No classifier training.
No validation/test strategy selection.
No permanent imputation of original datasets.
"""

import json
import hashlib

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from config import PROJECT_ROOT, DATA_DIR, REPORTS_DIR

from frozen_feature_schema import FrozenFeatureSchema

from missing_value_transformer import (
    MissingValueTransformer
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
    / "missing_value_analysis_summary.json"
)

RECOMMENDATIONS_PATH = (
    REPORTS_DIR
    / "missing_value_handling_recommendations.json"
)

SEPARATION_SUMMARY_PATH = (
    REPORTS_DIR
    / "predictor_target_separation_summary.json"
)

SEPARATION_INVENTORY_PATH = (
    REPORTS_DIR
    / "predictor_target_file_inventory.csv"
)

PHASE_9_1_SUMMARY_PATH = (
    REPORTS_DIR
    / "model_preparation_input_summary.json"
)

PHASE_9_1_INVENTORY_PATH = (
    REPORTS_DIR
    / "model_preparation_input_inventory.csv"
)

PREDICTOR_SCHEMA_PATH = (
    REPORTS_DIR
    / "model_predictor_schema.csv"
)

SUMMARY_PATH = (
    REPORTS_DIR
    / "missing_value_strategy_summary.json"
)

COMPARISON_PATH = (
    REPORTS_DIR
    / "missing_value_strategy_comparison.csv"
)

STATISTICS_PATH = (
    REPORTS_DIR
    / "missing_value_imputation_statistics.csv"
)

SYNTHETIC_TEST_PATH = (
    REPORTS_DIR
    / "missing_value_synthetic_tests.csv"
)

FOLD_ASSIGNMENT_PATH = (
    REPORTS_DIR
    / "missing_value_fold_assignments.csv"
)

HANDOVER_PATH = (
    REPORTS_DIR
    / "missing_value_strategy_handover.json"
)

PRIMARY_TASKS = [
    "asana",
    "supervised_correctness"
]

EXPECTED_TRAIN_COUNTS = {
    "asana": 4515,
    "supervised_correctness": 4416
}

N_SPLITS = 3

RANDOM_STATE = 42

CONFIGURATIONS = [
    ("native", "geometry"),
    ("native", "combined"),
    ("median", "geometry"),
    ("median", "combined"),
    ("mean", "geometry"),
    ("mean", "combined"),
    ("native", "masks")
]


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
# 3. VERIFY PHASE 9.3 HANDOVER
# ============================================================

def verify_previous_phase():

    summary = read_json(
        PREVIOUS_SUMMARY_PATH
    )

    recommendations = read_json(
        RECOMMENDATIONS_PATH
    )

    checks = {
        "correct_source_phase":
            summary["phase"] == "9.3",

        "missingness_analysis_completed":
            summary["missing_value_analysis_completed"],

        "ready_for_phase_9_4":
            summary["ready_for_phase_9_4"],

        "training_only_analysis":
            summary["analysis_partition"] == "train",

        "correct_primary_training_count":
            summary["primary_training_records_analyzed"]
            == 4846,

        "correct_feature_count":
            summary["geometric_features_analyzed"]
            == 125,

        "correct_predictor_count":
            summary["candidate_predictors"] == 250,

        "correct_zero_feature_count":
            summary["unique_zero_feature_hashes"] == 3,

        "reports_reconciled":
            summary["report_reconciliation_passed"],

        "protected_inputs_unchanged":
            summary["protected_files_unchanged"],

        "frozen_implementations_unchanged":
            summary["frozen_implementations_unchanged"],

        "missing_values_preserved":
            summary["missing_values_preserved_as_nan"],

        "binary_masks_preserved":
            summary["availability_masks_binary"],

        "no_validation_analysis":
            summary["validation_records_analyzed"] == 0,

        "no_test_analysis":
            summary["test_records_analyzed"] == 0,

        "no_previous_imputation":
            not summary["imputation_applied"],

        "no_previous_model_training":
            summary["models_trained"] == 0,

        "no_previous_record_removal":
            summary["primary_records_removed"] == 0,

        "recommendations_ready":
            recommendations["ready_for_phase_9_4"],

        "no_final_strategy_selected":
            not recommendations[
                "missing_value_strategy_selected"
            ]
    }

    for name, passed in checks.items():

        require(
            bool(passed),
            f"Previous phase check failed: {name}"
        )

        print(f"[PASS] {name}")

    return summary, checks


# ============================================================
# 4. VERIFY HISTORICAL INPUT ARTIFACTS
# ============================================================

def verify_protected_inputs(previous_summary):

    protected = {}

    def register(name, expected):

        if name in protected:

            require(
                protected[name] == expected,
                f"Conflicting artifact hash: {name}"
            )

        protected[name] = expected

    def register_report_hashes(hashes):

        for name, expected in hashes.items():

            require(
                sha256_file(PROJECT_ROOT / name)
                == expected,
                f"Historical report changed: {name}"
            )

            register(name, expected)

    # Phase 9.3 reports.

    register_report_hashes(
        previous_summary["output_report_sha256"]
    )

    # Phase 9.2 reports.

    separation_summary = read_json(
        SEPARATION_SUMMARY_PATH
    )

    require(
        separation_summary[
            "predictor_target_separation_completed"
        ],
        "Phase 9.2 not completed."
    )

    register_report_hashes(
        separation_summary["output_report_sha256"]
    )

    separation_inventory = pd.read_csv(
        SEPARATION_INVENTORY_PATH
    )

    require(
        len(separation_inventory) == 72,
        "Incorrect separated file inventory count."
    )

    require(
        separation_inventory["file_path"].is_unique,
        "Duplicate separated file paths."
    )

    for row in separation_inventory.itertuples(
        index=False
    ):

        register(
            row.file_path,
            row.sha256
        )

    # Phase 9.1 reports.

    phase_9_1 = read_json(
        PHASE_9_1_SUMMARY_PATH
    )

    register_report_hashes(
        phase_9_1["output_file_sha256"]
    )

    historical_inventory = pd.read_csv(
        PHASE_9_1_INVENTORY_PATH
    )

    require(
        len(historical_inventory) == 106,
        "Incorrect historical inventory count."
    )

    for row in historical_inventory.itertuples(
        index=False
    ):

        require(
            row.expected_sha256 == row.actual_sha256,
            "Historical inventory mismatch."
        )

        register(
            row.artifact_path,
            row.expected_sha256
        )

    completion_path = (
        REPORTS_DIR
        / "feature_engineering_completion_summary.json"
    )

    register(
        relative_path(completion_path),
        phase_9_1[
            "completion_summary_current_sha256"
        ]
    )

    # Current execution baselines for summary files.

    for path in [
        PHASE_9_1_SUMMARY_PATH,
        SEPARATION_SUMMARY_PATH,
        PREVIOUS_SUMMARY_PATH
    ]:

        register(
            relative_path(path),
            sha256_file(path)
        )

    # Validation/test files are verified by hash only.

    for name, expected in protected.items():

        require(
            sha256_file(PROJECT_ROOT / name)
            == expected,
            f"Protected input changed: {name}"
        )

    print(
        "Protected input artifacts verified:",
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

    predictors = list(
        schema.predictor_names
    )

    report = pd.read_csv(
        PREDICTOR_SCHEMA_PATH
    )

    require(
        report["predictor_name"].tolist()
        == predictors,
        "Frozen predictor order mismatch."
    )

    feature_indices = tuple(
        predictors.index(name)

        for name in schema.feature_names
    )

    mask_indices = tuple(
        predictors.index(name)

        for name in schema.mask_names
    )

    require(
        len(feature_indices) == 125,
        "Incorrect feature count."
    )

    require(
        len(mask_indices) == 125,
        "Incorrect mask count."
    )

    return (
        schema,
        feature_indices,
        mask_indices
    )


# ============================================================
# 6. SYNTHETIC VALIDATION TESTS
# ============================================================

def run_synthetic_tests():

    results = []

    feature_indices = tuple(range(125))

    mask_indices = tuple(range(125, 250))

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

    def build_matrix(values):

        values = np.asarray(
            values,
            dtype=np.float64
        )

        masks = np.isfinite(
            values
        ).astype(float)

        return np.concatenate(
            [values, masks],
            axis=1
        )

    def transformer(
        strategy="median",
        mode="combined"
    ):

        return MissingValueTransformer(
            feature_indices=feature_indices,
            mask_indices=mask_indices,
            strategy=strategy,
            predictor_mode=mode
        )

    train_values = np.full(
        (4, 125),
        np.nan
    )

    train_values[:, 0] = [
        10, 20, 90, np.nan
    ]

    train_values[:, 1] = [
        2, 4, 6, 8
    ]

    X_train = build_matrix(
        train_values
    )

    X_original = X_train.copy()

    # 1. Median statistics.

    median = transformer().fit(
        X_train
    )

    check(
        "median_statistic_correct",
        median.statistics_[0] == 20
    )

    # 2. Mean statistics.

    mean = transformer(
        "mean"
    ).fit(X_train)

    check(
        "mean_statistic_correct",
        mean.statistics_[0] == 40
    )

    # 3. Missing median replacement.

    median_output = median.transform(
        X_train
    )

    check(
        "median_replacement_correct",
        median_output[3, 0] == 20
    )

    # 4. Missing mean replacement.

    mean_output = mean.transform(
        X_train
    )

    check(
        "mean_replacement_correct",
        mean_output[3, 0] == 40
    )

    # 5. Observed measurements preserved.

    observed = np.isfinite(
        train_values
    )

    check(
        "observed_measurements_preserved",
        np.array_equal(
            median_output[:, :125][observed],
            train_values[observed]
        )
    )

    # 6. Availability masks preserved.

    check(
        "availability_masks_preserved",
        np.array_equal(
            median_output[:, 125:],
            X_train[:, 125:]
        )
    )

    # 7. Input matrix not modified.

    check(
        "original_input_unchanged",
        np.array_equal(
            X_train,
            X_original,
            equal_nan=True
        )
    )

    # 8. Native NaN preservation.

    native = transformer(
        "native"
    ).fit(X_train)

    check(
        "native_nan_preserved",
        np.array_equal(
            native.transform(X_train),
            X_train,
            equal_nan=True
        )
    )

    # 9. Geometry-only output.

    geometry = transformer(
        "median",
        "geometry"
    ).fit(X_train)

    check(
        "geometry_output_dimensions",
        geometry.transform(
            X_train
        ).shape == (4, 125)
    )

    # 10. Mask-only output.

    masks_only = transformer(
        "native",
        "masks"
    ).fit(X_train)

    check(
        "mask_only_output_correct",
        np.array_equal(
            masks_only.transform(X_train),
            X_train[:, 125:]
        )
    )

    # 11. Combined output dimensions.

    check(
        "combined_output_dimensions",
        median_output.shape == (4, 250)
    )

    # 12. Entirely missing fitting columns.

    check(
        "empty_feature_fallback",
        median.statistics_[2] == 0
        and 2 in median.empty_feature_indices_
    )

    # 13. Imputed output is finite.

    check(
        "imputed_output_finite",
        np.isfinite(median_output).all()
    )

    # 14. Held-out values cannot change statistics.

    holdout_values = np.full(
        (2, 125),
        np.nan
    )

    holdout_values[0, 0] = 10000

    X_holdout = build_matrix(
        holdout_values
    )

    statistics_before = (
        median.statistics_.copy()
    )

    transformed_holdout = (
        median.transform(X_holdout)
    )

    check(
        "heldout_statistics_unchanged",
        np.array_equal(
            statistics_before,
            median.statistics_,
            equal_nan=True
        )
    )

    # 15. Held-out observed value retained.

    check(
        "heldout_observed_value_preserved",
        transformed_holdout[0, 0] == 10000
    )

    # 16. Held-out missing value uses training median.

    check(
        "heldout_uses_training_median",
        transformed_holdout[1, 0] == 20
    )

    # 17. Zero-feature eligibility.

    check(
        "zero_feature_gate_correct",
        np.array_equal(
            median.eligibility_mask(
                X_holdout,
                minimum_available_features=1
            ),
            np.array([True, False])
        )
    )

    # 18. Legitimate zero retained.

    zero_values = np.full(
        (1, 125),
        np.nan
    )

    zero_values[0, 0] = 0

    X_zero = build_matrix(
        zero_values
    )

    check(
        "legitimate_zero_preserved",
        median.transform(X_zero)[0, 0] == 0
    )

    # 19. Nonbinary masks rejected.

    invalid = X_train.copy()

    invalid[0, 125] = 0.5

    rejected = False

    try:

        median.transform(invalid)

    except ValueError:

        rejected = True

    check(
        "nonbinary_mask_rejected",
        rejected
    )

    # 20. Feature-mask mismatch rejected.

    invalid = X_train.copy()

    invalid[0, 125] = 0

    rejected = False

    try:

        median.transform(invalid)

    except ValueError:

        rejected = True

    check(
        "feature_mask_mismatch_rejected",
        rejected
    )

    # 21. Infinite values rejected.

    invalid = X_train.copy()

    invalid[0, 0] = np.inf

    rejected = False

    try:

        median.transform(invalid)

    except ValueError:

        rejected = True

    check(
        "infinite_value_rejected",
        rejected
    )

    # 22. Scikit-learn clone compatibility.

    cloned = clone(median)

    check(
        "sklearn_clone_compatible",
        not hasattr(
            cloned,
            "statistics_"
        )
        and cloned.strategy == "median"
    )

    # 23. Feature names preserved.

    names = np.asarray([
        f"feature_{index}"
        for index in range(250)
    ])

    check(
        "combined_feature_names_preserved",
        np.array_equal(
            median.get_feature_names_out(names),
            names
        )
    )

    # 24. Noncontiguous predictor ordering.

    permutation = np.random.default_rng(
        42
    ).permutation(250)

    reordered = X_train[:, permutation]

    reordered_feature_indices = tuple(
        int(np.flatnonzero(
            permutation == index
        )[0])

        for index in range(125)
    )

    reordered_mask_indices = tuple(
        int(np.flatnonzero(
            permutation == index
        )[0])

        for index in range(125, 250)
    )

    reordered_transformer = (
        MissingValueTransformer(
            feature_indices=reordered_feature_indices,
            mask_indices=reordered_mask_indices,
            strategy="median",
            predictor_mode="combined"
        ).fit(reordered)
    )

    check(
        "arbitrary_frozen_order_preserved",
        np.array_equal(
            reordered_transformer.transform(
                reordered
            ),
            median_output[:, permutation]
        )
    )

    # 25. Transformation before fit rejected.

    unfitted = transformer()

    rejected = False

    try:

        unfitted.transform(X_train)

    except Exception as error:

        from sklearn.exceptions import (
            NotFittedError
        )

        rejected = isinstance(
            error,
            NotFittedError
        )

    check(
        "unfitted_transform_rejected",
        rejected
    )

    report = pd.DataFrame(results)

    require(
        len(report) == 25,
        "Incorrect synthetic test count."
    )

    return report


# ============================================================
# 7. LOAD PRIMARY TRAINING DATA
# ============================================================

def load_training_task(task):

    directory = INPUT_ROOT / task / "train"

    X = np.load(
        directory / "X.npy",
        allow_pickle=False
    )

    y = pd.read_csv(
        directory / "y.csv"
    )

    groups = pd.read_csv(
        directory / "groups.csv"
    )

    metadata = pd.read_csv(
        directory / "metadata.csv"
    )

    records = EXPECTED_TRAIN_COUNTS[task]

    require(
        X.shape == (records, 250),
        f"Incorrect training shape: {task}"
    )

    require(
        len(X) == len(y)
        == len(groups) == len(metadata),
        f"Row alignment mismatch: {task}"
    )

    for frame in [y, groups, metadata]:

        require(
            np.array_equal(
                frame["row_index"].to_numpy(),
                np.arange(records)
            ),
            f"Row index mismatch: {task}"
        )

    require(
        metadata["split"].eq("train").all(),
        f"Nontraining records detected: {task}"
    )

    require(
        metadata["sha256"].is_unique,
        f"Duplicate training hashes: {task}"
    )

    require(
        groups["similarity_group_id"].notna().all(),
        f"Missing group identifiers: {task}"
    )

    require(
        np.array_equal(
            groups["similarity_group_id"]
            .astype(str).to_numpy(),

            metadata["similarity_group_id"]
            .astype(str).to_numpy()
        ),
        f"Group alignment mismatch: {task}"
    )

    require(
        y["target"].notna().all(),
        f"Missing targets: {task}"
    )

    require(
        y["task_class"].notna().all(),
        f"Missing task classes: {task}"
    )

    target = y["target"].astype(str).to_numpy()

    stratification_labels = (
        y["task_class"].astype(str).to_numpy()
    )

    group_vector = (
        groups["similarity_group_id"]
        .astype(str).to_numpy()
    )

    return (
        X,
        target,
        stratification_labels,
        group_vector,
        metadata
    )


# ============================================================
# 8. INDEPENDENT STATISTICS VERIFICATION
# ============================================================

def verify_imputation_statistics(
    transformer,
    X_fit,
    feature_indices
):

    if not transformer.uses_imputation_:

        return True

    values = X_fit[
        :,
        list(feature_indices)
    ]

    for index in range(125):

        observed = values[
            np.isfinite(values[:, index]),
            index
        ]

        if len(observed) == 0:

            expected = (
                transformer.empty_feature_fill
            )

        elif transformer.strategy == "median":

            expected = float(
                pd.Series(observed).median()
            )

        else:

            expected = float(
                pd.Series(observed).mean()
            )

        require(
            np.isclose(
                transformer.statistics_[index],
                expected,
                atol=1e-10,
                rtol=1e-10
            ),
            "Independent imputation statistic mismatch."
        )

    return True


# ============================================================
# 9. VERIFY TRANSFORMED MATRIX
# ============================================================

def verify_transformed_matrix(
    original,
    transformed,
    transformer,
    feature_indices,
    mask_indices
):

    values = original[
        :,
        list(feature_indices)
    ]

    masks = original[
        :,
        list(mask_indices)
    ]

    require(
        transformed.shape == (
            len(original),
            transformer.output_feature_count_
        ),
        "Transformed matrix shape mismatch."
    )

    require(
        not np.isinf(transformed).any(),
        "Infinite transformed measurements."
    )

    if transformer.predictor_mode == "masks":

        require(
            np.array_equal(
                transformed,
                masks
            ),
            "Mask-only output mismatch."
        )

        return

    if transformer.predictor_mode == "combined":

        transformed_values = transformed[
            :,
            list(feature_indices)
        ]

        transformed_masks = transformed[
            :,
            list(mask_indices)
        ]

        require(
            np.array_equal(
                transformed_masks,
                masks
            ),
            "Availability masks changed."
        )

    else:

        transformed_values = transformed

    observed = masks.astype(bool)

    require(
        np.array_equal(
            transformed_values[observed],
            values[observed]
        ),
        "Observed geometric values changed."
    )

    if transformer.strategy == "native":

        require(
            np.array_equal(
                transformed_values,
                values,
                equal_nan=True
            ),
            "Native strategy modified values."
        )

    else:

        require(
            np.isfinite(
                transformed_values
            ).all(),
            "Imputed values are not finite."
        )

        missing_rows, missing_columns = (
            np.where(~observed)
        )

        require(
            np.array_equal(
                transformed_values[
                    missing_rows,
                    missing_columns
                ],

                transformer.statistics_[
                    missing_columns
                ]
            ),
            "Incorrect imputation replacement."
        )


# ============================================================
# 10. GROUP-AWARE STRATEGY EXPERIMENTS
# ============================================================

def evaluate_task(
    task,
    schema,
    feature_indices,
    mask_indices
):

    (
        X,
        target,
        labels,
        groups,
        metadata
    ) = load_training_task(task)

    X_original = X.copy()

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    comparison_rows = []

    statistic_rows = []

    assignment_rows = []

    heldout_counts = np.zeros(
        len(X),
        dtype=int
    )

    all_labels = set(labels)

    fold_coverage = []

    for fold, (
        fit_indices,
        heldout_indices
    ) in enumerate(
        splitter.split(
            X,
            labels,
            groups
        ),
        start=1
    ):

        fit_groups = set(
            groups[fit_indices]
        )

        heldout_groups = set(
            groups[heldout_indices]
        )

        require(
            not fit_groups.intersection(
                heldout_groups
            ),
            f"Group leakage: {task}/fold{fold}"
        )

        require(
            not set(fit_indices).intersection(
                heldout_indices
            ),
            "Fold record overlap."
        )

        require(
            len(fit_indices)
            + len(heldout_indices)
            == len(X),
            "Fold partition count mismatch."
        )

        heldout_counts[
            heldout_indices
        ] += 1

        fit_classes = set(
            labels[fit_indices]
        )

        heldout_classes = set(
            labels[heldout_indices]
        )

        fold_coverage.append({
            "fold": fold,

            "fit_records": len(fit_indices),

            "heldout_records": len(heldout_indices),

            "fit_groups": len(fit_groups),

            "heldout_groups": len(heldout_groups),

            "all_fit_classes_present":
                fit_classes == all_labels,

            "all_heldout_classes_present":
                heldout_classes == all_labels,

            "group_overlap": 0
        })

        for index in heldout_indices:

            assignment_rows.append({
                "task": task,

                "row_index": int(index),

                "sha256":
                    metadata.iloc[index]["sha256"],

                "similarity_group_id":
                    groups[index],

                "target": target[index],

                "task_class": labels[index],

                "heldout_fold": fold
            })

        X_fit = X[fit_indices]

        X_heldout = X[heldout_indices]

        for strategy, mode in CONFIGURATIONS:

            transformer = MissingValueTransformer(
                feature_indices=feature_indices,
                mask_indices=mask_indices,
                strategy=strategy,
                predictor_mode=mode
            )

            transformer.fit(X_fit)

            require(
                transformer.training_records_
                == len(fit_indices),
                "Incorrect fitting record count."
            )

            verify_imputation_statistics(
                transformer,
                X_fit,
                feature_indices
            )

            statistics_before = (
                transformer.statistics_.copy()
            )

            transformed_fit = (
                transformer.transform(X_fit)
            )

            transformed_heldout = (
                transformer.transform(X_heldout)
            )

            require(
                np.array_equal(
                    statistics_before,
                    transformer.statistics_,
                    equal_nan=True
                ),
                "Statistics changed during transform."
            )

            verify_transformed_matrix(
                X_fit,
                transformed_fit,
                transformer,
                feature_indices,
                mask_indices
            )

            verify_transformed_matrix(
                X_heldout,
                transformed_heldout,
                transformer,
                feature_indices,
                mask_indices
            )

            available_counts = (
                transformer.available_feature_counts(
                    X_heldout
                )
            )

            if mode == "masks":

                missing_before = 0

            else:

                missing_before = int(
                    np.isnan(
                        X_heldout[
                            :,
                            list(feature_indices)
                        ]
                    ).sum()
                )

            missing_after = int(
                np.isnan(
                    transformed_heldout
                ).sum()
            )

            comparison_rows.append({
                "task": task,

                "fold": fold,

                "strategy": strategy,

                "predictor_mode": mode,

                "fit_records": len(X_fit),

                "heldout_records": len(X_heldout),

                "output_predictors":
                    transformed_heldout.shape[1],

                "heldout_missing_before":
                    missing_before,

                "heldout_missing_after":
                    missing_after,

                "heldout_imputed_measurements":
                    missing_before - missing_after,

                "fit_empty_geometric_features":
                    len(
                        transformer.empty_feature_indices_
                    ),

                "empty_feature_fallbacks_used":
                    len(
                        transformer.empty_feature_indices_
                    )
                    if transformer.uses_imputation_
                    else 0,

                "heldout_zero_feature_records":
                    int(
                        (available_counts == 0).sum()
                    ),

                "heldout_nonzero_feature_records":
                    int(
                        (available_counts >= 1).sum()
                    ),

                "fit_group_overlap": 0,

                "observed_values_preserved": True,

                "availability_masks_preserved":
                    mode in {"combined", "masks"},

                "independent_statistics_verified": True,

                "statistics_unchanged_on_transform": True,

                "all_fit_classes_present":
                    fit_classes == all_labels,

                "all_heldout_classes_present":
                    heldout_classes == all_labels,

                "model_trained": False,

                "verification_passed": True
            })

            # Geometry and combined modes have
            # identical fitting statistics.
            # Record them once per strategy and fold.

            if (
                strategy in {"median", "mean"}
                and mode == "combined"
            ):

                for index, name in enumerate(
                    schema.feature_names
                ):

                    statistic_rows.append({
                        "task": task,

                        "fold": fold,

                        "strategy": strategy,

                        "feature_name": name,

                        "observed_fit_measurements":
                            int(
                                transformer
                                .observed_counts_[index]
                            ),

                        "missing_fit_measurements":
                            int(
                                len(X_fit)
                                - transformer
                                .observed_counts_[index]
                            ),

                        "imputation_statistic":
                            float(
                                transformer
                                .statistics_[index]
                            ),

                        "empty_feature_fallback":
                            bool(
                                transformer
                                .observed_counts_[index]
                                == 0
                            ),

                        "fit_partition":
                            "internal_training_fold"
                    })

            print(
                f"[PASS] {task}/fold{fold}/"
                f"{strategy}/{mode}"
            )

    require(
        np.all(heldout_counts == 1),
        f"Held-out fold coverage mismatch: {task}"
    )

    require(
        np.array_equal(
            X,
            X_original,
            equal_nan=True
        ),
        f"Original training matrix changed: {task}"
    )

    assignments = pd.DataFrame(
        assignment_rows
    )

    require(
        assignments["sha256"].is_unique,
        f"Duplicate fold assignments: {task}"
    )

    require(
        assignments.groupby(
            "similarity_group_id"
        )["heldout_fold"].nunique().eq(1).all(),
        f"Group assigned to multiple folds: {task}"
    )

    return (
        comparison_rows,
        statistic_rows,
        assignment_rows,
        fold_coverage
    )


# ============================================================
# 11. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print("PHASE 9.4: MISSING VALUE HANDLING")

    print("=" * 70)

    previous_summary, checks = (
        verify_previous_phase()
    )

    protected = verify_protected_inputs(
        previous_summary
    )

    (
        schema,
        feature_indices,
        mask_indices
    ) = load_schema()

    synthetic_report = (
        run_synthetic_tests()
    )

    comparison_rows = []

    statistic_rows = []

    assignment_rows = []

    fold_summary = {}

    for task in PRIMARY_TASKS:

        (
            comparisons,
            statistics,
            assignments,
            coverage
        ) = evaluate_task(
            task,
            schema,
            feature_indices,
            mask_indices
        )

        comparison_rows.extend(
            comparisons
        )

        statistic_rows.extend(
            statistics
        )

        assignment_rows.extend(
            assignments
        )

        fold_summary[task] = coverage

    comparison_report = pd.DataFrame(
        comparison_rows
    )

    statistics_report = pd.DataFrame(
        statistic_rows
    )

    assignment_report = pd.DataFrame(
        assignment_rows
    )

    require(
        len(comparison_report) == 42,
        "Incorrect strategy experiment count."
    )

    require(
        len(statistics_report) == 1500,
        "Incorrect imputation statistic count."
    )

    require(
        len(assignment_report) == 8931,
        "Incorrect fold assignment count."
    )

    require(
        synthetic_report["passed"].all(),
        "Synthetic validation failure."
    )

    require(
        comparison_report[
            "verification_passed"
        ].all(),
        "Strategy verification failure."
    )

    require(
        comparison_report[
            "fit_group_overlap"
        ].eq(0).all(),
        "Group leakage detected."
    )

    require(
        comparison_report[
            "observed_values_preserved"
        ].all(),
        "Observed values changed."
    )

    require(
        comparison_report[
            "statistics_unchanged_on_transform"
        ].all(),
        "Transform modified fitted statistics."
    )

    imputed = comparison_report[
        comparison_report["strategy"].isin(
            ["median", "mean"]
        )
    ]

    require(
        imputed[
            "heldout_missing_after"
        ].eq(0).all(),
        "Imputed matrices contain NaNs."
    )

    # ========================================================
    # 12. SAVE GENERATED REPORTS
    # ========================================================

    reports = {
        COMPARISON_PATH: comparison_report,

        STATISTICS_PATH: statistics_report,

        SYNTHETIC_TEST_PATH: synthetic_report,

        FOLD_ASSIGNMENT_PATH: assignment_report
    }

    output_hashes = {}

    for path, frame in reports.items():

        frame.to_csv(
            path,
            index=False
        )

        loaded = pd.read_csv(path)

        require(
            loaded.shape == frame.shape,
            f"Serialized report mismatch: {path.name}"
        )

        output_hashes[
            relative_path(path)
        ] = sha256_file(path)

    # ========================================================
    # 13. PHASE 9.5 HANDOVER
    # ========================================================

    handover = {
        "source_phase": "9.4",

        "destination_phase": "9.5",

        "transformer_module":
            "src/missing_value_transformer.py",

        "transformer_class":
            "MissingValueTransformer",

        "transformer_sha256":
            sha256_file(
                PROJECT_ROOT
                / "src"
                / "missing_value_transformer.py"
            ),

        "supported_strategies": [
            "native",
            "median",
            "mean"
        ],

        "supported_predictor_modes": [
            "geometry",
            "masks",
            "combined"
        ],

        "feature_indices":
            list(feature_indices),

        "mask_indices":
            list(mask_indices),

        "candidate_configurations": [
            {
                "strategy": strategy,
                "predictor_mode": mode
            }

            for strategy, mode in CONFIGURATIONS
        ],

        "empty_feature_fallback": 0.0,

        "empty_feature_fallback_is_general_imputation":
            False,

        "preserve_availability_masks": True,

        "fit_inside_training_folds": True,

        "experimental_cv_folds": N_SPLITS,

        "formal_cv_configuration_frozen": False,

        "candidate_zero_feature_gate": 1,

        "zero_feature_gate_applied": False,

        "zero_feature_policy_frozen": False,

        "final_missing_value_strategy_selected": False,

        "final_imputation_parameters_fitted": False,

        "experimental_fold_statistics_are_deployment_parameters":
            False,

        "scale_geometric_features_only_when_required":
            True,

        "scale_availability_masks": False,

        "use_test_for_strategy_selection": False,

        "ready_for_phase_9_5": True
    }

    write_json(
        HANDOVER_PATH,
        handover
    )

    output_hashes[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(HANDOVER_PATH)

    # ========================================================
    # 14. FINAL INPUT INTEGRITY VERIFICATION
    # ========================================================

    for name, expected in protected.items():

        require(
            sha256_file(PROJECT_ROOT / name)
            == expected,
            f"Protected input modified: {name}"
        )

    schema.verify_implementation_files()

    # ========================================================
    # 15. FINAL SUMMARY
    # ========================================================

    summary = {
        "phase": "9.4",

        "phase_name":
            "Missing Value Handling Strategies",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "source_phase": "9.3",

        "previous_phase_checks_passed":
            sum(bool(value) for value in checks.values()),

        "previous_phase_checks_total":
            len(checks),

        "analysis_partition": "train",

        "primary_tasks_evaluated": 2,

        "primary_tasks": PRIMARY_TASKS,

        "geometric_features": 125,

        "availability_masks": 125,

        "candidate_predictors": 250,

        "missing_value_strategies": 3,

        "predictor_modes": 3,

        "candidate_configurations": 7,

        "experimental_folds_per_task":
            N_SPLITS,

        "strategy_experiments":
            len(comparison_report),

        "strategy_experiments_passed":
            int(
                comparison_report[
                    "verification_passed"
                ].sum()
            ),

        "synthetic_tests_total":
            len(synthetic_report),

        "synthetic_tests_passed":
            int(
                synthetic_report["passed"].sum()
            ),

        "imputation_statistics_rows":
            len(statistics_report),

        "fold_assignment_rows":
            len(assignment_report),

        "task_training_records_overlap": True,

        "fold_summary": fold_summary,

        "empty_feature_fallback_rows":
            int(
                statistics_report[
                    "empty_feature_fallback"
                ].sum()
            ),

        "group_leakage": 0,

        "heldout_fold_coverage_verified": True,

        "independent_imputation_statistics_verified":
            True,

        "observed_values_preserved": True,

        "availability_masks_preserved_when_included":
            True,

        "native_nan_handling_verified": True,

        "median_imputation_verified": True,

        "mean_imputation_verified": True,

        "mask_only_baseline_verified": True,

        "imputed_matrices_finite": True,

        "original_training_matrices_unchanged": True,

        "experimental_preprocessing_parameters_fitted":
            True,

        "final_preprocessing_parameters_fitted":
            False,

        "experimental_imputation_applied": True,

        "original_datasets_imputed": False,

        "transformed_dataset_files_saved": 0,

        "deployment_transformers_saved": 0,

        "formal_cv_configuration_frozen": False,

        "final_missing_value_strategy_selected": False,

        "zero_feature_policy_frozen": False,

        "threshold_filtering_applied": False,

        "feature_scaling_applied": False,

        "feature_selection_applied": False,

        "resampling_applied": False,

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0,

        "primary_records_removed": 0,

        "models_trained": 0,

        "protected_files_verified":
            len(protected),

        "protected_files_unchanged": True,

        "frozen_implementations_unchanged": True,

        "csv_reports_generated": 4,

        "output_report_sha256": output_hashes,

        "missing_value_transformer_sha256":
            handover["transformer_sha256"],

        "missing_value_strategy_implementation_completed":
            True,

        "ready_for_phase_9_5": True,

        "ready_for_direct_model_fitting": False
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

    print("PHASE 9.4 FINAL SUMMARY")

    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nPHASE 9.4 COMPLETED SUCCESSFULLY")

    print("READY FOR PHASE 9.5")

    print("FEATURE SCALING AND STANDARDIZATION")


if __name__ == "__main__":

    main()
