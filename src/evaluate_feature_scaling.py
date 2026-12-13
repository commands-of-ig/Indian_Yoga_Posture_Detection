
"""
Phase 9.5 - Feature Scaling and Standardization

Training-only preprocessing experiments.

No classifier training.
No validation/test analysis.
No permanent modification of feature datasets.
"""

import json
import hashlib

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline

from config import (
    PROJECT_ROOT,
    DATA_DIR,
    REPORTS_DIR
)

from frozen_feature_schema import (
    FrozenFeatureSchema
)

from missing_value_transformer import (
    MissingValueTransformer
)

from feature_scaling_transformer import (
    FeatureScalingTransformer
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
    / "missing_value_strategy_summary.json"
)

PREVIOUS_HANDOVER_PATH = (
    REPORTS_DIR
    / "missing_value_strategy_handover.json"
)

FOLD_ASSIGNMENT_PATH = (
    REPORTS_DIR
    / "missing_value_fold_assignments.csv"
)

SUMMARY_PATH = (
    REPORTS_DIR
    / "feature_scaling_summary.json"
)

COMPARISON_PATH = (
    REPORTS_DIR
    / "feature_scaling_comparison.csv"
)

STATISTICS_PATH = (
    REPORTS_DIR
    / "feature_scaling_statistics.csv"
)

SYNTHETIC_PATH = (
    REPORTS_DIR
    / "feature_scaling_synthetic_tests.csv"
)

HANDOVER_PATH = (
    REPORTS_DIR
    / "feature_scaling_handover.json"
)

PRIMARY_TASKS = [
    "asana",
    "supervised_correctness"
]

EXPECTED_COUNTS = {
    "asana": 4515,
    "supervised_correctness": 4416
}

SCALING_STRATEGIES = [
    "none",
    "standard",
    "minmax",
    "robust"
]

MISSING_STRATEGIES = [
    "native",
    "median",
    "mean"
]

PREDICTOR_MODES = [
    "geometry",
    "combined"
]

CONFIGURATIONS = [
    (missing, mode, scaling)

    for missing in MISSING_STRATEGIES

    for mode in PREDICTOR_MODES

    for scaling in SCALING_STRATEGIES
]

# Mask-only predictors do not require scaling.

CONFIGURATIONS.append(
    ("native", "masks", "none")
)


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
# 3. VERIFY PHASE 9.4
# ============================================================

def verify_previous_phase():

    summary = read_json(
        PREVIOUS_SUMMARY_PATH
    )

    handover = read_json(
        PREVIOUS_HANDOVER_PATH
    )

    checks = {

        "correct_source_phase":
            summary["phase"] == "9.4",

        "previous_phase_completed":
            summary[
                "missing_value_strategy_implementation_completed"
            ],

        "ready_for_phase_9_5":
            summary["ready_for_phase_9_5"],

        "training_only_analysis":
            summary["analysis_partition"] == "train",

        "synthetic_tests_passed":
            summary["synthetic_tests_passed"] == 25,

        "strategy_experiments_passed":
            summary["strategy_experiments_passed"] == 42,

        "correct_fold_assignments":
            summary["fold_assignment_rows"] == 8931,

        "correct_feature_count":
            summary["geometric_features"] == 125,

        "correct_predictor_count":
            summary["candidate_predictors"] == 250,

        "no_group_leakage":
            summary["group_leakage"] == 0,

        "original_matrices_unchanged":
            summary[
                "original_training_matrices_unchanged"
            ],

        "protected_inputs_unchanged":
            summary["protected_files_unchanged"],

        "frozen_implementations_unchanged":
            summary["frozen_implementations_unchanged"],

        "no_final_imputation_strategy":
            not summary[
                "final_missing_value_strategy_selected"
            ],

        "no_final_preprocessing_parameters":
            not summary[
                "final_preprocessing_parameters_fitted"
            ],

        "no_previous_scaling":
            not summary["feature_scaling_applied"],

        "no_validation_analysis":
            summary["validation_records_analyzed"] == 0,

        "no_test_analysis":
            summary["test_records_analyzed"] == 0,

        "no_previous_model_training":
            summary["models_trained"] == 0,

        "handover_ready":
            handover["ready_for_phase_9_5"],

        "availability_masks_not_scaled":
            not handover["scale_availability_masks"],

        "fit_inside_training_folds":
            handover["fit_inside_training_folds"]
    }

    for name, passed in checks.items():

        require(
            bool(passed),
            f"Previous phase check failed: {name}"
        )

        print(f"[PASS] {name}")

    return summary, handover, checks


# ============================================================
# 4. PROTECTED INPUT VERIFICATION
# ============================================================

def verify_protected_inputs(previous_summary):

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

    # Phase 9.4 generated reports.

    register_hashes(
        previous_summary["output_report_sha256"]
    )

    register(
        "src/missing_value_transformer.py",
        previous_summary[
            "missing_value_transformer_sha256"
        ]
    )

    # Phase 9.3 reports.

    missing_summary_path = (
        REPORTS_DIR
        / "missing_value_analysis_summary.json"
    )

    missing_summary = read_json(
        missing_summary_path
    )

    register_hashes(
        missing_summary["output_report_sha256"]
    )

    # Phase 9.2 reports and separated datasets.

    separation_summary_path = (
        REPORTS_DIR
        / "predictor_target_separation_summary.json"
    )

    separation_summary = read_json(
        separation_summary_path
    )

    register_hashes(
        separation_summary["output_report_sha256"]
    )

    separation_inventory = pd.read_csv(
        REPORTS_DIR
        / "predictor_target_file_inventory.csv"
    )

    require(
        len(separation_inventory) == 72,
        "Incorrect separated dataset inventory."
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

    # Phase 9.1 reports and historical artifacts.

    input_summary_path = (
        REPORTS_DIR
        / "model_preparation_input_summary.json"
    )

    input_summary = read_json(
        input_summary_path
    )

    register_hashes(
        input_summary["output_file_sha256"]
    )

    historical_inventory = pd.read_csv(
        REPORTS_DIR
        / "model_preparation_input_inventory.csv"
    )

    require(
        len(historical_inventory) == 106,
        "Incorrect historical artifact count."
    )

    for row in historical_inventory.itertuples(
        index=False
    ):

        require(
            row.expected_sha256 == row.actual_sha256,
            "Historical inventory hash mismatch."
        )

        register(
            row.artifact_path,
            row.expected_sha256
        )

    register(
        "results/reports/"
        "feature_engineering_completion_summary.json",

        input_summary[
            "completion_summary_current_sha256"
        ]
    )

    # Protect existing summary files against
    # modification during the current execution.

    for path in [
        PREVIOUS_SUMMARY_PATH,
        missing_summary_path,
        separation_summary_path,
        input_summary_path
    ]:

        register(
            relative_path(path),
            sha256_file(path)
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
# 5. LOAD FROZEN SCHEMA
# ============================================================

def load_schema(handover):

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    predictors = list(
        schema.predictor_names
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
        list(feature_indices)
        == handover["feature_indices"],
        "Feature index mismatch."
    )

    require(
        list(mask_indices)
        == handover["mask_indices"],
        "Mask index mismatch."
    )

    require(
        len(feature_indices) == 125
        and len(mask_indices) == 125,
        "Incorrect frozen schema dimensions."
    )

    return (
        schema,
        feature_indices,
        mask_indices
    )


# ============================================================
# 6. SYNTHETIC VALIDATION
# ============================================================

def run_synthetic_tests():

    results = []

    features = tuple(range(125))

    masks = tuple(range(125, 250))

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

    def make_scaler(
        strategy="standard",
        mode="combined"
    ):

        return FeatureScalingTransformer(
            feature_indices=features,
            mask_indices=masks,
            strategy=strategy,
            predictor_mode=mode
        )

    geometry = np.full(
        (5, 125),
        np.nan
    )

    geometry[:, 0] = [
        60, 90, 120, 150, 180
    ]

    geometry[:, 1] = [
        5, 5, 5, 5, 5
    ]

    geometry[:, 2] = [
        10, 20, np.nan, 40, 50
    ]

    availability = np.isfinite(
        geometry
    ).astype(float)

    X = np.concatenate(
        [geometry, availability],
        axis=1
    )

    original = X.copy()

    # 1. StandardScaler mean.

    standard = make_scaler().fit(X)

    standard_output = standard.transform(X)

    check(
        "standard_mean_correct",
        np.isclose(
            standard.center_[0],
            120
        )
    )

    # 2. StandardScaler population deviation.

    check(
        "standard_deviation_correct",
        np.isclose(
            standard.scale_[0],
            np.sqrt(1800)
        )
    )

    # 3. Standardized mean.

    check(
        "standardized_mean_zero",
        np.isclose(
            standard_output[:, 0].mean(),
            0
        )
    )

    # 4. Standardized variance.

    check(
        "standardized_variance_one",
        np.isclose(
            standard_output[:, 0].var(),
            1
        )
    )

    # 5. MinMax lower bound.

    minmax = make_scaler(
        "minmax"
    ).fit(X)

    minmax_output = minmax.transform(X)

    check(
        "minmax_training_minimum_zero",
        np.isclose(
            minmax_output[:, 0].min(),
            0
        )
    )

    # 6. MinMax upper bound.

    check(
        "minmax_training_maximum_one",
        np.isclose(
            minmax_output[:, 0].max(),
            1
        )
    )

    # 7. RobustScaler median.

    robust = make_scaler(
        "robust"
    ).fit(X)

    robust_output = robust.transform(X)

    check(
        "robust_median_correct",
        np.isclose(
            robust.center_[0],
            120
        )
    )

    # 8. RobustScaler IQR.

    check(
        "robust_iqr_correct",
        np.isclose(
            robust.scale_[0],
            60
        )
    )

    # 9. Robust scaled median.

    check(
        "robust_scaled_median_zero",
        np.isclose(
            np.median(
                robust_output[:, 0]
            ),
            0
        )
    )

    # 10. Robust scaled IQR.

    check(
        "robust_scaled_iqr_one",
        np.isclose(
            np.percentile(
                robust_output[:, 0], 75
            )
            - np.percentile(
                robust_output[:, 0], 25
            ),
            1
        )
    )

    # 11. Constant feature handling.

    check(
        "constant_feature_standardized_zero",
        np.allclose(
            standard_output[:, 1],
            0
        )
    )

    # 12. Constant feature denominator.

    check(
        "constant_feature_safe_denominator",
        standard.scale_[1] == 1
    )

    # 13. Empty fitting column preservation.

    check(
        "empty_feature_nan_preserved",
        np.isnan(
            standard_output[:, 3]
        ).all()
    )

    # 14. Native missingness preserved.

    check(
        "native_nan_pattern_preserved",
        np.array_equal(
            np.isnan(X),
            np.isnan(standard_output)
        )
    )

    # 15. Binary mask preservation.

    check(
        "availability_masks_unchanged",
        np.array_equal(
            standard_output[:, 125:],
            X[:, 125:]
        )
    )

    # 16. No-scaling baseline.

    identity = make_scaler(
        "none"
    ).fit(X)

    check(
        "no_scaling_identity",
        np.array_equal(
            identity.transform(X),
            X,
            equal_nan=True
        )
    )

    # 17. Geometry-only output.

    geometry_scaler = make_scaler(
        "standard",
        "geometry"
    ).fit(geometry)

    check(
        "geometry_only_shape_correct",
        geometry_scaler.transform(
            geometry
        ).shape == (5, 125)
    )

    # 18. Mask-only bypass.

    mask_scaler = make_scaler(
        "none",
        "masks"
    ).fit(availability)

    check(
        "mask_only_bypass_correct",
        np.array_equal(
            mask_scaler.transform(
                availability
            ),
            availability
        )
    )

    # 19. Original matrix unchanged.

    check(
        "original_matrix_unchanged",
        np.array_equal(
            X,
            original,
            equal_nan=True
        )
    )

    # 20. Held-out parameters unchanged.

    holdout = X[:1].copy()

    holdout[0, 0] = 240

    center_before = standard.center_.copy()

    scale_before = standard.scale_.copy()

    holdout_output = standard.transform(
        holdout
    )

    check(
        "heldout_parameters_unchanged",
        np.array_equal(
            center_before,
            standard.center_
        )
        and np.array_equal(
            scale_before,
            standard.scale_
        )
    )

    # 21. Held-out training statistics.

    check(
        "heldout_uses_training_statistics",
        np.isclose(
            holdout_output[0, 0],
            (240 - 120) / np.sqrt(1800)
        )
    )

    # 22. MinMax does not clip held-out values.

    check(
        "minmax_heldout_not_clipped",
        minmax.transform(
            holdout
        )[0, 0] > 1
    )

    # 23. Newly observed value in an empty
    # fitting column remains unscaled.

    new_observation = holdout.copy()

    new_observation[0, 3] = 42

    new_observation[0, 128] = 1

    check(
        "empty_fit_column_bypass",
        standard.transform(
            new_observation
        )[0, 3] == 42
    )

    # 24. Nonbinary masks rejected.

    invalid = X.copy()

    invalid[0, 125] = 0.5

    rejected = False

    try:

        standard.transform(invalid)

    except ValueError:

        rejected = True

    check(
        "nonbinary_masks_rejected",
        rejected
    )

    # 25. Infinite measurements rejected.

    invalid = X.copy()

    invalid[0, 0] = np.inf

    rejected = False

    try:

        standard.transform(invalid)

    except ValueError:

        rejected = True

    check(
        "infinite_measurements_rejected",
        rejected
    )

    # 26. Clone compatibility.

    cloned = clone(standard)

    check(
        "sklearn_clone_compatible",
        not hasattr(
            cloned,
            "is_fitted_"
        )
    )

    # 27. Missing-value pipeline integration.

    pipeline = Pipeline([
        (
            "missing",
            MissingValueTransformer(
                feature_indices=features,
                mask_indices=masks,
                strategy="median",
                predictor_mode="combined"
            )
        ),
        (
            "scaling",
            make_scaler("standard")
        )
    ])

    pipeline_output = pipeline.fit_transform(X)

    check(
        "imputation_scaling_pipeline_finite",
        np.isfinite(
            pipeline_output
        ).all()
    )

    # 28. Pipeline mask preservation.

    check(
        "pipeline_masks_preserved",
        np.array_equal(
            pipeline_output[:, 125:],
            availability
        )
    )

    # 29. Feature names preserved.

    names = np.asarray([
        f"feature_{index}"

        for index in range(250)
    ])

    check(
        "feature_names_preserved",
        np.array_equal(
            standard.get_feature_names_out(
                names
            ),
            names
        )
    )

    # 30. Arbitrary frozen predictor order.

    permutation = np.random.default_rng(
        42
    ).permutation(250)

    reordered_features = tuple(
        int(
            np.flatnonzero(
                permutation == index
            )[0]
        )

        for index in range(125)
    )

    reordered_masks = tuple(
        int(
            np.flatnonzero(
                permutation == index
            )[0]
        )

        for index in range(125, 250)
    )

    reordered = X[:, permutation]

    reordered_scaler = (
        FeatureScalingTransformer(
            feature_indices=reordered_features,
            mask_indices=reordered_masks,
            strategy="standard",
            predictor_mode="combined"
        ).fit(reordered)
    )

    check(
        "arbitrary_predictor_order_preserved",
        np.allclose(
            reordered_scaler.transform(
                reordered
            ),
            standard_output[:, permutation],
            equal_nan=True
        )
    )

    report = pd.DataFrame(results)

    require(
        len(report) == 30,
        "Incorrect synthetic test count."
    )

    return report


# ============================================================
# 7. LOAD TRAINING DATA AND EXISTING FOLDS
# ============================================================

def load_training_task(task, assignments):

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

    expected = EXPECTED_COUNTS[task]

    require(
        X.shape == (expected, 250),
        f"Incorrect predictor shape: {task}"
    )

    for frame in [y, groups, metadata]:

        require(
            len(frame) == expected,
            "Training row count mismatch."
        )

        require(
            np.array_equal(
                frame["row_index"].to_numpy(),
                np.arange(expected)
            ),
            "Training row index mismatch."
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
        groups["similarity_group_id"].notna().all(),
        "Missing similarity group."
    )

    require(
        y["target"].notna().all(),
        "Missing target labels."
    )

    require(
        y["task_class"].notna().all(),
        "Missing task classes."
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
            .astype(str)
            .to_numpy()
        ),
        "Metadata group alignment mismatch."
    )

    task_assignments = (
        assignments[
            assignments["task"] == task
        ]
        .sort_values("row_index")
        .reset_index(drop=True)
    )

    require(
        len(task_assignments) == expected,
        "Incorrect fold assignment count."
    )

    require(
        np.array_equal(
            task_assignments[
                "row_index"
            ].to_numpy(),
            np.arange(expected)
        ),
        "Fold row alignment mismatch."
    )

    require(
        np.array_equal(
            task_assignments[
                "sha256"
            ].astype(str).to_numpy(),

            metadata[
                "sha256"
            ].astype(str).to_numpy()
        ),
        "Fold hash alignment mismatch."
    )

    require(
        np.array_equal(
            task_assignments[
                "similarity_group_id"
            ].astype(str).to_numpy(),

            group_vector
        ),
        "Fold group alignment mismatch."
    )

    require(
        np.array_equal(
            task_assignments[
                "target"
            ].astype(str).to_numpy(),

            y["target"].astype(str).to_numpy()
        ),
        "Fold target alignment mismatch."
    )

    require(
        np.array_equal(
            task_assignments[
                "task_class"
            ].astype(str).to_numpy(),

            y["task_class"].astype(str).to_numpy()
        ),
        "Fold class alignment mismatch."
    )

    folds = task_assignments[
        "heldout_fold"
    ].to_numpy()

    require(
        set(folds) == {1, 2, 3},
        "Incorrect experimental folds."
    )

    require(
        task_assignments.groupby(
            "similarity_group_id"
        )["heldout_fold"].nunique().eq(1).all(),
        "Similarity group assigned to multiple folds."
    )

    return X, group_vector, folds


# ============================================================
# 8. INDEPENDENT SCALING VERIFICATION
# ============================================================

def verify_scaling(
    original,
    transformed,
    scaler
):

    require(
        original.shape == transformed.shape,
        "Scaling changed output dimensions."
    )

    require(
        not np.isinf(transformed).any(),
        "Infinite scaled values."
    )

    require(
        np.array_equal(
            np.isnan(original),
            np.isnan(transformed)
        ),
        "Scaling modified NaN locations."
    )

    if (
        scaler.predictor_mode == "masks"
        or scaler.strategy == "none"
    ):

        require(
            np.array_equal(
                original,
                transformed,
                equal_nan=True
            ),
            "Identity scaling mismatch."
        )

        return 0.0

    if scaler.predictor_mode == "combined":

        feature_indices = list(
            scaler.feature_indices
        )

        mask_indices = list(
            scaler.mask_indices
        )

        require(
            np.array_equal(
                original[:, mask_indices],
                transformed[:, mask_indices]
            ),
            "Availability masks changed."
        )

        values = original[:, feature_indices]

        actual = transformed[:, feature_indices]

    else:

        values = original

        actual = transformed

    # Independently reconstruct the affine
    # transformation from fitted parameters.

    expected = (
        values - scaler.center_
    ) / scaler.scale_

    require(
        np.allclose(
            expected,
            actual,
            atol=1e-8,
            rtol=1e-8,
            equal_nan=True
        ),
        "Independent scaling formula mismatch."
    )

    finite = np.isfinite(expected)

    if not finite.any():

        return 0.0

    return float(
        np.max(
            np.abs(
                expected[finite]
                - actual[finite]
            )
        )
    )


# ============================================================
# 9. INDEPENDENT FIT STATISTICS VERIFICATION
# ============================================================

def verify_fitted_statistics(
    X_fit,
    scaler
):

    if not scaler.scaling_applied_:

        return

    if scaler.predictor_mode == "combined":

        values = X_fit[
            :,
            list(scaler.feature_indices)
        ]

    else:

        values = X_fit

    for index in range(125):

        observed = values[
            np.isfinite(values[:, index]),
            index
        ]

        require(
            len(observed)
            == scaler.observed_counts_[index],
            "Scaling fitting count mismatch."
        )

        if len(observed) == 0:

            require(
                scaler.center_[index] == 0
                and scaler.scale_[index] == 1,
                "Empty feature fallback mismatch."
            )

            continue

        series = pd.Series(observed)

        if scaler.strategy == "standard":

            expected_center = float(
                series.mean()
            )

            expected_scale = float(
                series.std(ddof=0)
            )

        elif scaler.strategy == "minmax":

            expected_center = float(
                series.min()
            )

            expected_scale = float(
                series.max()
                - series.min()
            )

        else:

            expected_center = float(
                series.median()
            )

            expected_scale = float(
                series.quantile(0.75)
                - series.quantile(0.25)
            )

        require(
            np.isclose(
                scaler.center_[index],
                expected_center,
                atol=1e-10,
                rtol=1e-8
            ),
            "Independent scaling center mismatch."
        )

        # Scikit-learn uses safe denominators for
        # constant and numerically near-constant
        # features.

        actual_scale = scaler.scale_[index]

        if expected_scale == 0:

            require(
                actual_scale == 1,
                "Constant feature denominator mismatch."
            )

        elif not np.isclose(
            actual_scale,
            expected_scale,
            atol=1e-10,
            rtol=1e-8
        ):

            near_constant = (
                expected_scale
                <= 1e-7
                * max(
                    1.0,
                    abs(expected_center)
                )
            )

            require(
                near_constant
                and actual_scale == 1,
                "Independent scaling denominator mismatch."
            )


# ============================================================
# 10. EVALUATE PRIMARY TASK
# ============================================================

def evaluate_task(
    task,
    schema,
    feature_indices,
    mask_indices,
    assignments
):

    X, groups, folds = load_training_task(
        task,
        assignments
    )

    original = X.copy()

    comparisons = []

    statistics = []

    for fold in [1, 2, 3]:

        fit_indices = np.flatnonzero(
            folds != fold
        )

        heldout_indices = np.flatnonzero(
            folds == fold
        )

        require(
            len(fit_indices) > 0
            and len(heldout_indices) > 0,
            "Empty experimental fold."
        )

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
            "Experimental fold group leakage."
        )

        X_fit = X[fit_indices]

        X_heldout = X[heldout_indices]

        for (
            missing_strategy,
            predictor_mode,
            scaling_strategy
        ) in CONFIGURATIONS:

            pipeline = Pipeline([
                (
                    "missing",

                    MissingValueTransformer(
                        feature_indices=feature_indices,
                        mask_indices=mask_indices,
                        strategy=missing_strategy,
                        predictor_mode=predictor_mode
                    )
                ),

                (
                    "scaling",

                    FeatureScalingTransformer(
                        feature_indices=feature_indices,
                        mask_indices=mask_indices,
                        strategy=scaling_strategy,
                        predictor_mode=predictor_mode
                    )
                )
            ])

            # Fit both preprocessing stages using
            # only the internal fitting partition.

            pipeline.fit(X_fit)

            missing = pipeline.named_steps[
                "missing"
            ]

            scaler = pipeline.named_steps[
                "scaling"
            ]

            require(
                missing.training_records_
                == len(X_fit)
                and scaler.training_records_
                == len(X_fit),
                "Incorrect fitting record count."
            )

            prepared_fit = missing.transform(
                X_fit
            )

            prepared_heldout = missing.transform(
                X_heldout
            )

            center_before = scaler.center_.copy()

            scale_before = scaler.scale_.copy()

            imputation_before = (
                missing.statistics_.copy()
            )

            scaled_fit = pipeline.transform(
                X_fit
            )

            scaled_heldout = pipeline.transform(
                X_heldout
            )

            verify_fitted_statistics(
                prepared_fit,
                scaler
            )

            fit_error = verify_scaling(
                prepared_fit,
                scaled_fit,
                scaler
            )

            heldout_error = verify_scaling(
                prepared_heldout,
                scaled_heldout,
                scaler
            )

            require(
                np.array_equal(
                    center_before,
                    scaler.center_
                )
                and np.array_equal(
                    scale_before,
                    scaler.scale_
                )
                and np.array_equal(
                    imputation_before,
                    missing.statistics_,
                    equal_nan=True
                ),
                "Fitted statistics changed on transform."
            )

            # Independently verify the original
            # availability masks when included.

            if predictor_mode == "combined":

                require(
                    np.array_equal(
                        scaled_heldout[
                            :,
                            list(mask_indices)
                        ],

                        X_heldout[
                            :,
                            list(mask_indices)
                        ]
                    ),
                    "Original availability masks changed."
                )

                scaled_geometry = scaled_heldout[
                    :,
                    list(feature_indices)
                ]

            elif predictor_mode == "geometry":

                scaled_geometry = scaled_heldout

            else:

                require(
                    np.array_equal(
                        scaled_heldout,

                        X_heldout[
                            :,
                            list(mask_indices)
                        ]
                    ),
                    "Mask-only output mismatch."
                )

                scaled_geometry = None

            outside_unit_range = 0

            if (
                scaling_strategy == "minmax"
                and scaled_geometry is not None
            ):

                finite = np.isfinite(
                    scaled_geometry
                )

                outside_unit_range = int(
                    (
                        finite
                        &
                        (
                            (scaled_geometry < -1e-10)
                            |
                            (scaled_geometry > 1 + 1e-10)
                        )
                    ).sum()
                )

            comparisons.append({

                "task": task,

                "fold": fold,

                "missing_strategy":
                    missing_strategy,

                "predictor_mode":
                    predictor_mode,

                "scaling_strategy":
                    scaling_strategy,

                "fit_records":
                    len(X_fit),

                "heldout_records":
                    len(X_heldout),

                "output_predictors":
                    scaled_heldout.shape[1],

                "missing_before_scaling":
                    int(
                        np.isnan(
                            prepared_heldout
                        ).sum()
                    ),

                "missing_after_scaling":
                    int(
                        np.isnan(
                            scaled_heldout
                        ).sum()
                    ),

                "empty_fit_features":
                    len(
                        scaler.empty_feature_indices_
                    ),

                "constant_fit_features":
                    len(
                        scaler.constant_feature_indices_
                    ),

                "active_scaled_features":
                    len(
                        scaler.active_feature_indices_
                    )
                    if scaler.scaling_applied_
                    else 0,

                "minmax_outside_unit_range":
                    outside_unit_range,

                "maximum_formula_error":
                    max(
                        fit_error,
                        heldout_error
                    ),

                "group_overlap": 0,

                "nan_pattern_preserved": True,

                "availability_masks_preserved":
                    predictor_mode
                    in {"combined", "masks"},

                "fitted_statistics_unchanged": True,

                "independent_statistics_verified": True,

                "model_trained": False,

                "verification_passed": True
            })

            # Geometry and combined configurations
            # use identical geometric statistics.
            # Save combined-mode statistics once.

            if (
                predictor_mode == "combined"
                and scaling_strategy != "none"
            ):

                original_counts = (
                    missing.observed_counts_
                )

                for index, name in enumerate(
                    schema.feature_names
                ):

                    statistics.append({

                        "task": task,

                        "fold": fold,

                        "missing_strategy":
                            missing_strategy,

                        "scaling_strategy":
                            scaling_strategy,

                        "feature_name": name,

                        "original_observed_count":
                            int(
                                original_counts[index]
                            ),

                        "finite_scaler_fit_count":
                            int(
                                scaler
                                .observed_counts_[index]
                            ),

                        "scaling_center":
                            float(
                                scaler.center_[index]
                            ),

                        "scaling_denominator":
                            float(
                                scaler.scale_[index]
                            ),

                        "empty_fit_feature":
                            bool(
                                index
                                in scaler
                                .empty_feature_indices_
                            ),

                        "constant_fit_feature":
                            bool(
                                index
                                in scaler
                                .constant_feature_indices_
                            ),

                        "fit_partition":
                            "internal_training_fold"
                    })

            print(
                f"[PASS] {task}/fold{fold}/"
                f"{missing_strategy}/"
                f"{predictor_mode}/"
                f"{scaling_strategy}"
            )

    require(
        np.array_equal(
            X,
            original,
            equal_nan=True
        ),
        "Original training matrix modified."
    )

    return comparisons, statistics


# ============================================================
# 11. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 9.5: "
        "FEATURE SCALING AND STANDARDIZATION"
    )

    print("=" * 70)

    previous, handover, checks = (
        verify_previous_phase()
    )

    protected = verify_protected_inputs(
        previous
    )

    (
        schema,
        feature_indices,
        mask_indices
    ) = load_schema(handover)

    synthetic = run_synthetic_tests()

    assignments = pd.read_csv(
        FOLD_ASSIGNMENT_PATH
    )

    require(
        len(assignments) == 8931,
        "Incorrect experimental assignment count."
    )

    all_comparisons = []

    all_statistics = []

    for task in PRIMARY_TASKS:

        comparisons, statistics = (
            evaluate_task(
                task,
                schema,
                feature_indices,
                mask_indices,
                assignments
            )
        )

        all_comparisons.extend(
            comparisons
        )

        all_statistics.extend(
            statistics
        )

    comparison = pd.DataFrame(
        all_comparisons
    )

    statistics = pd.DataFrame(
        all_statistics
    )

    # ========================================================
    # 12. FINAL EXPERIMENT VERIFICATION
    # ========================================================

    require(
        len(CONFIGURATIONS) == 25,
        "Incorrect configuration count."
    )

    require(
        len(comparison) == 150,
        "Incorrect experiment count."
    )

    require(
        len(statistics) == 6750,
        "Incorrect scaling statistic count."
    )

    require(
        synthetic["passed"].all(),
        "Synthetic validation failed."
    )

    require(
        comparison[
            "verification_passed"
        ].all(),
        "Scaling verification failed."
    )

    require(
        comparison[
            "group_overlap"
        ].eq(0).all(),
        "Group leakage detected."
    )

    require(
        comparison[
            "missing_before_scaling"
        ].eq(
            comparison[
                "missing_after_scaling"
            ]
        ).all(),
        "Scaling modified missingness."
    )

    require(
        comparison[
            "fitted_statistics_unchanged"
        ].all(),
        "Fitted statistics changed."
    )

    imputed = comparison[
        comparison["missing_strategy"].isin(
            ["median", "mean"]
        )
    ]

    require(
        imputed[
            "missing_after_scaling"
        ].eq(0).all(),
        "Imputed matrices contain NaNs."
    )

    require(
        np.isfinite(
            statistics[
                "scaling_center"
            ]
        ).all(),
        "Nonfinite scaling centers."
    )

    require(
        statistics[
            "scaling_denominator"
        ].gt(0).all(),
        "Invalid scaling denominators."
    )

    # ========================================================
    # 13. SAVE REPORTS
    # ========================================================

    output_hashes = {}

    reports = {
        COMPARISON_PATH: comparison,

        STATISTICS_PATH: statistics,

        SYNTHETIC_PATH: synthetic
    }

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
    # 14. PHASE 9.6 HANDOVER
    # ========================================================

    scaling_handover = {

        "source_phase": "9.5",

        "destination_phase": "9.6",

        "transformer_module":
            "src/feature_scaling_transformer.py",

        "transformer_class":
            "FeatureScalingTransformer",

        "transformer_sha256":
            sha256_file(
                PROJECT_ROOT
                / "src"
                / "feature_scaling_transformer.py"
            ),

        "missing_value_transformer_sha256":
            previous[
                "missing_value_transformer_sha256"
            ],

        "supported_scaling_strategies":
            SCALING_STRATEGIES,

        "feature_indices":
            list(feature_indices),

        "mask_indices":
            list(mask_indices),

        "candidate_configurations": [
            {
                "missing_strategy": missing,

                "predictor_mode": mode,

                "scaling_strategy": scaling
            }

            for missing, mode, scaling
            in CONFIGURATIONS
        ],

        "scale_geometric_features_only": True,

        "scale_availability_masks": False,

        "preserve_native_nan_pattern": True,

        "clip_minmax_heldout_values": False,

        "empty_fit_feature_policy":
            "identity_scaling",

        "fit_preprocessing_inside_training_folds":
            True,

        "reuse_phase_9_4_experimental_folds":
            True,

        "experimental_fold_assignment_sha256":
            sha256_file(
                FOLD_ASSIGNMENT_PATH
            ),

        "formal_cv_configuration_frozen": False,

        "final_scaling_strategy_selected": False,

        "final_imputation_strategy_selected": False,

        "final_preprocessing_parameters_fitted":
            False,

        "experimental_statistics_are_deployment_parameters":
            False,

        "feature_selection_applied": False,

        "fit_feature_selection_on_training_only":
            True,

        "use_test_for_feature_selection": False,

        "ready_for_phase_9_6": True
    }

    write_json(
        HANDOVER_PATH,
        scaling_handover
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
            f"Protected input modified: {name}"
        )

    schema.verify_implementation_files()

    # ========================================================
    # 16. FINAL SUMMARY
    # ========================================================

    summary = {

        "phase": "9.5",

        "phase_name":
            "Feature Scaling and Standardization",

        "created_at_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "source_phase": "9.4",

        "previous_phase_checks_passed":
            sum(
                bool(value)

                for value in checks.values()
            ),

        "previous_phase_checks_total":
            len(checks),

        "analysis_partition": "train",

        "primary_tasks":
            PRIMARY_TASKS,

        "primary_tasks_evaluated": 2,

        "geometric_features": 125,

        "availability_masks": 125,

        "candidate_predictors": 250,

        "scaling_strategies": 4,

        "missing_value_strategies": 3,

        "predictor_modes": 3,

        "candidate_configurations":
            len(CONFIGURATIONS),

        "experimental_folds_per_task": 3,

        "experimental_folds_reused": True,

        "fold_assignment_rows":
            len(assignments),

        "scaling_experiments":
            len(comparison),

        "scaling_experiments_passed":
            int(
                comparison[
                    "verification_passed"
                ].sum()
            ),

        "synthetic_tests_total":
            len(synthetic),

        "synthetic_tests_passed":
            int(
                synthetic["passed"].sum()
            ),

        "scaling_statistics_rows":
            len(statistics),

        "maximum_scaling_formula_error":
            float(
                comparison[
                    "maximum_formula_error"
                ].max()
            ),

        "empty_scaler_fit_feature_rows":
            int(
                statistics[
                    "empty_fit_feature"
                ].sum()
            ),

        "constant_scaler_fit_feature_rows":
            int(
                statistics[
                    "constant_fit_feature"
                ].sum()
            ),

        "group_leakage": 0,

        "standard_scaling_verified": True,

        "minmax_scaling_verified": True,

        "robust_scaling_verified": True,

        "no_scaling_baseline_verified": True,

        "missing_value_pipeline_integration_verified":
            True,

        "independent_scaling_statistics_verified":
            True,

        "native_nan_pattern_preserved": True,

        "availability_masks_preserved_when_included":
            True,

        "availability_masks_scaled": False,

        "minmax_heldout_values_clipped": False,

        "original_training_matrices_unchanged":
            True,

        "experimental_scaling_applied": True,

        "experimental_preprocessing_parameters_fitted":
            True,

        "original_datasets_scaled": False,

        "transformed_dataset_files_saved": 0,

        "deployment_transformers_saved": 0,

        "final_scaling_strategy_selected": False,

        "final_imputation_strategy_selected": False,

        "final_preprocessing_parameters_fitted":
            False,

        "formal_cv_configuration_frozen": False,

        "feature_selection_applied": False,

        "resampling_applied": False,

        "threshold_filtering_applied": False,

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0,

        "primary_records_removed": 0,

        "models_trained": 0,

        "protected_files_verified":
            len(protected),

        "protected_files_unchanged": True,

        "frozen_implementations_unchanged": True,

        "csv_reports_generated": 3,

        "output_report_sha256":
            output_hashes,

        "feature_scaling_transformer_sha256":
            scaling_handover[
                "transformer_sha256"
            ],

        "feature_scaling_completed": True,

        "ready_for_phase_9_6": True,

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

    print("PHASE 9.5 FINAL SUMMARY")

    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nPHASE 9.5 COMPLETED SUCCESSFULLY")

    print("READY FOR PHASE 9.6")

    print("FEATURE IMPORTANCE AND RELEVANCE ANALYSIS")


if __name__ == "__main__":

    main()
