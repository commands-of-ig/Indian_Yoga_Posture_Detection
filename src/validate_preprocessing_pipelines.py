
"""
Phase 9.10 - Validate Machine Learning Preprocessing Pipelines

Evaluates candidate preprocessing configurations using
formal training-only group-aware cross-validation.

No classifiers are trained.
No validation/test records are transformed.
No final preprocessing strategy is selected.
"""

import json
import hashlib
import tempfile

from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone

from config import (
    PROJECT_ROOT,
    DATA_DIR,
    REPORTS_DIR
)

from frozen_feature_schema import FrozenFeatureSchema

from group_cross_validation_engine import (
    GroupCrossValidationEngine
)

from configure_group_cross_validation import (
    verify_protected_artifacts
)

from model_preprocessing_pipeline import (

    YogaPreprocessingPipeline,

    get_candidate_pipeline_registry,

    build_preprocessing_pipeline,

    prepare_training_data
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

OUTPUT_ROOT = (

    DATA_DIR

    / "model_preparation"

    / "pipelines"
)

SEPARATED_ROOT = (

    DATA_DIR

    / "model_preparation"

    / "separated"
)

SUMMARY_PATH = (

    REPORTS_DIR

    / "preprocessing_pipeline_summary.json"
)

HANDOVER_PATH = (

    REPORTS_DIR

    / "preprocessing_pipeline_handover.json"
)

REGISTRY_PATH = (

    OUTPUT_ROOT

    / "candidate_pipeline_registry.json"
)

TASKS = (

    "asana",

    "supervised_correctness"
)

EXPECTED_RECORDS = {

    "asana": 4515,

    "supervised_correctness": 4416
}

IMBALANCE_STRATEGIES = (

    "none",

    "balanced_weights",

    "random_oversampling"
)

OUTPUT_ROOT.mkdir(

    parents=True,

    exist_ok=True
)


# ============================================================
# 2. UTILITY FUNCTIONS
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


def arrays_equal(a, b):

    return np.array_equal(

        a,

        b,

        equal_nan=True
    )


# ============================================================
# 3. VERIFY PHASE 9.9
# ============================================================

def verify_previous_phase():

    summary = read_json(

        REPORTS_DIR / "group_cv_summary.json"
    )

    handover = read_json(

        REPORTS_DIR / "group_cv_handover.json"
    )

    checks = {

        "correct_source_phase":

            summary["phase"] == "9.9",

        "previous_phase_completed":

            summary["group_cv_configuration_completed"],

        "ready_for_current_phase":

            summary["ready_for_phase_9_10"],

        "formal_cv_selected":

            summary["cv_configuration_selected"],

        "training_only":

            summary["analysis_partition"] == "train",

        "correct_asana_count":

            summary["asana_training_records"] == 4515,

        "correct_correctness_count":

            summary[

                "supervised_correctness_training_records"

            ] == 4416,

        "correct_predictor_count":

            summary["candidate_predictors"] == 250,

        "synthetic_tests_passed":

            summary["synthetic_tests_passed"]

            == summary["synthetic_tests_total"] == 24,

        "zero_group_leakage":

            summary["group_leakage"] == 0,

        "all_classes_retained":

            summary["all_selected_folds_retain_classes"],

        "fold_reproducibility":

            summary["fold_reproducibility_verified"],

        "original_splits_preserved":

            summary["original_split_assignments_preserved"],

        "original_groups_preserved":

            summary["original_similarity_groups_preserved"],

        "no_validation_analysis":

            summary["validation_records_analyzed"] == 0,

        "no_test_analysis":

            summary["test_records_analyzed"] == 0,

        "no_previous_model_training":

            summary["models_trained"] == 0,

        "protected_files_unchanged":

            summary["protected_files_unchanged"],

        "fold_specific_imputation":

            handover["fit_imputation_inside_cv_folds"],

        "fold_specific_scaling":

            handover["fit_scaling_inside_cv_folds"],

        "fold_specific_selection":

            handover["fit_feature_selection_inside_cv_folds"],

        "fold_specific_weighting":

            handover["apply_weighting_inside_cv_folds"],

        "fold_specific_resampling":

            handover["apply_resampling_inside_cv_folds"],

        "heldout_distribution_preserved":

            handover["preserve_heldout_distribution"]
    }

    for name, passed in checks.items():

        require(

            passed,

            f"Previous phase check failed: {name}"
        )

        print(f"[PASS] {name}")

    return summary, handover, checks


# ============================================================
# 4. PROTECTED ARTIFACT REGISTRY
# ============================================================

def build_protected_registry(
    previous,
    handover
):

    # Reuse the historical verification function
    # implemented in Phase 9.9.
    protected = verify_protected_artifacts()

    def register(name, expected):

        if name in protected:

            require(

                protected[name] == expected,

                f"Conflicting hashes: {name}"
            )

        protected[name] = expected

    for name, expected in previous[

        "output_report_sha256"

    ].items():

        register(name, expected)

    register(

        handover["cv_engine"],

        handover["cv_engine_sha256"]
    )

    for task, path in handover[

        "fold_assignment_paths"

    ].items():

        register(

            path,

            handover["fold_assignment_sha256"][task]
        )

    previous_path = (

        REPORTS_DIR / "group_cv_summary.json"
    )

    register(

        relative_path(previous_path),

        sha256_file(previous_path)
    )

    verify_registry(protected)

    return protected


def verify_registry(protected):

    for name, expected in protected.items():

        require(

            sha256_file(

                PROJECT_ROOT / name

            ) == expected,

            f"Protected artifact changed: {name}"
        )


# ============================================================
# 5. SYNTHETIC PIPELINE VALIDATION
# ============================================================

def run_synthetic_tests():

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

    names = (

        "angle_a",

        "angle_b",

        "angle_a_available",

        "angle_b_available"
    )

    features = (

        "angle_a",

        "angle_b"
    )

    masks = (

        "angle_a_available",

        "angle_b_available"
    )

    X = np.array([

        [10, 20, 1, 1],

        [30, np.nan, 1, 0],

        [50, 60, 1, 1],

        [np.nan, 80, 0, 1]

    ], dtype=float)

    y = np.array(["A", "A", "B", "B"])

    heldout = np.array([

        [1000, np.nan, 1, 0],

        [np.nan, np.nan, 0, 0]

    ], dtype=float)

    original = X.copy()

    def make(**kwargs):

        return YogaPreprocessingPipeline(

            predictor_names=names,

            feature_names=features,

            mask_names=masks,

            **kwargs
        )

    median = make(

        missing_strategy="median",

        scaling_strategy="none"
    ).fit(X, y)

    result = median.transform(X)

    check(

        "median_statistics",

        np.allclose(

            median.imputation_statistics_,

            [30, 60]
        )
    )

    check(

        "median_imputation",

        result[1, 1] == 60

        and result[3, 0] == 30
    )

    check(

        "observed_values_preserved",

        np.array_equal(

            result[:, :2][np.isfinite(X[:, :2])],

            X[:, :2][np.isfinite(X[:, :2])]
        )
    )

    check(

        "binary_masks_preserved",

        np.array_equal(

            result[:, 2:],

            X[:, 2:]
        )
    )

    check(

        "original_input_unchanged",

        arrays_equal(X, original)
    )

    before = median.imputation_statistics_.copy()

    evaluation = median.transform(heldout)

    check(

        "heldout_uses_fitting_statistics",

        evaluation[0, 1] == 60

        and evaluation[1, 0] == 30
    )

    check(

        "heldout_does_not_refit_imputer",

        arrays_equal(

            before,

            median.imputation_statistics_
        )
    )

    mean = make(

        missing_strategy="mean",

        scaling_strategy="none"

    ).fit(X, y)

    check(

        "mean_statistics",

        np.allclose(

            mean.imputation_statistics_,

            [30, 160 / 3]
        )
    )

    native = make(

        missing_strategy="native",

        scaling_strategy="none"

    ).fit(X, y)

    check(

        "native_nan_preservation",

        arrays_equal(native.transform(X), X)
    )

    mask_only = make(

        representation="masks",

        missing_strategy="native",

        scaling_strategy="none"

    ).fit(X, y)

    check(

        "mask_only_representation",

        np.array_equal(

            mask_only.transform(X),

            X[:, 2:]
        )
    )

    geometry_only = make(

        representation="geometry",

        missing_strategy="median",

        scaling_strategy="none"

    ).fit(X, y)

    check(

        "geometry_only_representation",

        geometry_only.transform(X).shape == (4, 2)
    )

    standard = make(

        missing_strategy="median",

        scaling_strategy="standard"

    ).fit(X, y)

    standard_output = standard.transform(X)

    check(

        "standardized_mean",

        np.allclose(

            standard_output[:, :2].mean(axis=0),

            0,

            atol=1e-10
        )
    )

    check(

        "standardized_variance",

        np.allclose(

            standard_output[:, :2].std(axis=0),

            1
        )
    )

    check(

        "standard_scaling_preserves_masks",

        np.array_equal(

            standard_output[:, 2:],

            X[:, 2:]
        )
    )

    robust = make(

        scaling_strategy="robust"

    ).fit(X, y)

    check(

        "robust_scaling_center",

        np.allclose(

            np.median(

                robust.transform(X)[:, :2],

                axis=0
            ),

            0
        )
    )

    minmax = make(

        scaling_strategy="minmax"

    ).fit(X, y)

    minmax_output = minmax.transform(X)

    check(

        "minmax_scaling_range",

        np.allclose(

            minmax_output[:, :2].min(axis=0),

            0

        )

        and np.allclose(

            minmax_output[:, :2].max(axis=0),

            1
        )
    )

    selected = make(

        top_k=2

    ).fit(X, y)

    check(

        "top_k_output_dimension",

        selected.transform(X).shape == (4, 2)
    )

    check(

        "selected_names_alignment",

        len(selected.get_feature_names_out()) == 2
    )

    check(

        "clone_compatibility",

        clone(selected).get_params()

        == selected.get_params()
    )

    all_missing = X.copy()

    all_missing[:, 1] = np.nan

    all_missing[:, 3] = 0

    fallback = make(

        scaling_strategy="none"

    ).fit(all_missing, y)

    check(

        "all_missing_feature_detected",

        fallback.all_missing_features_[1]
    )

    check(

        "all_missing_feature_fallback",

        np.all(

            fallback.transform(all_missing)[:, 1] == 0
        )
    )

    check(

        "unseen_fitting_feature_held_constant",

        np.all(

            fallback.transform(X)[:, 1] == 0
        )
    )

    eligibility = median.assess_eligibility(

        heldout
    )

    check(

        "zero_feature_record_detected",

        eligibility["zero_feature_records"].tolist()

        == [False, True]
    )

    check(

        "candidate_zero_feature_abstention",

        eligibility["candidate_eligible"].tolist()

        == [True, False]
    )

    # --------------------------------------------------------
    # Invalid input tests
    # --------------------------------------------------------

    invalid_cases = {}

    invalid_mask = X.copy()

    invalid_mask[0, 2] = 0.5

    invalid_cases["nonbinary_mask_rejected"] = (

        invalid_mask
    )

    inconsistent = X.copy()

    inconsistent[0, 2] = 0

    invalid_cases["inconsistent_mask_rejected"] = (

        inconsistent
    )

    infinite = X.copy()

    infinite[0, 0] = np.inf

    invalid_cases["infinite_value_rejected"] = (

        infinite
    )

    invalid_cases["incorrect_width_rejected"] = (

        X[:, :3]
    )

    for name, invalid in invalid_cases.items():

        try:

            median.transform(invalid)

            rejected = False

        except ValueError:

            rejected = True

        check(name, rejected)

    # --------------------------------------------------------
    # Serialization
    # --------------------------------------------------------

    with tempfile.TemporaryDirectory() as directory:

        from pathlib import Path

        path = Path(directory) / "pipeline.joblib"

        joblib.dump(standard, path)

        restored = joblib.load(path)

        check(

            "serialization_roundtrip",

            arrays_equal(

                standard.transform(heldout),

                restored.transform(heldout)
            )
        )

    # --------------------------------------------------------
    # Class imbalance tests
    # --------------------------------------------------------

    imbalance_X = np.arange(

        12, dtype=float

    ).reshape(6, 2)

    imbalance_y = np.array([

        "A", "A", "A", "A", "B", "B"
    ])

    weighted = prepare_training_data(

        imbalance_X,

        imbalance_y,

        strategy="balanced_weights"
    )

    weights = weighted["sample_weight"]

    check(

        "balanced_weight_class_totals",

        np.isclose(

            weights[imbalance_y == "A"].sum(),

            weights[imbalance_y == "B"].sum()
        )
    )

    oversampled = prepare_training_data(

        imbalance_X,

        imbalance_y,

        strategy="random_oversampling"
    )

    _, counts = np.unique(

        oversampled["y"],

        return_counts=True
    )

    check(

        "oversampling_balances_classes",

        counts.tolist() == [4, 4]
    )

    check(

        "oversampling_source_traceability",

        np.array_equal(

            oversampled["X"],

            imbalance_X[

                oversampled["source_indices"]
            ]
        )
    )

    repeated = prepare_training_data(

        imbalance_X,

        imbalance_y,

        strategy="random_oversampling"
    )

    check(

        "oversampling_reproducibility",

        np.array_equal(

            oversampled["source_indices"],

            repeated["source_indices"]
        )
    )

    return pd.DataFrame(tests)


# ============================================================
# 6. LOAD TRAINING DATA AND FORMAL CV ASSIGNMENTS
# ============================================================

def load_training_task(
    task,
    handover,
    schema
):

    directory = SEPARATED_ROOT / task / "train"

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

    assignments = pd.read_csv(

        PROJECT_ROOT

        / handover["fold_assignment_paths"][task]
    )

    expected = EXPECTED_RECORDS[task]

    require(

        X.shape == (expected, schema.predictor_count),

        f"Invalid predictor shape: {task}"
    )

    for frame in [

        targets, groups, metadata, assignments

    ]:

        require(

            len(frame) == expected,

            "Incorrect training row count."
        )

        require(

            np.array_equal(

                frame["row_index"].to_numpy(),

                np.arange(expected)
            ),

            "Training row alignment mismatch."
        )

    require(

        metadata["split"].eq("train").all()

        and assignments["split"].eq("train").all(),

        "Nontraining records detected."
    )

    require(

        metadata["sha256"].is_unique,

        "Duplicate training hashes."
    )

    require(

        np.array_equal(

            metadata["sha256"].astype(str),

            assignments["sha256"].astype(str)
        ),

        "CV hash alignment mismatch."
    )

    group_values = (

        groups["similarity_group_id"]

        .astype(str)

        .to_numpy()
    )

    for frame in [metadata, assignments]:

        require(

            np.array_equal(

                group_values,

                frame["similarity_group_id"]

                .astype(str).to_numpy()
            ),

            "CV group alignment mismatch."
        )

    y = targets["target"].astype(str).to_numpy()

    require(

        np.array_equal(

            y,

            assignments["target"].astype(str).to_numpy()
        ),

        "CV target alignment mismatch."
    )

    require(

        np.array_equal(

            targets["task_class"].astype(str),

            assignments["task_class"].astype(str)
        ),

        "CV task-class alignment mismatch."
    )

    require(

        np.array_equal(

            metadata["asana_name"].astype(str),

            assignments["asana_name"].astype(str)
        ),

        "CV asana conditioning mismatch."
    )

    folds = assignments[

        "heldout_fold"

    ].to_numpy(dtype=int)

    k = handover["selected_configurations"][task][

        "n_splits"
    ]

    require(

        set(folds) == set(range(1, k + 1)),

        "Invalid formal fold assignments."
    )

    require(

        assignments.groupby(

            "similarity_group_id"

        )["heldout_fold"].nunique().eq(1).all(),

        "Formal CV group leakage."
    )

    scopes = {

        "overall": np.ones(

            expected,

            dtype=bool
        )
    }

    if task == "supervised_correctness":

        asanas = metadata[

            "asana_name"

        ].astype(str).to_numpy()

        require(

            len(np.unique(asanas)) == 8,

            "Incorrect supervised asana count."
        )

        require(

            not set(asanas).intersection({

                "Sarvangasana",

                "Viparita Karani"
            }),

            "Reference-only asana included."
        )

        for asana in sorted(np.unique(asanas)):

            scopes[asana] = asanas == asana

    return {

        "X": X,

        "y": y,

        "groups": group_values,

        "folds": folds,

        "n_splits": k,

        "scopes": scopes
    }


# ============================================================
# 7. INDEPENDENT OUTPUT VALIDATION
# ============================================================

def validate_transformation(
    pipeline,
    raw,
    transformed
):

    require(

        transformed.shape == (

            len(raw),

            pipeline.n_features_out_
        ),

        "Unexpected transformed shape."
    )

    require(

        not np.isinf(transformed).any(),

        "Infinite transformed predictors."
    )

    names = pipeline.get_feature_names_out()

    original_names = list(

        pipeline.predictor_names
    )

    masks = set(pipeline.mask_names)

    for output_index, name in enumerate(names):

        original_index = original_names.index(name)

        if name in masks:

            require(

                np.array_equal(

                    transformed[:, output_index],

                    raw[:, original_index]
                ),

                f"Availability mask changed: {name}"
            )

        elif pipeline.missing_strategy == "native":

            require(

                arrays_equal(

                    transformed[:, output_index],

                    raw[:, original_index]
                ),

                f"Native geometry changed: {name}"
            )

    if (

        pipeline.missing_strategy != "native"

        or pipeline.representation == "masks"
    ):

        require(

            np.isfinite(transformed).all(),

            "Finite output requirement failed."
        )


# ============================================================
# 8. VALIDATE CLASS IMBALANCE STRATEGIES
# ============================================================

def validate_imbalance(
    X_fit,
    y_fit,
    X_eval,
    fitting_groups,
    evaluation_groups,
    task,
    scope,
    fold,
    pipeline_id
):

    rows = []

    heldout_snapshot = X_eval.copy()

    for strategy in IMBALANCE_STRATEGIES:

        prepared = prepare_training_data(

            X_fit,

            y_fit,

            strategy=strategy,

            random_state=42
        )

        source = prepared["source_indices"]

        require(

            np.all(source >= 0)

            and np.all(source < len(X_fit)),

            "Invalid resampling source indices."
        )

        require(

            arrays_equal(

                prepared["X"],

                X_fit[source]
            ),

            "Resampling source mismatch."
        )

        require(

            np.array_equal(

                prepared["y"],

                y_fit[source]
            ),

            "Resampling target mismatch."
        )

        prepared_groups = fitting_groups[source]

        leakage = len(

            set(prepared_groups).intersection(

                evaluation_groups
            )
        )

        require(

            leakage == 0,

            "Resampling caused group leakage."
        )

        classes, counts = np.unique(

            prepared["y"],

            return_counts=True
        )

        require(

            set(classes) == set(y_fit),

            "Imbalance handling removed a class."
        )

        weights = prepared["sample_weight"]

        weight_balance_verified = False

        if strategy == "balanced_weights":

            require(

                len(weights) == len(y_fit)

                and np.isfinite(weights).all()

                and np.all(weights > 0),

                "Invalid class weights."
            )

            totals = [

                weights[y_fit == label].sum()

                for label in classes
            ]

            weight_balance_verified = bool(

                np.allclose(totals, totals[0])
            )

            require(

                weight_balance_verified,

                "Class weight balance failure."
            )

        if strategy == "random_oversampling":

            require(

                counts.min() == counts.max(),

                "Oversampling class balance failure."
            )

        require(

            arrays_equal(X_eval, heldout_snapshot),

            "Evaluation matrix modified."
        )

        rows.append({

            "task": task,

            "analysis_scope": scope,

            "fold": fold,

            "pipeline_id": pipeline_id,

            "imbalance_strategy": strategy,

            "original_fitting_records": len(y_fit),

            "prepared_fitting_records":

                prepared["prepared_records"],

            "additional_records":

                prepared["prepared_records"] - len(y_fit),

            "classes": len(classes),

            "minimum_class_count": int(counts.min()),

            "maximum_class_count": int(counts.max()),

            "class_imbalance_ratio":

                float(counts.max() / counts.min()),

            "weight_balance_verified":

                weight_balance_verified,

            "evaluation_records": len(X_eval),

            "group_leakage": leakage,

            "heldout_unchanged": True,

            "validation_passed": True
        })

    return rows


# ============================================================
# 9. VALIDATE ALL PIPELINES ON FORMAL FOLDS
# ============================================================

def validate_task(
    task,
    data,
    schema,
    registry
):

    fold_rows = []

    imbalance_rows = []

    engine = GroupCrossValidationEngine()

    X = data["X"]

    y = data["y"]

    groups = data["groups"]

    original_X = X.copy()

    for scope, scope_mask in data["scopes"].items():

        scope_indices = np.flatnonzero(

            scope_mask
        )

        scope_folds = data["folds"][

            scope_indices
        ]

        for fold in range(

            1,

            data["n_splits"] + 1
        ):

            local_fit, local_eval = (

                engine.get_fold_indices(

                    scope_folds,

                    fold
                )
            )

            fit_idx = scope_indices[local_fit]

            eval_idx = scope_indices[local_eval]

            X_fit = X[fit_idx]

            X_eval = X[eval_idx]

            y_fit = y[fit_idx]

            y_eval = y[eval_idx]

            fit_groups = groups[fit_idx]

            eval_groups = groups[eval_idx]

            require(

                not set(fit_groups).intersection(

                    eval_groups
                ),

                "Group leakage before preprocessing."
            )

            require(

                set(y_fit) == set(y_eval)

                == set(y[scope_indices]),

                "Missing fitting/evaluation classes."
            )

            for pipeline_id in registry:

                pipeline = build_preprocessing_pipeline(

                    pipeline_id,

                    schema=schema
                )

                # Fit ONLY on the fitting partition.
                transformed_fit = pipeline.fit_transform(

                    X_fit,

                    y_fit
                )

                # Hash fitted state before evaluation.
                fitted_hash = joblib.hash(pipeline)

                transformed_eval = pipeline.transform(

                    X_eval
                )

                require(

                    joblib.hash(pipeline) == fitted_hash,

                    "Evaluation changed fitted parameters."
                )

                validate_transformation(

                    pipeline,

                    X_fit,

                    transformed_fit
                )

                validate_transformation(

                    pipeline,

                    X_eval,

                    transformed_eval
                )

                diagnostics = pipeline.get_diagnostics()

                fit_eligibility = (

                    pipeline.assess_eligibility(X_fit)
                )

                eval_eligibility = (

                    pipeline.assess_eligibility(X_eval)
                )

                # Independently verify imputation statistics.
                if (

                    pipeline.representation != "masks"

                    and pipeline.missing_strategy != "native"
                ):

                    feature_indices = [

                        list(schema.predictor_names).index(name)

                        for name in schema.feature_names
                    ]

                    geometry = X_fit[:, feature_indices]

                    for column in range(geometry.shape[1]):

                        observed = geometry[:, column]

                        observed = observed[

                            np.isfinite(observed)
                        ]

                        if len(observed) == 0:

                            expected = 0.0

                        elif pipeline.missing_strategy == "median":

                            expected = np.median(observed)

                        else:

                            expected = np.mean(observed)

                        require(

                            np.isclose(

                                pipeline.imputation_statistics_[column],

                                expected,

                                rtol=1e-10,

                                atol=1e-12
                            ),

                            "Independent imputation check failed."
                        )

                # Independently refit a cloned transformer
                # using the same fitting partition.
                repeated = clone(pipeline).fit(

                    X_fit,

                    y_fit
                )

                require(

                    arrays_equal(

                        transformed_eval,

                        repeated.transform(X_eval)
                    ),

                    "Pipeline reproducibility failure."
                )

                require(

                    np.array_equal(

                        pipeline.get_feature_names_out(),

                        repeated.get_feature_names_out()
                    ),

                    "Feature selection reproducibility failure."
                )

                # Verify serialization without retaining
                # experimental fitted preprocessing artifacts.
                with tempfile.TemporaryDirectory() as directory:

                    from pathlib import Path

                    path = Path(directory) / "pipeline.joblib"

                    joblib.dump(pipeline, path)

                    restored = joblib.load(path)

                    require(

                        arrays_equal(

                            transformed_eval,

                            restored.transform(X_eval)
                        ),

                        "Pipeline serialization failure."
                    )

                fold_rows.append({

                    "task": task,

                    "analysis_scope": scope,

                    "fold": fold,

                    "n_splits": data["n_splits"],

                    "pipeline_id": pipeline_id,

                    "representation":

                        diagnostics["representation"],

                    "missing_strategy":

                        diagnostics["missing_strategy"],

                    "scaling_strategy":

                        diagnostics["scaling_strategy"],

                    "top_k": diagnostics["top_k"],

                    "fitting_records": len(X_fit),

                    "evaluation_records": len(X_eval),

                    "input_predictors": X.shape[1],

                    "output_predictors":

                        diagnostics["output_predictors"],

                    "output_geometry_features":

                        diagnostics["output_geometry_features"],

                    "output_availability_masks":

                        diagnostics["output_availability_masks"],

                    "all_missing_fitting_features":

                        diagnostics["all_missing_fitting_features"],

                    "fitting_output_nan_values":

                        int(np.isnan(transformed_fit).sum()),

                    "evaluation_output_nan_values":

                        int(np.isnan(transformed_eval).sum()),

                    "fitting_zero_feature_records":

                        int(

                            fit_eligibility[

                                "zero_feature_records"

                            ].sum()
                        ),

                    "evaluation_zero_feature_records":

                        int(

                            eval_eligibility[

                                "zero_feature_records"

                            ].sum()
                        ),

                    "group_leakage": 0,

                    "fitted_state_unchanged": True,

                    "mask_integrity_verified": True,

                    "serialization_verified": True,

                    "reproducibility_verified": True,

                    "validation_passed": True
                })

                imbalance_rows.extend(

                    validate_imbalance(

                        transformed_fit,

                        y_fit,

                        transformed_eval,

                        fit_groups,

                        eval_groups,

                        task,

                        scope,

                        fold,

                        pipeline_id
                    )
                )

            print(

                f"[PASS] {task} | {scope} | "

                f"Fold {fold}/{data['n_splits']} | "

                f"{len(registry)} pipelines"
            )

    require(

        arrays_equal(X, original_X),

        "Original training matrix modified."
    )

    return fold_rows, imbalance_rows


# ============================================================
# 10. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print("PHASE 9.10: MACHINE LEARNING PREPROCESSING")

    print("=" * 70)

    previous, cv_handover, checks = (

        verify_previous_phase()
    )

    protected = build_protected_registry(

        previous,

        cv_handover
    )

    print(

        "Protected artifacts verified:",

        len(protected)
    )

    schema = FrozenFeatureSchema(

        verify_implementations=True
    )

    require(

        schema.feature_count == 125

        and schema.predictor_count == 250,

        "Frozen schema mismatch."
    )

    registry = get_candidate_pipeline_registry()

    require(

        len(registry) == 12,

        "Pipeline registry count mismatch."
    )

    synthetic = run_synthetic_tests()

    require(

        len(synthetic) == 33

        and synthetic["passed"].all(),

        "Synthetic validation failed."
    )

    fold_rows = []

    imbalance_rows = []

    expected_experiments = 0

    scope_count = 0

    selected_fold_counts = {}

    for task in TASKS:

        data = load_training_task(

            task,

            cv_handover,

            schema
        )

        scope_count += len(data["scopes"])

        selected_fold_counts[task] = (

            data["n_splits"]
        )

        expected_experiments += (

            len(data["scopes"])

            * data["n_splits"]

            * len(registry)
        )

        rows, imbalance = validate_task(

            task,

            data,

            schema,

            registry
        )

        fold_rows.extend(rows)

        imbalance_rows.extend(imbalance)

    folds = pd.DataFrame(fold_rows)

    imbalance = pd.DataFrame(imbalance_rows)

    require(

        scope_count == 10,

        "Analysis scope coverage mismatch."
    )

    require(

        len(folds) == expected_experiments,

        "Pipeline experiment count mismatch."
    )

    require(

        len(imbalance) == expected_experiments * 3,

        "Imbalance experiment count mismatch."
    )

    require(

        folds["validation_passed"].all()

        and imbalance["validation_passed"].all(),

        "Pipeline validation failed."
    )

    require(

        folds["group_leakage"].eq(0).all()

        and imbalance["group_leakage"].eq(0).all(),

        "Group leakage detected."
    )

    # ========================================================
    # 11. CANDIDATE COMPARISON REPORT
    # ========================================================

    comparison = folds.groupby(

        "pipeline_id",

        as_index=False
    ).agg(

        experiments=("fold", "size"),

        minimum_output_predictors=(

            "output_predictors", "min"
        ),

        maximum_output_predictors=(

            "output_predictors", "max"
        ),

        mean_output_geometry_features=(

            "output_geometry_features", "mean"
        ),

        mean_output_availability_masks=(

            "output_availability_masks", "mean"
        ),

        maximum_all_missing_fitting_features=(

            "all_missing_fitting_features", "max"
        ),

        total_evaluation_nan_values=(

            "evaluation_output_nan_values", "sum"
        ),

        successful_experiments=(

            "validation_passed", "sum"
        )
    )

    configurations = pd.DataFrame([

        {

            "pipeline_id": name,

            **configuration
        }

        for name, configuration in registry.items()
    ])

    comparison = configurations.merge(

        comparison,

        on="pipeline_id",

        validate="one_to_one"
    )

    comparison["validation_success_percentage"] = (

        comparison["successful_experiments"]

        / comparison["experiments"]

        * 100
    )

    require(

        len(comparison) == 12,

        "Pipeline comparison coverage mismatch."
    )

    # ========================================================
    # 12. SAVE GENERATED REPORTS
    # ========================================================

    reports = {

        "preprocessing_pipeline_comparison.csv":

            comparison,

        "preprocessing_pipeline_fold_validation.csv":

            folds,

        "preprocessing_pipeline_synthetic_tests.csv":

            synthetic,

        "preprocessing_pipeline_imbalance_validation.csv":

            imbalance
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

            len(reloaded) == len(frame)

            and list(reloaded.columns) == list(frame.columns),

            f"Report serialization failure: {filename}"
        )

        output_hashes[relative_path(path)] = (

            sha256_file(path)
        )

    write_json(

        REGISTRY_PATH,

        {

            "registry_version": "1.0",

            "source_phase": "9.10",

            "candidate_pipelines": registry,

            "imbalance_strategies":

                list(IMBALANCE_STRATEGIES),

            "candidate_zero_feature_threshold": 1,

            "zero_feature_threshold_frozen": False,

            "final_pipeline_selected": False
        }
    )

    output_hashes[

        relative_path(REGISTRY_PATH)

    ] = sha256_file(REGISTRY_PATH)

    # ========================================================
    # 13. PHASE 9.11 HANDOVER
    # ========================================================

    module_path = (

        PROJECT_ROOT

        / "src"

        / "model_preprocessing_pipeline.py"
    )

    module_hash = sha256_file(module_path)

    handover = {

        "source_phase": "9.10",

        "destination_phase": "9.11",

        "preprocessing_module":

            relative_path(module_path),

        "preprocessing_module_sha256":

            module_hash,

        "candidate_registry_path":

            relative_path(REGISTRY_PATH),

        "candidate_registry_sha256":

            sha256_file(REGISTRY_PATH),

        "candidate_pipeline_ids":

            list(registry),

        "candidate_imbalance_strategies":

            list(IMBALANCE_STRATEGIES),

        "primary_tasks": list(TASKS),

        "formal_cv_handover_path":

            "results/reports/group_cv_handover.json",

        "formal_cv_fold_counts":

            selected_fold_counts,

        "fold_assignment_paths":

            cv_handover["fold_assignment_paths"],

        "fold_assignment_sha256":

            cv_handover["fold_assignment_sha256"],

        "raw_predictor_count": 250,

        "geometric_features": 125,

        "availability_masks": 125,

        "fit_preprocessing_inside_cv_folds": True,

        "fit_feature_selection_inside_cv_folds": True,

        "apply_imbalance_handling_inside_cv_folds": True,

        "preserve_original_heldout_distribution": True,

        "preserve_original_nan_values": True,

        "preserve_original_records": True,

        "candidate_zero_feature_abstention": True,

        "zero_feature_policy_frozen": False,

        "all_missing_fitting_feature_policy":

            "Constant zero for imputed representations; "

            "retain original availability masks when selected.",

        "native_nan_model_compatibility_required": True,

        "per_asana_correctness_training_required": True,

        "reference_only_asanas": [

            "Sarvangasana",

            "Viparita Karani"
        ],

        "final_pipeline_selected": False,

        "final_preprocessing_policy_frozen": False,

        "permanent_fitted_artifacts_created": False,

        "ready_for_phase_9_11": True
    }

    write_json(HANDOVER_PATH, handover)

    output_hashes[

        relative_path(HANDOVER_PATH)

    ] = sha256_file(HANDOVER_PATH)

    # ========================================================
    # 14. FINAL INTEGRITY VERIFICATION
    # ========================================================

    verify_registry(protected)

    schema.verify_implementation_files()

    require(

        sha256_file(module_path) == module_hash,

        "Preprocessing module modified during validation."
    )

    # ========================================================
    # 15. FINAL SUMMARY
    # ========================================================

    summary = {

        "phase": "9.10",

        "phase_name":

            "Machine Learning Preprocessing Pipelines",

        "created_at_utc":

            datetime.now(timezone.utc).isoformat(),

        "source_phase": "9.9",

        "previous_phase_checks_passed":

            sum(bool(value) for value in checks.values()),

        "previous_phase_checks_total": len(checks),

        "analysis_partition": "train",

        "primary_tasks_analyzed": 2,

        "analysis_scopes": scope_count,

        "asana_training_records": 4515,

        "supervised_correctness_training_records": 4416,

        "geometric_features": 125,

        "availability_masks": 125,

        "candidate_predictors": 250,

        "candidate_pipelines": len(registry),

        "candidate_imbalance_strategies":

            len(IMBALANCE_STRATEGIES),

        "selected_cv_fold_counts":

            selected_fold_counts,

        "expected_pipeline_experiments":

            expected_experiments,

        "pipeline_experiments_completed":

            len(folds),

        "pipeline_experiments_passed":

            int(folds["validation_passed"].sum()),

        "imbalance_experiments_completed":

            len(imbalance),

        "imbalance_experiments_passed":

            int(imbalance["validation_passed"].sum()),

        "synthetic_tests_total": len(synthetic),

        "synthetic_tests_passed":

            int(synthetic["passed"].sum()),

        "pipeline_comparison_rows":

            len(comparison),

        "fold_validation_rows": len(folds),

        "imbalance_validation_rows": len(imbalance),

        "csv_reports_generated": len(reports),

        "group_leakage": 0,

        "fold_specific_preprocessing_verified": True,

        "fitting_statistics_independently_verified": True,

        "availability_mask_integrity_verified": True,

        "heldout_transform_does_not_refit": True,

        "serialization_verified": True,

        "pipeline_reproducibility_verified": True,

        "experimental_preprocessing_parameters_fitted": True,

        "experimental_resampling_applied": True,

        "permanent_resampling_applied": False,

        "permanent_fitted_artifacts_created": False,

        "original_training_matrices_unchanged": True,

        "original_split_assignments_preserved": True,

        "original_similarity_groups_preserved": True,

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0,

        "primary_records_removed": 0,

        "models_trained": 0,

        "protected_files_verified": len(protected),

        "protected_files_unchanged": True,

        "frozen_implementations_unchanged": True,

        "final_pipeline_selected": False,

        "zero_feature_policy_frozen": False,

        "final_preprocessing_policy_frozen": False,

        "preprocessing_module_sha256": module_hash,

        "output_report_sha256": output_hashes,

        "preprocessing_pipeline_validation_completed": True,

        "ready_for_phase_9_11": True,

        "ready_for_direct_model_fitting": False
    }

    write_json(SUMMARY_PATH, summary)

    require(

        read_json(SUMMARY_PATH) == summary,

        "Summary serialization failure."
    )

    print("\n" + "=" * 70)

    print(json.dumps(summary, indent=4))

    print("=" * 70)

    print("PHASE 9.10 COMPLETED SUCCESSFULLY")

    print("READY FOR PHASE 9.11")

    print("MODEL-READY DATASET PREPARATION")


if __name__ == "__main__":

    main()
