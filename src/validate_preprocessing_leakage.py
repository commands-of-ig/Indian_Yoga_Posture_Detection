
"""
Phase 9.12 - Data Leakage and Preprocessing Validation

Independent validation of:
    1. Historical artifact integrity
    2. Predictor and target isolation
    3. Cross-partition duplicate isolation
    4. Formal cross-validation isolation
    5. Fold-specific preprocessing
    6. Held-out transformation invariance
    7. Training-only imbalance handling
    8. Serialization and reproducibility
    9. Single-record inference compatibility

No classifiers are trained.
No permanent transformed datasets are created.
"""

import io
import json
import hashlib
import warnings

from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from config import (
    PROJECT_ROOT,
    DATA_DIR,
    REPORTS_DIR
)

from frozen_feature_schema import FrozenFeatureSchema

from model_ready_dataset import (
    ModelReadyDatasetLoader,
    YogaTargetEncoder,
    TASKS,
    SPLITS,
    ASANA_CLASSES,
    EXPECTED_COUNTS,
    SUPPORTED_CORRECTNESS_ASANAS,
    REFERENCE_ONLY_ASANAS
)

from model_preprocessing_pipeline import (
    build_preprocessing_pipeline,
    prepare_training_data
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

RANDOM_STATE = 42

MODEL_READY_ROOT = (
    DATA_DIR
    / "model_preparation"
    / "model_ready"
)

SUMMARY_PATH = (
    REPORTS_DIR
    / "preprocessing_leakage_validation_summary.json"
)

HANDOVER_PATH = (
    REPORTS_DIR
    / "preprocessing_leakage_handover.json"
)

STRUCTURAL_PATH = (
    REPORTS_DIR
    / "preprocessing_leakage_structural_checks.csv"
)

PIPELINE_PATH = (
    REPORTS_DIR
    / "preprocessing_leakage_pipeline_checks.csv"
)

RESAMPLING_PATH = (
    REPORTS_DIR
    / "preprocessing_leakage_resampling_checks.csv"
)

SYNTHETIC_PATH = (
    REPORTS_DIR
    / "preprocessing_leakage_synthetic_checks.csv"
)

INVENTORY_PATH = (
    REPORTS_DIR
    / "preprocessing_leakage_artifact_inventory.csv"
)


# ============================================================
# 2. GENERAL UTILITIES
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


def relative_path(path):

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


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


def same_array(first, second):

    first = np.asarray(first)

    second = np.asarray(second)

    return (
        first.shape == second.shape
        and np.array_equal(
            first,
            second,
            equal_nan=True
        )
    )


def close_array(first, second):

    first = np.asarray(first)

    second = np.asarray(second)

    return (
        first.shape == second.shape
        and np.allclose(
            first,
            second,
            atol=1e-8,
            rtol=1e-8,
            equal_nan=True
        )
    )


def record_check(rows, scope, name, passed):

    passed = bool(passed)

    rows.append({
        "scope": scope,
        "check": name,
        "passed": passed
    })

    require(
        passed,
        f"Validation failed: {scope} | {name}"
    )


# ============================================================
# 3. VERIFY PHASE 9.11 PREREQUISITES
# ============================================================

def verify_previous_phase():

    previous = read_json(
        REPORTS_DIR
        / "model_ready_dataset_summary.json"
    )

    handover = read_json(
        REPORTS_DIR
        / "model_ready_dataset_handover.json"
    )

    checks = {
        "correct_phase":
            previous["phase"] == "9.11",

        "phase_completed":
            previous[
                "model_ready_dataset_preparation_completed"
            ],

        "ready_for_phase_9_12":
            previous["ready_for_phase_9_12"],

        "six_base_tasks":
            previous["tasks_prepared"] == 6,

        "sixteen_dataset_scopes":
            previous["dataset_scopes"] == 16,

        "forty_eight_partitions":
            previous["dataset_partitions_verified"] == 48,

        "six_target_encoders":
            previous["target_encoders_generated"] == 6,

        "correct_predictor_count":
            previous["raw_predictors"] == 250,

        "correct_geometric_count":
            previous["geometric_features"] == 125,

        "correct_mask_count":
            previous["availability_masks"] == 125,

        "ten_asana_classes":
            previous["asana_target_classes"] == 10,

        "eight_correctness_asanas":
            previous["supervised_correctness_asanas"] == 8,

        "two_reference_asanas":
            previous["reference_only_asanas"] == 2,

        "reversible_target_encoding":
            previous["target_encoding_reversible"],

        "formal_cv_scopes":
            previous["formal_cv_scopes"] == 10,

        "pipeline_integration":
            previous[
                "pipeline_integration_checks_passed"
            ] == 10,

        "zero_hash_leakage":
            previous["cross_partition_hash_leakage"] == 0,

        "zero_partition_group_leakage":
            previous["cross_partition_group_leakage"] == 0,

        "zero_cv_group_leakage":
            previous["cross_validation_group_leakage"] == 0,

        "original_features_preserved":
            previous["original_predictor_values_preserved"],

        "raw_missingness_preserved":
            previous["raw_nan_values_preserved"],

        "historical_files_preserved":
            previous["protected_source_files_unchanged"],

        "no_permanent_preprocessing":
            not previous["permanent_preprocessing_applied"],

        "no_permanent_resampling":
            not previous["permanent_resampling_applied"],

        "no_model_training":
            previous["models_trained"] == 0,

        "no_final_pipeline":
            not previous["final_pipeline_selected"],

        "no_test_selection":
            not previous["test_used_for_model_selection"],

        "reference_binary_training_disabled":
            not handover["reference_binary_training_allowed"]
    }

    for name, passed in checks.items():

        require(
            passed,
            f"Previous phase failure: {name}"
        )

        print(f"[PASS] {name}")

    return previous, handover, checks


# ============================================================
# 4. BUILD HISTORICAL INTEGRITY REGISTRY
# ============================================================

def build_protected_registry(previous, handover):

    registry = read_json(
        MODEL_READY_ROOT
        / "dataset_registry.json"
    )

    protected = {}

    def register(name, expected):

        if name in protected:

            require(
                protected[name] == expected,
                f"Conflicting historical hashes: {name}"
            )

        protected[name] = expected

    for name, expected in registry[
        "source_sha256"
    ].items():

        register(name, expected)

    for name, expected in previous[
        "output_report_sha256"
    ].items():

        register(name, expected)

    register(
        handover["dataset_loader_module"],
        handover["dataset_loader_sha256"]
    )

    register(
        handover["dataset_registry_path"],
        handover["dataset_registry_sha256"]
    )

    register(
        handover["target_encoding_path"],
        handover["target_encoding_sha256"]
    )

    # Discover earlier Phase 9 summaries and verify
    # their explicitly recorded output hashes.

    discovered_phases = set()

    for path in REPORTS_DIR.glob("*summary.json"):

        content = read_json(path)

        phase = str(content.get("phase", ""))

        if not phase.startswith("9."):
            continue

        suffix = phase.split(".")[-1]

        if not suffix.isdigit():
            continue

        if not 1 <= int(suffix) <= 11:
            continue

        discovered_phases.add(phase)

        for key in (
            "output_report_sha256",
            "output_file_sha256"
        ):

            entries = content.get(key, {})

            if isinstance(entries, dict):

                for name, expected in entries.items():

                    register(name, expected)

        register(
            relative_path(path),
            sha256_file(path)
        )

    expected_phases = {
        f"9.{number}"
        for number in range(1, 12)
    }

    require(
        expected_phases.issubset(discovered_phases),
        "Missing Phase 9 historical summaries: "
        + str(expected_phases - discovered_phases)
    )

    # Explicit module hash verification.

    module_sources = [
        (
            "missing_value_strategy_summary.json",
            "missing_value_transformer_sha256",
            "src/missing_value_transformer.py"
        ),
        (
            "feature_scaling_summary.json",
            "feature_scaling_transformer_sha256",
            "src/feature_scaling_transformer.py"
        )
    ]

    for filename, key, module in module_sources:

        content = read_json(
            REPORTS_DIR / filename
        )

        register(
            module,
            content[key]
        )

    pipeline_handover = read_json(
        REPORTS_DIR
        / "preprocessing_pipeline_handover.json"
    )

    register(
        pipeline_handover["preprocessing_module"],
        pipeline_handover[
            "preprocessing_module_sha256"
        ]
    )

    inventory_rows = []

    for name, expected in sorted(
        protected.items()
    ):

        path = PROJECT_ROOT / name

        actual = sha256_file(path)

        require(
            actual == expected,
            f"Historical integrity failure: {name}"
        )

        inventory_rows.append({
            "artifact_path": name,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "size_bytes": path.stat().st_size,
            "verification_passed": True
        })

    print(
        "Historical Phase 9 summaries:",
        len(discovered_phases)
    )

    print(
        "Protected artifacts:",
        len(protected)
    )

    return (
        protected,
        pd.DataFrame(inventory_rows),
        discovered_phases
    )


# ============================================================
# 5. FROZEN PREDICTOR SCHEMA VALIDATION
# ============================================================

def validate_predictor_schema(schema):

    rows = []

    names = list(schema.predictor_names)

    geometry_names = list(
        schema.feature_names
    )

    mask_names = list(
        schema.mask_names
    )

    predictor_schema = pd.read_csv(
        REPORTS_DIR
        / "model_predictor_schema.csv"
    )

    record_check(
        rows,
        "predictor_schema",
        "predictor_count",
        len(names) == 250
    )

    record_check(
        rows,
        "predictor_schema",
        "unique_predictor_names",
        len(set(names)) == 250
    )

    record_check(
        rows,
        "predictor_schema",
        "geometric_feature_count",
        len(geometry_names) == 125
    )

    record_check(
        rows,
        "predictor_schema",
        "availability_mask_count",
        len(mask_names) == 125
    )

    record_check(
        rows,
        "predictor_schema",
        "geometry_mask_disjointness",
        not set(geometry_names).intersection(
            mask_names
        )
    )

    record_check(
        rows,
        "predictor_schema",
        "exact_frozen_predictor_order",
        predictor_schema[
            "predictor_name"
        ].tolist() == names
    )

    record_check(
        rows,
        "predictor_schema",
        "complete_predictor_schema",
        set(names)
        == set(geometry_names + mask_names)
    )

    forbidden_columns = {
        "sha256",
        "image_path",
        "image_id",
        "file_name",
        "similarity_group_id",
        "split",
        "row_index",
        "asana_name",
        "correctness",
        "step_number",
        "task_class",
        "target",
        "combined_label",
        "combined_class"
    }

    record_check(
        rows,
        "predictor_schema",
        "identity_and_target_exclusion",
        not forbidden_columns.intersection(names)
    )

    feature_indices = tuple(
        names.index(name)
        for name in geometry_names
    )

    mask_indices = tuple(
        names.index(name)
        for name in mask_names
    )

    return rows, feature_indices, mask_indices


# ============================================================
# 6. INDEPENDENT PARTITION VALIDATION
# ============================================================

def validate_partitions(
    loader,
    feature_indices,
    mask_indices
):

    rows = []

    target_columns = {
        "asana": "asana_name",
        "correctness": "correctness",
        "conditioned_correctness": "task_class",
        "supervised_correctness": "correctness",
        "reference": "asana_name",
        "step": "task_class"
    }

    for task in TASKS:

        hashes = {}

        groups = {}

        for split in SPLITS:

            dataset = loader.load(
                task,
                split
            )

            scope = f"{task}/{split}"

            X = dataset["X"]

            metadata = dataset["metadata"]

            y = dataset["y"]

            geometry = X[:, feature_indices]

            masks = X[:, mask_indices]

            hashes[split] = set(
                metadata["sha256"]
            )

            groups[split] = set(
                dataset["groups"]
            )

            checks = {
                "expected_record_count":
                    len(X)
                    == EXPECTED_COUNTS[task][split],

                "predictor_shape":
                    X.shape == (len(y), 250),

                "predictor_dtype":
                    X.dtype == np.float64,

                "unique_image_hashes":
                    len(hashes[split]) == len(X),

                "split_alignment":
                    metadata["split"].eq(split).all(),

                "binary_availability_masks":
                    np.isin(masks, [0, 1]).all(),

                "finite_geometry_when_available":
                    np.array_equal(
                        np.isfinite(geometry),
                        masks.astype(bool)
                    ),

                "missing_geometry_is_nan":
                    np.isnan(
                        geometry[masks == 0]
                    ).all(),

                "target_alignment":
                    np.array_equal(
                        dataset["labels"],
                        metadata[
                            target_columns[task]
                        ].astype(str).to_numpy()
                    ),

                "reversible_target_encoding":
                    np.array_equal(
                        dataset["encoder"].decode(y),
                        dataset["labels"]
                    ),

                "group_alignment":
                    np.array_equal(
                        dataset["groups"],
                        metadata[
                            "similarity_group_id"
                        ].astype(str).to_numpy()
                    ),

                "predictor_order":
                    dataset["predictor_names"]
                    == list(
                        loader.schema.predictor_names
                    )
            }

            for name, passed in checks.items():

                record_check(
                    rows,
                    scope,
                    name,
                    passed
                )

            if task == "reference":

                record_check(
                    rows,
                    scope,
                    "reference_labels_are_right",
                    metadata[
                        "correctness"
                    ].eq("Right").all()
                )

            if task == "supervised_correctness":

                record_check(
                    rows,
                    scope,
                    "reference_only_asanas_excluded",
                    not set(
                        metadata["asana_name"]
                    ).intersection(
                        REFERENCE_ONLY_ASANAS
                    )
                )

        for index, first in enumerate(SPLITS):

            for second in SPLITS[index + 1:]:

                scope = (
                    f"{task}/{first}_vs_{second}"
                )

                record_check(
                    rows,
                    scope,
                    "zero_exact_duplicate_overlap",
                    not hashes[first].intersection(
                        hashes[second]
                    )
                )

                record_check(
                    rows,
                    scope,
                    "zero_similarity_group_overlap",
                    not groups[first].intersection(
                        groups[second]
                    )
                )

        print(
            f"[PASS] Partition isolation: {task}"
        )

    return rows


# ============================================================
# 7. PRIMARY MODEL SCOPES
# ============================================================

def get_primary_scopes():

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

    return scopes


# ============================================================
# 8. INDEPENDENT CV ISOLATION
# ============================================================

def validate_cv_isolation(loader):

    rows = []

    for task, scope, asana in get_primary_scopes():

        dataset = loader.load(
            task,
            "train",
            asana=asana
        )

        coverage = np.zeros(
            len(dataset["X"]),
            dtype=int
        )

        expected_classes = set(dataset["y"])

        for assignment in loader.iter_cv_folds(
            dataset
        ):

            fit = assignment["fit_indices"]

            held = assignment["eval_indices"]

            fold = assignment["fold"]

            identifier = (
                f"{task}/{scope}/fold_{fold}"
            )

            coverage[held] += 1

            checks = {
                "nonempty_fitting_partition":
                    len(fit) > 0,

                "nonempty_evaluation_partition":
                    len(held) > 0,

                "zero_row_overlap":
                    not set(fit).intersection(held),

                "complete_fold_partition":
                    len(fit) + len(held)
                    == len(dataset["X"]),

                "zero_hash_overlap":
                    not set(
                        dataset["metadata"]
                        .iloc[fit]["sha256"]
                    ).intersection(
                        dataset["metadata"]
                        .iloc[held]["sha256"]
                    ),

                "zero_group_overlap":
                    not set(
                        dataset["groups"][fit]
                    ).intersection(
                        dataset["groups"][held]
                    ),

                "fitting_class_coverage":
                    set(dataset["y"][fit])
                    == expected_classes,

                "evaluation_class_coverage":
                    set(dataset["y"][held])
                    == expected_classes
            }

            for name, passed in checks.items():

                record_check(
                    rows,
                    identifier,
                    name,
                    passed
                )

        record_check(
            rows,
            f"{task}/{scope}",
            "every_training_record_evaluated_once",
            np.all(coverage == 1)
        )

        print(
            f"[PASS] Formal CV isolation: "
            f"{task} | {scope}"
        )

    return rows


# ============================================================
# 9. SYNTHETIC IMPUTATION AND SCALING AUDIT
# ============================================================

def validate_synthetic_preprocessing(
    feature_indices,
    mask_indices
):

    rows = []

    X_fit = np.zeros(
        (4, 250),
        dtype=np.float64
    )

    X_fit[:, feature_indices] = np.nan

    X_fit[:, mask_indices] = 0

    # First feature has one missing fitting value.
    f0 = feature_indices[0]

    m0 = mask_indices[0]

    X_fit[:, f0] = [
        10.0,
        20.0,
        90.0,
        np.nan
    ]

    X_fit[:, m0] = [1, 1, 1, 0]

    # Second feature is constant.
    f1 = feature_indices[1]

    m1 = mask_indices[1]

    X_fit[:, f1] = 5.0

    X_fit[:, m1] = 1

    # Extreme held-out values must not affect fit.
    X_held = X_fit.copy()

    X_held[:, f0] = [
        10000.0,
        -10000.0,
        5000.0,
        np.nan
    ]

    for strategy in (
        "native",
        "median",
        "mean"
    ):

        transformer = MissingValueTransformer(
            feature_indices=feature_indices,
            mask_indices=mask_indices,
            strategy=strategy,
            predictor_mode="combined"
        )

        transformer.fit(X_fit)

        before = joblib.hash(transformer)

        transformed_fit = transformer.transform(
            X_fit
        )

        transformed_held = transformer.transform(
            X_held
        )

        record_check(
            rows,
            f"imputation/{strategy}",
            "heldout_does_not_change_fitted_state",
            before == joblib.hash(transformer)
        )

        record_check(
            rows,
            f"imputation/{strategy}",
            "observed_values_preserved",
            np.array_equal(
                transformed_held[:3, f0],
                X_held[:3, f0]
            )
        )

        record_check(
            rows,
            f"imputation/{strategy}",
            "availability_masks_preserved",
            np.array_equal(
                transformed_held[:, mask_indices],
                X_held[:, mask_indices]
            )
        )

        if strategy == "native":

            record_check(
                rows,
                "imputation/native",
                "native_missingness_preserved",
                same_array(
                    transformed_held,
                    X_held
                )
            )

        else:

            expected = (
                20.0
                if strategy == "median"
                else 40.0
            )

            record_check(
                rows,
                f"imputation/{strategy}",
                "independent_fitting_statistic",
                np.isclose(
                    transformer.statistics_[0],
                    expected
                )
            )

            record_check(
                rows,
                f"imputation/{strategy}",
                "heldout_missing_value_uses_fit_statistic",
                np.isclose(
                    transformed_held[3, f0],
                    expected
                )
            )

            record_check(
                rows,
                f"imputation/{strategy}",
                "imputed_output_is_finite",
                np.isfinite(
                    transformed_fit
                ).all()
            )

    # Use native NaN handling for scaler checks.

    observed = np.array([
        10.0,
        20.0,
        90.0
    ])

    expected_parameters = {
        "none": (0.0, 1.0),

        "standard": (
            float(np.mean(observed)),
            float(np.std(observed, ddof=0))
        ),

        "minmax": (
            float(np.min(observed)),
            float(np.ptp(observed))
        ),

        "robust": (
            float(np.median(observed)),
            float(
                np.percentile(observed, 75)
                - np.percentile(observed, 25)
            )
        )
    }

    for strategy, parameters in (
        expected_parameters.items()
    ):

        scaler = FeatureScalingTransformer(
            feature_indices=feature_indices,
            mask_indices=mask_indices,
            strategy=strategy,
            predictor_mode="combined"
        )

        scaler.fit(X_fit)

        state_before = joblib.hash(scaler)

        transformed = scaler.transform(X_held)

        center, denominator = parameters

        expected = (
            X_held[:, f0] - center
        ) / denominator

        record_check(
            rows,
            f"scaling/{strategy}",
            "independent_fitting_center",
            np.isclose(
                scaler.center_[0],
                center
            )
        )

        record_check(
            rows,
            f"scaling/{strategy}",
            "independent_fitting_denominator",
            np.isclose(
                scaler.scale_[0],
                denominator
            )
        )

        record_check(
            rows,
            f"scaling/{strategy}",
            "independent_transformation_formula",
            close_array(
                transformed[:, f0],
                expected
            )
        )

        record_check(
            rows,
            f"scaling/{strategy}",
            "native_nan_pattern_preserved",
            np.array_equal(
                np.isnan(transformed),
                np.isnan(X_held)
            )
        )

        record_check(
            rows,
            f"scaling/{strategy}",
            "availability_masks_not_scaled",
            np.array_equal(
                transformed[:, mask_indices],
                X_held[:, mask_indices]
            )
        )

        record_check(
            rows,
            f"scaling/{strategy}",
            "heldout_does_not_change_scaler",
            state_before == joblib.hash(scaler)
        )

        record_check(
            rows,
            f"scaling/{strategy}",
            "constant_feature_safe_denominator",
            scaler.scale_[1] > 0
        )

    encoder = YogaTargetEncoder(
        ("Wrong", "Right")
    )

    record_check(
        rows,
        "target_encoding",
        "deterministic_binary_encoding",
        np.array_equal(
            encoder.encode(
                ["Right", "Wrong", "Right"]
            ),
            [1, 0, 1]
        )
    )

    record_check(
        rows,
        "target_encoding",
        "binary_decoding",
        np.array_equal(
            encoder.decode(
                np.array([0, 1])
            ),
            ["Wrong", "Right"]
        )
    )

    print(
        "[PASS] Synthetic preprocessing checks:",
        len(rows)
    )

    return rows


# ============================================================
# 10. SERIALIZATION AUDIT
# ============================================================

def serialize_pipeline(pipeline):

    buffer = io.BytesIO()

    joblib.dump(
        pipeline,
        buffer
    )

    buffer.seek(0)

    return joblib.load(buffer)


# ============================================================
# 11. PIPELINE OUTPUT MASK VALIDATION
# ============================================================

def verify_output_masks(
    transformed,
    output_names,
    raw,
    schema
):

    raw_names = list(
        schema.predictor_names
    )

    output_names = list(output_names)

    for name in schema.mask_names:

        if name not in output_names:
            continue

        output_index = output_names.index(name)

        raw_index = raw_names.index(name)

        if not np.array_equal(
            transformed[:, output_index],
            raw[:, raw_index]
        ):

            return False

    return True


# ============================================================
# 12. PIPELINE ISOLATION AND REPRODUCIBILITY
# ============================================================

def validate_candidate_pipelines(
    loader,
    handover,
    feature_indices,
    mask_indices
):

    rows = []

    pipeline_ids = handover[
        "candidate_pipeline_ids"
    ]

    require(
        len(pipeline_ids) == 12
        and len(set(pipeline_ids)) == 12,
        "Expected 12 unique candidate pipelines."
    )

    for task, scope, asana in get_primary_scopes():

        dataset = loader.load(
            task,
            "train",
            asana=asana
        )

        original_hash = joblib.hash(
            dataset["X"]
        )

        for assignment in loader.iter_cv_folds(
            dataset
        ):

            fit = assignment["fit_indices"]

            held = assignment["eval_indices"]

            fold = assignment["fold"]

            X_fit = dataset["X"][fit].copy()

            y_fit = dataset["y"][fit].copy()

            X_held = dataset["X"][held].copy()

            y_held = dataset["y"][held].copy()

            original_held_hash = joblib.hash(
                X_held
            )

            # Create an artificial shifted held-out
            # batch while retaining mask consistency.

            shifted_held = X_held.copy()

            geometry = shifted_held[
                :, feature_indices
            ].copy()

            available = np.isfinite(geometry)

            geometry[available] += 1000.0

            shifted_held[
                :, feature_indices
            ] = geometry

            for pipeline_id in pipeline_ids:

                pipeline = build_preprocessing_pipeline(
                    pipeline_id,
                    schema=loader.schema
                )

                with warnings.catch_warnings():

                    warnings.simplefilter(
                        "default"
                    )

                    transformed_fit = (
                        pipeline.fit_transform(
                            X_fit,
                            y_fit
                        )
                    )

                state_before = joblib.hash(
                    pipeline
                )

                transformed_held = (
                    pipeline.transform(X_held)
                )

                # Extreme evaluation input must not
                # modify learned preprocessing state.

                pipeline.transform(
                    shifted_held
                )

                state_unchanged = (
                    state_before
                    == joblib.hash(pipeline)
                )

                repeated = pipeline.transform(
                    X_held
                )

                # Independent refitting on the same
                # fitting records.

                independent = (
                    build_preprocessing_pipeline(
                        pipeline_id,
                        schema=loader.schema
                    )
                )

                independent.fit(
                    X_fit.copy(),
                    y_fit.copy()
                )

                independently_transformed = (
                    independent.transform(
                        X_held
                    )
                )

                restored = serialize_pipeline(
                    pipeline
                )

                restored_output = (
                    restored.transform(X_held)
                )

                output_names = list(
                    pipeline.get_feature_names_out()
                )

                # Simulate a future single-frame
                # predictor vector using a held-out
                # record from internal training CV.

                sample = X_held[:1]

                single_output = pipeline.transform(
                    sample
                )

                # Also test a completely unavailable
                # geometric input. No prediction is
                # requested for this input.

                zero_input = np.zeros(
                    (1, 250),
                    dtype=np.float64
                )

                zero_input[
                    :, feature_indices
                ] = np.nan

                zero_input[
                    :, mask_indices
                ] = 0

                zero_output = pipeline.transform(
                    zero_input
                )

                checks = {
                    "fit_record_count_preserved":
                        len(transformed_fit)
                        == len(X_fit),

                    "heldout_record_count_preserved":
                        len(transformed_held)
                        == len(X_held),

                    "heldout_state_unchanged":
                        state_unchanged,

                    "repeated_transform_consistent":
                        close_array(
                            repeated,
                            transformed_held
                        ),

                    "independent_refit_consistent":
                        close_array(
                            independently_transformed,
                            transformed_held
                        ),

                    "serialization_consistent":
                        close_array(
                            restored_output,
                            transformed_held
                        ),

                    "output_names_consistent":
                        len(output_names)
                        == transformed_held.shape[1]
                        and len(set(output_names))
                        == len(output_names),

                    "output_predictors_from_schema":
                        set(output_names).issubset(
                            loader.schema.predictor_names
                        ),

                    "output_masks_preserved":
                        verify_output_masks(
                            transformed_held,
                            output_names,
                            X_held,
                            loader.schema
                        ),

                    "no_infinite_outputs":
                        not np.isinf(
                            transformed_fit
                        ).any()
                        and not np.isinf(
                            transformed_held
                        ).any(),

                    "single_record_consistency":
                        close_array(
                            single_output,
                            transformed_held[:1]
                        ),

                    "zero_feature_input_shape_valid":
                        zero_output.shape
                        == (
                            1,
                            transformed_held.shape[1]
                        ),

                    "zero_feature_input_no_infinity":
                        not np.isinf(
                            zero_output
                        ).any(),

                    "heldout_input_unchanged":
                        original_held_hash
                        == joblib.hash(X_held),

                    "heldout_labels_unchanged":
                        np.array_equal(
                            y_held,
                            dataset["y"][held]
                        ),

                    "zero_group_overlap":
                        not set(
                            dataset["groups"][fit]
                        ).intersection(
                            dataset["groups"][held]
                        )
                }

                for name, passed in checks.items():

                    require(
                        passed,
                        f"{task} | {scope} | "
                        f"fold {fold} | "
                        f"{pipeline_id} | {name}"
                    )

                rows.append({
                    "task": task,
                    "analysis_scope": scope,
                    "fold": fold,
                    "pipeline_id": pipeline_id,
                    "fitting_records": len(X_fit),
                    "heldout_records": len(X_held),
                    "output_predictors":
                        transformed_held.shape[1],
                    "output_nan_values":
                        int(
                            np.isnan(
                                transformed_held
                            ).sum()
                        ),
                    "checks_passed": len(checks),
                    **{
                        key: bool(value)
                        for key, value in checks.items()
                    },
                    "verification_passed": True
                })

            print(
                f"[PASS] {task} | {scope} | "
                f"Fold {fold} | "
                f"{len(pipeline_ids)} pipelines"
            )

        require(
            original_hash
            == joblib.hash(dataset["X"]),
            f"Original predictors modified: {scope}"
        )

    return pd.DataFrame(rows)


# ============================================================
# 13. TRAINING-ONLY IMBALANCE HANDLING
# ============================================================

def validate_imbalance_handling(
    loader,
    handover
):

    rows = []

    strategies = handover[
        "candidate_imbalance_strategies"
    ]

    require(
        isinstance(strategies, list)
        and len(strategies) == 3,
        "Expected three imbalance strategies."
    )

    for task, scope, asana in get_primary_scopes():

        dataset = loader.load(
            task,
            "train",
            asana=asana
        )

        for assignment in loader.iter_cv_folds(
            dataset
        ):

            fit = assignment["fit_indices"]

            held = assignment["eval_indices"]

            fold = assignment["fold"]

            pipeline = build_preprocessing_pipeline(
                "P05",
                schema=loader.schema
            )

            X_fit = pipeline.fit_transform(
                dataset["X"][fit],
                dataset["y"][fit]
            )

            y_fit = dataset["y"][fit].copy()

            X_held = pipeline.transform(
                dataset["X"][held]
            )

            y_held = dataset["y"][held].copy()

            held_hash = joblib.hash(
                (X_held, y_held)
            )

            for strategy in strategies:

                prepared = prepare_training_data(
                    X_fit.copy(),
                    y_fit.copy(),
                    strategy=strategy,
                    random_state=RANDOM_STATE
                )

                source = np.asarray(
                    prepared["source_indices"]
                )

                require(
                    source.ndim == 1
                    and np.issubdtype(
                        source.dtype,
                        np.integer
                    ),
                    "Invalid resampling source indices."
                )

                require(
                    np.all(source >= 0)
                    and np.all(source < len(fit)),
                    "Resampling accessed nonfitting records."
                )

                original_indices = fit[source]

                X_prepared = prepared["X"]

                y_prepared = prepared["y"]

                weights = prepared[
                    "sample_weight"
                ]

                repeated = prepare_training_data(
                    X_fit.copy(),
                    y_fit.copy(),
                    strategy=strategy,
                    random_state=RANDOM_STATE
                )

                checks = {
                    "source_indices_valid":
                        len(source)
                        == len(X_prepared),

                    "source_predictors_preserved":
                        same_array(
                            X_prepared,
                            X_fit[source]
                        ),

                    "source_targets_preserved":
                        np.array_equal(
                            y_prepared,
                            y_fit[source]
                        ),

                    "all_classes_retained":
                        set(y_prepared)
                        == set(y_fit),

                    "zero_heldout_source_overlap":
                        not set(
                            original_indices
                        ).intersection(held),

                    "zero_heldout_group_overlap":
                        not set(
                            dataset["groups"][
                                original_indices
                            ]
                        ).intersection(
                            dataset["groups"][held]
                        ),

                    "heldout_distribution_preserved":
                        held_hash
                        == joblib.hash(
                            (X_held, y_held)
                        ),

                    "resampling_reproducible":
                        np.array_equal(
                            source,
                            repeated[
                                "source_indices"
                            ]
                        )
                }

                if weights is not None:

                    weights = np.asarray(weights)

                    checks["sample_weights_valid"] = (
                        len(weights)
                        == len(y_prepared)
                        and np.isfinite(weights).all()
                        and np.all(weights > 0)
                    )

                    checks[
                        "sample_weights_reproducible"
                    ] = close_array(
                        weights,
                        repeated["sample_weight"]
                    )

                    if strategy == "balanced_weights":

                        classes, counts = np.unique(
                            y_prepared,
                            return_counts=True
                        )

                        expected_weights = {
                            label:
                                len(y_prepared)
                                / (
                                    len(classes)
                                    * count
                                )
                            for label, count
                            in zip(classes, counts)
                        }

                        independent_weights = np.array([
                            expected_weights[label]
                            for label in y_prepared
                        ])

                        checks[
                            "independent_weight_formula"
                        ] = close_array(
                            weights,
                            independent_weights
                        )

                for name, passed in checks.items():

                    require(
                        passed,
                        f"Imbalance validation failure: "
                        f"{scope} | {fold} | "
                        f"{strategy} | {name}"
                    )

                rows.append({
                    "task": task,
                    "analysis_scope": scope,
                    "fold": fold,
                    "imbalance_strategy": strategy,
                    "original_fitting_records":
                        len(X_fit),
                    "prepared_fitting_records":
                        len(X_prepared),
                    "heldout_records":
                        len(X_held),
                    "unique_fitting_sources":
                        len(np.unique(source)),
                    "duplicate_fitting_sources":
                        len(source)
                        - len(np.unique(source)),
                    "sample_weights_used":
                        weights is not None,
                    "group_leakage": 0,
                    "checks_passed": len(checks),
                    "verification_passed": True
                })

    print(
        "[PASS] Imbalance handling experiments:",
        len(rows)
    )

    return pd.DataFrame(rows)


# ============================================================
# 14. REFERENCE-ONLY CLASSIFIER PROTECTION
# ============================================================

def validate_reference_protection(loader):

    rows = []

    for asana in REFERENCE_ONLY_ASANAS:

        dataset = loader.load(
            "reference",
            "train",
            asana=asana
        )

        rejected = False

        try:

            loader.prepare_fold(
                dataset,
                fold=1,
                pipeline_id="P05"
            )

        except RuntimeError:

            rejected = True

        record_check(
            rows,
            asana,
            "reference_classifier_training_rejected",
            rejected
        )

    return rows


# ============================================================
# 15. SAVE REPORT
# ============================================================

def save_report(path, frame):

    require(
        len(frame) > 0,
        f"Empty report: {path.name}"
    )

    frame.to_csv(
        path,
        index=False
    )

    restored = pd.read_csv(path)

    require(
        len(restored) == len(frame)
        and list(restored.columns)
        == list(frame.columns),
        f"Report serialization failure: {path.name}"
    )

    return sha256_file(path)


# ============================================================
# 16. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 9.12: DATA LEAKAGE VALIDATION")
    print("=" * 70)

    previous, handover, previous_checks = (
        verify_previous_phase()
    )

    protected, inventory, phases = (
        build_protected_registry(
            previous,
            handover
        )
    )

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    loader = ModelReadyDatasetLoader(
        verify_integrity=True
    )

    structural_rows, feature_indices, mask_indices = (
        validate_predictor_schema(schema)
    )

    structural_rows.extend(
        validate_partitions(
            loader,
            feature_indices,
            mask_indices
        )
    )

    structural_rows.extend(
        validate_cv_isolation(loader)
    )

    structural_rows.extend(
        validate_reference_protection(loader)
    )

    structural = pd.DataFrame(
        structural_rows
    )

    synthetic = pd.DataFrame(
        validate_synthetic_preprocessing(
            feature_indices,
            mask_indices
        )
    )

    pipelines = validate_candidate_pipelines(
        loader,
        handover,
        feature_indices,
        mask_indices
    )

    resampling = validate_imbalance_handling(
        loader,
        handover
    )

    # ========================================================
    # 17. RECONCILE EXPERIMENT COUNTS
    # ========================================================

    ka = handover[
        "formal_cv_fold_counts"
    ]["asana"]

    kc = handover[
        "formal_cv_fold_counts"
    ]["supervised_correctness"]

    total_scope_folds = ka + 9 * kc

    expected_pipeline_experiments = (
        total_scope_folds
        * len(handover["candidate_pipeline_ids"])
    )

    expected_resampling_experiments = (
        total_scope_folds
        * len(
            handover[
                "candidate_imbalance_strategies"
            ]
        )
    )

    require(
        len(pipelines)
        == expected_pipeline_experiments,
        "Pipeline experiment count mismatch."
    )

    require(
        len(resampling)
        == expected_resampling_experiments,
        "Imbalance experiment count mismatch."
    )

    require(
        not pipelines.duplicated([
            "task",
            "analysis_scope",
            "fold",
            "pipeline_id"
        ]).any(),
        "Duplicate pipeline experiments."
    )

    require(
        not resampling.duplicated([
            "task",
            "analysis_scope",
            "fold",
            "imbalance_strategy"
        ]).any(),
        "Duplicate imbalance experiments."
    )

    require(
        structural["passed"].all()
        and synthetic["passed"].all()
        and pipelines["verification_passed"].all()
        and resampling["verification_passed"].all(),
        "One or more mandatory checks failed."
    )

    # ========================================================
    # 18. FINAL SOURCE INTEGRITY
    # ========================================================

    for name, expected in protected.items():

        require(
            sha256_file(PROJECT_ROOT / name)
            == expected,
            f"Protected source modified: {name}"
        )

    schema.verify_implementation_files()

    # ========================================================
    # 19. SAVE AUDIT REPORTS
    # ========================================================

    reports = {
        STRUCTURAL_PATH: structural,
        PIPELINE_PATH: pipelines,
        RESAMPLING_PATH: resampling,
        SYNTHETIC_PATH: synthetic,
        INVENTORY_PATH: inventory
    }

    output_hashes = {}

    for path, frame in reports.items():

        output_hashes[
            relative_path(path)
        ] = save_report(
            path,
            frame
        )

    # ========================================================
    # 20. PHASE 9.13 HANDOVER
    # ========================================================

    next_handover = {
        "source_phase": "9.12",
        "destination_phase": "9.13",
        "dataset_loader_module":
            handover["dataset_loader_module"],
        "dataset_loader_sha256":
            handover["dataset_loader_sha256"],
        "dataset_registry_path":
            handover["dataset_registry_path"],
        "dataset_registry_sha256":
            handover["dataset_registry_sha256"],
        "target_encoding_path":
            handover["target_encoding_path"],
        "target_encoding_sha256":
            handover["target_encoding_sha256"],
        "candidate_pipeline_ids":
            handover["candidate_pipeline_ids"],
        "candidate_imbalance_strategies":
            handover[
                "candidate_imbalance_strategies"
            ],
        "formal_cv_fold_counts":
            handover["formal_cv_fold_counts"],
        "supported_correctness_asanas":
            list(SUPPORTED_CORRECTNESS_ASANAS),
        "reference_only_asanas":
            list(REFERENCE_ONLY_ASANAS),
        "protected_artifact_sha256":
            protected,
        "audit_report_sha256":
            output_hashes.copy(),
        "structural_validation_passed": True,
        "synthetic_validation_passed": True,
        "pipeline_isolation_validation_passed": True,
        "resampling_validation_passed": True,
        "fit_preprocessing_on_training_only": True,
        "fit_feature_selection_inside_cv_folds": True,
        "resample_fitting_records_only": True,
        "preserve_evaluation_distribution": True,
        "use_test_for_model_selection": False,
        "reference_binary_training_allowed": False,
        "zero_feature_abstention_required": True,
        "final_nonzero_feature_threshold_selected": False,
        "independent_participant_validation_required": True,
        "clinical_validation_required": True,
        "final_pipeline_selected": False,
        "final_preprocessing_policy_frozen": False,
        "ready_for_phase_9_13": True
    }

    write_json(
        HANDOVER_PATH,
        next_handover
    )

    output_hashes[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(HANDOVER_PATH)

    # ========================================================
    # 21. COMPLETION SUMMARY
    # ========================================================

    summary = {
        "phase": "9.12",
        "phase_name":
            "Data Leakage and Preprocessing Validation",
        "source_phase": "9.11",
        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),
        "previous_phase_checks_passed":
            sum(
                bool(value)
                for value in previous_checks.values()
            ),
        "previous_phase_checks_total":
            len(previous_checks),
        "historical_phase_9_summaries_verified":
            len(phases),
        "protected_artifacts_verified":
            len(protected),
        "base_tasks_verified": 6,
        "base_task_partitions_verified": 18,
        "primary_cv_scopes_verified": 10,
        "geometric_features": 125,
        "availability_masks": 125,
        "raw_predictors": 250,
        "formal_cv_fold_counts":
            handover["formal_cv_fold_counts"],
        "total_scope_folds": total_scope_folds,
        "candidate_pipelines": 12,
        "candidate_imbalance_strategies": 3,
        "structural_checks_total":
            len(structural),
        "structural_checks_passed":
            int(structural["passed"].sum()),
        "synthetic_checks_total":
            len(synthetic),
        "synthetic_checks_passed":
            int(synthetic["passed"].sum()),
        "expected_pipeline_experiments":
            expected_pipeline_experiments,
        "pipeline_experiments_completed":
            len(pipelines),
        "pipeline_experiments_passed":
            int(
                pipelines[
                    "verification_passed"
                ].sum()
            ),
        "expected_resampling_experiments":
            expected_resampling_experiments,
        "resampling_experiments_completed":
            len(resampling),
        "resampling_experiments_passed":
            int(
                resampling[
                    "verification_passed"
                ].sum()
            ),
        "pipeline_individual_checks_passed":
            int(
                pipelines["checks_passed"].sum()
            ),
        "resampling_individual_checks_passed":
            int(
                resampling["checks_passed"].sum()
            ),
        "cross_partition_hash_leakage": 0,
        "cross_partition_group_leakage": 0,
        "cross_validation_group_leakage": 0,
        "resampling_group_leakage": 0,
        "identity_columns_excluded": True,
        "target_columns_excluded": True,
        "frozen_predictor_order_verified": True,
        "target_alignment_verified": True,
        "group_alignment_verified": True,
        "independent_imputation_statistics_verified": True,
        "independent_scaling_statistics_verified": True,
        "heldout_transform_state_invariance_verified": True,
        "pipeline_refit_reproducibility_verified": True,
        "pipeline_serialization_verified": True,
        "availability_mask_integrity_verified": True,
        "single_record_preprocessing_verified": True,
        "zero_feature_input_preprocessing_verified": True,
        "reference_classifier_protection_verified": True,
        "resampling_source_traceability_verified": True,
        "heldout_distribution_preserved": True,
        "protected_artifacts_unchanged": True,
        "frozen_implementations_unchanged": True,
        "preprocessing_experiment_partition": "train",
        "validation_test_structural_checks_only": True,
        "validation_used_for_preprocessing_selection": False,
        "test_used_for_preprocessing_selection": False,
        "test_used_for_model_selection": False,
        "test_used_for_threshold_tuning": False,
        "permanent_transformed_datasets_saved": 0,
        "permanent_fitted_pipelines_saved": 0,
        "primary_records_removed": 0,
        "models_trained": 0,
        "final_pipeline_selected": False,
        "final_preprocessing_policy_frozen": False,
        "zero_feature_policy_frozen": False,
        "independent_participant_validation_completed": False,
        "clinical_validation_completed": False,
        "csv_reports_generated": len(reports),
        "output_report_sha256": output_hashes,
        "data_leakage_validation_completed": True,
        "ready_for_phase_9_13": True,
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
    print("PHASE 9.12 COMPLETED SUCCESSFULLY")
    print("READY FOR PHASE 9.13")
    print("FINAL MODEL PREPARATION POLICY FREEZING")


if __name__ == "__main__":

    main()
