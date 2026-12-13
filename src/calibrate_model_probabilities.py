
"""
Phase 12.2: Probability Calibration.

Uses Phase 12.1 cached validation probabilities.

Outputs:
- Shared group-aware calibration folds
- Cross-fitted calibrated probabilities
- Selected probability representations
- Calibration reliability reports
- Serialized calibration parameters
- Phase 12.3 handover
"""

import os

for variable in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import json
import time
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from threadpoolctl import threadpool_limits

from probability_calibration_engine import (
    TemperatureScaler,
    validate_probabilities,
    apply_temperature,
    calibration_metrics,
    create_shared_calibration_folds,
    cross_fit_temperature,
    select_calibration_method,
    run_synthetic_tests
)


ROOT = Path(__file__).resolve().parents[1]

BASELINE = (
    ROOT / "results/reports/optimization/baseline"
)

REPORT = (
    ROOT / "results/reports/optimization/calibration"
)

DATA = (
    ROOT / "data/model_optimization/calibration"
)

MODEL = ROOT / "models/optimized"

SUMMARY_PATH = (
    REPORT / "probability_calibration_summary.json"
)

HANDOVER_PATH = (
    REPORT / "probability_calibration_handover.json"
)

PARAMETERS_PATH = (
    MODEL / "probability_calibration_parameters.json"
)

CHECKS = []

START = time.perf_counter()


# ============================================================
# UTILITIES
# ============================================================

def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check_name": name,
        "status": "PASS" if passed else "FAIL"
    })

    print(
        "[PASS]" if passed else "[FAIL]",
        name,
        flush=True
    )

    if not passed:
        raise RuntimeError(name)


def read_json(path):

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def write_json(path, payload):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            payload,
            file,
            indent=4,
            allow_nan=False
        )

    temporary.replace(path)


def save_csv(path, frame):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(
        temporary,
        index=False
    )

    temporary.replace(path)


def sha256_file(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def verify_registry(registry):

    for filename, expected in registry.items():

        path = ROOT / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        if sha256_file(path) != expected:

            raise RuntimeError(
                f"Artifact hash mismatch: {filename}"
            )

    return len(registry)


def merge_registry(target, source):

    for filename, digest in source.items():

        if (
            filename in target
            and target[filename] != digest
        ):

            raise RuntimeError(
                f"Conflicting hashes: {filename}"
            )

        target[filename] = digest


def register(registry, path):

    registry[relative(path)] = sha256_file(path)


# ============================================================
# VERIFY PHASE 12.1
# ============================================================

def verify_baseline():

    summary_path = (
        BASELINE / "optimization_baseline_summary.json"
    )

    handover_path = (
        BASELINE / "optimization_baseline_handover.json"
    )

    if not summary_path.exists():

        raise RuntimeError(
            "Complete Phase 12.1 before running calibration."
        )

    summary = read_json(summary_path)
    handover = read_json(handover_path)

    conditions = {
        "Correct previous phase":
            summary["phase"] == "12.1",

        "Baseline verification completed":
            summary["baseline_verification_completed"],

        "Validation probability caches ready":
            summary["validation_probability_cache_ready"],

        "Ready for Phase 12.2":
            summary["ready_for_phase_12_2"],

        "Correct handover destination":
            handover["destination_phase"] == "12.2",

        "SC001 preserved":
            handover["asana_candidate_id"] == "SC001",

        "CH001 preserved":
            handover["correctness_candidate_id"] == "CH001",

        "Previous integrity checks passed":
            summary["integrity_checks_total"]
            == summary["integrity_checks_passed"],

        "Test records untouched":
            summary["test_records_analyzed"] == 0,

        "No test-based selection":
            not summary["test_used_for_model_selection"],

        "Final models not yet frozen":
            not summary["final_models_frozen"]
    }

    for name, condition in conditions.items():
        check(name, condition)

    protected = {}

    for registry in [
        handover["protected_artifact_sha256"],
        handover["source_code_sha256"],
        handover["baseline_artifact_sha256"],
        summary["source_code_sha256"],
        summary["output_artifact_sha256"]
    ]:

        merge_registry(
            protected,
            registry
        )

    register(protected, summary_path)
    register(protected, handover_path)

    check(
        "Historical artifacts verified",
        verify_registry(protected) == len(protected)
    )

    return summary, handover, protected


# ============================================================
# LOAD AND VERIFY VALIDATION CACHES
# ============================================================

def load_validation_caches(handover):

    asana_path = (
        ROOT / handover["asana_validation_cache_path"]
    )

    integrated_path = (
        ROOT / handover["integrated_validation_cache_path"]
    )

    check(
        "Asana probability cache hash verified",
        sha256_file(asana_path)
        == handover["asana_validation_cache_sha256"]
    )

    check(
        "Integrated probability cache hash verified",
        sha256_file(integrated_path)
        == handover["integrated_validation_cache_sha256"]
    )

    asana = pd.read_csv(
        asana_path,
        dtype={
            "sha256": str,
            "similarity_group_id": str
        }
    )

    integrated = pd.read_csv(
        integrated_path,
        dtype={
            "sha256": str,
            "similarity_group_id": str
        }
    )

    check(
        "975 asana validation records",
        len(asana) == 975
    )

    check(
        "955 correctness validation records",
        len(integrated) == 955
    )

    for name, frame in [
        ("asana", asana),
        ("integrated", integrated)
    ]:

        check(
            f"{name}: validation records only",
            frame["split"].eq("validation").all()
        )

        check(
            f"{name}: unique image identities",
            frame["sha256"].is_unique
        )

        check(
            f"{name}: valid similarity groups",
            frame["similarity_group_id"].notna().all()
        )

        check(
            f"{name}: valid feature counts",
            frame["available_features"]
            .between(0, 125).all()
        )

    shared = integrated.merge(
        asana[
            [
                "sha256",
                "similarity_group_id",
                "actual_asana_id",
                "predicted_asana_id"
            ]
        ],
        on="sha256",
        suffixes=("_integrated", "_asana"),
        validate="one_to_one"
    )

    check(
        "955 shared validation identities",
        len(shared) == 955
    )

    for column in [
        "similarity_group_id",
        "actual_asana_id",
        "predicted_asana_id"
    ]:

        check(
            f"Shared {column} aligned",
            shared[f"{column}_integrated"].eq(
                shared[f"{column}_asana"]
            ).all()
        )

    return asana, integrated


# ============================================================
# CALIBRATE ONE CLASSIFIER
# ============================================================

def calibrate_task(
    task,
    frame,
    probability_columns,
    target_column,
    prediction_column,
    policy
):

    p = frame[
        probability_columns
    ].to_numpy(dtype=float)

    y = frame[
        target_column
    ].to_numpy(dtype=int)

    groups = frame[
        "similarity_group_id"
    ].to_numpy()

    folds = frame[
        "calibration_fold"
    ].to_numpy(dtype=int)

    p, eligible = validate_probabilities(p)

    historical_predictions = frame[
        prediction_column
    ].to_numpy(dtype=int)

    check(
        f"{task}: probability eligibility preserved",
        np.array_equal(
            eligible,
            historical_predictions != -1
        )
    )

    check(
        f"{task}: historical argmax preserved",
        np.array_equal(
            p[eligible].argmax(axis=1),
            historical_predictions[eligible]
        )
    )

    raw_metrics, raw_bins = calibration_metrics(
        y,
        p,
        n_bins=policy["calibration_bins"]
    )

    cross_fitted, fold_rows = cross_fit_temperature(
        p,
        y,
        groups,
        folds,
        n_folds=policy["calibration_folds"],
        bounds=policy["temperature_bounds"],
        max_iterations=policy[
            "maximum_optimizer_iterations"
        ]
    )

    calibrated_metrics, calibrated_bins = (
        calibration_metrics(
            y,
            cross_fitted,
            n_bins=policy["calibration_bins"]
        )
    )

    method = select_calibration_method(
        raw_metrics,
        calibrated_metrics
    )

    final_fit_count = 0

    if method == "temperature_scaling":

        selected = cross_fitted.copy()

        scaler = TemperatureScaler(
            bounds=policy["temperature_bounds"],
            max_iterations=policy[
                "maximum_optimizer_iterations"
            ]
        )

        scaler.fit(p, y)

        parameters = scaler.get_parameters()

        final_fit_count = 1

    else:

        selected = p.copy()

        parameters = {
            "method": "uncalibrated",
            "temperature": 1.0,
            "fitting_records": 0
        }

    selected_metrics, selected_bins = (
        calibration_metrics(
            y,
            selected,
            n_bins=policy["calibration_bins"]
        )
    )

    check(
        f"{task}: selected argmax unchanged",
        np.array_equal(
            selected[eligible].argmax(axis=1),
            historical_predictions[eligible]
        )
    )

    check(
        f"{task}: abstention probabilities preserved",
        np.isnan(selected[~eligible]).all()
    )

    check(
        f"{task}: coverage unchanged",
        np.array_equal(
            np.isfinite(selected).all(axis=1),
            eligible
        )
    )

    check(
        f"{task}: selected NLL not degraded",
        selected_metrics["negative_log_likelihood"]
        <= raw_metrics["negative_log_likelihood"] + 1e-8
    )

    comparison_rows = []

    reliability_rows = []

    for representation, metrics, bins in [
        (
            "uncalibrated",
            raw_metrics,
            raw_bins
        ),
        (
            "temperature_cross_fitted",
            calibrated_metrics,
            calibrated_bins
        ),
        (
            "selected_cross_fitted",
            selected_metrics,
            selected_bins
        )
    ]:

        comparison_rows.append({
            "task": task,
            "representation": representation,
            "selected_method": method,
            **metrics
        })

        for row in bins:

            reliability_rows.append({
                "task": task,
                "representation": representation,
                **row
            })

    fold_rows = [
        {
            "task": task,
            **row
        }
        for row in fold_rows
    ]

    parameters.update({
        "task": task,

        "selected_using":
            "group_aware_cross_fitted_nll",

        "calibration_folds":
            policy["calibration_folds"],

        "deployment_temperature_fitted_on":
            "eligible_validation_records"
            if final_fit_count
            else "not_applicable",

        "uncalibrated_cross_fitted_nll":
            raw_metrics["negative_log_likelihood"],

        "selected_cross_fitted_nll":
            selected_metrics["negative_log_likelihood"],

        "selected_cross_fitted_brier":
            selected_metrics["brier_score"],

        "selected_cross_fitted_ece":
            selected_metrics[
                "expected_calibration_error"
            ],

        "final_calibrator_fits":
            final_fit_count
    })

    print(
        f"\n{task}: selected method = {method}"
    )

    print(
        f"{task}: deployment temperature = "
        f"{parameters['temperature']:.6f}"
    )

    return {
        "cross_fitted": cross_fitted,
        "selected": selected,
        "parameters": parameters,
        "comparison_rows": comparison_rows,
        "reliability_rows": reliability_rows,
        "fold_rows": fold_rows,
        "final_fit_count": final_fit_count
    }


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 12.2: PROBABILITY CALIBRATION")
    print("=" * 70)

    for directory in [REPORT, DATA, MODEL]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    # Reuse completed artifacts on successful reruns.
    if SUMMARY_PATH.exists():

        previous = read_json(SUMMARY_PATH)

        if previous.get("ready_for_phase_12_3"):

            previous_handover = read_json(
                HANDOVER_PATH
            )

            verify_registry(
                previous_handover[
                    "protected_artifact_sha256"
                ]
            )

            verify_registry(
                previous["source_code_sha256"]
            )

            verify_registry(
                previous["output_artifact_sha256"]
            )

            print(
                "[PASS] Existing calibration artifacts verified."
            )

            print("No additional calibration fits required.")
            print("READY FOR PHASE 12.3")

            return

    baseline, handover, protected = (
        verify_baseline()
    )

    policy = handover["calibration_policy"]

    check(
        "Three calibration folds configured",
        policy["calibration_folds"] == 3
    )

    check(
        "Group-aware calibration enabled",
        policy["group_aware_cross_fitting"]
    )

    check(
        "Test calibration prohibited",
        not policy["test_calibration_allowed"]
    )

    check(
        "Threshold selection uses cross-fitted scores",
        policy[
            "threshold_selection_uses_cross_fitted_scores"
        ]
    )

    synthetic_tests = run_synthetic_tests()

    check(
        "All synthetic calibration tests passed",
        all(
            row["status"] == "PASS"
            for row in synthetic_tests
        )
    )

    asana, integrated = load_validation_caches(
        handover
    )

    asana_columns = [
        f"asana_probability_{index}"
        for index in range(10)
    ]

    correctness_columns = [
        "wrong_probability",
        "right_probability"
    ]

    # --------------------------------------------------------
    # SHARED CALIBRATION FOLDS
    # --------------------------------------------------------

    assignments = create_shared_calibration_folds(
        asana,
        integrated,
        n_folds=policy["calibration_folds"],
        random_state=handover["random_state"]
    )

    fold_lookup = assignments.set_index(
        "sha256"
    )["calibration_fold"]

    asana["calibration_fold"] = (
        asana["sha256"]
        .map(fold_lookup)
        .astype(int)
    )

    integrated["calibration_fold"] = (
        integrated["sha256"]
        .map(fold_lookup)
        .astype(int)
    )

    check(
        "All validation groups assigned to one fold",
        assignments.groupby(
            "similarity_group_id"
        )["calibration_fold"].nunique().max() == 1
    )

    fold_distribution = []

    for task, frame in [
        ("asana", asana),
        ("supervised_correctness", integrated)
    ]:

        for fold in range(1, 4):

            subset = frame.loc[
                frame["calibration_fold"].eq(fold)
            ]

            check(
                f"{task}: fold {fold} nonempty",
                len(subset) > 0
            )

            fold_distribution.append({
                "task": task,
                "fold": fold,
                "records": len(subset),

                "similarity_groups":
                    subset[
                        "similarity_group_id"
                    ].nunique()
            })

    # --------------------------------------------------------
    # FIT CROSS-FITTED CALIBRATION
    # --------------------------------------------------------

    calibration_start = time.perf_counter()

    with threadpool_limits(limits=2):

        asana_result = calibrate_task(
            task="asana",
            frame=asana,
            probability_columns=asana_columns,
            target_column="actual_asana_id",
            prediction_column="predicted_asana_id",
            policy=policy
        )

        correctness_result = calibrate_task(
            task="supervised_correctness",
            frame=integrated,
            probability_columns=correctness_columns,
            target_column="actual_correctness_id",
            prediction_column="predicted_correctness_id",
            policy=policy
        )

    calibration_seconds = (
        time.perf_counter()
        - calibration_start
    )

    # --------------------------------------------------------
    # CACHE CROSS-FITTED ASANA PROBABILITIES
    # --------------------------------------------------------

    for index in range(10):

        asana[
            f"temperature_asana_probability_{index}"
        ] = asana_result[
            "cross_fitted"
        ][:, index]

        asana[
            f"selected_asana_probability_{index}"
        ] = asana_result[
            "selected"
        ][:, index]

    asana["selected_asana_confidence"] = (
        asana_result["selected"].max(axis=1)
    )

    asana["selected_asana_calibration_method"] = (
        asana_result["parameters"]["method"]
    )

    # --------------------------------------------------------
    # TRANSFER IDENTICAL ASANA SCORES TO INTEGRATED CACHE
    # --------------------------------------------------------

    selected_asana_columns = [
        f"selected_asana_probability_{index}"
        for index in range(10)
    ]

    temperature_asana_columns = [
        f"temperature_asana_probability_{index}"
        for index in range(10)
    ]

    transfer_columns = (
        selected_asana_columns
        + temperature_asana_columns
        + [
            "selected_asana_confidence",
            "selected_asana_calibration_method"
        ]
    )

    lookup = asana.set_index("sha256")

    # Verify original shared probabilities before transfer.
    check(
        "Shared original asana probabilities identical",
        np.allclose(
            integrated[asana_columns].to_numpy(),
            lookup.loc[
                integrated["sha256"],
                asana_columns
            ].to_numpy(),
            atol=1e-10,
            equal_nan=True
        )
    )

    for column in transfer_columns:

        integrated[column] = (
            integrated["sha256"]
            .map(lookup[column])
        )

    # --------------------------------------------------------
    # CACHE CROSS-FITTED CORRECTNESS PROBABILITIES
    # --------------------------------------------------------

    for index, name in enumerate(["wrong", "right"]):

        integrated[
            f"temperature_{name}_probability"
        ] = correctness_result[
            "cross_fitted"
        ][:, index]

        integrated[
            f"selected_{name}_probability"
        ] = correctness_result[
            "selected"
        ][:, index]

    integrated["selected_correctness_confidence"] = (
        correctness_result["selected"].max(axis=1)
    )

    integrated[
        "selected_correctness_calibration_method"
    ] = correctness_result["parameters"]["method"]

    # --------------------------------------------------------
    # VERIFY DEPLOYMENT GATING
    # --------------------------------------------------------

    reference_mask = integrated[
        "predicted_asana"
    ].isin(
        handover["reference_only_asanas"]
    )

    check(
        "Reference-only correctness abstentions preserved",
        integrated.loc[
            reference_mask,
            [
                "selected_wrong_probability",
                "selected_right_probability"
            ]
        ].isna().all().all()
    )

    check(
        "Zero-feature asana abstentions preserved",
        asana.loc[
            asana["available_features"].eq(0),
            selected_asana_columns
        ].isna().all().all()
    )

    check(
        "Integrated selected asana probabilities aligned",
        np.allclose(
            integrated[
                selected_asana_columns
            ].to_numpy(),

            lookup.loc[
                integrated["sha256"],
                selected_asana_columns
            ].to_numpy(),

            equal_nan=True
        )
    )

    # --------------------------------------------------------
    # INTEGRATED ASANA CALIBRATION DIAGNOSTICS
    # --------------------------------------------------------

    comparison_rows = (
        asana_result["comparison_rows"]
        + correctness_result["comparison_rows"]
    )

    reliability_rows = (
        asana_result["reliability_rows"]
        + correctness_result["reliability_rows"]
    )

    for representation, columns in [
        ("uncalibrated", asana_columns),
        (
            "temperature_cross_fitted",
            temperature_asana_columns
        ),
        (
            "selected_cross_fitted",
            selected_asana_columns
        )
    ]:

        metrics, bins = calibration_metrics(
            integrated["actual_asana_id"],
            integrated[columns].to_numpy()
        )

        comparison_rows.append({
            "task": "integrated_asana",
            "representation": representation,

            "selected_method":
                asana_result["parameters"]["method"],

            **metrics
        })

        for row in bins:

            reliability_rows.append({
                "task": "integrated_asana",
                "representation": representation,
                **row
            })

    comparison = pd.DataFrame(comparison_rows)

    fold_metrics = pd.DataFrame(
        asana_result["fold_rows"]
        + correctness_result["fold_rows"]
    )

    # --------------------------------------------------------
    # CALIBRATION IMPROVEMENT SUMMARY
    # --------------------------------------------------------

    improvements = []

    for task in [
        "asana",
        "supervised_correctness",
        "integrated_asana"
    ]:

        subset = comparison.loc[
            comparison["task"].eq(task)
        ].set_index("representation")

        before = subset.loc["uncalibrated"]

        after = subset.loc["selected_cross_fitted"]

        row = {
            "task": task,

            "selected_method":
                after["selected_method"]
        }

        for metric in [
            "negative_log_likelihood",
            "brier_score",
            "expected_calibration_error",
            "maximum_calibration_error",
            "mean_confidence",
            "covered_accuracy",
            "prediction_coverage"
        ]:

            row[f"before_{metric}"] = float(
                before[metric]
            )

            row[f"after_{metric}"] = float(
                after[metric]
            )

            row[f"change_{metric}"] = float(
                after[metric] - before[metric]
            )

        improvements.append(row)

    improvement_frame = pd.DataFrame(
        improvements
    )

    # --------------------------------------------------------
    # SERIALIZE DEPLOYMENT CALIBRATION PARAMETERS
    # --------------------------------------------------------

    final_fit_count = (
        asana_result["final_fit_count"]
        + correctness_result["final_fit_count"]
    )

    parameters = {
        "artifact_version": "1.0",
        "source_phase": "12.2",

        "artifact_status":
            "validation_selected_calibration_candidate",

        "asana_candidate_id": "SC001",
        "correctness_candidate_id": "CH001",

        "asana_model_sha256":
            handover["asana_model_sha256"],

        "correctness_model_sha256":
            handover["correctness_model_sha256"],

        "asana_classes":
            handover["asana_classes"],

        "correctness_classes":
            handover["correctness_classes"],

        "asana":
            asana_result["parameters"],

        "correctness":
            correctness_result["parameters"],

        "reference_only_asanas":
            handover["reference_only_asanas"],

        "calibration_cross_fitted": True,

        "threshold_selection_uses_cross_fitted_scores":
            True,

        "final_calibrator_fits":
            final_fit_count,

        "final_models_frozen": False,
        "clinical_safety_validated": False,
        "test_records_analyzed": 0
    }

    write_json(
        PARAMETERS_PATH,
        parameters
    )

    reloaded = read_json(PARAMETERS_PATH)

    for name, frame, columns in [
        ("asana", asana, asana_columns),

        (
            "correctness",
            integrated,
            correctness_columns
        )
    ]:

        raw = frame[columns].to_numpy()

        temperature = reloaded[name][
            "temperature"
        ]

        transformed = apply_temperature(
            raw,
            temperature
        )

        _, eligible = validate_probabilities(raw)

        check(
            f"{name}: serialized temperature valid",
            np.isfinite(temperature)
            and temperature > 0
        )

        check(
            f"{name}: serialized transform preserves argmax",
            np.array_equal(
                raw[eligible].argmax(axis=1),
                transformed[eligible].argmax(axis=1)
            )
        )

        check(
            f"{name}: serialized transform preserves abstention",
            np.isnan(
                transformed[~eligible]
            ).all()
        )

    # --------------------------------------------------------
    # VERIFY HISTORICAL ARTIFACTS REMAIN UNCHANGED
    # --------------------------------------------------------

    check(
        "Protected artifacts remain unchanged",
        verify_registry(protected) == len(protected)
    )

    # --------------------------------------------------------
    # SAVE CACHES AND REPORTS
    # --------------------------------------------------------

    output_registry = {}

    asana_cache_path = (
        DATA / "asana_calibrated_validation_cache.csv"
    )

    integrated_cache_path = (
        DATA / "integrated_calibrated_validation_cache.csv"
    )

    for path, frame in [
        (asana_cache_path, asana),
        (integrated_cache_path, integrated)
    ]:

        save_csv(path, frame)
        register(output_registry, path)

    register(
        output_registry,
        PARAMETERS_PATH
    )

    reports = {
        "calibration_fold_assignments.csv":
            assignments,

        "calibration_fold_distribution.csv":
            pd.DataFrame(fold_distribution),

        "calibration_fold_metrics.csv":
            fold_metrics,

        "calibration_method_comparison.csv":
            comparison,

        "calibration_reliability_bins.csv":
            pd.DataFrame(reliability_rows),

        "calibration_improvement_summary.csv":
            improvement_frame,

        "calibration_synthetic_tests.csv":
            pd.DataFrame(synthetic_tests),

        "calibration_integrity_checks.csv":
            pd.DataFrame(CHECKS)
    }

    for filename, frame in reports.items():

        path = REPORT / filename

        save_csv(path, frame)

        register(
            output_registry,
            path
        )

    source_registry = {}

    for filename in [
        "src/probability_calibration_engine.py",
        "src/calibrate_model_probabilities.py"
    ]:

        register(
            source_registry,
            ROOT / filename
        )

    # --------------------------------------------------------
    # PHASE 12.3 HANDOVER
    # --------------------------------------------------------

    next_handover = {
        "source_phase": "12.2",
        "destination_phase": "12.3",

        "destination_task":
            "confidence_and_feature_threshold_optimization",

        "asana_candidate_id": "SC001",
        "correctness_candidate_id": "CH001",

        "asana_model_path":
            handover["asana_model_path"],

        "asana_model_sha256":
            handover["asana_model_sha256"],

        "correctness_model_path":
            handover["correctness_model_path"],

        "correctness_model_sha256":
            handover["correctness_model_sha256"],

        "integration_manifest_path":
            handover["integration_manifest_path"],

        "integration_manifest_sha256":
            handover["integration_manifest_sha256"],

        "configuration_path":
            handover["configuration_path"],

        "configuration_sha256":
            handover["configuration_sha256"],

        "calibration_parameters_path":
            relative(PARAMETERS_PATH),

        "calibration_parameters_sha256":
            sha256_file(PARAMETERS_PATH),

        "asana_calibrated_cache_path":
            relative(asana_cache_path),

        "asana_calibrated_cache_sha256":
            sha256_file(asana_cache_path),

        "integrated_calibrated_cache_path":
            relative(integrated_cache_path),

        "integrated_calibrated_cache_sha256":
            sha256_file(integrated_cache_path),

        "asana_calibration":
            parameters["asana"],

        "correctness_calibration":
            parameters["correctness"],

        "asana_classes":
            handover["asana_classes"],

        "correctness_classes":
            handover["correctness_classes"],

        "supported_asanas":
            handover["supported_asanas"],

        "reference_only_asanas":
            handover["reference_only_asanas"],

        "threshold_policy":
            handover["threshold_policy"],

        "threshold_candidates":
            handover["threshold_candidates"],

        "baseline_metrics":
            handover["baseline_metrics"],

        "asana_validation_records":
            len(asana),

        "correctness_validation_records":
            len(integrated),

        "asana_test_records_reserved": 939,

        "correctness_test_records_reserved": 915,

        "random_state": 42,

        "maximum_threads": 2,

        "calibration_folds": 3,

        "cross_fitted_calibration_fits": 6,

        "final_calibrator_fits":
            final_fit_count,

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "threshold_selection_uses_cross_fitted_scores":
            True,

        "selected_asana_probability_columns":
            selected_asana_columns,

        "selected_correctness_probability_columns": [
            "selected_wrong_probability",
            "selected_right_probability"
        ],

        "protected_artifact_sha256":
            protected,

        "source_code_sha256":
            source_registry,

        "calibration_artifact_sha256":
            dict(output_registry),

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "final_models_frozen": False,

        "probability_calibration_completed": True,

        "ready_for_phase_12_3": True
    }

    write_json(
        HANDOVER_PATH,
        next_handover
    )

    register(
        output_registry,
        HANDOVER_PATH
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    summary = {
        "phase": "12.2",

        "phase_name": "Probability Calibration",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "asana_candidate_id": "SC001",

        "correctness_candidate_id": "CH001",

        "asana_validation_records": len(asana),

        "correctness_validation_records":
            len(integrated),

        "unique_validation_images": len(asana),

        "calibration_similarity_groups":
            int(
                assignments[
                    "similarity_group_id"
                ].nunique()
            ),

        "calibration_folds": 3,

        "group_overlap_records": 0,

        "calibration_methods_compared": 2,

        "cross_fitted_calibration_fits": 6,

        "final_calibrator_fits":
            final_fit_count,

        "total_calibration_fits":
            6 + final_fit_count,

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "additional_classifier_inference_batches": 0,

        "asana_selected_calibration_method":
            parameters["asana"]["method"],

        "asana_selected_temperature":
            parameters["asana"]["temperature"],

        "correctness_selected_calibration_method":
            parameters["correctness"]["method"],

        "correctness_selected_temperature":
            parameters["correctness"]["temperature"],

        "asana_temperature_scaling_selected":
            parameters["asana"]["method"]
            == "temperature_scaling",

        "correctness_temperature_scaling_selected":
            parameters["correctness"]["method"]
            == "temperature_scaling",

        "classification_predictions_unchanged": True,

        "abstentions_preserved": True,

        "prediction_coverage_unchanged": True,

        "calibration_improvements":
            improvements,

        "synthetic_tests_total":
            len(synthetic_tests),

        "synthetic_tests_passed":
            len(synthetic_tests),

        "integrity_checks_total":
            len(CHECKS),

        "integrity_checks_passed":
            sum(
                row["status"] == "PASS"
                for row in CHECKS
            ),

        "protected_artifacts_verified":
            len(protected),

        "protected_artifacts_unchanged": True,

        "maximum_threads": 2,

        "calibration_seconds":
            calibration_seconds,

        "wall_time_seconds":
            time.perf_counter() - START,

        "asana_test_records_reserved": 939,

        "correctness_test_records_reserved": 915,

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "final_models_frozen": False,

        "clinical_safety_validated": False,

        "csv_reports_generated":
            len(reports),

        "calibrated_cache_files_generated": 2,

        "calibration_parameter_files_generated": 1,

        "json_files_generated": 3,

        "source_code_sha256":
            source_registry,

        "output_artifact_sha256":
            output_registry,

        "probability_calibration_completed": True,

        "cross_fitted_probabilities_ready": True,

        "ready_for_phase_12_3": True
    }

    write_json(
        SUMMARY_PATH,
        summary
    )

    print("\nCALIBRATION METHOD COMPARISON")

    print(
        comparison[
            [
                "task",
                "representation",
                "negative_log_likelihood",
                "brier_score",
                "expected_calibration_error",
                "covered_accuracy"
            ]
        ].round(6).to_string(index=False)
    )

    print("\nCALIBRATION PARAMETERS")

    print(
        json.dumps(
            {
                "asana": parameters["asana"],
                "correctness": parameters["correctness"]
            },
            indent=4
        )
    )

    print("\nPHASE 12.2 SUMMARY")

    for key, value in summary.items():

        if not isinstance(value, (dict, list)):
            print(f"{key}: {value}")

    print("\nPHASE 12.2 COMPLETED SUCCESSFULLY")
    print("READY FOR PHASE 12.3")
    print("=" * 70)


if __name__ == "__main__":
    main()
