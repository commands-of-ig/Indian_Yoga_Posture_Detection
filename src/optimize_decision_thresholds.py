
"""
Phase 12.3: Confidence and Feature Availability
Threshold Optimization.

Uses Phase 12.2 cross-fitted probability caches.

No classifier fits.
No preprocessing fits.
No calibration fits.
No test evaluation.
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

from decision_threshold_engine import (
    DEFAULT_GRID,
    DEFAULT_CONSTRAINTS,
    generate_configurations,
    prepare_probabilities,
    evaluate_configuration,
    evaluate_constraints,
    classification_metrics,
    correctness_metrics,
    pareto_frontier,
    run_threshold_tests
)


ROOT = Path(__file__).resolve().parents[1]

PREVIOUS = (
    ROOT / "results/reports/optimization/calibration"
)

REPORT = (
    ROOT / "results/reports/optimization/thresholds"
)

DATA = (
    ROOT / "data/model_optimization/thresholds"
)

MODEL = ROOT / "models/optimized"

SUMMARY_PATH = (
    REPORT / "threshold_optimization_summary.json"
)

HANDOVER_PATH = (
    REPORT / "threshold_optimization_handover.json"
)

POLICY_PATH = (
    MODEL / "optimized_decision_policy.json"
)

CHECKS = []
START = time.perf_counter()

ASANA_NAMES = [
    "Anantasana",
    "Ardhakati Chakrasana",
    "Bhujangasana",
    "Kati Chakrasana",
    "Marjariasana",
    "Parvatasana",
    "Sarvangasana",
    "Tadasana",
    "Vajrasana",
    "Viparita Karani"
]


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


def json_safe(value):

    if isinstance(value, dict):

        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            json_safe(item)
            for item in value
        ]

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, float):

        return (
            value
            if np.isfinite(value)
            else None
        )

    return value


def write_json(path, payload):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            json_safe(payload),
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


def register(registry, path):

    registry[relative(path)] = sha256_file(path)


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


# ============================================================
# VERIFY PHASE 12.2
# ============================================================

def verify_previous_phase():

    summary_path = (
        PREVIOUS
        / "probability_calibration_summary.json"
    )

    handover_path = (
        PREVIOUS
        / "probability_calibration_handover.json"
    )

    if not summary_path.exists():

        raise RuntimeError(
            "Complete Phase 12.2 before "
            "executing threshold optimization."
        )

    summary = read_json(summary_path)
    handover = read_json(handover_path)

    conditions = {

        "Correct previous phase":
            summary["phase"] == "12.2",

        "Probability calibration completed":
            summary[
                "probability_calibration_completed"
            ],

        "Cross-fitted probabilities ready":
            summary[
                "cross_fitted_probabilities_ready"
            ],

        "Ready for Phase 12.3":
            summary["ready_for_phase_12_3"],

        "Correct handover destination":
            handover["destination_phase"] == "12.3",

        "SC001 preserved":
            handover["asana_candidate_id"] == "SC001",

        "CH001 preserved":
            handover[
                "correctness_candidate_id"
            ] == "CH001",

        "Previous integrity checks passed":
            summary["integrity_checks_total"]
            == summary["integrity_checks_passed"],

        "Cross-fitted threshold selection":
            handover[
                "threshold_selection_uses_cross_fitted_scores"
            ],

        "Test dataset untouched":
            summary["test_records_analyzed"] == 0,

        "No test-based model selection":
            not summary[
                "test_used_for_model_selection"
            ],

        "Final models not frozen":
            not summary["final_models_frozen"]
    }

    for name, condition in conditions.items():
        check(name, condition)

    protected = {}

    for registry in [

        handover["protected_artifact_sha256"],

        handover["source_code_sha256"],

        handover["calibration_artifact_sha256"],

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
# RESOLVE THRESHOLD SEARCH POLICY
# ============================================================

def resolve_search_policy(handover):

    candidate_grid = handover.get(
        "threshold_candidates",
        {}
    )

    grid = {
        key: list(values)
        for key, values in DEFAULT_GRID.items()
    }

    grid_source = "explicit_default_grid"

    if isinstance(candidate_grid, dict):

        if all(
            key in candidate_grid
            and isinstance(
                candidate_grid[key],
                list
            )
            and len(candidate_grid[key]) > 0
            for key in DEFAULT_GRID
        ):

            grid = {
                key: candidate_grid[key]
                for key in DEFAULT_GRID
            }

            grid_source = "phase_12_2_handover"

    if grid_source == "explicit_default_grid":

        print(
            "[NOTICE] Previous grid schema not "
            "recognized; using documented 720-point grid."
        )

    constraints = dict(
        DEFAULT_CONSTRAINTS
    )

    previous_policy = handover.get(
        "threshold_policy",
        {}
    )

    if isinstance(previous_policy, dict):

        nested = previous_policy.get(
            "constraints",
            previous_policy
        )

        if isinstance(nested, dict):

            for key in constraints:

                if key in nested:

                    constraints[key] = float(
                        nested[key]
                    )

    check(
        "All optimization constraints valid",
        all(
            0 <= value <= 1
            for value in constraints.values()
        )
    )

    return grid, constraints, grid_source


# ============================================================
# LOAD VALIDATION PROBABILITY CACHES
# ============================================================

def load_caches(handover):

    asana_path = (
        ROOT
        / handover["asana_calibrated_cache_path"]
    )

    integrated_path = (
        ROOT
        / handover["integrated_calibrated_cache_path"]
    )

    check(
        "Asana cache hash verified",
        sha256_file(asana_path)
        == handover["asana_calibrated_cache_sha256"]
    )

    check(
        "Integrated cache hash verified",
        sha256_file(integrated_path)
        == handover[
            "integrated_calibrated_cache_sha256"
        ]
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
            f"{name}: valid feature availability",
            frame["available_features"]
            .between(0, 125).all()
        )

        check(
            f"{name}: valid calibration folds",
            frame["calibration_fold"]
            .between(1, 3).all()
        )

        check(
            f"{name}: valid similarity groups",
            frame["similarity_group_id"]
            .notna().all()
        )

        check(
            f"{name}: group-aware calibration",
            frame.groupby(
                "similarity_group_id"
            )["calibration_fold"]
            .nunique().max() == 1
        )

    shared = integrated.merge(

        asana[[
            "sha256",
            "similarity_group_id",
            "calibration_fold",
            "actual_asana_id",
            "predicted_asana_id"
        ]],

        on="sha256",

        suffixes=(
            "_integrated",
            "_asana"
        ),

        validate="one_to_one"
    )

    check(
        "Shared validation identities aligned",
        len(shared) == 955
    )

    for column in [
        "similarity_group_id",
        "calibration_fold",
        "actual_asana_id",
        "predicted_asana_id"
    ]:

        check(
            f"Shared {column} aligned",
            shared[
                f"{column}_integrated"
            ].eq(
                shared[f"{column}_asana"]
            ).all()
        )

    return asana, integrated


# ============================================================
# PREPARE CACHED ARRAYS
# ============================================================

def prepare_arrays(
    asana,
    integrated,
    handover
):

    asana_columns = handover[
        "selected_asana_probability_columns"
    ]

    correctness_columns = handover[
        "selected_correctness_probability_columns"
    ]

    check(
        "Ten ordered asana probability columns",
        asana_columns == [
            f"selected_asana_probability_{i}"
            for i in range(10)
        ]
    )

    check(
        "Correctness probability order Wrong/Right",
        correctness_columns == [
            "selected_wrong_probability",
            "selected_right_probability"
        ]
    )

    a = {

        "prepared":
            prepare_probabilities(
                asana[asana_columns]
                .to_numpy(dtype=float)
            ),

        "targets":
            asana["actual_asana_id"]
            .to_numpy(dtype=int),

        "features":
            asana["available_features"]
            .to_numpy(dtype=int)
    }

    c = {

        "asana_prepared":
            prepare_probabilities(
                integrated[asana_columns]
                .to_numpy(dtype=float)
            ),

        "correctness_prepared":
            prepare_probabilities(
                integrated[correctness_columns]
                .to_numpy(dtype=float)
            ),

        "asana_targets":
            integrated["actual_asana_id"]
            .to_numpy(dtype=int),

        "correctness_targets":
            integrated["actual_correctness_id"]
            .to_numpy(dtype=int),

        "features":
            integrated["available_features"]
            .to_numpy(dtype=int)
    }

    check(
        "Asana target encoding valid",
        np.isin(
            a["targets"],
            np.arange(10)
        ).all()
    )

    check(
        "Correctness target encoding valid",
        np.isin(
            c["correctness_targets"],
            [0, 1]
        ).all()
    )

    # Verify actual label mapping if names are present.
    for frame in [asana, integrated]:

        if "actual_asana" in frame.columns:

            expected = np.array(
                ASANA_NAMES
            )[frame[
                "actual_asana_id"
            ].to_numpy(dtype=int)]

            check(
                "Actual asana label mapping verified",
                np.array_equal(
                    expected,
                    frame["actual_asana"].to_numpy()
                )
            )

    supported_ids = [
        ASANA_NAMES.index(name)
        for name in handover["supported_asanas"]
    ]

    check(
        "Eight supervised correctness asanas",
        len(set(supported_ids)) == 8
    )

    check(
        "Reference-only asanas excluded",
        set(supported_ids).isdisjoint({
            ASANA_NAMES.index("Sarvangasana"),
            ASANA_NAMES.index("Viparita Karani")
        })
    )

    for name, prepared, historical in [

        (
            "asana",
            a["prepared"],
            asana["predicted_asana_id"]
        ),

        (
            "integrated_asana",
            c["asana_prepared"],
            integrated["predicted_asana_id"]
        ),

        (
            "correctness",
            c["correctness_prepared"],
            integrated["predicted_correctness_id"]
        )
    ]:

        check(
            f"{name}: historical predictions reproduced",
            np.array_equal(
                prepared["predictions"],
                historical.to_numpy(dtype=int)
            )
        )

    return a, c, supported_ids


# ============================================================
# PER-ASANA PERFORMANCE REPORT
# ============================================================

def build_per_asana_report(
    asana_arrays,
    integrated_arrays,
    baseline_predictions,
    selected_predictions
):

    rows = []

    for scenario, predictions in [

        ("baseline", baseline_predictions),

        ("optimized", selected_predictions)
    ]:

        for asana_id, name in enumerate(
            ASANA_NAMES
        ):

            mask = (
                asana_arrays["targets"]
                == asana_id
            )

            if mask.any():

                metrics = classification_metrics(

                    asana_arrays[
                        "targets"
                    ][mask],

                    predictions[
                        "asana_predictions"
                    ][mask],

                    classes=[asana_id]
                )

                rows.append({

                    "task": "asana",

                    "scenario": scenario,

                    "asana_name": name,

                    **metrics
                })

            mask = (
                integrated_arrays[
                    "asana_targets"
                ] == asana_id
            )

            if mask.any():

                metrics = correctness_metrics(

                    integrated_arrays[
                        "correctness_targets"
                    ][mask],

                    predictions[
                        "correctness_predictions"
                    ][mask]
                )

                rows.append({

                    "task": "correctness",

                    "scenario": scenario,

                    "asana_name": name,

                    **metrics
                })

    return pd.DataFrame(rows)


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 12.3: THRESHOLD OPTIMIZATION")
    print("=" * 70)

    for directory in [
        REPORT, DATA, MODEL
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    # Reuse completed outputs on reruns.
    if SUMMARY_PATH.exists():

        previous = read_json(SUMMARY_PATH)

        if previous.get("ready_for_phase_12_4"):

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
                "[PASS] Existing threshold artifacts verified."
            )

            print("No repeated threshold search required.")
            print("READY FOR PHASE 12.4")

            return

    previous, handover, protected = (
        verify_previous_phase()
    )

    grid, constraints, grid_source = (
        resolve_search_policy(handover)
    )

    synthetic_tests = run_threshold_tests()

    check(
        "All synthetic threshold tests passed",
        all(
            row["status"] == "PASS"
            for row in synthetic_tests
        )
    )

    asana, integrated = load_caches(
        handover
    )

    a, c, supported_ids = prepare_arrays(
        asana,
        integrated,
        handover
    )

    # --------------------------------------------------------
    # BASELINE CONFIGURATION
    # --------------------------------------------------------

    baseline_configuration = {

        "configuration_id": "BASELINE",

        "minimum_available_features": 1,

        "asana_confidence_threshold": 0.0,

        "right_probability_threshold": 0.5,

        "wrong_probability_threshold": 0.5
    }

    baseline, baseline_predictions = (
        evaluate_configuration(
            baseline_configuration,
            a,
            c,
            supported_ids
        )
    )

    baseline.update(
        evaluate_constraints(
            baseline,
            constraints
        )
    )

    check(
        "Baseline asana accuracy reproduced",
        np.isclose(
            baseline["asana_accuracy"],
            0.8646153846153846,
            atol=1e-8
        )
    )

    check(
        "Baseline correctness accuracy reproduced",
        np.isclose(
            baseline["correctness_accuracy"],
            0.7214659685863875,
            atol=1e-8
        )
    )

    check(
        "Baseline false acceptance reproduced",
        np.isclose(
            baseline[
                "correctness_false_acceptance_rate"
            ],
            0.3369330453563715,
            atol=1e-8
        )
    )

    check(
        "Baseline joint accuracy reproduced",
        np.isclose(
            baseline["joint_accuracy"],
            0.6450261780104712,
            atol=1e-8
        )
    )

    # --------------------------------------------------------
    # LIGHTWEIGHT THRESHOLD GRID SEARCH
    # --------------------------------------------------------

    configurations = generate_configurations(
        grid
    )

    check(
        "Threshold configurations within budget",
        0 < len(configurations) <= 1000
    )

    print(
        f"\nEvaluating {len(configurations)} "
        "threshold configurations..."
    )

    rows = []

    search_start = time.perf_counter()

    with threadpool_limits(limits=2):

        for index, configuration in enumerate(
            configurations,
            start=1
        ):

            row, _ = evaluate_configuration(
                configuration,
                a,
                c,
                supported_ids
            )

            row.update(
                evaluate_constraints(
                    row,
                    constraints
                )
            )

            rows.append(row)

            if (
                index % 100 == 0
                or index == len(configurations)
            ):

                print(
                    f"Completed {index}/"
                    f"{len(configurations)}",
                    flush=True
                )

    search_seconds = (
        time.perf_counter()
        - search_start
    )

    results = pd.DataFrame(rows)

    check(
        "All threshold configurations evaluated",
        len(results) == len(configurations)
    )

    check(
        "Unique threshold configuration IDs",
        results["configuration_id"].is_unique
    )

    check(
        "No configuration increases false acceptance",
        (
            results[
                "correctness_false_acceptance_rate"
            ]
            <= baseline[
                "correctness_false_acceptance_rate"
            ] + 1e-12
        ).all()
    )

    # --------------------------------------------------------
    # PARETO FRONTIER
    # --------------------------------------------------------

    results["pareto_efficient"] = (
        pareto_frontier(results)
    )

    pareto = results.loc[
        results["pareto_efficient"]
    ].copy()

    # --------------------------------------------------------
    # CONFIGURATION RANKING
    # --------------------------------------------------------

    feasible = results.loc[
        results["constraints_satisfied"]
    ].copy()

    feasible_count = len(feasible)

    if feasible_count > 0:

        ranking = feasible.sort_values(

            by=[
                "correctness_macro_f1",
                "joint_accuracy",
                "correctness_false_acceptance_rate",
                "correctness_coverage",
                "configuration_id"
            ],

            ascending=[
                False,
                False,
                True,
                False,
                True
            ]
        ).copy()

        selection_status = (
            "all_constraints_satisfied"
        )

    else:

        print(
            "[WARNING] No configuration satisfies "
            "all optimization constraints."
        )

        ranking = results.sort_values(

            by=[
                "total_constraint_violation",
                "correctness_macro_f1",
                "joint_accuracy",
                "correctness_false_acceptance_rate",
                "configuration_id"
            ],

            ascending=[
                True,
                False,
                False,
                True,
                True
            ]
        ).copy()

        selection_status = (
            "provisional_minimum_violation_fallback"
        )

    ranking.insert(
        0,
        "selection_rank",
        np.arange(1, len(ranking) + 1)
    )

    selected_row = (
        ranking.iloc[0].to_dict()
    )

    selected_configuration = {

        key: selected_row[key]

        for key in [
            "configuration_id",
            "minimum_available_features",
            "asana_confidence_threshold",
            "right_probability_threshold",
            "wrong_probability_threshold"
        ]
    }

    selected_configuration[
        "minimum_available_features"
    ] = int(
        selected_configuration[
            "minimum_available_features"
        ]
    )

    selected, selected_predictions = (
        evaluate_configuration(
            selected_configuration,
            a,
            c,
            supported_ids
        )
    )

    selected.update(
        evaluate_constraints(
            selected,
            constraints
        )
    )

    # --------------------------------------------------------
    # VERIFY SELECTED DECISION POLICY
    # --------------------------------------------------------

    for key in [
        "asana_predictions",
        "integrated_asana_predictions",
        "correctness_predictions"
    ]:

        original = baseline_predictions[key]
        optimized = selected_predictions[key]

        accepted = optimized != -1

        check(
            f"{key}: original classes preserved",
            np.array_equal(
                optimized[accepted],
                original[accepted]
            )
        )

        check(
            f"{key}: original abstentions preserved",
            np.all(
                optimized[original == -1] == -1
            )
        )

    optimized_asana = selected_predictions[
        "integrated_asana_predictions"
    ]

    optimized_correctness = selected_predictions[
        "correctness_predictions"
    ]

    check(
        "Correctness requires accepted supported asana",
        np.isin(
            optimized_asana[
                optimized_correctness != -1
            ],
            supported_ids
        ).all()
    )

    check(
        "Minimum feature threshold enforced",
        np.all(
            c["features"][
                optimized_correctness != -1
            ]
            >= selected_configuration[
                "minimum_available_features"
            ]
        )
    )

    # --------------------------------------------------------
    # BASELINE VS OPTIMIZED COMPARISON
    # --------------------------------------------------------

    comparison = pd.DataFrame([

        {
            "scenario": "baseline",
            **baseline
        },

        {
            "scenario": "optimized",
            **selected
        }
    ])

    metric_names = [

        "asana_accuracy",

        "asana_covered_accuracy",

        "asana_coverage",

        "correctness_accuracy",

        "correctness_covered_accuracy",

        "correctness_macro_f1",

        "correctness_coverage",

        "correctness_false_acceptance_rate",

        "correctness_covered_false_acceptance_rate",

        "correctness_wrong_recall",

        "correctness_right_recall",

        "correctness_wrong_coverage",

        "correctness_right_coverage",

        "joint_accuracy",

        "joint_covered_accuracy"
    ]

    improvement = pd.DataFrame([

        {
            "metric": metric,

            "baseline": baseline[metric],

            "optimized": selected[metric],

            "absolute_change":
                selected[metric] - baseline[metric],

            "percentage_point_change":
                100 * (
                    selected[metric]
                    - baseline[metric]
                )
        }

        for metric in metric_names
    ])

    # --------------------------------------------------------
    # PER-ASANA PERFORMANCE
    # --------------------------------------------------------

    per_asana = build_per_asana_report(
        a,
        c,
        baseline_predictions,
        selected_predictions
    )

    # --------------------------------------------------------
    # FOLD-WISE DIAGNOSTICS
    # --------------------------------------------------------

    fold_rows = []

    for fold in [1, 2, 3]:

        amask = (
            asana["calibration_fold"]
            .to_numpy() == fold
        )

        cmask = (
            integrated["calibration_fold"]
            .to_numpy() == fold
        )

        for scenario, predictions in [

            ("baseline", baseline_predictions),

            ("optimized", selected_predictions)
        ]:

            am = classification_metrics(

                a["targets"][amask],

                predictions[
                    "asana_predictions"
                ][amask],

                classes=list(range(10))
            )

            cm = correctness_metrics(

                c["correctness_targets"][cmask],

                predictions[
                    "correctness_predictions"
                ][cmask]
            )

            fold_rows.append({

                "fold": fold,

                "scenario": scenario,

                **{
                    f"asana_{key}": value
                    for key, value in am.items()
                },

                **{
                    f"correctness_{key}": value
                    for key, value in cm.items()
                }
            })

    fold_report = pd.DataFrame(fold_rows)

    # --------------------------------------------------------
    # SAVE SELECTED VALIDATION PREDICTIONS
    # --------------------------------------------------------

    asana_output = asana.copy()

    asana_output["optimized_asana_id"] = (
        selected_predictions[
            "asana_predictions"
        ]
    )

    asana_output["optimized_asana"] = [

        ASANA_NAMES[value]
        if value >= 0
        else "Uncertain"

        for value in asana_output[
            "optimized_asana_id"
        ]
    ]

    asana_output["optimized_asana_abstained"] = (
        asana_output[
            "optimized_asana_id"
        ].eq(-1)
    )

    integrated_output = integrated.copy()

    integrated_output[
        "optimized_asana_id"
    ] = optimized_asana

    integrated_output[
        "optimized_correctness_id"
    ] = optimized_correctness

    integrated_output[
        "optimized_correctness"
    ] = [

        "Right" if value == 1

        else "Wrong" if value == 0

        else "Uncertain"

        for value in optimized_correctness
    ]

    integrated_output[
        "optimized_correctness_abstained"
    ] = optimized_correctness == -1

    # Distinguish the main abstention reasons.
    statuses = np.full(
        len(integrated),
        "prediction_available",
        dtype=object
    )

    statuses[
        optimized_correctness == -1
    ] = "low_correctness_confidence"

    statuses[
        ~c["correctness_prepared"]["eligible"]
    ] = "correctness_probability_unavailable"

    statuses[
        ~np.isin(
            optimized_asana,
            supported_ids
        )
    ] = "correctness_assessment_unavailable"

    statuses[
        optimized_asana == -1
    ] = "asana_uncertain_or_unavailable"

    statuses[
        c["features"]
        < selected_configuration[
            "minimum_available_features"
        ]
    ] = "insufficient_features"

    integrated_output[
        "optimized_status"
    ] = statuses

    status_report = (
        integrated_output[
            "optimized_status"
        ]
        .value_counts()
        .rename_axis("status")
        .reset_index(name="records")
    )

    # --------------------------------------------------------
    # SERIALIZE DECISION POLICY
    # --------------------------------------------------------

    policy = {

        "artifact_version": "1.0",

        "source_phase": "12.3",

        "artifact_status":
            "validation_selected_decision_policy",

        "asana_candidate_id": "SC001",

        "correctness_candidate_id": "CH001",

        "asana_model_sha256":
            handover["asana_model_sha256"],

        "correctness_model_sha256":
            handover["correctness_model_sha256"],

        "calibration_parameters_sha256":
            handover[
                "calibration_parameters_sha256"
            ],

        "selected_configuration":
            selected_configuration,

        "selection_status":
            selection_status,

        "optimization_constraints":
            constraints,

        "constraints_satisfied":
            selected["constraints_satisfied"],

        "fallback_review_required":
            feasible_count == 0,

        "supported_asanas":
            handover["supported_asanas"],

        "supported_asana_ids":
            supported_ids,

        "reference_only_asanas":
            handover["reference_only_asanas"],

        "asana_class_names":
            ASANA_NAMES,

        "correctness_target_encoding": {
            "Wrong": 0,
            "Right": 1
        },

        "abstention_id": -1,

        "abstention_label": "Uncertain",

        "preserve_original_argmax": True,

        "minimum_geometric_features":
            selected_configuration[
                "minimum_available_features"
            ],

        "total_geometric_features": 125,

        "raw_predictors": 250,

        "cross_fitted_scores_used": True,

        "selection_dataset": "validation",

        "validation_metrics": selected,

        "final_models_frozen": False,

        "clinical_safety_validated": False,

        "test_records_analyzed": 0
    }

    write_json(
        POLICY_PATH,
        policy
    )

    reloaded_policy = read_json(
        POLICY_PATH
    )

    _, reproduced = evaluate_configuration(

        reloaded_policy[
            "selected_configuration"
        ],

        a,
        c,
        supported_ids
    )

    for key in selected_predictions:

        check(
            f"Serialized policy reproduces {key}",
            np.array_equal(
                reproduced[key],
                selected_predictions[key]
            )
        )

    # --------------------------------------------------------
    # PROTECTED ARTIFACT VERIFICATION
    # --------------------------------------------------------

    check(
        "Historical artifacts remain unchanged",
        verify_registry(protected) == len(protected)
    )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    output_registry = {}

    asana_output_path = (
        DATA / "asana_threshold_validation_cache.csv"
    )

    integrated_output_path = (
        DATA
        / "integrated_threshold_validation_cache.csv"
    )

    for path, frame in [

        (asana_output_path, asana_output),

        (
            integrated_output_path,
            integrated_output
        )
    ]:

        save_csv(path, frame)
        register(output_registry, path)

    register(
        output_registry,
        POLICY_PATH
    )

    reports = {

        "threshold_grid_results.csv":
            results,

        "threshold_configuration_ranking.csv":
            ranking,

        "threshold_pareto_frontier.csv":
            pareto,

        "threshold_baseline_comparison.csv":
            comparison,

        "threshold_metric_improvement.csv":
            improvement,

        "threshold_per_asana_metrics.csv":
            per_asana,

        "threshold_fold_diagnostics.csv":
            fold_report,

        "threshold_status_distribution.csv":
            status_report,

        "threshold_synthetic_tests.csv":
            pd.DataFrame(synthetic_tests),

        "threshold_integrity_checks.csv":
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

        "src/decision_threshold_engine.py",

        "src/optimize_decision_thresholds.py"
    ]:

        register(
            source_registry,
            ROOT / filename
        )

    # --------------------------------------------------------
    # PHASE 12.4 HANDOVER
    # --------------------------------------------------------

    next_handover = dict(handover)

    next_handover.update({

        "source_phase": "12.3",

        "destination_phase": "12.4",

        "destination_task":
            "final_model_selection_and_freezing",

        "decision_policy_path":
            relative(POLICY_PATH),

        "decision_policy_sha256":
            sha256_file(POLICY_PATH),

        "selected_threshold_configuration":
            selected_configuration,

        "threshold_selection_status":
            selection_status,

        "threshold_constraints":
            constraints,

        "threshold_constraints_satisfied":
            selected["constraints_satisfied"],

        "fallback_review_required":
            feasible_count == 0,

        "threshold_grid_source":
            grid_source,

        "threshold_grid":
            grid,

        "threshold_configurations_evaluated":
            len(results),

        "feasible_threshold_configurations":
            feasible_count,

        "baseline_threshold_metrics":
            baseline,

        "optimized_threshold_metrics":
            selected,

        "asana_threshold_cache_path":
            relative(asana_output_path),

        "asana_threshold_cache_sha256":
            sha256_file(asana_output_path),

        "integrated_threshold_cache_path":
            relative(integrated_output_path),

        "integrated_threshold_cache_sha256":
            sha256_file(integrated_output_path),

        "protected_artifact_sha256":
            protected,

        "source_code_sha256":
            source_registry,

        "threshold_artifact_sha256":
            dict(output_registry),

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "additional_calibration_fits": 0,

        "additional_classifier_inference_batches": 0,

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "final_models_frozen": False,

        "clinical_safety_validated": False,

        "threshold_optimization_completed": True,

        "ready_for_phase_12_4": True
    })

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

    baseline_far = baseline[
        "correctness_false_acceptance_rate"
    ]

    selected_far = selected[
        "correctness_false_acceptance_rate"
    ]

    summary = {

        "phase": "12.3",

        "phase_name":
            "Confidence and Feature Threshold Optimization",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "asana_candidate_id": "SC001",

        "correctness_candidate_id": "CH001",

        "asana_validation_records":
            len(asana),

        "correctness_validation_records":
            len(integrated),

        "threshold_grid_source":
            grid_source,

        "threshold_configurations_evaluated":
            len(results),

        "feasible_configurations":
            feasible_count,

        "pareto_configurations":
            len(pareto),

        "selected_configuration":
            selected_configuration,

        "selection_status":
            selection_status,

        "optimization_constraints":
            constraints,

        "all_constraints_satisfied":
            selected["constraints_satisfied"],

        "fallback_review_required":
            feasible_count == 0,

        "baseline_false_acceptance_rate":
            baseline_far,

        "optimized_false_acceptance_rate":
            selected_far,

        "false_acceptance_reduction_percentage_points":
            100 * (
                baseline_far - selected_far
            ),

        "relative_false_acceptance_reduction":
            (
                (baseline_far - selected_far)
                / baseline_far
                if baseline_far > 0
                else 0.0
            ),

        "baseline_asana_accuracy":
            baseline["asana_accuracy"],

        "optimized_asana_accuracy":
            selected["asana_accuracy"],

        "optimized_asana_covered_accuracy":
            selected["asana_covered_accuracy"],

        "optimized_asana_coverage":
            selected["asana_coverage"],

        "baseline_correctness_accuracy":
            baseline["correctness_accuracy"],

        "optimized_correctness_accuracy":
            selected["correctness_accuracy"],

        "optimized_correctness_covered_accuracy":
            selected["correctness_covered_accuracy"],

        "optimized_correctness_coverage":
            selected["correctness_coverage"],

        "optimized_correctness_macro_f1":
            selected["correctness_macro_f1"],

        "optimized_wrong_recall":
            selected["correctness_wrong_recall"],

        "optimized_right_recall":
            selected["correctness_right_recall"],

        "optimized_covered_false_acceptance_rate":
            selected[
                "correctness_covered_false_acceptance_rate"
            ],

        "optimized_joint_accuracy":
            selected["joint_accuracy"],

        "optimized_joint_covered_accuracy":
            selected["joint_covered_accuracy"],

        "baseline_metrics":
            baseline,

        "optimized_metrics":
            selected,

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "additional_calibration_fits": 0,

        "additional_classifier_inference_batches": 0,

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

        "threshold_search_seconds":
            search_seconds,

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

        "optimized_cache_files_generated": 2,

        "json_files_generated": 3,

        "source_code_sha256":
            source_registry,

        "output_artifact_sha256":
            output_registry,

        "threshold_optimization_completed": True,

        "ready_for_phase_12_4": True
    }

    write_json(
        SUMMARY_PATH,
        summary
    )

    # --------------------------------------------------------
    # CONSOLE RESULTS
    # --------------------------------------------------------

    print("\nSELECTED THRESHOLD CONFIGURATION")

    print(
        json.dumps(
            json_safe(selected_configuration),
            indent=4
        )
    )

    print("\nBASELINE VS OPTIMIZED")

    print(
        improvement.round(6)
        .to_string(index=False)
    )

    print("\nOPTIMIZATION SUMMARY")

    for key, value in summary.items():

        if not isinstance(
            value,
            (dict, list)
        ):

            print(f"{key}: {value}")

    if feasible_count == 0:

        print(
            "\n[WARNING] Selected policy is provisional."
        )

        print(
            "Review unmet constraints before "
            "final model freezing."
        )

    print("\nPHASE 12.3 COMPLETED SUCCESSFULLY")
    print("READY FOR PHASE 12.4")
    print("=" * 70)


if __name__ == "__main__":
    main()
