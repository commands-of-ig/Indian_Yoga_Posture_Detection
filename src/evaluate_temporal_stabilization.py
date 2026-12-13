"""
Phase 12.9.6
Temporal stabilization evaluation.

Uses synthetic sequences and optional cached webcam
prediction replay. No additional classifier or
MediaPipe inference.
"""

import os

for variable in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import json
import hashlib
import time

from pathlib import Path

import numpy as np
import pandas as pd

from temporal_stabilization_engine import (
    TemporalStabilizationEngine,
    TemporalConfiguration,
    generate_configurations,
    run_temporal_tests,
    SUPPORTED_ASANAS,
    UNCERTAIN
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

PREVIOUS_DIR = (
    ROOT
    / "results/reports/refinement/correctness"
)

REPORT_DIR = (
    ROOT
    / "results/reports/refinement/temporal"
)

DATA_DIR = (
    ROOT
    / "data/model_refinement/temporal"
)

MODEL_DIR = ROOT / "models/refined"

WEBCAM_DIR = (
    ROOT
    / "results/reports/optimization/webcam"
)

for directory in [
    REPORT_DIR,
    DATA_DIR,
    MODEL_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

START = time.perf_counter()

MAXIMUM_REPLAY_SESSIONS = 2

MAXIMUM_FRAMES_PER_SESSION = 1500

checks = []

outputs = []


# ==========================================================
# 2. UTILITIES
# ==========================================================

def check(name, condition):

    passed = bool(condition)

    checks.append({
        "check": name,
        "passed": passed
    })

    print(
        f"[{'PASS' if passed else 'FAIL'}] {name}"
    )

    if not passed:

        raise RuntimeError(
            f"Integrity check failed: {name}"
        )


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def read_json(path):

    with open(
        path,
        encoding="utf-8-sig"
    ) as file:

        return json.load(file)


def save_json(path, content):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            content,
            file,
            indent=4,
            allow_nan=False
        )

    print("[SAVED]", path.name)

    return path


def save_csv(frame, path):

    frame.to_csv(
        path,
        index=False
    )

    outputs.append(path)

    print("[SAVED]", path.name)

    return path


def section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ==========================================================
# 3. PREVIOUS PHASE VERIFICATION
# ==========================================================

section("VERIFYING PHASE 12.9.5")

previous = read_json(
    PREVIOUS_DIR
    / "correctness_refinement_summary.json"
)

handover_path = (
    PREVIOUS_DIR
    / "temporal_stabilization_handover.json"
)

handover = read_json(handover_path)

check(
    "Previous correctness refinement completed",
    previous.get(
        "phase_12_9_5_completed"
    ) is True
)

check(
    "Temporal stabilization handover available",
    handover.get(
        "ready_for_phase_12_9_6"
    ) is True
)

check(
    "Handover integrity verified",
    sha256_file(handover_path)
    == previous["handover_sha256"]
)

check(
    "Previous phase excluded test refinement",
    previous.get(
        "test_records_used_for_refinement"
    ) == 0
)

protected = handover[
    "protected_artifact_sha256"
]

refinement_registry = handover[
    "refinement_artifact_sha256"
]

check(
    "Frozen artifact registry available",
    len(protected) >= 4
)

for relative, expected in protected.items():

    check(
        f"Frozen artifact verified: {relative}",
        sha256_file(ROOT / relative).lower()
        == expected.lower()
    )

for relative, expected in (
    refinement_registry.items()
):

    check(
        f"Refinement artifact verified: {relative}",
        sha256_file(ROOT / relative).lower()
        == expected.lower()
    )


# ==========================================================
# 4. SYNTHETIC ENGINE TESTS
# ==========================================================

section("RUNNING TEMPORAL UNIT TESTS")

unit_tests = run_temporal_tests()

check(
    "All temporal unit tests passed",
    len(unit_tests) == 13
)

save_csv(
    pd.DataFrame({
        "test": unit_tests,
        "passed": True
    }),
    REPORT_DIR / "temporal_unit_tests.csv"
)

configurations = generate_configurations()

check(
    "Exactly 12 temporal configurations",
    len(configurations) == 12
)


# ==========================================================
# 5. CONTROLLED SEQUENCE GENERATION
# ==========================================================

def generate_sequences(partition):

    rng = np.random.default_rng(
        42 if partition == "selection" else 137
    )

    first_asana = (
        "Tadasana"
        if partition == "selection"
        else "Bhujangasana"
    )

    second_asana = (
        "Kati Chakrasana"
        if partition == "selection"
        else "Marjariasana"
    )

    sequences = []

    def add_scenario(name, records):

        for index, row in enumerate(records):

            sequences.append({
                "partition": partition,

                "scenario": name,

                "frame_index": index,

                "timestamp": index * 0.10,

                **row
            })

    def frame(
        actual_asana=first_asana,
        actual_correctness="Right",
        predicted_asana=None,
        predicted_correctness=None,
        pose=True,
        quality=True,
        confidence=0.90
    ):

        return {
            "actual_asana": actual_asana,

            "actual_correctness":
                actual_correctness,

            "raw_asana": (
                predicted_asana
                if predicted_asana is not None
                else actual_asana
            ),

            "raw_correctness": (
                predicted_correctness
                if predicted_correctness is not None
                else actual_correctness
            ),

            "asana_confidence": confidence,

            "correctness_confidence": confidence,

            "pose_detected": pose,

            "quality_accepted": quality
        }

    # Scenario 1: Stable posture.

    add_scenario(
        "stable_posture",
        [frame() for _ in range(80)]
    )

    # Scenario 2: Isolated asana noise.

    records = []

    noise_indices = set(
        rng.choice(
            np.arange(8, 95),
            size=10,
            replace=False
        ).tolist()
    )

    for index in range(100):

        records.append(
            frame(
                predicted_asana=(
                    second_asana
                    if index in noise_indices
                    else first_asana
                ),

                confidence=(
                    0.65
                    if index in noise_indices
                    else 0.92
                )
            )
        )

    add_scenario(
        "isolated_asana_noise",
        records
    )

    # Scenario 3: Actual posture transition.

    records = []

    for index in range(100):

        asana = (
            first_asana
            if index < 50
            else second_asana
        )

        records.append(
            frame(actual_asana=asana)
        )

    add_scenario(
        "genuine_asana_transition",
        records
    )

    # Scenario 4: Isolated false Right predictions.

    records = []

    noise_indices = set(
        rng.choice(
            np.arange(8, 95),
            size=12,
            replace=False
        ).tolist()
    )

    for index in range(100):

        records.append(
            frame(
                actual_correctness="Wrong",

                predicted_correctness=(
                    "Right"
                    if index in noise_indices
                    else "Wrong"
                )
            )
        )

    add_scenario(
        "false_right_noise",
        records
    )

    # Scenario 5: Right to Wrong transition.

    add_scenario(
        "correctness_transition",
        [
            frame(
                actual_correctness=(
                    "Right"
                    if index < 50
                    else "Wrong"
                )
            )
            for index in range(100)
        ]
    )

    # Scenario 6: Pose disappearance.

    records = []

    for index in range(90):

        detected = not (
            30 <= index < 45
        )

        records.append(
            frame(
                actual_asana=(
                    first_asana
                    if detected
                    else UNCERTAIN
                ),

                actual_correctness=(
                    "Right"
                    if detected
                    else UNCERTAIN
                ),

                predicted_asana=(
                    first_asana
                    if detected
                    else UNCERTAIN
                ),

                predicted_correctness=(
                    "Right"
                    if detected
                    else UNCERTAIN
                ),

                pose=detected
            )
        )

    add_scenario(
        "pose_loss_and_recovery",
        records
    )

    # Scenario 7: Rejected input quality.

    add_scenario(
        "input_quality_rejection",
        [
            frame(
                quality=not (
                    25 <= index < 40
                )
            )
            for index in range(80)
        ]
    )

    # Scenario 8: Unsupported correctness.

    add_scenario(
        "reference_only_asana",
        [
            frame(
                actual_asana="Sarvangasana",

                actual_correctness=UNCERTAIN,

                predicted_correctness="Right"
            )
            for _ in range(50)
        ]
    )

    # Scenario 9: Explicit uncertainty.

    add_scenario(
        "uncertain_predictions",
        [
            frame(
                predicted_correctness=(
                    UNCERTAIN
                    if index % 7 == 0
                    else "Right"
                )
            )
            for index in range(80)
        ]
    )

    return pd.DataFrame(sequences)


selection = generate_sequences("selection")

assessment = generate_sequences("assessment")

synthetic = pd.concat(
    [selection, assessment],
    ignore_index=True
)

save_csv(
    synthetic,
    DATA_DIR
    / "controlled_temporal_sequences.csv"
)

print(
    "Synthetic selection frames:",
    len(selection)
)

print(
    "Synthetic assessment frames:",
    len(assessment)
)


# ==========================================================
# 6. BASELINE AND TEMPORAL REPLAY
# ==========================================================

def replay(frame, configuration=None):

    engine = (
        TemporalStabilizationEngine(configuration)
        if configuration is not None
        else None
    )

    records = []

    for scenario, sequence in frame.groupby(
        "scenario",
        sort=False
    ):

        if engine is not None:

            engine.reset()

        sequence = sequence.sort_values(
            "frame_index"
        )

        for row in sequence.to_dict(
            orient="records"
        ):

            started = time.perf_counter_ns()

            if engine is None:

                asana = row["raw_asana"]

                correctness = row["raw_correctness"]

                if (
                    not row["pose_detected"]

                    or not row["quality_accepted"]
                ):

                    asana = UNCERTAIN

                    correctness = UNCERTAIN

                if asana not in SUPPORTED_ASANAS:

                    correctness = UNCERTAIN

                result = {
                    "stabilized_asana": asana,

                    "stabilized_correctness":
                        correctness,

                    "asana_vote_share": np.nan,

                    "correctness_vote_share":
                        np.nan,

                    "status": "baseline"
                }

            else:

                result = engine.update(
                    pose_detected=(
                        row["pose_detected"]
                    ),

                    asana=row["raw_asana"],

                    asana_confidence=(
                        row["asana_confidence"]
                    ),

                    correctness=(
                        row["raw_correctness"]
                    ),

                    correctness_confidence=(
                        row["correctness_confidence"]
                    ),

                    quality_accepted=(
                        row["quality_accepted"]
                    ),

                    timestamp=row["timestamp"]
                )

            overhead = (
                time.perf_counter_ns() - started
            ) / 1e6

            records.append({
                **row,

                **result,

                "configuration_id": (
                    configuration.configuration_id
                    if configuration is not None
                    else "BASELINE"
                ),

                "temporal_processing_ms": overhead
            })

    return pd.DataFrame(records)


# ==========================================================
# 7. METRIC COMPUTATION
# ==========================================================

def count_switches(frame, column):

    switches = 0

    opportunities = 0

    for _, sequence in frame.groupby(
        "scenario",
        sort=False
    ):

        sequence = sequence.sort_values(
            "frame_index"
        )

        values = sequence[column].to_numpy()

        if len(values) < 2:

            continue

        valid = (
            (values[1:] != UNCERTAIN)

            & (values[:-1] != UNCERTAIN)
        )

        switches += int(
            (
                valid
                & (values[1:] != values[:-1])
            ).sum()
        )

        opportunities += int(valid.sum())

    return switches, opportunities


def transition_delay(frame):

    delays = []

    scenario = frame[
        frame["scenario"].eq(
            "genuine_asana_transition"
        )
    ]

    if scenario.empty:

        return None

    scenario = scenario.sort_values(
        "frame_index"
    ).reset_index(drop=True)

    actual = scenario[
        "actual_asana"
    ].to_numpy()

    predicted = scenario[
        "stabilized_asana"
    ].to_numpy()

    for index in range(1, len(scenario)):

        if actual[index] == actual[index - 1]:

            continue

        matched = np.flatnonzero(
            predicted[index:] == actual[index]
        )

        if len(matched):

            delays.append(int(matched[0]))

        else:

            delays.append(
                len(scenario) - index
            )

    return (
        float(np.mean(delays))
        if delays
        else None
    )


def calculate_metrics(frame, labeled=True):

    asana = frame[
        "stabilized_asana"
    ]

    correctness = frame[
        "stabilized_correctness"
    ]

    asana_covered = asana.ne(UNCERTAIN)

    correctness_covered = correctness.isin(
        ["Right", "Wrong"]
    )

    blocked = (
        ~frame["pose_detected"]

        | ~frame["quality_accepted"]
    )

    switches, opportunities = count_switches(
        frame,
        "stabilized_asana"
    )

    correctness_switches, correctness_pairs = (
        count_switches(
            frame,
            "stabilized_correctness"
        )
    )

    metrics = {
        "frames": int(len(frame)),

        "asana_coverage": float(
            asana_covered.mean()
        ),

        "correctness_coverage": float(
            correctness_covered.mean()
        ),

        "asana_switches": switches,

        "asana_covered_adjacent_pairs":
            opportunities,

        "asana_switch_rate": (
            switches / opportunities
            if opportunities
            else None
        ),

        "correctness_switches":
            correctness_switches,

        "correctness_covered_adjacent_pairs":
            correctness_pairs,

        "correctness_switch_rate": (
            correctness_switches / correctness_pairs
            if correctness_pairs
            else None
        ),

        "blocked_input_prediction_violations":
            int(
                (
                    blocked

                    & (
                        asana_covered
                        | correctness_covered
                    )
                ).sum()
            ),

        "new_right_violations": int(
            (
                correctness.eq("Right")

                & frame["raw_correctness"].ne(
                    "Right"
                )
            ).sum()
        ),

        "stale_asana_violations": int(
            (
                asana_covered

                & asana.ne(frame["raw_asana"])
            ).sum()
        ),

        "mean_temporal_processing_ms": float(
            frame["temporal_processing_ms"].mean()
        ),

        "p95_temporal_processing_ms": float(
            frame["temporal_processing_ms"]
            .quantile(0.95)
        )
    }

    if labeled:

        valid_asana = (
            frame["actual_asana"].ne(UNCERTAIN)

            & ~blocked
        )

        valid_correctness = (
            frame["actual_correctness"].isin(
                ["Right", "Wrong"]
            )

            & ~blocked
        )

        wrong = (
            valid_correctness

            & frame["actual_correctness"].eq(
                "Wrong"
            )
        )

        right = (
            valid_correctness

            & frame["actual_correctness"].eq(
                "Right"
            )
        )

        false_acceptance = (
            wrong & correctness.eq("Right")
        )

        metrics.update({
            "asana_accuracy": float(
                asana[valid_asana]
                .eq(
                    frame.loc[
                        valid_asana,
                        "actual_asana"
                    ]
                ).mean()
            ) if valid_asana.any() else None,

            "correctness_accuracy": float(
                correctness[valid_correctness]
                .eq(
                    frame.loc[
                        valid_correctness,
                        "actual_correctness"
                    ]
                ).mean()
            ) if valid_correctness.any() else None,

            "false_acceptance_records": int(
                false_acceptance.sum()
            ),

            "false_acceptance_rate": (
                float(
                    false_acceptance.sum()
                    / wrong.sum()
                )
                if wrong.any()
                else None
            ),

            "right_recall": (
                float(
                    (
                        right
                        & correctness.eq("Right")
                    ).sum() / right.sum()
                )
                if right.any()
                else None
            ),

            "wrong_recall": (
                float(
                    (
                        wrong
                        & correctness.eq("Wrong")
                    ).sum() / wrong.sum()
                )
                if wrong.any()
                else None
            ),

            "transition_delay_frames":
                transition_delay(frame)
        })

    return metrics


# ==========================================================
# 8. CONFIGURATION SELECTION
# ==========================================================

section("EVALUATING 12 TEMPORAL CONFIGURATIONS")

baseline_selection = replay(selection)

baseline_metrics = calculate_metrics(
    baseline_selection
)

grid_records = []

for configuration in configurations:

    result = replay(
        selection,
        configuration
    )

    metrics = calculate_metrics(result)

    feasible = (
        metrics[
            "blocked_input_prediction_violations"
        ] == 0

        and metrics["new_right_violations"] == 0

        and metrics["stale_asana_violations"] == 0

        and metrics["asana_coverage"]
        >= baseline_metrics["asana_coverage"]
        - 0.15

        and metrics["correctness_coverage"]
        >= baseline_metrics["correctness_coverage"]
        - 0.20

        and metrics["transition_delay_frames"] <= 5

        and metrics["false_acceptance_rate"]
        <= baseline_metrics["false_acceptance_rate"]
    )

    grid_records.append({
        **configuration.to_dict(),

        **metrics,

        "feasible": bool(feasible)
    })

    print(
        configuration.configuration_id,

        "| Window:",
        configuration.window_size,

        "| FAR:",
        round(
            metrics["false_acceptance_rate"],
            4
        ),

        "| Feasible:",
        feasible
    )

grid = pd.DataFrame(grid_records)

save_csv(
    grid,
    REPORT_DIR
    / "temporal_configuration_grid.csv"
)

feasible = grid[
    grid["feasible"]
].copy()

if feasible.empty:

    selected_configuration = None

    print(
        "[INFO] No feasible temporal candidate."
    )

else:

    ranked = feasible.sort_values(
        [
            "false_acceptance_rate",
            "asana_accuracy",
            "correctness_accuracy",
            "transition_delay_frames",
            "window_size",
            "configuration_id"
        ],
        ascending=[
            True,
            False,
            False,
            True,
            True,
            True
        ]
    )

    selected_id = ranked.iloc[0][
        "configuration_id"
    ]

    selected_configuration = next(
        configuration

        for configuration in configurations

        if configuration.configuration_id
        == selected_id
    )

    print(
        "Selected configuration:",
        selected_configuration.to_dict()
    )


# ==========================================================
# 9. SEPARATE SYNTHETIC ASSESSMENT
# ==========================================================

section("ASSESSING SELECTED CONFIGURATION")

baseline_assessment = replay(assessment)

selected_assessment = replay(
    assessment,
    selected_configuration
)

base_metrics = calculate_metrics(
    baseline_assessment
)

selected_metrics = calculate_metrics(
    selected_assessment
)

comparison = pd.DataFrame([
    {
        "method": "baseline",
        **base_metrics
    },
    {
        "method": "stabilized",
        **selected_metrics
    }
])

save_csv(
    comparison,
    REPORT_DIR
    / "synthetic_temporal_comparison.csv"
)

save_csv(
    pd.concat(
        [
            baseline_assessment.assign(
                method="baseline"
            ),

            selected_assessment.assign(
                method="stabilized"
            )
        ],
        ignore_index=True
    ),
    DATA_DIR
    / "synthetic_temporal_assessment.csv"
)

scenario_records = []

for method, evaluated in [
    ("baseline", baseline_assessment),

    ("stabilized", selected_assessment)
]:

    for scenario, subset in evaluated.groupby(
        "scenario"
    ):

        scenario_records.append({
            "method": method,

            "scenario": scenario,

            **calculate_metrics(subset)
        })

save_csv(
    pd.DataFrame(scenario_records),
    REPORT_DIR
    / "temporal_scenario_comparison.csv"
)

criteria = {
    "candidate_available": (
        selected_configuration is not None
    ),

    "no_blocked_input_violations": (
        selected_metrics[
            "blocked_input_prediction_violations"
        ] == 0
    ),

    "no_new_right_violations": (
        selected_metrics[
            "new_right_violations"
        ] == 0
    ),

    "no_stale_asana_violations": (
        selected_metrics[
            "stale_asana_violations"
        ] == 0
    ),

    "false_acceptance_not_increased": (
        selected_metrics["false_acceptance_rate"]
        <= base_metrics["false_acceptance_rate"]
    ),

    "asana_coverage_retention": (
        selected_metrics["asana_coverage"]
        >= base_metrics["asana_coverage"] - 0.15
    ),

    "correctness_coverage_retention": (
        selected_metrics["correctness_coverage"]
        >= base_metrics["correctness_coverage"]
        - 0.20
    ),

    "transition_delay_within_five_frames": (
        selected_metrics["transition_delay_frames"]
        <= 5
    ),

    "synthetic_benefit_observed": (
        selected_metrics["false_acceptance_rate"]
        < base_metrics["false_acceptance_rate"]

        or selected_metrics["asana_accuracy"]
        > base_metrics["asana_accuracy"]
    )
}

synthetic_candidate_accepted = all(
    criteria.values()
)

save_csv(
    pd.DataFrame([
        {
            "criterion": name,
            "passed": bool(passed)
        }

        for name, passed in criteria.items()
    ]),
    REPORT_DIR
    / "temporal_acceptance_criteria.csv"
)


# ==========================================================
# 10. OPTIONAL REAL WEBCAM CACHE REPLAY
# ==========================================================

section("SEARCHING EXISTING WEBCAM SESSIONS")

replay_reports = []

replay_records = []

replay_source_registry = {}

skipped_sessions = []

replayed_sessions = 0

required_columns = {
    "frame_index",
    "elapsed_seconds",
    "pose_detected",
    "optimized_asana",
    "optimized_asana_confidence",
    "optimized_correctness",
    "optimized_correctness_confidence"
}


def parse_boolean(series):

    normalized = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "1.0": True,
        "0.0": False
    }

    parsed = normalized.map(mapping)

    if parsed.isna().any():

        raise ValueError(
            "Invalid boolean values"
        )

    return parsed.astype(bool)


def prepare_webcam_cache(path):

    summary_path = (
        path.parent
        / "optimized_testing_summary.json"
    )

    if not summary_path.exists():

        raise ValueError(
            "Session metadata unavailable"
        )

    metadata = read_json(summary_path)

    mode = metadata.get(
        "mode",
        metadata.get(
            "testing_mode",
            metadata.get("session_mode")
        )
    )

    if str(mode).lower() != "webcam":

        raise ValueError(
            "Session not explicitly identified "
            "as webcam"
        )

    # Require explicit development provenance.
    # Never assume that a webcam file is eligible
    # for refinement simply from its filename.

    provenance = metadata.get(
        "data_provenance"
    )

    if provenance not in (
        "live_development_webcam",
        "development_webcam"
    ):

        raise ValueError(
            "Development webcam provenance "
            "not explicitly verified"
        )

    frame = pd.read_csv(
        path,
        low_memory=False
    )

    if not required_columns.issubset(
        frame.columns
    ):

        raise ValueError(
            "Required prediction columns missing"
        )

    if frame["frame_index"].duplicated().any():

        raise ValueError(
            "Duplicate frame identifiers"
        )

    frame = frame.sort_values(
        "frame_index"
    ).head(
        MAXIMUM_FRAMES_PER_SESSION
    ).copy()

    if len(frame) < 30:

        raise ValueError(
            "Insufficient consecutive frames"
        )

    timestamp = pd.to_numeric(
        frame["elapsed_seconds"],
        errors="raise"
    )

    if (
        not np.isfinite(timestamp).all()

        or not timestamp.is_monotonic_increasing
    ):

        raise ValueError(
            "Invalid frame timestamps"
        )

    pose = parse_boolean(
        frame["pose_detected"]
    )

    raw_asana = (
        frame["optimized_asana"]
        .fillna(UNCERTAIN)
        .replace("Unavailable", UNCERTAIN)
    )

    raw_correctness = (
        frame["optimized_correctness"]
        .fillna(UNCERTAIN)
        .replace("Unavailable", UNCERTAIN)
    )

    asana_confidence = pd.to_numeric(
        frame["optimized_asana_confidence"],
        errors="raise"
    ).fillna(0.0)

    correctness_confidence = pd.to_numeric(
        frame["optimized_correctness_confidence"],
        errors="raise"
    ).fillna(0.0)

    if not (
        asana_confidence.between(0, 1).all()

        and correctness_confidence
        .between(0, 1).all()
    ):

        raise ValueError(
            "Invalid cached confidence values"
        )

    if "quality_accepted" in frame.columns:

        quality = parse_boolean(
            frame["quality_accepted"]
        )

    else:

        # Replay of historical V1 predictions only.
        # V2 quality gating is not reconstructed.

        quality = pd.Series(
            True,
            index=frame.index
        )

    return pd.DataFrame({
        "scenario": path.parent.name,

        "frame_index": frame["frame_index"],

        "timestamp": timestamp,

        "raw_asana": raw_asana,

        "raw_correctness": raw_correctness,

        "asana_confidence": asana_confidence,

        "correctness_confidence":
            correctness_confidence,

        "pose_detected": pose,

        "quality_accepted": quality
    })


if (
    WEBCAM_DIR.exists()

    and synthetic_candidate_accepted
):

    candidates = sorted(
        WEBCAM_DIR.rglob(
            "comparative_predictions.csv"
        ),
        key=lambda path: path.parent.name,
        reverse=True
    )

    for path in candidates:

        if replayed_sessions >= (
            MAXIMUM_REPLAY_SESSIONS
        ):

            break

        try:

            webcam = prepare_webcam_cache(path)

        except (
            ValueError,
            KeyError,
            TypeError,
            OSError
        ) as error:

            skipped_sessions.append({
                "session": path.parent.name,

                "reason": str(error)
            })

            continue

        replay_source_registry[
            path.relative_to(ROOT).as_posix()
        ] = sha256_file(path)

        for method, configuration in [
            ("baseline", None),

            (
                "stabilized",
                selected_configuration
            )
        ]:

            result = replay(
                webcam,
                configuration
            )

            replay_reports.append({
                "session": path.parent.name,

                "method": method,

                **calculate_metrics(
                    result,
                    labeled=False
                )
            })

            replay_records.append(
                result.assign(method=method)
            )

        replayed_sessions += 1

        print(
            "[PASS] Replayed webcam session:",
            path.parent.name
        )


if replay_reports:

    replay_comparison = pd.DataFrame(
        replay_reports
    )

    save_csv(
        replay_comparison,
        REPORT_DIR
        / "webcam_temporal_comparison.csv"
    )

    save_csv(
        pd.concat(
            replay_records,
            ignore_index=True
        ),
        DATA_DIR
        / "webcam_temporal_replay.csv"
    )

else:

    print(
        "[INFO] No verified eligible webcam "
        "sessions replayed."
    )

    print(
        "[INFO] Real webcam evaluation "
        "remains pending."
    )

save_csv(
    pd.DataFrame(
        skipped_sessions,
        columns=["session", "reason"]
    ),
    REPORT_DIR
    / "skipped_webcam_sessions.csv"
)


# ==========================================================
# 11. COMPUTATIONAL BENCHMARK
# ==========================================================

section("MEASURING TEMPORAL OVERHEAD")

benchmark_configuration = (
    selected_configuration
    or TemporalConfiguration()
)

engine = TemporalStabilizationEngine(
    benchmark_configuration
)

timings = []

# Small warm-up.

for _ in range(50):

    engine.update(
        True,
        "Tadasana",
        0.95,
        "Right",
        0.90
    )

# Only 2000 lightweight queue updates.

for index in range(2000):

    start = time.perf_counter_ns()

    engine.update(
        True,

        (
            "Tadasana"
            if index % 50 != 0
            else "Kati Chakrasana"
        ),

        0.90,

        (
            "Right"
            if index % 20 != 0
            else "Wrong"
        ),

        0.85
    )

    timings.append(
        (
            time.perf_counter_ns() - start
        ) / 1e6
    )

timings = np.asarray(timings)

benchmark = {
    "updates": int(len(timings)),

    "mean_ms": float(timings.mean()),

    "median_ms": float(
        np.median(timings)
    ),

    "p95_ms": float(
        np.percentile(timings, 95)
    ),

    "p99_ms": float(
        np.percentile(timings, 99)
    ),

    "maximum_ms": float(timings.max()),

    "updates_per_second": float(
        1000 / timings.mean()
    ),

    "window_size": (
        benchmark_configuration.window_size
    )
}

save_csv(
    pd.DataFrame([benchmark]),
    REPORT_DIR
    / "temporal_computational_benchmark.csv"
)

save_csv(
    pd.DataFrame({
        "update": np.arange(len(timings)),

        "processing_ms": timings
    }),
    DATA_DIR
    / "temporal_benchmark_timings.csv"
)


# ==========================================================
# 12. FINAL INTEGRITY
# ==========================================================

section("VERIFYING FINAL INTEGRITY")

check(
    "Synthetic pose-loss protection",
    selected_metrics[
        "blocked_input_prediction_violations"
    ] == 0
)

check(
    "Synthetic Right preservation restrictions",
    selected_metrics[
        "new_right_violations"
    ] == 0
)

check(
    "Synthetic stale-asana protection",
    selected_metrics[
        "stale_asana_violations"
    ] == 0
)

for relative, expected in protected.items():

    check(
        f"Frozen artifact unchanged: {relative}",
        sha256_file(ROOT / relative).lower()
        == expected.lower()
    )

for relative, expected in (
    refinement_registry.items()
):

    check(
        f"Refinement artifact unchanged: {relative}",
        sha256_file(ROOT / relative).lower()
        == expected.lower()
    )

for relative, expected in (
    replay_source_registry.items()
):

    check(
        f"Replay source unchanged: {relative}",
        sha256_file(ROOT / relative) == expected
    )

integrity = pd.DataFrame(checks)

save_csv(
    integrity,
    REPORT_DIR
    / "temporal_integrity_checks.csv"
)


# ==========================================================
# 13. PROVISIONAL TEMPORAL POLICY
# ==========================================================

policy = {
    "artifact_version": "2.0-provisional",

    "source_phase": "12.9.6",

    "selected_configuration": (
        selected_configuration.to_dict()
        if selected_configuration is not None
        else None
    ),

    "synthetic_candidate_accepted":
        synthetic_candidate_accepted,

    "enabled_for_experimental_testing": (
        synthetic_candidate_accepted
    ),

    "enabled_for_final_deployment": False,

    "reset_on_pose_loss": True,

    "reset_on_quality_rejection": True,

    "reset_on_asana_uncertainty": True,

    "reset_on_session_change": True,

    "preserve_current_correctness_uncertainty":
        True,

    "allow_historical_right_override": False,

    "allow_stale_asana_prediction": False,

    "supported_correctness_asanas": list(
        SUPPORTED_ASANAS
    ),

    "previous_correctness_policy_sha256":
        handover[
            "correctness_refinement_policy_sha256"
        ],

    "real_webcam_sessions_replayed":
        replayed_sessions,

    "real_temporal_accuracy_validated": False,

    "full_refined_pipeline_replay_completed":
        False,

    "clinical_safety_validated": False,

    "acceptance_criteria": criteria
}

policy_path = save_json(
    MODEL_DIR
    / "provisional_temporal_stabilization_policy.json",
    policy
)

outputs.append(policy_path)


# ==========================================================
# 14. ARTIFACT REGISTRY
# ==========================================================

registry = {
    path.relative_to(ROOT).as_posix():
        sha256_file(path)

    for path in outputs
}


# ==========================================================
# 15. NEXT PHASE HANDOVER
# ==========================================================

next_handover = {
    "source_phase": "12.9.6",

    "destination_phase": "12.9.7",

    "destination_task": (
        "comparative_validation_and_refined_model_freezing"
    ),

    "temporal_policy_path": (
        policy_path.relative_to(ROOT).as_posix()
    ),

    "temporal_policy_sha256": sha256_file(
        policy_path
    ),

    "synthetic_candidate_accepted":
        synthetic_candidate_accepted,

    "real_webcam_sessions_replayed":
        replayed_sessions,

    "require_real_temporal_validation": True,

    "require_full_pipeline_inference_parity": True,

    "require_refined_pipeline_comparison": True,

    "require_independent_subject_evaluation": True,

    "allow_classifier_retraining": False,

    "allow_frozen_model_modification": False,

    "allow_test_records_for_refinement": False,

    "maximum_threads": 2,

    "protected_artifact_sha256": protected,

    "previous_refinement_artifact_sha256":
        refinement_registry,

    "temporal_artifact_sha256": registry,

    "deployment_approved": False,

    "clinical_safety_validated": False,

    "ready_for_phase_12_9_7": True
}

next_handover_path = save_json(
    REPORT_DIR
    / "refined_model_freezing_handover.json",
    next_handover
)


# ==========================================================
# 16. FINAL SUMMARY
# ==========================================================

summary = {
    "phase": "12.9.6",

    "phase_name": (
        "Lightweight Temporal Prediction Stabilization"
    ),

    "synthetic_unit_tests_passed": len(
        unit_tests
    ),

    "temporal_configurations_evaluated": len(
        configurations
    ),

    "feasible_configurations": int(
        grid["feasible"].sum()
    ),

    "synthetic_selection_frames": int(
        len(selection)
    ),

    "synthetic_assessment_frames": int(
        len(assessment)
    ),

    "selected_configuration": (
        selected_configuration.to_dict()
        if selected_configuration is not None
        else None
    ),

    "synthetic_baseline_metrics": base_metrics,

    "synthetic_stabilized_metrics":
        selected_metrics,

    "synthetic_candidate_accepted":
        synthetic_candidate_accepted,

    "synthetic_false_acceptance_reduction": (
        base_metrics["false_acceptance_rate"]

        - selected_metrics["false_acceptance_rate"]
    ),

    "synthetic_asana_coverage_loss": (
        base_metrics["asana_coverage"]

        - selected_metrics["asana_coverage"]
    ),

    "synthetic_correctness_coverage_loss": (
        base_metrics["correctness_coverage"]

        - selected_metrics["correctness_coverage"]
    ),

    "real_webcam_sessions_replayed":
        replayed_sessions,

    "skipped_webcam_sessions": len(
        skipped_sessions
    ),

    "real_temporal_accuracy_validated": False,

    "full_refined_pipeline_replay_completed":
        False,

    "computational_benchmark": benchmark,

    "additional_classifier_fits": 0,

    "additional_calibration_fits": 0,

    "additional_classifier_inference_calls": 0,

    "additional_mediapipe_inference_calls": 0,

    "test_records_used_for_refinement": 0,

    "maximum_threads": 2,

    "frozen_deployment_artifacts_unchanged": True,

    "temporal_policy_deployed": False,

    "independent_subject_evaluation_completed":
        False,

    "clinical_safety_validated": False,

    "integrity_checks_total": int(
        len(integrity)
    ),

    "integrity_checks_passed": int(
        integrity["passed"].sum()
    ),

    "protected_artifact_sha256": protected,

    "output_artifact_sha256": registry,

    "replay_source_sha256":
        replay_source_registry,

    "source_code_sha256": {
        "src/temporal_stabilization_engine.py":
            sha256_file(
                ROOT
                / "src/temporal_stabilization_engine.py"
            ),

        "src/evaluate_temporal_stabilization.py":
            sha256_file(Path(__file__))
    },

    "handover_sha256": sha256_file(
        next_handover_path
    ),

    "wall_time_seconds": float(
        time.perf_counter() - START
    ),

    "phase_12_9_6_completed": True,

    "ready_for_phase_12_9_7": True
}

save_json(
    REPORT_DIR
    / "temporal_stabilization_summary.json",
    summary
)

section("PHASE 12.9.6 COMPLETED")

print(
    comparison.to_string(index=False)
)

print(
    "Synthetic candidate accepted:",
    synthetic_candidate_accepted
)

print(
    "Webcam sessions replayed:",
    replayed_sessions
)

print(
    "Mean temporal overhead:",
    round(benchmark["mean_ms"], 6),
    "ms"
)

print(
    "P95 temporal overhead:",
    round(benchmark["p95_ms"], 6),
    "ms"
)

print("Additional classifier fits: 0")

print("Additional MediaPipe calls: 0")

print("Test records used: 0")

print(
    "Execution time:",
    round(summary["wall_time_seconds"], 2),
    "seconds"
)

print("[PASS] Ready for Phase 12.9.7")