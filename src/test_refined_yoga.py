"""
Phase 12.9.8
Baseline retesting and paired identity control.
"""

import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
):
    os.environ[variable] = "2"

import sys
import argparse
import subprocess
import time

from pathlib import Path

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from refined_model_registry import (
    ROOT,
    RefinedModelRegistry,
    sha256_file,
    read_json,
    write_json,
    verify_registry
)


REPORT_DIR = (
    ROOT
    / "results/reports/refinement/final_testing"
)

PREVIOUS_DIR = (
    ROOT
    / "results/reports/refinement/completion"
)

BASELINE_DIR = (
    ROOT
    / "results/reports/optimization/webcam"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def verify_prerequisites():

    summary = read_json(
        PREVIOUS_DIR
        / "model_refinement_completion_summary.json"
    )

    handover_path = (
        PREVIOUS_DIR
        / "final_refined_testing_handover.json"
    )

    handover = read_json(handover_path)

    if not summary.get(
        "phase_12_9_7_completed"
    ):

        raise RuntimeError(
            "Phase 12.9.7 incomplete"
        )

    if not handover.get(
        "ready_for_phase_12_9_8"
    ):

        raise RuntimeError(
            "Phase 12.9.8 handover unavailable"
        )

    if sha256_file(handover_path) != (
        summary["handover_sha256"]
    ):

        raise RuntimeError(
            "Handover integrity failed"
        )

    verify_registry(
        handover["protected_artifact_sha256"]
    )

    manifest = (
        ROOT
        / handover["refined_manifest_path"]
    )

    if sha256_file(manifest) != (
        handover["refined_manifest_sha256"]
    ):

        raise RuntimeError(
            "Refined manifest hash mismatch"
        )

    registry = RefinedModelRegistry(
        verify_integrity=True
    )

    print(
        "[PASS] Previous phase and artifacts verified"
    )

    return registry, handover


def parse_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "image",
            "folder",
            "webcam",
            "video"
        ],
        required=True
    )

    parser.add_argument(
        "--source",
        default=None
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0
    )

    parser.add_argument(
        "--width",
        type=int,
        default=640
    )

    parser.add_argument(
        "--height",
        type=int,
        default=480
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=30
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=2
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=120
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=60
    )

    parser.add_argument(
        "--expected-asana",
        default=None
    )

    parser.add_argument(
        "--expected-correctness",
        choices=["Right", "Wrong"],
        default=None
    )

    parser.add_argument(
        "--labels",
        default=None
    )

    parser.add_argument(
        "--no-display",
        action="store_true"
    )

    return parser.parse_args()


def run_baseline(args):

    existing = set(
        BASELINE_DIR.glob(
            "*/comparative_predictions.csv"
        )
    )

    command = [
        sys.executable,

        "-u",

        str(
            ROOT / "src/test_optimized_yoga.py"
        ),

        "--mode", args.mode,

        "--width", str(args.width),

        "--height", str(args.height),

        "--fps", str(args.fps),

        "--stride", str(args.stride),

        "--limit", str(args.limit)
    ]

    if args.mode == "webcam":

        command.extend([
            "--camera", str(args.camera),

            "--duration", str(args.duration)
        ])

    else:

        if not args.source:

            raise ValueError(
                "--source is required"
            )

        source = Path(args.source)

        if not source.exists():

            raise FileNotFoundError(source)

        command.extend([
            "--source", str(source)
        ])

    if args.expected_asana:

        command.extend([
            "--expected-asana",

            args.expected_asana
        ])

    if args.expected_correctness:

        command.extend([
            "--expected-correctness",

            args.expected_correctness
        ])

    if args.labels:

        if args.mode != "folder":

            raise ValueError(
                "--labels requires folder mode"
            )

        command.extend([
            "--labels", args.labels
        ])

    if args.no_display:

        command.append("--no-display")

    print(
        "[INFO] Starting existing optimized application"
    )

    subprocess.run(
        command,

        cwd=ROOT,

        check=True
    )

    current = set(
        BASELINE_DIR.glob(
            "*/comparative_predictions.csv"
        )
    )

    new_sessions = sorted(
        current - existing
    )

    if len(new_sessions) != 1:

        raise RuntimeError(
            "Expected exactly one new baseline session; "
            f"found {len(new_sessions)}"
        )

    return new_sessions[0]


def construct_identity_control(frame):

    required = [
        "optimized_asana",

        "optimized_correctness",

        "optimized_asana_confidence",

        "optimized_correctness_confidence",

        "available_features",

        "pose_detected"
    ]

    missing = [
        column for column in required
        if column not in frame.columns
    ]

    if missing:

        raise RuntimeError(
            f"Missing baseline columns: {missing}"
        )

    result = frame.copy()

    mapping = {
        "asana": "optimized_asana",

        "correctness":
            "optimized_correctness",

        "asana_confidence":
            "optimized_asana_confidence",

        "correctness_confidence":
            "optimized_correctness_confidence"
    }

    for name, source in mapping.items():

        result["v1_" + name] = frame[source]

        result["v2_control_" + name] = frame[source]

    result["asana_changed"] = False

    result["correctness_changed"] = False

    result["active_refinement_count"] = 0

    result["comparison_type"] = (
        "identity_control_not_active_refinement"
    )

    return result


def rate(numerator, denominator):

    return (
        float(numerator / denominator)

        if denominator > 0

        else None
    )


def evaluate(frame, prefix):

    asana = frame[
        prefix + "_asana"
    ].fillna("Uncertain")

    correctness = frame[
        prefix + "_correctness"
    ].fillna("Unavailable")

    asana_covered = ~asana.isin([
        "Uncertain",

        "Unavailable",

        "Unknown",

        ""
    ])

    correctness_covered = correctness.isin([
        "Right",

        "Wrong"
    ])

    metrics = {
        "records": len(frame),

        "asana_coverage": rate(
            asana_covered.sum(),
            len(frame)
        ),

        "correctness_coverage": rate(
            correctness_covered.sum(),
            len(frame)
        ),

        "asana_accuracy": None,

        "correctness_accuracy": None,

        "joint_accuracy": None,

        "false_acceptance_rate": None,

        "asana_labeled_records": 0,

        "correctness_labeled_records": 0,

        "actual_wrong_records": 0
    }

    actual_asana = frame.get(
        "actual_asana",

        pd.Series(
            "",
            index=frame.index
        )
    ).fillna("").astype(str).str.strip()

    actual_correctness = frame.get(
        "actual_correctness",

        pd.Series(
            "",
            index=frame.index
        )
    ).fillna("").astype(str).str.strip()

    valid_asana = ~actual_asana.isin([
        "",
        "Unknown",
        "Uncertain",
        "Unavailable"
    ])

    valid_correctness = (
        actual_correctness.isin([
            "Right",
            "Wrong"
        ])
    )

    wrong = actual_correctness.eq(
        "Wrong"
    )

    joint = (
        valid_asana
        & valid_correctness
    )

    metrics.update({
        "asana_labeled_records":
            int(valid_asana.sum()),

        "correctness_labeled_records":
            int(valid_correctness.sum()),

        "actual_wrong_records":
            int(wrong.sum()),

        "asana_accuracy": rate(
            (
                asana.eq(actual_asana)
                & valid_asana
            ).sum(),

            valid_asana.sum()
        ),

        "correctness_accuracy": rate(
            (
                correctness.eq(actual_correctness)
                & valid_correctness
            ).sum(),

            valid_correctness.sum()
        ),

        "joint_accuracy": rate(
            (
                asana.eq(actual_asana)

                & correctness.eq(
                    actual_correctness
                )

                & joint
            ).sum(),

            joint.sum()
        ),

        "false_acceptance_rate": rate(
            (
                wrong
                & correctness.eq("Right")
            ).sum(),

            wrong.sum()
        )
    })

    return metrics


def main():

    args = parse_arguments()

    registry, handover = (
        verify_prerequisites()
    )

    eligible = (
        registry.get_experimental_components()
    )

    print(
        "Eligible experimental components:",
        eligible
    )

    print(
        "[INFO] Running identity-control comparison."
    )

    print(
        "[INFO] No experimental refinement "
        "is activated by this runner."
    )

    start = time.perf_counter()

    source_path = run_baseline(args)

    source_hash = sha256_file(
        source_path
    )

    frame = pd.read_csv(source_path)

    if frame.empty:

        raise RuntimeError(
            "No processed records"
        )

    paired = construct_identity_control(
        frame
    )

    baseline_metrics = evaluate(
        paired,
        "v1"
    )

    control_metrics = evaluate(
        paired,
        "v2_control"
    )

    if baseline_metrics != control_metrics:

        raise RuntimeError(
            "Identity-control metrics mismatch"
        )

    reference_only = paired[
        "v1_asana"
    ].isin([
        "Sarvangasana",

        "Viparita Karani"
    ])

    unsupported = (
        reference_only

        & paired[
            "v1_correctness"
        ].isin([
            "Right",

            "Wrong"
        ])
    )

    if unsupported.any():

        raise RuntimeError(
            "Unsupported correctness predictions"
        )

    verify_registry(
        handover["protected_artifact_sha256"]
    )

    if sha256_file(source_path) != source_hash:

        raise RuntimeError(
            "Source predictions changed"
        )

    session = REPORT_DIR / datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    session.mkdir(
        parents=True,
        exist_ok=False
    )

    predictions_path = (
        session
        / "paired_identity_control_predictions.csv"
    )

    paired.to_csv(
        predictions_path,

        index=False
    )

    comparison = pd.DataFrame([
        {
            "version": "Version 1",

            **baseline_metrics
        },

        {
            "version": "Version 2 identity control",

            **control_metrics
        }
    ])

    metrics_path = (
        session
        / "paired_identity_control_metrics.csv"
    )

    comparison.to_csv(
        metrics_path,

        index=False
    )

    pose_detected = paired[
        "pose_detected"
    ].astype(str).str.lower().isin([
        "true",
        "1",
        "1.0"
    ])

    summary = {
        "phase": "12.9.8",

        "mode": args.mode,

        "processed_records": len(paired),

        "pose_detected_records":
            int(pose_detected.sum()),

        "pose_detection_rate":
            float(pose_detected.mean()),

        "mean_available_features":
            float(
                paired[
                    "available_features"
                ].mean()
            ),

        "eligible_experimental_components":
            eligible,

        "active_experimental_components": [],

        "comparison_type":
            "identity_control",

        "identity_control_passed": True,

        "independent_inference_parity_verified":
            False,

        "active_refinement_comparison_completed":
            False,

        "version_1_metrics":
            baseline_metrics,

        "version_2_control_metrics":
            control_metrics,

        "additional_classifier_fits": 0,

        "additional_calibration_fits": 0,

        "maximum_threads": 2,

        "test_records_used_for_refinement": 0,

        "independent_subject_evaluation_verified":
            False,

        "deployment_approved": False,

        "source_prediction_path":
            source_path.relative_to(
                ROOT
            ).as_posix(),

        "source_prediction_sha256":
            source_hash,

        "output_artifact_sha256": {
            predictions_path.relative_to(
                ROOT
            ).as_posix():

                sha256_file(predictions_path),

            metrics_path.relative_to(
                ROOT
            ).as_posix():

                sha256_file(metrics_path)
        },

        "wall_time_seconds":
            time.perf_counter() - start
    }

    if "total_processing_ms" in paired:

        latency = pd.to_numeric(
            paired["total_processing_ms"],

            errors="coerce"
        ).dropna()

        if len(latency):

            summary[
                "baseline_mean_processing_ms"
            ] = float(latency.mean())

            summary[
                "baseline_p95_processing_ms"
            ] = float(
                np.percentile(latency, 95)
            )

    write_json(
        session / "refined_testing_summary.json",

        summary
    )

    print()

    print(comparison.to_string(index=False))

    print()

    print(
        "Pose detection rate:",
        round(
            summary["pose_detection_rate"] * 100,
            2
        ),
        "%"
    )

    print(
        "Mean available features:",
        round(
            summary["mean_available_features"],
            2
        ),
        "/ 125"
    )

    print(
        "[PASS] Frozen artifacts unchanged"
    )

    print(
        "[PASS] Identity-control comparison completed"
    )

    print(
        "[SAVED]",
        session
    )


if __name__ == "__main__":

    main()