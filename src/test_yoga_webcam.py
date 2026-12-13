
"""
Phase 11.8: Preliminary Live Yoga Webcam Test.

Usage:
    python -u src/test_yoga_webcam.py

Optional:
    python -u src/test_yoga_webcam.py --camera 1
    python -u src/test_yoga_webcam.py --duration 60
    python -u src/test_yoga_webcam.py --stride 3

Controls:
    Q / ESC : Quit
    S       : Toggle skeleton
    M       : Toggle mirrored display

No video frames or landmark coordinates are saved.
"""

import os

for variable in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import argparse
import time

from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from preliminary_webcam_engine import (
    PreliminaryWebcamEngine
)

from correctness_cv_engine import (
    require,
    write_json,
    save_csv,
    sha256_file
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_ROOT / (
    "results/reports/correctness/webcam"
)

WINDOW_NAME = "Indian Yoga Posture Detection"

FONT = cv2.FONT_HERSHEY_SIMPLEX


# ============================================================
# ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser()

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
        type=float,
        default=0
    )

    args = parser.parse_args()

    require(
        args.camera >= 0,
        "Camera index must be nonnegative."
    )

    require(
        args.width > 0
        and args.height > 0
        and args.fps > 0,
        "Invalid camera configuration."
    )

    require(
        args.stride >= 1,
        "Stride must be at least one."
    )

    require(
        args.duration >= 0,
        "Duration cannot be negative."
    )

    return args


# ============================================================
# CAMERA INITIALIZATION
# ============================================================

def open_camera(args):

    backends = (
        [cv2.CAP_DSHOW, cv2.CAP_ANY]
        if os.name == "nt"
        else [cv2.CAP_ANY]
    )

    camera = None

    for backend in backends:

        candidate = cv2.VideoCapture(
            args.camera,
            backend
        )

        if candidate.isOpened():

            camera = candidate

            break

        candidate.release()

    require(
        camera is not None,
        "Unable to open webcam."
    )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        args.width
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        args.height
    )

    camera.set(
        cv2.CAP_PROP_FPS,
        args.fps
    )

    camera.set(
        cv2.CAP_PROP_BUFFERSIZE,
        1
    )

    return camera


# ============================================================
# DISPLAY UTILITIES
# ============================================================

def format_score(value):

    if value is None:

        return "Unavailable"

    return f"{value * 100:.1f}%"


def put_text(
    image,
    text,
    position,
    scale=0.55,
    color=(230, 230, 230),
    thickness=1
):

    cv2.putText(
        image,
        str(text),
        position,
        FONT,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def draw_dashboard(
    frame,
    result,
    display_fps,
    update_fps,
    processed_frames,
    stride,
    show_skeleton,
    mirror,
    prediction_age
):

    frame = frame.copy()

    if result is None:

        prediction = (
            PreliminaryWebcamEngine.empty_prediction(
                "initializing"
            )
        )

        pose_detected = False

        model_ms = 0.0

        total_ms = 0.0

        feature_ms = 0.0

        mediapipe_ms = 0.0

    else:

        prediction = result["prediction"]

        pose_detected = result["pose_detected"]

        model_ms = result["model_inference_ms"]

        total_ms = result["total_processing_ms"]

        feature_ms = result["feature_extraction_ms"]

        mediapipe_ms = result["mediapipe_ms"]

        if show_skeleton and prediction_age <= 0.5:

            PreliminaryWebcamEngine.draw_skeleton(
                frame,
                result["landmarks"]
            )

        # Avoid displaying stale predictions indefinitely.

        if prediction_age > 0.5:

            prediction = (
                PreliminaryWebcamEngine.empty_prediction(
                    "prediction_stale"
                )
            )

            pose_detected = False

    if mirror:

        frame = cv2.flip(frame, 1)

    height, width = frame.shape[:2]

    panel_width = 365

    panel_height = max(height, 480)

    panel = np.zeros(
        (panel_height, panel_width, 3),
        dtype=np.uint8
    )

    panel[:] = (28, 28, 28)

    asana_name = (
        prediction["asana_name"]
        or "Unavailable"
    )

    correctness = prediction["correctness"]

    status = prediction["status"]

    correctness_color = {
        "Right": (70, 220, 70),
        "Wrong": (70, 70, 240)
    }.get(
        correctness,
        (0, 200, 255)
    )

    put_text(
        panel,
        "YOGA POSTURE DETECTION",
        (15, 27),
        0.62,
        (255, 255, 255),
        2
    )

    put_text(
        panel,
        "Preliminary research prototype",
        (15, 49),
        0.43,
        (170, 170, 170)
    )

    cv2.line(
        panel,
        (15, 62),
        (350, 62),
        (85, 85, 85),
        1
    )

    put_text(
        panel,
        "DETECTED ASANA",
        (15, 83),
        0.47,
        (170, 170, 170)
    )

    put_text(
        panel,
        asana_name,
        (15, 110),
        0.62,
        (255, 255, 255),
        2
    )

    put_text(
        panel,
        "Asana score: "
        + format_score(
            prediction["asana_confidence"]
        ),
        (15, 133)
    )

    cv2.line(
        panel,
        (15, 145),
        (350, 145),
        (85, 85, 85),
        1
    )

    put_text(
        panel,
        "CORRECTNESS CLASSIFICATION",
        (15, 166),
        0.47,
        (170, 170, 170)
    )

    put_text(
        panel,
        correctness,
        (15, 195),
        0.85,
        correctness_color,
        2
    )

    put_text(
        panel,
        "Correctness score: "
        + format_score(
            prediction["correctness_confidence"]
        ),
        (15, 219)
    )

    available = prediction["available_features"]

    put_text(
        panel,
        f"Available features: {available}/125",
        (15, 247)
    )

    cv2.rectangle(
        panel,
        (15, 257),
        (350, 269),
        (75, 75, 75),
        -1
    )

    fill_width = int(
        335 * available / 125
    )

    if fill_width > 0:

        cv2.rectangle(
            panel,
            (15, 257),
            (15 + fill_width, 269),
            (80, 190, 230),
            -1
        )

    put_text(
        panel,
        f"Display FPS: {display_fps:.1f}",
        (15, 293)
    )

    put_text(
        panel,
        f"Prediction updates/s: {update_fps:.1f}",
        (15, 315)
    )

    put_text(
        panel,
        f"MediaPipe: {mediapipe_ms:.1f} ms",
        (15, 337)
    )

    put_text(
        panel,
        f"Features: {feature_ms:.1f} ms",
        (15, 359)
    )

    put_text(
        panel,
        f"Models: {model_ms:.1f} ms",
        (15, 381)
    )

    put_text(
        panel,
        f"Total processing: {total_ms:.1f} ms",
        (15, 403)
    )

    put_text(
        panel,
        f"Pose: {'Detected' if pose_detected else 'Unavailable'}",
        (15, 425),
        0.48
    )

    status_text = {
        "prediction_available":
            "Prediction available",

        "no_pose_detected":
            "No person detected",

        "insufficient_features":
            "Insufficient geometric features",

        "correctness_assessment_unavailable":
            "Correctness unsupported for this asana",

        "asana_unavailable_or_unknown":
            "Asana identity unavailable",

        "world_landmarks_unavailable":
            "World landmarks unavailable",

        "prediction_stale":
            "Waiting for fresh prediction",

        "initializing":
            "Initializing"
    }.get(status, status)

    put_text(
        panel,
        status_text,
        (15, 447),
        0.42,
        (0, 200, 255)
    )

    put_text(
        panel,
        "Scores are not calibrated safety ratings",
        (15, 469),
        0.38,
        (160, 160, 160)
    )

    if height < panel_height:

        frame = cv2.copyMakeBorder(
            frame,
            0,
            panel_height - height,
            0,
            0,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0)
        )

    combined = np.hstack([
        frame,
        panel
    ])

    footer = np.zeros(
        (32, combined.shape[1], 3),
        dtype=np.uint8
    )

    put_text(
        footer,
        (
            "Q/ESC: Quit | S: Skeleton | M: Mirror"
            f" | Stride: {stride}"
            f" | Updates: {processed_frames}"
        ),
        (10, 21),
        0.43
    )

    return np.vstack([
        combined,
        footer
    ])


# ============================================================
# PERFORMANCE SUMMARY
# ============================================================

def summarize_latency(frame, column):

    if frame.empty:

        return {
            "mean": None,
            "median": None,
            "p95": None,
            "maximum": None
        }

    values = frame[column].to_numpy(
        dtype=float
    )

    return {
        "mean": float(values.mean()),

        "median": float(np.median(values)),

        "p95": float(
            np.percentile(values, 95)
        ),

        "maximum": float(values.max())
    }


def save_session(
    rows,
    session_id,
    args,
    camera_info,
    captured_frames,
    displayed_frames,
    elapsed,
    exit_reason,
    error_message,
    engine
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    columns = [
        "frame_index",
        "elapsed_seconds",
        "pose_detected",
        "asana_name",
        "asana_confidence",
        "correctness",
        "correctness_confidence",
        "available_features",
        "status",
        "mediapipe_ms",
        "feature_extraction_ms",
        "model_inference_ms",
        "total_processing_ms"
    ]

    frame = pd.DataFrame(
        rows,
        columns=columns
    )

    processed = len(frame)

    detected = frame.loc[
        frame["pose_detected"].eq(True)
    ]

    available = frame.loc[
        frame["status"].eq(
            "prediction_available"
        )
    ]

    asana_predictions = frame.loc[
        frame["asana_name"].notna()
    ]

    latency = {
        "mediapipe_ms":
            summarize_latency(
                frame,
                "mediapipe_ms"
            ),

        "feature_extraction_ms":
            summarize_latency(
                detected.loc[
                    detected[
                        "feature_extraction_ms"
                    ] > 0
                ],
                "feature_extraction_ms"
            ),

        "model_inference_ms":
            summarize_latency(
                frame.loc[
                    frame[
                        "model_inference_ms"
                    ] > 0
                ],
                "model_inference_ms"
            ),

        "total_processing_ms":
            summarize_latency(
                frame,
                "total_processing_ms"
            )
    }

    distribution = (
        asana_predictions.groupby(
            "asana_name"
        )
        .size()
        .rename("predictions")
        .reset_index()
    )

    statuses = (
        frame.groupby("status")
        .size()
        .rename("records")
        .reset_index()
    )

    csv_reports = {
        "webcam_frame_metrics.csv":
            frame,

        "webcam_asana_distribution.csv":
            distribution,

        "webcam_status_distribution.csv":
            statuses
    }

    registry = {}

    for filename, data in csv_reports.items():

        path = REPORT_DIR / filename

        save_csv(path, data)

        registry[
            path.relative_to(
                PROJECT_ROOT
            ).as_posix()
        ] = sha256_file(path)

    # A successful smoke test is not an accuracy evaluation.

    smoke_test_passed = bool(
        error_message is None
        and exit_reason in {
            "user_exit",
            "duration_completed"
        }
        and processed >= 30
        and len(available) >= 10
        and displayed_frames > 0
    )

    summary = {
        "phase": "11.8",

        "session_id": session_id,

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "asana_candidate_id":
            engine.summary["asana_candidate_id"],

        "correctness_candidate_id":
            engine.summary["correctness_candidate_id"],

        "conditioning_mode":
            engine.summary["conditioning_mode"],

        "camera": camera_info,

        "requested_fps": args.fps,

        "frame_stride": args.stride,

        "session_duration_seconds": elapsed,

        "captured_frames": captured_frames,

        "displayed_frames": displayed_frames,

        "processed_frames": processed,

        "pose_detected_frames": len(detected),

        "no_pose_frames":
            processed - len(detected),

        "asana_prediction_frames":
            len(asana_predictions),

        "correctness_prediction_frames":
            len(available),

        "right_predictions":
            int(
                frame["correctness"]
                .eq("Right").sum()
            ),

        "wrong_predictions":
            int(
                frame["correctness"]
                .eq("Wrong").sum()
            ),

        "correctness_abstentions":
            processed - len(available),

        "pose_detection_rate":
            len(detected) / processed
            if processed else 0.0,

        "correctness_prediction_coverage":
            len(available) / processed
            if processed else 0.0,

        "mean_available_features":
            float(
                detected[
                    "available_features"
                ].mean()
            )
            if len(detected) else None,

        "display_fps":
            displayed_frames / elapsed
            if elapsed else 0.0,

        "capture_fps":
            captured_frames / elapsed
            if elapsed else 0.0,

        "prediction_updates_per_second":
            processed / elapsed
            if elapsed else 0.0,

        "latency": latency,

        "maximum_classifier_threads": 2,

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "test_records_analyzed": 0,

        "video_recorded": False,

        "landmark_coordinates_saved": False,

        "ground_truth_labels_available": False,

        "webcam_accuracy_measured": False,

        "probabilities_are_calibrated": False,

        "clinical_safety_validated": False,

        "exit_reason": exit_reason,

        "error_message": error_message,

        "webcam_smoke_test_passed":
            smoke_test_passed,

        "webcam_test_completed":
            smoke_test_passed,

        "ready_for_phase_completion":
            smoke_test_passed,

        "output_report_sha256":
            registry
    }

    write_json(
        REPORT_DIR / "webcam_session_summary.json",
        summary
    )

    print("\n" + "=" * 75)

    print("PRELIMINARY WEBCAM SESSION SUMMARY")

    print("=" * 75)

    for key, value in summary.items():

        if not isinstance(value, dict):

            print(f"{key}: {value}")

    print("\nLATENCY BREAKDOWN")

    for stage, values in latency.items():

        print(stage, values)

    if smoke_test_passed:

        print("\nWEBCAM SMOKE TEST PASSED")

    else:

        print(
            "\nWEBCAM SMOKE TEST INCOMPLETE OR FAILED"
        )

    return summary


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    args = parse_arguments()

    print("=" * 75)

    print("PHASE 11.8: PRELIMINARY LIVE WEBCAM TEST")

    print("=" * 75)

    cv2.setNumThreads(2)

    engine = PreliminaryWebcamEngine()

    camera = None

    rows = []

    captured_frames = 0

    displayed_frames = 0

    processed_frames = 0

    result = None

    last_prediction_time = 0.0

    show_skeleton = True

    mirror = True

    display_times = deque(maxlen=60)

    update_times = deque(maxlen=30)

    camera_info = {}

    exit_reason = "unknown"

    error_message = None

    session_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    start = time.perf_counter()

    try:

        camera = open_camera(args)

        camera_info = {
            "camera_index": args.camera,

            "width": int(
                camera.get(
                    cv2.CAP_PROP_FRAME_WIDTH
                )
            ),

            "height": int(
                camera.get(
                    cv2.CAP_PROP_FRAME_HEIGHT
                )
            ),

            "reported_fps": float(
                camera.get(
                    cv2.CAP_PROP_FPS
                )
            )
        }

        print("[PASS] Webcam opened")

        print(camera_info)

        print("\nControls:")

        print("Q / ESC : Quit")

        print("S       : Toggle skeleton")

        print("M       : Toggle mirror")

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        start = time.perf_counter()

        while True:

            success, frame = camera.read()

            if not success or frame is None:

                exit_reason = "camera_read_failed"

                error_message = (
                    "Unable to read webcam frame."
                )

                break

            captured_frames += 1

            # Process the first frame immediately, then
            # every Nth captured frame.

            if (
                captured_frames - 1
            ) % args.stride == 0:

                result = engine.process_frame(frame)

                processed_frames += 1

                last_prediction_time = (
                    time.perf_counter()
                )

                update_times.append(
                    last_prediction_time
                )

                prediction = result["prediction"]

                rows.append({
                    "frame_index":
                        captured_frames,

                    "elapsed_seconds":
                        last_prediction_time - start,

                    "pose_detected":
                        result["pose_detected"],

                    "asana_name":
                        prediction["asana_name"],

                    "asana_confidence":
                        prediction["asana_confidence"],

                    "correctness":
                        prediction["correctness"],

                    "correctness_confidence":
                        prediction[
                            "correctness_confidence"
                        ],

                    "available_features":
                        prediction[
                            "available_features"
                        ],

                    "status":
                        prediction["status"],

                    "mediapipe_ms":
                        result["mediapipe_ms"],

                    "feature_extraction_ms":
                        result[
                            "feature_extraction_ms"
                        ],

                    "model_inference_ms":
                        result[
                            "model_inference_ms"
                        ],

                    "total_processing_ms":
                        result[
                            "total_processing_ms"
                        ]
                })

            now = time.perf_counter()

            display_times.append(now)

            display_fps = (
                (len(display_times) - 1)
                / max(
                    display_times[-1]
                    - display_times[0],
                    1e-9
                )
                if len(display_times) > 1
                else 0.0
            )

            update_fps = (
                (len(update_times) - 1)
                / max(
                    update_times[-1]
                    - update_times[0],
                    1e-9
                )
                if len(update_times) > 1
                else 0.0
            )

            dashboard = draw_dashboard(
                frame=frame,
                result=result,
                display_fps=display_fps,
                update_fps=update_fps,
                processed_frames=processed_frames,
                stride=args.stride,
                show_skeleton=show_skeleton,
                mirror=mirror,
                prediction_age=(
                    now - last_prediction_time
                )
            )

            cv2.imshow(
                WINDOW_NAME,
                dashboard
            )

            displayed_frames += 1

            key = cv2.waitKey(1) & 0xFF

            if key in [ord("q"), ord("Q"), 27]:

                exit_reason = "user_exit"

                break

            if key in [ord("s"), ord("S")]:

                show_skeleton = not show_skeleton

            if key in [ord("m"), ord("M")]:

                mirror = not mirror

            if cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_VISIBLE
            ) < 1:

                exit_reason = "user_exit"

                break

            if (
                args.duration > 0
                and time.perf_counter() - start
                >= args.duration
            ):

                exit_reason = "duration_completed"

                break

    except KeyboardInterrupt:

        exit_reason = "user_exit"

    except Exception as error:

        exit_reason = "runtime_error"

        error_message = (
            f"{type(error).__name__}: {error}"
        )

        print("[ERROR]", error_message)

        raise

    finally:

        elapsed = time.perf_counter() - start

        if camera is not None:

            camera.release()

        cv2.destroyAllWindows()

        engine.close()

        save_session(
            rows=rows,
            session_id=session_id,
            args=args,
            camera_info=camera_info,
            captured_frames=captured_frames,
            displayed_frames=displayed_frames,
            elapsed=elapsed,
            exit_reason=exit_reason,
            error_message=error_message,
            engine=engine
        )

        print("\n[PASS] Webcam resources released")


if __name__ == "__main__":

    main()
