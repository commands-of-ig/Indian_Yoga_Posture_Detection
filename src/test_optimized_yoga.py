
"""
Phase 12.8
Optimized comparative yoga testing.

Modes:
    webcam
    image
    folder
    video
"""

import os

for variable in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import cv2
import json
import time
import argparse
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import mediapipe as mp

from feature_extraction_adapter import (
    CompleteFeatureExtractor
)

from comparative_yoga_inference import (
    ComparativeYogaInference,
    ASANA_CLASSES
)


ROOT = Path(__file__).resolve().parents[1]

REPORT = (
    ROOT / "results/reports/optimization/webcam"
)

POSE_MODEL = (
    ROOT / "models/mediapipe/pose_landmarker_full.task"
)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

POSE_CONNECTIONS = [

    (11, 12),

    (11, 13), (13, 15),

    (12, 14), (14, 16),

    (11, 23), (12, 24),

    (23, 24),

    (23, 25), (25, 27),

    (24, 26), (26, 28),

    (27, 29), (29, 31), (27, 31),

    (28, 30), (30, 32), (28, 32),

    (15, 17), (15, 19), (15, 21),

    (16, 18), (16, 20), (16, 22),

    (0, 1), (1, 2), (2, 3),

    (0, 4), (4, 5), (5, 6),

    (3, 7), (6, 8),

    (9, 10)
]


def sha256_file(path):

    with Path(path).open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def score(value):

    if value is None:

        return "N/A"

    return f"{float(value) * 100:.1f}%"


def json_safe(value):

    if isinstance(value, dict):

        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (tuple, list)):

        return [json_safe(v) for v in value]

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, float):

        return value if np.isfinite(value) else None

    return value


def write_json(path, payload):

    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(

        json.dumps(
            json_safe(payload),
            indent=4,
            allow_nan=False
        ),

        encoding="utf-8"
    )

    temporary.replace(path)


def parse_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["webcam", "image", "folder", "video"],
        default="webcam"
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
        type=float,
        default=0
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=40
    )

    parser.add_argument(
        "--expected-asana",
        choices=ASANA_CLASSES,
        default=None
    )

    parser.add_argument(
        "--expected-correctness",
        choices=["Right", "Wrong"],
        default=None
    )

    parser.add_argument(
        "--labels",
        default=None,
        help="Optional ground-truth CSV for image folders"
    )

    parser.add_argument(
        "--no-display",
        action="store_true"
    )

    parser.add_argument(
        "--allow-provisional-policy",
        action="store_true"
    )

    args = parser.parse_args()

    if args.stride < 1:

        parser.error("--stride must be at least 1")

    if args.limit < 1:

        parser.error("--limit must be at least 1")

    if args.duration < 0:

        parser.error("--duration cannot be negative")

    if min(args.width, args.height, args.fps) < 1:

        parser.error("Invalid camera configuration")

    if args.mode != "webcam" and not args.source:

        parser.error("--source is required for this mode")

    if args.labels and args.mode != "folder":

        parser.error("--labels requires folder mode")

    return args


def landmarks_to_array(landmarks):

    return np.asarray([

        [
            point.x,
            point.y,
            point.z,
            point.visibility,
            point.presence
        ]

        for point in landmarks

    ], dtype=np.float64)


class YogaTestingApplication:

    def __init__(self, args):

        self.args = args

        self.engine = ComparativeYogaInference()

        if (
            self.engine.provisional_policy
            and not args.allow_provisional_policy
        ):

            raise RuntimeError(

                "The frozen policy is marked provisional. "
                "Review its limitations before using "
                "--allow-provisional-policy for research testing."
            )

        self.engine.verify_registered(POSE_MODEL)

        self.extractor = CompleteFeatureExtractor()

        self.show_skeleton = True

        self.mirror = False

        self.records = []

        self.captured_frames = 0

        self.processed_frames = 0

        self.displayed_frames = 0

        self.last_timestamp = -1

        self.last_prediction = None

        self.last_landmarks = None

        self.labels = self.load_labels()

        self.session_id = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%S%fZ")

        self.session_dir = (
            REPORT / self.session_id
        )

        self.session_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        running_mode = (

            mp.tasks.vision.RunningMode.IMAGE

            if args.mode in ["image", "folder"]

            else mp.tasks.vision.RunningMode.VIDEO
        )

        options = (
            mp.tasks.vision.PoseLandmarkerOptions(

                base_options=mp.tasks.BaseOptions(

                    model_asset_path=str(POSE_MODEL),

                    delegate=mp.tasks.BaseOptions.Delegate.CPU
                ),

                running_mode=running_mode,

                num_poses=1,

                min_pose_detection_confidence=0.5,

                min_pose_presence_confidence=0.5,

                min_tracking_confidence=0.5,

                output_segmentation_masks=False
            )
        )

        self.detector = (
            mp.tasks.vision.PoseLandmarker
            .create_from_options(options)
        )

        self.started = time.perf_counter()

        cv2.setNumThreads(2)

        # Display configuration
        self.window_name = "Optimized Yoga Posture Detection"
        self.fullscreen = True
        self.window_initialized = False

    def load_labels(self):

        if not self.args.labels:

            return {}

        frame = pd.read_csv(
            self.args.labels,
            dtype=str
        ).fillna("")

        required = {
            "filename",
            "actual_asana",
            "actual_correctness"
        }

        if not required.issubset(frame.columns):

            raise RuntimeError(

                "Label CSV must contain filename, "
                "actual_asana, actual_correctness"
            )

        if frame["filename"].duplicated().any():

            raise RuntimeError(
                "Duplicate filenames in label CSV."
            )

        for row in frame.itertuples(index=False):

            if row.actual_asana not in ASANA_CLASSES:

                raise RuntimeError(
                    f"Invalid asana: {row.actual_asana}"
                )

            if row.actual_correctness not in [
                "", "Right", "Wrong"
            ]:

                raise RuntimeError(
                    "Invalid correctness label."
                )

        return frame.set_index(
            "filename"
        ).to_dict("index")

    def ground_truth(self, filename):

        label = self.labels.get(filename, {})

        return (

            label.get("actual_asana")
            or self.args.expected_asana,

            label.get("actual_correctness")
            or self.args.expected_correctness
        )

    def process_frame(
        self,
        frame,
        filename=None,
        timestamp_ms=None
    ):

        start = time.perf_counter()

        self.processed_frames += 1

        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = mp.Image(

            image_format=mp.ImageFormat.SRGB,

            data=np.ascontiguousarray(rgb)
        )

        pose_start = time.perf_counter()

        if self.args.mode in ["image", "folder"]:

            result = self.detector.detect(image)

        else:

            if timestamp_ms is None:

                timestamp_ms = int(
                    (time.perf_counter() - self.started)
                    * 1000
                )

            timestamp_ms = max(
                int(timestamp_ms),
                self.last_timestamp + 1
            )

            self.last_timestamp = timestamp_ms

            result = self.detector.detect_for_video(
                image,
                timestamp_ms
            )

        pose_ms = (
            time.perf_counter() - pose_start
        ) * 1000

        actual_asana, actual_correctness = (
            self.ground_truth(filename)
        )

        record = {

            "frame_index": self.captured_frames,

            "processed_index": self.processed_frames,

            "filename": filename,

            "elapsed_seconds":
                time.perf_counter() - self.started,

            "actual_asana": actual_asana,

            "actual_correctness": actual_correctness,

            "pose_detected": False,

            "available_features": 0,

            "base_asana": "Uncertain",

            "base_asana_id": -1,

            "base_asana_confidence": None,

            "base_correctness": "Unavailable",

            "base_correctness_id": -1,

            "base_correctness_confidence": None,

            "optimized_asana": "Uncertain",

            "optimized_asana_id": -1,

            "optimized_asana_confidence": None,

            "optimized_correctness": "Unavailable",

            "optimized_correctness_id": -1,

            "optimized_correctness_confidence": None,

            "asana_abstained": True,

            "correctness_abstained": True,

            "status": "no_pose_detected",

            "mediapipe_ms": pose_ms,

            "feature_extraction_ms": 0.0,

            "base_inference_ms": 0.0,

            "calibration_and_gating_ms": 0.0,

            "comparative_inference_ms": 0.0
        }

        self.last_landmarks = None

        if (
            result.pose_landmarks
            and result.pose_world_landmarks
        ):

            record["pose_detected"] = True

            image_landmarks = landmarks_to_array(
                result.pose_landmarks[0]
            )

            world_landmarks = landmarks_to_array(
                result.pose_world_landmarks[0]
            )

            self.last_landmarks = image_landmarks

            feature_start = time.perf_counter()

            extracted = self.extractor.extract(

                image_landmarks,

                world_landmarks,

                width,

                height
            )

            record["feature_extraction_ms"] = (

                time.perf_counter() - feature_start

            ) * 1000

            prediction = self.engine.predict(
                extracted["feature_vector"]
            )

            record.update(prediction)

        record["total_processing_ms"] = (

            time.perf_counter() - start

        ) * 1000

        self.last_prediction = record

        self.records.append(record)

        return record

    def draw_skeleton(self, frame):

        if (
            not self.show_skeleton
            or self.last_landmarks is None
        ):

            return frame

        height, width = frame.shape[:2]

        points = {}

        for index, landmark in enumerate(
            self.last_landmarks
        ):

            x, y, z, visibility, presence = landmark

            if not np.isfinite(landmark).all():

                continue

            if visibility < 0.5 or presence < 0.5:

                continue

            if not (0 <= x <= 1 and 0 <= y <= 1):

                continue

            points[index] = (

                int(x * (width - 1)),

                int(y * (height - 1))
            )

        for a, b in POSE_CONNECTIONS:

            if a in points and b in points:

                cv2.line(

                    frame,

                    points[a],

                    points[b],

                    (0, 220, 0),

                    2,

                    cv2.LINE_AA
                )

        for point in points.values():

            cv2.circle(

                frame,

                point,

                4,

                (0, 255, 255),

                -1,

                cv2.LINE_AA
            )

        return frame

    def render(self, frame):

        frame = self.draw_skeleton(frame.copy())

        if self.mirror:

            frame = cv2.flip(frame, 1)

        frame = cv2.resize(
            frame,
            (800, 600)
        )

        panel = np.full(
            (600, 510, 3),
            25,
            dtype=np.uint8
        )

        white = (240, 240, 240)

        gray = (165, 165, 165)

        yellow = (0, 215, 255)

        green = (80, 230, 80)

        red = (80, 80, 255)

        def text(
            value,
            y,
            color=white,
            scale=0.55,
            thickness=1
        ):

            cv2.putText(

                panel,

                str(value),

                (16, y),

                cv2.FONT_HERSHEY_SIMPLEX,

                scale,

                color,

                thickness,

                cv2.LINE_AA
            )

        def correctness_color(value):

            if value == "Right":

                return green

            if value == "Wrong":

                return red

            return yellow

        text(
            "YOGA POSTURE DETECTION",
            27,
            scale=0.73,
            thickness=2
        )

        text(
            "Phase 12.8 - Comparative research testing",
            51,
            gray,
            0.48
        )

        record = self.last_prediction

        if record is None:

            text("Waiting for prediction...", 100)

            return np.hstack([frame, panel])

        text(
            "PRELIMINARY INFERENCE",
            82,
            gray
        )

        text(
            record["base_asana"],
            111,
            scale=0.75,
            thickness=2
        )

        text(

            "Asana classification score: "

            + score(record["base_asana_confidence"]),

            135
        )

        text(

            "Correctness: "

            + record["base_correctness"],

            161,

            correctness_color(
                record["base_correctness"]
            ),

            0.65,

            2
        )

        text(

            "Correctness classification score: "

            + score(
                record["base_correctness_confidence"]
            ),

            184
        )

        cv2.line(
            panel,
            (16, 199),
            (494, 199),
            gray,
            1
        )

        text(
            "OPTIMIZED INFERENCE",
            225,
            gray
        )

        text(

            record["optimized_asana"],

            254,

            yellow if record["asana_abstained"]
            else white,

            0.75,

            2
        )

        text(

            "Asana classification score: "

            + score(
                record["optimized_asana_confidence"]
            ),

            279
        )

        text(

            "Correctness: "

            + record["optimized_correctness"],

            306,

            correctness_color(
                record["optimized_correctness"]
            ),

            0.65,

            2
        )

        text(

            "Correctness classification score: "

            + score(
                record[
                    "optimized_correctness_confidence"
                ]
            ),

            330
        )

        available = record["available_features"]

        text(
            f"Available features: {available}/125",
            359
        )

        cv2.rectangle(

            panel,

            (16, 370),

            (494, 383),

            (70, 70, 70),

            -1
        )

        if available > 0:

            cv2.rectangle(

                panel,

                (16, 370),

                (
                    16 + int(478 * available / 125),
                    383
                ),

                yellow,

                -1
            )

        elapsed = max(

            time.perf_counter() - self.started,

            1e-6
        )

        text(

            f"Display FPS: "
            f"{self.displayed_frames / elapsed:.1f}",

            409
        )

        text(

            f"Prediction updates/s: "
            f"{self.processed_frames / elapsed:.1f}",

            432
        )

        text(

            f"MediaPipe: "
            f"{record['mediapipe_ms']:.1f} ms",

            455
        )

        text(

            f"Model inference: "
            f"{record['base_inference_ms']:.1f} ms",

            478
        )

        text(

            f"Calibration/gating: "
            f"{record['calibration_and_gating_ms']:.2f} ms",

            501
        )

        text(

            f"Total processing: "
            f"{record['total_processing_ms']:.1f} ms",

            524
        )

        text(

            record["status"].replace("_", " "),

            548,

            yellow,

            0.52
        )

        if self.engine.provisional_policy:

            text(
                "PROVISIONAL POLICY - RESEARCH ONLY",
                571,
                yellow,
                0.45
            )

        else:

            text(
                "Not a clinically validated assessment",
                571,
                gray,
                0.45
            )

        text(
            "Q/ESC: Quit | S: Skeleton | M: Mirror | F: Fullscreen",
            590,
            gray,
            0.43
        )

        return np.hstack([frame, panel])

    def show(self, frame, wait=1):

        if self.args.no_display:
            return True

        # Initialize the window only once.
        if not self.window_initialized:

            cv2.namedWindow(
                self.window_name,
                cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO
            )

            cv2.setWindowProperty(
                self.window_name,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN
            )

            self.window_initialized = True

        while True:

            # Render existing webcam and prediction panel.
            output = self.render(frame)

            self.displayed_frames += 1

            cv2.imshow(
                self.window_name,
                output
            )

            key = cv2.waitKey(wait) & 0xFF

            # Quit application.
            if key in [ord("q"), ord("Q"), 27]:
                return False

            # Toggle skeleton.
            if key in [ord("s"), ord("S")]:

                self.show_skeleton = (
                    not self.show_skeleton
                )

                if wait == 0:
                    continue

            # Toggle mirror.
            elif key in [ord("m"), ord("M")]:

                self.mirror = not self.mirror

                if wait == 0:
                    continue

            # Toggle fullscreen.
            elif key in [ord("f"), ord("F")]:

                self.fullscreen = not self.fullscreen

                if self.fullscreen:

                    cv2.setWindowProperty(
                        self.window_name,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN
                    )

                else:

                    cv2.setWindowProperty(
                        self.window_name,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_NORMAL
                    )

                    cv2.resizeWindow(
                        self.window_name,
                        1310,
                        600
                    )

                if wait == 0:
                    continue

            return True

    def run_image(self, path, filename=None):

        frame = cv2.imread(str(path))

        if frame is None:

            raise RuntimeError(
                f"Unable to read image: {path}"
            )

        self.captured_frames += 1

        record = self.process_frame(

            frame,

            filename=filename or path.name
        )

        print(

            f"{path.name} | "

            f"Base: {record['base_asana']} / "
            f"{record['base_correctness']} | "

            f"Optimized: {record['optimized_asana']} / "
            f"{record['optimized_correctness']} | "

            f"Features: {record['available_features']}/125"
        )

        return self.show(frame, wait=0)

    def run_folder(self):

        directory = Path(
            self.args.source
        ).resolve()

        if not directory.is_dir():

            raise RuntimeError(
                f"Invalid image folder: {directory}"
            )

        paths = sorted(

            path

            for path in directory.rglob("*")

            if path.is_file()

            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        paths = paths[:self.args.limit]

        if not paths:

            raise RuntimeError(
                "No supported images found."
            )

        for path in paths:

            filename = path.relative_to(
                directory
            ).as_posix()

            if not self.run_image(path, filename):

                break

    def run_stream(self):

        if self.args.mode == "webcam":

            capture = cv2.VideoCapture(

                self.args.camera,

                cv2.CAP_DSHOW
            )

            capture.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                self.args.width
            )

            capture.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                self.args.height
            )

            capture.set(
                cv2.CAP_PROP_FPS,
                self.args.fps
            )

        else:

            capture = cv2.VideoCapture(
                self.args.source
            )

        if not capture.isOpened():

            capture.release()

            raise RuntimeError(
                "Unable to open camera or video."
            )

        source_fps = capture.get(
            cv2.CAP_PROP_FPS
        )

        if (
            not np.isfinite(source_fps)
            or source_fps <= 0
        ):

            source_fps = self.args.fps

        print("Source FPS:", source_fps)

        try:

            while True:

                success, frame = capture.read()

                if not success:

                    break

                self.captured_frames += 1

                if self.args.mode == "video":

                    timestamp_ms = int(

                        (self.captured_frames - 1)

                        / source_fps * 1000
                    )

                else:

                    timestamp_ms = None

                if (

                    (self.captured_frames - 1)

                    % self.args.stride == 0
                ):

                    self.process_frame(

                        frame,

                        timestamp_ms=timestamp_ms
                    )

                if not self.show(frame):

                    break

                elapsed = (

                    time.perf_counter() - self.started
                )

                if (
                    self.args.duration > 0

                    and elapsed >= self.args.duration
                ):

                    break

        finally:

            capture.release()

    def build_labeled_metrics(self, frame):

        rows = []

        for task in ["asana", "correctness"]:

            actual_column = f"actual_{task}"

            labeled = frame.loc[

                frame[actual_column].notna()

                & frame[actual_column].ne("")
            ].copy()

            if task == "correctness":

                # Only evaluate correctness for
                # supported ground-truth asanas.

                supported_names = [

                    ASANA_CLASSES[index]

                    for index in self.engine.supported_ids
                ]

                labeled = labeled.loc[

                    labeled["actual_asana"].isin(
                        supported_names
                    )
                ]

            for policy in ["base", "optimized"]:

                prediction_column = f"{policy}_{task}"

                id_column = f"{policy}_{task}_id"

                records = len(labeled)

                if records == 0:

                    continue

                covered = labeled[id_column].ge(0)

                correct = labeled[prediction_column].eq(
                    labeled[actual_column]
                ) & covered

                row = {

                    "task": task,

                    "policy": policy,

                    "records": records,

                    "correct_predictions":
                        int(correct.sum()),

                    "covered_records":
                        int(covered.sum()),

                    "accuracy":
                        float(correct.mean()),

                    "coverage":
                        float(covered.mean()),

                    "covered_accuracy":

                        float(correct[covered].mean())

                        if covered.any()

                        else None
                }

                if task == "correctness":

                    wrong = labeled[
                        actual_column
                    ].eq("Wrong")

                    false_acceptance = (

                        wrong

                        & labeled[prediction_column]
                        .eq("Right")
                    )

                    joint_correct = (

                        correct

                        & labeled[f"{policy}_asana"]
                        .eq(labeled["actual_asana"])
                    )

                    row.update({

                        "wrong_records":
                            int(wrong.sum()),

                        "false_acceptances":
                            int(false_acceptance.sum()),

                        "false_acceptance_rate":

                            float(
                                false_acceptance.sum()
                                / wrong.sum()
                            )

                            if wrong.any()

                            else None,

                        "joint_accuracy":
                            float(joint_correct.mean())
                    })

                rows.append(row)

        return pd.DataFrame(rows)

    def save_reports(self, completed):

        frame = pd.DataFrame(self.records)

        elapsed = (

            time.perf_counter() - self.started
        )

        if frame.empty:

            print("No processed records to report.")

            return

        frame.to_csv(

            self.session_dir
            / "comparative_predictions.csv",

            index=False
        )

        metrics = self.build_labeled_metrics(frame)

        if metrics.empty:

            metrics = pd.DataFrame(

                columns=[

                    "task",

                    "policy",

                    "records",

                    "accuracy",

                    "coverage",

                    "covered_accuracy"
                ]
            )

        metrics.to_csv(

            self.session_dir
            / "labeled_comparative_metrics.csv",

            index=False
        )

        status = (

            frame["status"]

            .value_counts()

            .rename_axis("status")

            .reset_index(name="records")
        )

        status.to_csv(

            self.session_dir
            / "optimized_status_distribution.csv",

            index=False
        )

        distributions = []

        for task in ["asana", "correctness"]:

            for policy in ["base", "optimized"]:

                counts = frame[
                    f"{policy}_{task}"
                ].value_counts()

                for label, count in counts.items():

                    distributions.append({

                        "task": task,

                        "policy": policy,

                        "prediction": label,

                        "records": int(count)
                    })

        pd.DataFrame(distributions).to_csv(

            self.session_dir
            / "prediction_distribution.csv",

            index=False
        )

        timing_rows = []

        timing_columns = [

            "mediapipe_ms",

            "feature_extraction_ms",

            "base_inference_ms",

            "calibration_and_gating_ms",

            "comparative_inference_ms",

            "total_processing_ms"
        ]

        for column in timing_columns:

            selected = (

                frame[column]

                if column in [
                    "mediapipe_ms",
                    "total_processing_ms"
                ]

                else frame.loc[
                    frame["pose_detected"],
                    column
                ]
            )

            timing_rows.append({

                "component": column,

                "records": len(selected),

                "mean_ms":
                    selected.mean(),

                "median_ms":
                    selected.median(),

                "p95_ms":
                    selected.quantile(0.95),

                "maximum_ms":
                    selected.max()
            })

        pd.DataFrame(timing_rows).to_csv(

            self.session_dir
            / "computational_performance.csv",

            index=False
        )

        self.engine.verify_frozen_model_artifacts()

        self.engine.verify_registered(
            self.engine.policy_path
        )

        self.engine.verify_registered(
            self.engine.calibration_path
        )

        detected = frame["pose_detected"]

        base_asana_covered = frame[
            "base_asana_id"
        ].ge(0)

        optimized_asana_covered = frame[
            "optimized_asana_id"
        ].ge(0)

        base_correctness_covered = frame[
            "base_correctness_id"
        ].ge(0)

        optimized_correctness_covered = frame[
            "optimized_correctness_id"
        ].ge(0)

        asana_rejected = (

            base_asana_covered

            & ~optimized_asana_covered
        )

        correctness_rejected = (

            base_correctness_covered

            & ~optimized_correctness_covered
        )

        summary = {

            "phase": "12.8",

            "session_id": self.session_id,

            "mode": self.args.mode,

            "source": self.args.source,

            "session_completed": completed,

            "duration_seconds": elapsed,

            "captured_frames":
                self.captured_frames,

            "processed_records":
                len(frame),

            "displayed_frames":
                self.displayed_frames,

            "pose_detected_records":
                int(detected.sum()),

            "pose_detection_rate":
                float(detected.mean()),

            "mean_available_features":

                frame.loc[
                    detected,
                    "available_features"
                ].mean(),

            "base_asana_coverage":
                float(base_asana_covered.mean()),

            "optimized_asana_coverage":
                float(optimized_asana_covered.mean()),

            "base_correctness_coverage":
                float(base_correctness_covered.mean()),

            "optimized_correctness_coverage":

                float(
                    optimized_correctness_covered.mean()
                ),

            "additional_asana_abstentions":
                int(asana_rejected.sum()),

            "additional_correctness_abstentions":
                int(correctness_rejected.sum()),

            "mean_total_processing_ms":
                frame["total_processing_ms"].mean(),

            "mean_calibration_and_gating_ms":

                frame.loc[
                    detected,
                    "calibration_and_gating_ms"
                ].mean(),

            "display_fps":

                self.displayed_frames
                / max(elapsed, 1e-6),

            "prediction_updates_per_second":

                self.processed_frames
                / max(elapsed, 1e-6),

            "ground_truth_available":
                not metrics.empty,

            "labeled_metrics":
                metrics.to_dict("records"),

            "frozen_configuration":
                self.engine.configuration,

            "asana_temperature":
                self.engine.asana_temperature,

            "correctness_temperature":
                self.engine.correctness_temperature,

            "provisional_policy":
                self.engine.provisional_policy,

            "additional_classifier_fits": 0,

            "additional_preprocessing_fits": 0,

            "additional_calibration_fits": 0,

            "thresholds_modified": False,

            "maximum_threads": 2,

            "frozen_artifacts_unchanged": True,

            "formal_heldout_test_repeated": False,

            "independent_subject_evaluation_completed":
                False,

            "clinical_safety_validated": False,

            "raw_video_saved": False,

            "raw_landmarks_saved": False,

            "evaluation_type":
                "exploratory_comparative_testing",

            "source_code_sha256": {

                "src/test_optimized_yoga.py":

                    sha256_file(Path(__file__)),

                "src/comparative_yoga_inference.py":

                    sha256_file(

                        ROOT
                        / "src/comparative_yoga_inference.py"
                    )
            }
        }

        summary["report_sha256"] = {

            path.name: sha256_file(path)

            for path in self.session_dir.glob("*.csv")
        }

        write_json(

            self.session_dir
            / "optimized_testing_summary.json",

            summary
        )

        print("\nCOMPARATIVE TESTING SUMMARY")

        for key, value in summary.items():

            if not isinstance(value, (dict, list)):

                print(f"{key}: {value}")

        if not metrics.empty:

            print("\nLABELED COMPARATIVE METRICS")

            print(
                metrics.round(6).to_string(index=False)
            )

        print("\nReports saved to:")

        print(self.session_dir)

    def run(self):

        completed = False

        try:

            if self.args.mode == "image":

                self.run_image(
                    Path(self.args.source)
                )

            elif self.args.mode == "folder":

                self.run_folder()

            else:

                self.run_stream()

            completed = True

        finally:

            self.detector.close()

            cv2.destroyAllWindows()

            self.save_reports(completed)


if __name__ == "__main__":

    arguments = parse_arguments()

    application = YogaTestingApplication(
        arguments
    )

    application.run()
