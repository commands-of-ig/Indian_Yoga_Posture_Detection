
import cv2
import mediapipe as mp
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "pretrained"
    / "pose_landmarker_full.task"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = (
    mp.tasks.vision.PoseLandmarkerOptions
)
RunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# Major body connections
CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    (27, 29), (29, 31),
    (28, 30), (30, 32)
]

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Webcam not accessible.")

start_time = time.monotonic()
last_timestamp = -1

try:
    with PoseLandmarker.create_from_options(
        options
    ) as landmarker:

        while True:
            success, frame = camera.read()

            if not success:
                break

            height, width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp = int(
                (time.monotonic() - start_time) * 1000
            )

            timestamp = max(
                timestamp,
                last_timestamp + 1
            )

            last_timestamp = timestamp

            result = landmarker.detect_for_video(
                mp_image,
                timestamp
            )

            if result.pose_landmarks:

                landmarks = result.pose_landmarks[0]

                points = [
                    (
                        int(lm.x * width),
                        int(lm.y * height)
                    )
                    for lm in landmarks
                ]

                for a, b in CONNECTIONS:

                    if (
                        landmarks[a].visibility >= 0.5
                        and landmarks[b].visibility >= 0.5
                    ):
                        cv2.line(
                            frame,
                            points[a],
                            points[b],
                            (255, 255, 0),
                            2
                        )

                for index, point in enumerate(points):

                    if landmarks[index].visibility >= 0.5:
                        cv2.circle(
                            frame,
                            point,
                            4,
                            (0, 255, 0),
                            -1
                        )

                status = (
                    f"Pose detected: "
                    f"{len(landmarks)} landmarks"
                )

                color = (0, 255, 0)

            else:
                status = "No pose detected"
                color = (0, 0, 255)

            cv2.putText(
                frame,
                status,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            cv2.imshow(
                "Yoga AI - Pose Estimation",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()
