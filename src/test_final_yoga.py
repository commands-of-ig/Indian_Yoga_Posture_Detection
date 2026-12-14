
"""
Final yoga prediction interface.

Displays preliminary inference only.
Preserves optimized inference and comparative reports.
No retraining or frozen model modification.
"""

import cv2
import numpy as np

from test_optimized_yoga import (
    YogaTestingApplication,
    parse_arguments,
    score
)


class FinalYogaTestingApplication(YogaTestingApplication):

    def render(self, frame):

        frame = self.draw_skeleton(frame.copy())

        if self.mirror:
            frame = cv2.flip(frame, 1)

        frame = cv2.resize(frame, (800, 600))

        panel = np.full(
            (600, 510, 3),
            25,
            dtype=np.uint8
        )

        WHITE = (240, 240, 240)
        GRAY = (165, 165, 165)
        GREEN = (80, 230, 80)
        RED = (80, 80, 255)
        YELLOW = (0, 215, 255)

        def text(
            value,
            y,
            color=WHITE,
            scale=0.60,
            thickness=1
        ):
            cv2.putText(
                panel,
                str(value),
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                thickness,
                cv2.LINE_AA
            )

        def divider(y):
            cv2.line(
                panel,
                (20, y),
                (490, y),
                (75, 75, 75),
                1
            )

        def confidence_bar(value, y, color):

            if value is None:
                return

            value = float(value)

            if not np.isfinite(value):
                return

            value = np.clip(value, 0, 1)

            cv2.rectangle(
                panel,
                (20, y),
                (490, y + 12),
                (65, 65, 65),
                -1
            )

            cv2.rectangle(
                panel,
                (20, y),
                (20 + int(470 * value), y + 12),
                color,
                -1
            )

        text(
            "YOGA POSTURE DETECTION",
            35,
            WHITE,
            0.78,
            2
        )

        text(
            "Indian Yoga Posture Assessment",
            62,
            GRAY,
            0.52
        )

        divider(80)

        record = self.last_prediction

        if record is None:
            text(
                "Waiting for prediction...",
                130,
                YELLOW
            )

            return np.hstack([frame, panel])

        pose_detected = bool(
            record.get("pose_detected", False)
        )

        asana = record.get(
            "base_asana",
            "Unavailable"
        )

        correctness = record.get(
            "base_correctness",
            "Unavailable"
        )

        asana_confidence = record.get(
            "base_asana_confidence"
        )

        correctness_confidence = record.get(
            "base_correctness_confidence"
        )

        available_features = int(
            record.get("available_features", 0)
        )

        processing_ms = float(
            record.get("total_processing_ms", 0)
        )

        if not pose_detected:
            asana = "No pose detected"
            correctness = "Unavailable"
            asana_confidence = None
            correctness_confidence = None

        # Preserve unsupported correctness categories.
        if asana in {
            "Sarvangasana",
            "Viparita Karani"
        }:
            correctness = "Unavailable"
            correctness_confidence = None

        if correctness == "Right":
            correctness_color = GREEN

        elif correctness == "Wrong":
            correctness_color = RED

        else:
            correctness_color = YELLOW

        # -----------------------------------------
        # FINAL ASANA PREDICTION
        # -----------------------------------------

        text(
            "FINAL ASANA PREDICTION",
            115,
            GRAY
        )

        text(
            asana,
            155,
            WHITE,
            0.85,
            2
        )

        text(
            "Classification score: "
            + score(asana_confidence),
            190
        )

        confidence_bar(
            asana_confidence,
            205,
            GREEN
        )

        divider(240)

        # -----------------------------------------
        # FINAL CORRECTNESS PREDICTION
        # -----------------------------------------

        text(
            "POSTURE CORRECTNESS",
            275,
            GRAY
        )

        text(
            correctness,
            320,
            correctness_color,
            1.10,
            2
        )

        text(
            "Classification score: "
            + score(correctness_confidence),
            355
        )

        confidence_bar(
            correctness_confidence,
            370,
            correctness_color
        )

        divider(405)

        # -----------------------------------------
        # SYSTEM INFORMATION
        # -----------------------------------------

        text(
            "SYSTEM INFORMATION",
            435,
            GRAY
        )

        text(
            "Pose: "
            + ("Detected" if pose_detected
               else "Not detected"),
            465,
            GREEN if pose_detected else YELLOW
        )

        text(
            f"Available features: "
            f"{available_features}/125",
            495
        )

        text(
            f"Processing time: {processing_ms:.1f} ms",
            525
        )

        text(
            "Research prediction - not clinical advice",
            550,
            GRAY,
            0.43
        )

        divider(565)

        text(
            "Q/ESC: Quit | S: Skeleton | M: Mirror | F: Fullscreen",
            585,
            GRAY,
            0.43
        )

        return np.hstack([frame, panel])


if __name__ == "__main__":

    arguments = parse_arguments()

    application = FinalYogaTestingApplication(
        arguments
    )

    application.run()
