"""
Phase 6B: Manual Anatomical Landmark Review

Controls:
A - Anatomically acceptable
P - Partially acceptable
R - Anatomically incorrect
U - Uncertain
S - Skip current image
Q - Save progress and quit
"""

import cv2
import numpy as np
import pandas as pd

from PIL import Image, ImageOps

from config import PROJECT_ROOT


# ============================================================
# CONFIGURATION
# ============================================================

RECOVERY_DIR = (
    PROJECT_ROOT / "data" / "landmarks" / "recovery"
)

REVIEW_PATH = (
    RECOVERY_DIR / "manual_landmark_review.csv"
)

CANDIDATES_PATH = (
    RECOVERY_DIR / "validation_recovery_candidates.npz"
)

VISIBILITY_THRESHOLD = 0.5
PRESENCE_THRESHOLD = 0.5

RANDOM_STATE = 42

WINDOW_NAME = "Manual Anatomical Landmark Review"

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

CORE_JOINTS = [
    11, 12, 13, 14, 15, 16,
    23, 24, 25, 26, 27, 28
]

KEY_ACTIONS = {
    ord("a"): "Acceptable",
    ord("p"): "Partially acceptable",
    ord("r"): "Anatomically incorrect",
    ord("u"): "Uncertain"
}


# ============================================================
# LOAD REVIEW DATA
# ============================================================

def load_review_data():

    review = pd.read_csv(
        REVIEW_PATH,
        dtype={"sha256": "string"},
        keep_default_na=False
    )

    assert review["sha256"].is_unique

    assert review["split"].eq("validation").all()

    with np.load(
        CANDIDATES_PATH,
        allow_pickle=False
    ) as data:

        hashes = data["sha256"].astype(str)

        landmarks = data["normalized"]

    assert len(set(hashes)) == len(hashes)

    assert set(review["sha256"]) == set(hashes)

    assert landmarks.shape == (
        len(hashes), 33, 5
    )

    lookup = {
        sha: index
        for index, sha in enumerate(hashes)
    }

    return review, landmarks, lookup


# ============================================================
# SELECT MANUAL REVIEW SAMPLES
# ============================================================

def select_review_samples(review):

    # Review all low-reliability candidates.

    low_quality = review.loc[
        review["quality_category"] == "Needs review"
    ]

    # Select up to two high-reliability and
    # two partial-reliability images per class.

    representative = (
        review.loc[
            review["quality_category"].isin([
                "High reliability",
                "Partial reliability"
            ])
        ]
        .sample(
            frac=1,
            random_state=RANDOM_STATE
        )
        .groupby([
            "asana_name",
            "quality_category"
        ])
        .head(2)
    )

    selected = pd.concat([
        low_quality,
        representative
    ]).drop_duplicates("sha256")

    return selected


# ============================================================
# LOAD IMAGE
# ============================================================

def load_image(path):

    with Image.open(path) as image:

        image = ImageOps.exif_transpose(image)

        image = image.convert("RGB")

        image = np.asarray(image)

    return cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )


# ============================================================
# DRAW LANDMARKS
# ============================================================

def draw_landmarks(image, landmarks):

    output = image.copy()

    height, width = image.shape[:2]

    reliable = (
        (landmarks[:, 3] >= VISIBILITY_THRESHOLD)
        &
        (landmarks[:, 4] >= PRESENCE_THRESHOLD)
    )

    in_frame = (
        (landmarks[:, 0] >= 0)
        &
        (landmarks[:, 0] <= 1)
        &
        (landmarks[:, 1] >= 0)
        &
        (landmarks[:, 1] <= 1)
    )

    usable = reliable & in_frame

    points = landmarks[:, :2].copy()

    points[:, 0] *= width
    points[:, 1] *= height

    points = points.astype(int)

    for start, end in CONNECTIONS:

        if usable[start] and usable[end]:

            cv2.line(
                output,
                tuple(points[start]),
                tuple(points[end]),
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

    for index in CORE_JOINTS:

        if not in_frame[index]:
            continue

        color = (
            (0, 0, 255)
            if usable[index]
            else (0, 165, 255)
        )

        point = tuple(points[index])

        cv2.circle(
            output,
            point,
            4,
            color,
            -1
        )

        cv2.putText(
            output,
            str(index),
            (point[0] + 5, point[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA
        )

    return output


# ============================================================
# RESIZE FOR DISPLAY
# ============================================================

def resize_image(image, max_width=550, max_height=450):

    height, width = image.shape[:2]

    scale = min(
        max_width / width,
        max_height / height
    )

    return cv2.resize(
        image,
        (
            max(1, int(width * scale)),
            max(1, int(height * scale))
        )
    )


# ============================================================
# BUILD REVIEW DISPLAY
# ============================================================

def build_display(
    image,
    landmarks,
    row,
    position,
    total
):

    original = resize_image(image)

    overlay = draw_landmarks(
        original,
        landmarks
    )

    combined = np.hstack([
        original,
        overlay
    ])

    combined = cv2.copyMakeBorder(
        combined,
        125,
        95,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(25, 25, 25)
    )

    lines = [
        f"Image {position}/{total}",

        f"Asana: {row['asana_name'] or 'Ambiguous'}",

        f"Category: {row['quality_category']}",

        f"Experiment: {row['experiment']} | "
        f"Quality: {float(row['quality_score']):.3f}"
    ]

    for index, line in enumerate(lines):

        cv2.putText(
            combined,
            line,
            (12, 25 + index * 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    height = combined.shape[0]

    instructions = [
        "A: Acceptable | P: Partial | R: Incorrect",
        "U: Uncertain | S: Skip | Q: Save and quit",
        "Red: reliable joint | Orange: unreliable joint"
    ]

    for index, text in enumerate(instructions):

        cv2.putText(
            combined,
            text,
            (12, height - 68 + index * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return combined


# ============================================================
# SAVE REVIEW PROGRESS
# ============================================================

def save_progress(review):

    temporary_path = REVIEW_PATH.with_suffix(".tmp")

    review.to_csv(
        temporary_path,
        index=False
    )

    temporary_path.replace(REVIEW_PATH)


# ============================================================
# MAIN REVIEW PROCESS
# ============================================================

def main():

    review, landmarks, lookup = load_review_data()

    selected = select_review_samples(review)

    pending = selected.loc[
        selected["manual_anatomical_status"]
        == "Not reviewed"
    ]

    print("=" * 65)
    print("MANUAL ANATOMICAL LANDMARK REVIEW")
    print("=" * 65)

    print("Total recovered images:", len(review))

    print("Selected review images:", len(selected))

    print("Pending selected images:", len(pending))

    if pending.empty:

        print("Selected manual review completed.")

        return

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    try:

        for position, (index, row) in enumerate(
            pending.iterrows(),
            start=1
        ):

            image_path = (
                PROJECT_ROOT / row["image_path"]
            )

            image = load_image(image_path)

            pose = landmarks[
                lookup[str(row["sha256"])]
            ]

            display = build_display(
                image,
                pose,
                row,
                position,
                len(pending)
            )

            cv2.imshow(
                WINDOW_NAME,
                display
            )

            while True:

                key = cv2.waitKey(100) & 0xFF

                if cv2.getWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_VISIBLE
                ) < 1:

                    save_progress(review)
                    return

                if key == ord("q"):

                    save_progress(review)

                    print("Review progress saved.")

                    return

                if key == ord("s"):

                    print("Image skipped.")

                    break

                if key in KEY_ACTIONS:

                    status = KEY_ACTIONS[key]

                    review.loc[
                        index,
                        "manual_anatomical_status"
                    ] = status

                    save_progress(review)

                    print(
                        position,
                        row["asana_name"],
                        status
                    )

                    break

    finally:

        cv2.destroyAllWindows()

        save_progress(review)

        print("\nREVIEW STATUS DISTRIBUTION")

        print(
            review["manual_anatomical_status"]
            .value_counts()
            .to_string()
        )

        print("\nReview progress saved to:")

        print(REVIEW_PATH)


if __name__ == "__main__":

    main()