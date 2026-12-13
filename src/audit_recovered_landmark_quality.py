"""
Phase 6B: Recovered Landmark Quality Audit

Objectives:
- Verify recovered landmark arrays.
- Measure individual joint reliability.
- Measure joint-angle feature availability.
- Identify candidates requiring anatomical review.
- Preserve all original landmark datasets.
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import PROJECT_ROOT, REPORTS_DIR


# ============================================================
# CONFIGURATION
# ============================================================

RECOVERY_DIR = (
    PROJECT_ROOT / "data" / "landmarks" / "recovery"
)

FIGURES_DIR = (
    PROJECT_ROOT / "results" / "figures" / "pose_recovery"
)

CANDIDATES_PATH = (
    RECOVERY_DIR / "validation_recovery_candidates.npz"
)

BEST_CANDIDATES_PATH = (
    RECOVERY_DIR / "validation_best_candidates.csv"
)

QUALITY_AUDIT_PATH = (
    REPORTS_DIR / "recovered_landmark_quality_audit.csv"
)

JOINT_RELIABILITY_PATH = (
    REPORTS_DIR / "recovered_joint_reliability.csv"
)

CLASS_QUALITY_PATH = (
    REPORTS_DIR / "recovered_class_quality.csv"
)

QUALITY_SUMMARY_PATH = (
    REPORTS_DIR / "recovered_landmark_quality_summary.json"
)

MANUAL_REVIEW_PATH = (
    RECOVERY_DIR / "manual_landmark_review.csv"
)

VISIBILITY_THRESHOLD = 0.5
PRESENCE_THRESHOLD = 0.5

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# MEDIAPIPE LANDMARK NAMES
# ============================================================

LANDMARK_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index"
]


# ============================================================
# IMPORTANT BODY JOINTS
# ============================================================

TORSO_JOINTS = [11, 12, 23, 24]

UPPER_BODY_JOINTS = [
    11, 12, 13, 14, 15, 16
]

LOWER_BODY_JOINTS = [
    23, 24, 25, 26, 27, 28
]

CORE_JOINTS = (
    UPPER_BODY_JOINTS + LOWER_BODY_JOINTS
)


# ============================================================
# JOINT ANGLE DEFINITIONS
# ============================================================

ANGLE_TRIPLETS = {
    "left_elbow": (11, 13, 15),
    "right_elbow": (12, 14, 16),

    "left_shoulder": (13, 11, 23),
    "right_shoulder": (14, 12, 24),

    "left_hip": (11, 23, 25),
    "right_hip": (12, 24, 26),

    "left_knee": (23, 25, 27),
    "right_knee": (24, 26, 28),

    "left_ankle": (25, 27, 31),
    "right_ankle": (26, 28, 32)
}


# ============================================================
# LOAD AND VERIFY DATA
# ============================================================

def load_data():

    metadata = pd.read_csv(
        BEST_CANDIDATES_PATH,
        dtype={"sha256": "string"}
    )

    with np.load(
        CANDIDATES_PATH,
        allow_pickle=False
    ) as data:

        hashes = data["sha256"].astype(str)

        normalized = data["normalized"]

        world = data["world"]

    assert len(metadata) == len(hashes)

    assert len(set(hashes)) == len(hashes)

    assert metadata["sha256"].is_unique

    assert metadata["split"].eq("validation").all()

    assert normalized.shape == (
        len(hashes), 33, 5
    )

    assert world.shape == (
        len(hashes), 33, 5
    )

    assert np.isfinite(normalized).all()

    assert np.isfinite(world).all()

    metadata = (
        metadata
        .set_index("sha256")
        .loc[hashes]
        .reset_index()
    )

    assert metadata["sha256"].tolist() == hashes.tolist()

    return metadata, normalized, world


# ============================================================
# JOINT RELIABILITY ANALYSIS
# ============================================================

def audit_landmarks(metadata, normalized, world):

    visibility = normalized[:, :, 3]

    presence = normalized[:, :, 4]

    reliable = (
        (visibility >= VISIBILITY_THRESHOLD)
        &
        (presence >= PRESENCE_THRESHOLD)
    )

    # Coordinates outside the original image
    # are flagged rather than automatically clipped.

    in_frame = (
        (normalized[:, :, 0] >= 0)
        &
        (normalized[:, :, 0] <= 1)
        &
        (normalized[:, :, 1] >= 0)
        &
        (normalized[:, :, 1] <= 1)
    )

    usable = reliable & in_frame

    audit = metadata[
        [
            "sha256",
            "image_path",
            "similarity_group_id",
            "split",
            "asana_name",
            "experiment",
            "quality_score"
        ]
    ].copy()

    audit["reliable_landmarks"] = reliable.sum(axis=1)

    audit["usable_landmarks"] = usable.sum(axis=1)

    audit["out_of_frame_landmarks"] = (
        (~in_frame).sum(axis=1)
    )

    audit["reliable_torso_joints"] = (
        usable[:, TORSO_JOINTS].sum(axis=1)
    )

    audit["reliable_upper_body_joints"] = (
        usable[:, UPPER_BODY_JOINTS].sum(axis=1)
    )

    audit["reliable_lower_body_joints"] = (
        usable[:, LOWER_BODY_JOINTS].sum(axis=1)
    )

    audit["reliable_core_joints"] = (
        usable[:, CORE_JOINTS].sum(axis=1)
    )

    audit["core_joint_reliability"] = (
        audit["reliable_core_joints"]
        / len(CORE_JOINTS)
    )

    # Check whether the three landmarks needed
    # for each joint angle are available.
    # Also reject degenerate world-coordinate vectors.

    for angle_name, triplet in ANGLE_TRIPLETS.items():

        a, b, c = triplet

        vector_1 = (
            world[:, a, :3] - world[:, b, :3]
        )

        vector_2 = (
            world[:, c, :3] - world[:, b, :3]
        )

        non_degenerate = (
            (np.linalg.norm(vector_1, axis=1) > 1e-6)
            &
            (np.linalg.norm(vector_2, axis=1) > 1e-6)
        )

        audit[f"angle_{angle_name}_available"] = (
            usable[:, list(triplet)].all(axis=1)
            &
            non_degenerate
        )

    angle_columns = [
        f"angle_{name}_available"
        for name in ANGLE_TRIPLETS
    ]

    audit["available_joint_angles"] = (
        audit[angle_columns].sum(axis=1)
    )

    audit["joint_angle_availability"] = (
        audit["available_joint_angles"]
        / len(ANGLE_TRIPLETS)
    )

    # Preliminary review categories.
    # These are heuristic flags, not verified
    # anatomical correctness labels.

    audit["quality_category"] = np.select(
        [
            (
                (audit["reliable_torso_joints"] == 4)
                &
                (audit["reliable_core_joints"] >= 10)
                &
                (audit["available_joint_angles"] >= 8)
            ),
            (
                (audit["reliable_torso_joints"] >= 3)
                &
                (audit["reliable_core_joints"] >= 7)
                &
                (audit["available_joint_angles"] >= 4)
            )
        ],
        [
            "High reliability",
            "Partial reliability"
        ],
        default="Needs review"
    )

    audit.to_csv(
        QUALITY_AUDIT_PATH,
        index=False
    )

    return audit, reliable, usable


# ============================================================
# INDIVIDUAL JOINT REPORT
# ============================================================

def generate_joint_report(
    normalized,
    reliable,
    usable
):

    report = pd.DataFrame({
        "landmark_index": range(33),

        "landmark_name": LANDMARK_NAMES,

        "mean_visibility":
            normalized[:, :, 3].mean(axis=0),

        "mean_presence":
            normalized[:, :, 4].mean(axis=0),

        "reliability_percentage":
            reliable.mean(axis=0) * 100,

        "usable_percentage":
            usable.mean(axis=0) * 100
    })

    report.to_csv(
        JOINT_RELIABILITY_PATH,
        index=False
    )

    return report


# ============================================================
# CLASS-WISE QUALITY REPORT
# ============================================================

def generate_class_report(audit):

    data = audit.copy()

    data["asana_name"] = (
        data["asana_name"].fillna("Ambiguous")
    )

    data["high_reliability"] = (
        data["quality_category"] == "High reliability"
    )

    data["partial_reliability"] = (
        data["quality_category"] == "Partial reliability"
    )

    data["needs_review"] = (
        data["quality_category"] == "Needs review"
    )

    report = (
        data.groupby("asana_name")
        .agg(
            recovered_images=("sha256", "size"),

            high_reliability=("high_reliability", "sum"),

            partial_reliability=("partial_reliability", "sum"),

            needs_review=("needs_review", "sum"),

            mean_core_reliability=(
                "core_joint_reliability", "mean"
            ),

            mean_available_angles=(
                "available_joint_angles", "mean"
            ),

            mean_quality_score=(
                "quality_score", "mean"
            )
        )
        .reset_index()
    )

    report.to_csv(
        CLASS_QUALITY_PATH,
        index=False
    )

    return report


# ============================================================
# MANUAL REVIEW MANIFEST
# ============================================================

def create_review_manifest(audit):

    review = audit.copy()

    priority_classes = [
        "Sarvangasana",
        "Viparita Karani",
        "Parvatasana",
        "Vajrasana"
    ]

    review["priority_class"] = (
        review["asana_name"].isin(priority_classes)
    )

    review["priority_quality"] = (
        review["quality_category"] == "Needs review"
    )

    review = review.sort_values(
        [
            "priority_quality",
            "priority_class",
            "quality_score"
        ],
        ascending=[False, False, True]
    )

    review["manual_anatomical_status"] = "Not reviewed"

    review["review_notes"] = ""

    # Avoid overwriting any completed manual reviews.

    if not MANUAL_REVIEW_PATH.exists():

        review.to_csv(
            MANUAL_REVIEW_PATH,
            index=False
        )

    else:

        print(
            "Existing manual review manifest preserved."
        )


# ============================================================
# VISUALIZATIONS
# ============================================================

def generate_figures(audit, joint_report):

    sns.set_theme(style="whitegrid")

    # Figure 1: Individual landmark reliability

    plt.figure(figsize=(12, 12))

    sns.barplot(
        data=joint_report.sort_values(
            "usable_percentage",
            ascending=False
        ),
        x="usable_percentage",
        y="landmark_name",
        color="steelblue"
    )

    plt.xlim(0, 100)

    plt.xlabel("Usable landmark percentage")

    plt.title(
        "Recovered Landmark Reliability by Joint"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "recovered_joint_reliability.png",
        dpi=150
    )

    plt.close()

    # Figure 2: Quality category distribution

    plt.figure(figsize=(9, 6))

    sns.countplot(
        data=audit,
        x="quality_category",
        order=[
            "High reliability",
            "Partial reliability",
            "Needs review"
        ],
        color="steelblue"
    )

    plt.title(
        "Recovered Landmark Reliability Categories"
    )

    plt.xlabel("Preliminary reliability category")

    plt.ylabel("Images")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "recovered_quality_categories.png",
        dpi=150
    )

    plt.close()

    # Figure 3: Class-wise joint-angle availability

    angle_columns = [
        f"angle_{name}_available"
        for name in ANGLE_TRIPLETS
    ]

    heatmap = (
        audit.dropna(subset=["asana_name"])
        .groupby("asana_name")[angle_columns]
        .mean()
        * 100
    )

    heatmap.columns = list(ANGLE_TRIPLETS)

    plt.figure(figsize=(15, 8))

    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".1f",
        cmap="YlGn",
        vmin=0,
        vmax=100
    )

    plt.title(
        "Joint Angle Availability by Yoga Asana (%)"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "recovered_angle_availability.png",
        dpi=150
    )

    plt.close()

    # Figure 4: Available joint angles per image

    plt.figure(figsize=(10, 6))

    sns.histplot(
        audit["available_joint_angles"],
        discrete=True,
        color="steelblue"
    )

    plt.xticks(range(11))

    plt.title(
        "Available Joint Angles per Recovered Image"
    )

    plt.xlabel("Available joint angles")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "recovered_available_angles.png",
        dpi=150
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)

    print("PHASE 6B: RECOVERED LANDMARK QUALITY AUDIT")

    print("=" * 65)

    metadata, normalized, world = load_data()

    audit, reliable, usable = audit_landmarks(
        metadata,
        normalized,
        world
    )

    joint_report = generate_joint_report(
        normalized,
        reliable,
        usable
    )

    class_report = generate_class_report(audit)

    create_review_manifest(audit)

    generate_figures(audit, joint_report)

    categories = (
        audit["quality_category"].value_counts()
    )

    summary = {

        "recovered_images_audited": len(audit),

        "landmarks_per_image": 33,

        "core_joints_per_image": len(CORE_JOINTS),

        "joint_angles_evaluated": len(ANGLE_TRIPLETS),

        "visibility_threshold": VISIBILITY_THRESHOLD,

        "presence_threshold": PRESENCE_THRESHOLD,

        "high_reliability_images": int(
            categories.get("High reliability", 0)
        ),

        "partial_reliability_images": int(
            categories.get("Partial reliability", 0)
        ),

        "needs_review_images": int(
            categories.get("Needs review", 0)
        ),

        "mean_reliable_landmarks": float(
            audit["reliable_landmarks"].mean()
        ),

        "mean_usable_landmarks": float(
            audit["usable_landmarks"].mean()
        ),

        "mean_reliable_core_joints": float(
            audit["reliable_core_joints"].mean()
        ),

        "mean_available_joint_angles": float(
            audit["available_joint_angles"].mean()
        ),

        "images_with_all_core_joints": int(
            (audit["reliable_core_joints"] == 12).sum()
        ),

        "images_with_all_joint_angles": int(
            (audit["available_joint_angles"] == 10).sum()
        ),

        "images_with_no_available_angles": int(
            (audit["available_joint_angles"] == 0).sum()
        ),

        "images_with_out_of_frame_landmarks": int(
            (audit["out_of_frame_landmarks"] > 0).sum()
        ),

        "all_landmark_values_finite": True,

        "automated_quality_audit_completed": True,

        "anatomical_verification_completed": False,

        "configuration_frozen": False,

        "recovered_images_deleted": 0,

        "baseline_landmarks_modified": 0,

        "test_images_processed": 0
    }

    with open(
        QUALITY_SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nQUALITY AUDIT SUMMARY")

    print(json.dumps(summary, indent=4))

    print("\nCLASS-WISE QUALITY REPORT")

    print(class_report.to_string(index=False))

    print("\nMANUAL REVIEW MANIFEST:")

    print(MANUAL_REVIEW_PATH)

    print("\nQUALITY AUDIT COMPLETED")


if __name__ == "__main__":

    main()