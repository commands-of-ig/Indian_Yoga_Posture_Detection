"""
Phase 8.3: Independent Numerical Validation
of the Joint-angle Calculation Engine.
"""

import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from joint_angle_engine import JointAngleEngine

from config import (
    FEATURE_ENGINEERING_HANDOVER_PATH,
    JOINT_ANGLE_DEFINITIONS_PATH,
    JOINT_ANGLE_DEFINITION_SUMMARY_PATH,

    JOINT_ANGLE_ENGINE_VERSION,
    JOINT_ANGLE_ENGINE_TOLERANCE,
    JOINT_ANGLE_ENGINE_SUMMARY_PATH,
    JOINT_ANGLE_ENGINE_TEST_REPORT_PATH,
    JOINT_ANGLE_ENGINE_FIGURES_DIR
)


# ============================================================
# 1. UTILITY FUNCTIONS
# ============================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def read_json(path):

    require(
        path.is_file(),
        f"Required file missing: {path}"
    )

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# 2. VERIFY PREREQUISITES
# ============================================================

def verify_prerequisites():

    summary = read_json(
        JOINT_ANGLE_DEFINITION_SUMMARY_PATH
    )

    require(

        summary[
            "joint_angle_definition_validation_passed"
        ],

        "Phase 8.2 validation failed."
    )

    require(

        summary[
            "ready_for_vector_angle_engine"
        ],

        "Joint-angle engine is not ready."
    )

    require(

        summary["total_angle_features"] == 20,

        "Unexpected angle feature count."
    )

    require(

        not summary["feature_definitions_frozen"],

        "Unexpected frozen definitions."
    )

    print("Phase 8.2 prerequisites: PASSED")


# ============================================================
# 3. VERIFY PROTECTED FILES
# ============================================================

def verify_protected_files():

    handover = read_json(
        FEATURE_ENGINEERING_HANDOVER_PATH
    )

    hashes = {}

    for name, expected in handover[
        "protected_input_sha256"
    ].items():

        key = (

            "normalization_policy"

            if name == "final_normalization_policy"

            else name
        )

        path = Path(
            handover["input_files"][key]
        )

        actual = file_hash(path)

        require(
            actual == expected,
            f"Protected input changed: {name}"
        )

        hashes[name] = actual

    require(
        len(hashes) == 6,
        "Unexpected protected input count."
    )

    hashes["joint_angle_definitions"] = (
        file_hash(
            JOINT_ANGLE_DEFINITIONS_PATH
        )
    )

    print("Protected file integrity: PASSED")

    return hashes


# ============================================================
# 4. RECORD TEST RESULTS
# ============================================================

def record_angle_test(
    records,
    category,
    name,
    result,
    expected,
    expected_reason=None
):

    actual = result["angle"]

    expected_available = (
        expected is not None
    )

    if expected_available:

        error = abs(
            actual - expected
        )

        passed = (

            result["available"]

            and np.isfinite(actual)

            and error
            <= JOINT_ANGLE_ENGINE_TOLERANCE
        )

    else:

        error = float("nan")

        passed = (

            not result["available"]

            and np.isnan(actual)
        )

    if expected_reason is not None:

        passed = (

            passed

            and result["reason"]
            == expected_reason
        )

    records.append({

        "category": category,

        "test_name": name,

        "expected_angle": (

            expected

            if expected_available

            else float("nan")
        ),

        "calculated_angle": actual,

        "absolute_error": error,

        "expected_available":
            expected_available,

        "actual_available":
            result["available"],

        "reason":
            result["reason"],

        "passed": bool(passed)
    })


def record_boolean_test(
    records,
    category,
    name,
    passed
):

    records.append({

        "category": category,

        "test_name": name,

        "expected_angle": float("nan"),

        "calculated_angle": float("nan"),

        "absolute_error": float("nan"),

        "expected_available": None,

        "actual_available": None,

        "reason": "boolean_assertion",

        "passed": bool(passed)
    })


# ============================================================
# 5. KNOWN ANGLE TESTS
# ============================================================

def test_known_angles(
    engine,
    records
):

    expected_angles = [

        0, 30, 45, 60, 90,

        120, 135, 150, 180
    ]

    for dimensions in [2, 3]:

        for angle in expected_angles:

            radians = np.deg2rad(
                angle
            )

            a = np.array([1.0, 0.0])

            b = np.array([0.0, 0.0])

            c = np.array([

                np.cos(radians),

                np.sin(radians)
            ])

            if dimensions == 3:

                a = np.append(a, 0.0)

                b = np.append(b, 0.0)

                c = np.append(c, 0.0)

            result = (
                engine.calculate_three_point_angle(
                    a, b, c
                )
            )

            record_angle_test(

                records,

                "known_angles",

                f"{dimensions}D_{angle}_degrees",

                result,

                float(angle)
            )

    # A genuinely nonplanar 3D vector pair.

    result = engine.calculate_vector_angle(

        [1.0, 1.0, 1.0],

        [1.0, -1.0, 0.0]
    )

    record_angle_test(

        records,

        "known_angles",

        "3D_nonplanar_orthogonal",

        result,

        90.0
    )


# ============================================================
# 6. DEGENERATE VECTOR TESTS
# ============================================================

def test_degenerate_vectors(
    engine,
    records
):

    cases = [

        (
            "zero_first_vector",
            [0, 0],
            [1, 0],
            "degenerate_vector"
        ),

        (
            "zero_second_vector",
            [1, 0],
            [0, 0],
            "degenerate_vector"
        ),

        (
            "both_vectors_zero",
            [0, 0],
            [0, 0],
            "degenerate_vector"
        ),

        (
            "below_epsilon",
            [engine.epsilon / 2, 0],
            [0, 1],
            "degenerate_vector"
        ),

        (
            "exactly_epsilon",
            [engine.epsilon, 0],
            [0, 1],
            "degenerate_vector"
        ),

        (
            "nan_vector",
            [np.nan, 0],
            [1, 0],
            "non_finite_vector"
        ),

        (
            "infinite_vector",
            [np.inf, 0],
            [1, 0],
            "non_finite_vector"
        ),

        (
            "zero_3d_vector",
            [0, 0, 0],
            [1, 1, 1],
            "degenerate_vector"
        )
    ]

    for name, u, v, reason in cases:

        result = (
            engine.calculate_vector_angle(
                u, v
            )
        )

        record_angle_test(

            records,

            "degenerate_vectors",

            name,

            result,

            None,

            reason
        )

    result = engine.calculate_vector_angle(

        [engine.epsilon * 2, 0],

        [0, 1]
    )

    record_angle_test(

        records,

        "degenerate_vectors",

        "above_epsilon",

        result,

        90.0
    )


# ============================================================
# 7. TRANSLATION AND SCALE INVARIANCE
# ============================================================

def test_geometric_invariance(
    engine,
    records
):

    a = np.array([1.0, 0.0])

    b = np.array([0.0, 0.0])

    c = np.array([1.0, 1.0])

    expected = 45.0

    for shift in [

        np.array([10.0, 20.0]),

        np.array([-100.0, 50.0]),

        np.array([1000.0, -1000.0])
    ]:

        result = (
            engine.calculate_three_point_angle(

                a + shift,

                b + shift,

                c + shift
            )
        )

        record_angle_test(

            records,

            "geometric_invariance",

            f"translation_{shift.tolist()}",

            result,

            expected
        )

    for scale in [

        0.001,

        0.1,

        1.0,

        10.0,

        1000.0
    ]:

        result = (
            engine.calculate_three_point_angle(

                a * scale,

                b * scale,

                c * scale
            )
        )

        record_angle_test(

            records,

            "geometric_invariance",

            f"uniform_scale_{scale}",

            result,

            expected
        )

    for degrees in [

        30, 90, 180, 270
    ]:

        radians = np.deg2rad(
            degrees
        )

        rotation = np.array([

            [
                np.cos(radians),
                -np.sin(radians)
            ],

            [
                np.sin(radians),
                np.cos(radians)
            ]
        ])

        result = (
            engine.calculate_three_point_angle(

                rotation @ a,

                rotation @ b,

                rotation @ c
            )
        )

        record_angle_test(

            records,

            "geometric_invariance",

            f"2D_rotation_{degrees}",

            result,

            expected
        )

    # Three-dimensional rotation about the X-axis.

    a3 = np.array([1.0, 0.0, 0.0])

    b3 = np.array([0.0, 0.0, 0.0])

    c3 = np.array([1.0, 1.0, 0.0])

    radians = np.deg2rad(60)

    rotation3 = np.array([

        [1, 0, 0],

        [
            0,
            np.cos(radians),
            -np.sin(radians)
        ],

        [
            0,
            np.sin(radians),
            np.cos(radians)
        ]
    ])

    result = (
        engine.calculate_three_point_angle(

            rotation3 @ a3,

            rotation3 @ b3,

            rotation3 @ c3
        )
    )

    record_angle_test(

        records,

        "geometric_invariance",

        "3D_rotation_60",

        result,

        expected
    )

    result = (
        engine.calculate_three_point_angle(

            c,

            b,

            a
        )
    )

    record_angle_test(

        records,

        "geometric_invariance",

        "endpoint_reversal",

        result,

        expected
    )


# ============================================================
# 8. SYNTHETIC LANDMARK GENERATION
# ============================================================

def create_synthetic_landmarks():

    rng = np.random.default_rng(42)

    landmarks = np.zeros(

        (33, 5),

        dtype=np.float64
    )

    landmarks[:, :3] = rng.uniform(

        0.1,

        0.9,

        size=(33, 3)
    )

    landmarks[:, 3] = 1.0

    landmarks[:, 4] = 1.0

    return landmarks


# ============================================================
# 9. RELIABILITY MASK TESTS
# ============================================================

def test_reliability(
    engine,
    records
):

    base = create_synthetic_landmarks()

    # Define an exact 90-degree left elbow.

    base[11, :3] = [1, 0, 0]

    base[13, :3] = [0, 0, 0]

    base[15, :3] = [0, 1, 0]

    cases = [

        (
            "all_landmarks_reliable",
            None,
            None,
            None,
            90.0
        ),

        (
            "low_visibility_endpoint",
            11,
            3,
            0.49,
            None
        ),

        (
            "low_presence_vertex",
            13,
            4,
            0.49,
            None
        ),

        (
            "low_visibility_wrist",
            15,
            3,
            0.1,
            None
        ),

        (
            "visibility_at_threshold",
            11,
            3,
            0.5,
            90.0
        ),

        (
            "presence_at_threshold",
            13,
            4,
            0.5,
            90.0
        ),

        (
            "visibility_above_one",
            11,
            3,
            1.1,
            None
        ),

        (
            "negative_presence",
            15,
            4,
            -0.1,
            None
        ),

        (
            "nan_coordinate",
            11,
            0,
            np.nan,
            None
        ),

        (
            "nan_confidence",
            13,
            3,
            np.nan,
            None
        ),

        (
            "unrelated_landmark_unreliable",
            0,
            3,
            0.1,
            90.0
        )
    ]

    for name, index, attribute, value, expected in cases:

        landmarks = base.copy()

        if index is not None:

            landmarks[index, attribute] = value

        coordinates = (
            engine.convert_world_geometry(
                landmarks
            )
        )

        mask = (
            engine.create_reliability_mask(
                landmarks
            )
        )

        result = engine.calculate_joint_angle(

            coordinates,

            mask,

            "left_elbow"
        )

        record_angle_test(

            records,

            "landmark_reliability",

            name,

            result,

            expected
        )


# ============================================================
# 10. IMAGE ASPECT-RATIO CORRECTION
# ============================================================

def test_image_geometry(
    engine,
    records
):

    # Construct the same pixel-space geometry
    # under different image aspect ratios.

    pixel_points = {

        11: (200, 100),

        13: (100, 100),

        15: (200, 200)
    }

    for width, height in [

        (640, 480),

        (480, 640),

        (1280, 720),

        (720, 1280),

        (1000, 1000)
    ]:

        landmarks = (
            create_synthetic_landmarks()
        )

        for index, point in pixel_points.items():

            x, y = point

            landmarks[index, :3] = [

                x / width,

                y / height,

                0.0
            ]

        result = engine.extract_image_angles(

            landmarks,

            width,

            height
        )

        angle = result["angle_details"][
            "image_left_elbow_angle"
        ]

        record_angle_test(

            records,

            "image_geometry",

            f"aspect_ratio_{width}x{height}",

            angle,

            45.0
        )

    # Verify that finite image z values
    # do not affect the calculated 2D angle.

    landmarks = create_synthetic_landmarks()

    original = engine.extract_image_angles(

        landmarks,

        640,

        480
    )

    modified = landmarks.copy()

    modified[:, 2] += 100.0

    changed = engine.extract_image_angles(

        modified,

        640,

        480
    )

    record_boolean_test(

        records,

        "image_geometry",

        "image_z_not_used_for_angle_geometry",

        np.allclose(

            list(
                original["angle_values"].values()
            ),

            list(
                changed["angle_values"].values()
            ),

            atol=JOINT_ANGLE_ENGINE_TOLERANCE,

            rtol=0,

            equal_nan=True
        )
    )


# ============================================================
# 11. ANGLES WITHOUT TORSO NORMALIZATION
# ============================================================

def test_torso_independence(
    engine,
    records
):

    landmarks = create_synthetic_landmarks()

    landmarks[11, :3] = [1, 0, 0]

    landmarks[13, :3] = [0, 0, 0]

    landmarks[15, :3] = [0, 1, 0]

    # Both hip anchors are unreliable.

    landmarks[23, 3:] = 0.1

    landmarks[24, 3:] = 0.1

    result = (
        engine.extract_world_angles(
            landmarks
        )
    )

    record_angle_test(

        records,

        "torso_independence",

        "elbow_available_without_hip_anchors",

        result["angle_details"][
            "world_left_elbow_angle"
        ],

        90.0
    )

    record_angle_test(

        records,

        "torso_independence",

        "hip_angle_unavailable",

        result["angle_details"][
            "world_left_hip_angle"
        ],

        None
    )


# ============================================================
# 12. COMPLETE FEATURE OUTPUT TESTS
# ============================================================

def test_feature_output(
    engine,
    records
):

    landmarks = create_synthetic_landmarks()

    original = landmarks.copy()

    result = engine.extract_combined_angles(

        landmarks,

        landmarks,

        640,

        480
    )

    expected_features = {

        definition["feature_name"]

        for definition in engine.policy[
            "feature_definitions"
        ]
    }

    expected_masks = {

        definition["availability_mask_name"]

        for definition in engine.policy[
            "feature_definitions"
        ]
    }

    record_boolean_test(

        records,

        "feature_output",

        "twenty_angle_features",

        len(result["angle_values"]) == 20
    )

    record_boolean_test(

        records,

        "feature_output",

        "twenty_availability_masks",

        len(result["availability_masks"]) == 20
    )

    record_boolean_test(

        records,

        "feature_output",

        "feature_names_match_definitions",

        set(result["angle_values"])
        == expected_features
    )

    record_boolean_test(

        records,

        "feature_output",

        "mask_names_match_definitions",

        set(result["availability_masks"])
        == expected_masks
    )

    record_boolean_test(

        records,

        "feature_output",

        "all_reliable_angles_available",

        result["available_angles"] == 20
    )

    record_boolean_test(

        records,

        "feature_output",

        "input_landmarks_unchanged",

        np.array_equal(
            landmarks,
            original
        )
    )

    record_boolean_test(

        records,

        "feature_output",

        "all_angles_within_valid_range",

        all(

            0 <= value <= 180

            for value in
            result["angle_values"].values()
        )
    )

    # All landmarks unreliable.

    unavailable = landmarks.copy()

    unavailable[:, 3:] = 0.0

    result = engine.extract_combined_angles(

        unavailable,

        unavailable,

        640,

        480
    )

    record_boolean_test(

        records,

        "feature_output",

        "all_unreliable_angles_masked",

        result["available_angles"] == 0
    )

    record_boolean_test(

        records,

        "feature_output",

        "all_unavailable_values_nan",

        all(

            np.isnan(value)

            for value in
            result["angle_values"].values()
        )
    )

    # Zero degrees is valid and must not be
    # interpreted as a missing feature.

    result = engine.calculate_vector_angle(

        [1, 0],

        [2, 0]
    )

    record_angle_test(

        records,

        "feature_output",

        "zero_angle_is_available",

        result,

        0.0
    )


# ============================================================
# 13. INVALID INPUT HANDLING
# ============================================================

def test_invalid_inputs(
    engine,
    records
):

    landmarks = create_synthetic_landmarks()

    cases = [

        (
            "invalid_landmark_shape",

            lambda: engine.validate_landmarks(
                np.zeros((32, 5))
            )
        ),

        (
            "invalid_vector_dimensions",

            lambda: engine.calculate_vector_angle(
                [1, 0],
                [1, 0, 0]
            )
        ),

        (
            "zero_image_width",

            lambda: engine.convert_image_geometry(
                landmarks,
                0,
                480
            )
        ),

        (
            "negative_image_height",

            lambda: engine.convert_image_geometry(
                landmarks,
                640,
                -480
            )
        ),

        (
            "nan_image_width",

            lambda: engine.convert_image_geometry(
                landmarks,
                np.nan,
                480
            )
        ),

        (
            "invalid_source",

            lambda: engine.calculate_all_angles(
                landmarks[:, :2],
                np.ones(33, dtype=bool),
                "invalid"
            )
        ),

        (
            "invalid_reliability_mask",

            lambda: engine.calculate_joint_angle(
                landmarks[:, :3],
                np.full(33, 2),
                "left_elbow"
            )
        )
    ]

    for name, operation in cases:

        passed = False

        try:

            operation()

        except ValueError:

            passed = True

        record_boolean_test(

            records,

            "invalid_input_handling",

            name,

            passed
        )


# ============================================================
# 14. GENERATE VALIDATION FIGURES
# ============================================================

def create_figures(frame):

    known = frame[

        frame["category"] == "known_angles"

    ].copy()

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.scatter(

        known["expected_angle"],

        known["calculated_angle"],

        s=55,

        alpha=0.75,

        label="Calculated angles"
    )

    ax.plot(

        [0, 180],

        [0, 180],

        linestyle="--",

        label="Ideal agreement"
    )

    ax.set_xlabel(
        "Expected angle (degrees)"
    )

    ax.set_ylabel(
        "Calculated angle (degrees)"
    )

    ax.set_title(
        "Synthetic Joint-angle Numerical Validation"
    )

    ax.set_xlim(-5, 185)

    ax.set_ylim(-5, 185)

    ax.set_aspect("equal")

    ax.legend()

    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(

        JOINT_ANGLE_ENGINE_FIGURES_DIR
        / "expected_vs_calculated_angles.png",

        dpi=160
    )

    plt.close(fig)

    # Test category summary.

    category_summary = (

        frame.groupby("category")["passed"]

        .agg(["sum", "count"])
    )

    category_summary["failed"] = (

        category_summary["count"]

        - category_summary["sum"]
    )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.barh(

        category_summary.index,

        category_summary["sum"],

        label="Passed"
    )

    ax.barh(

        category_summary.index,

        category_summary["failed"],

        left=category_summary["sum"],

        label="Failed"
    )

    ax.set_xlabel(
        "Number of synthetic tests"
    )

    ax.set_title(
        "Joint-angle Engine Validation by Category"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(

        JOINT_ANGLE_ENGINE_FIGURES_DIR
        / "joint_angle_test_results.png",

        dpi=160
    )

    plt.close(fig)


# ============================================================
# 15. MAIN VALIDATION PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 8.3: REUSABLE VECTOR "
        "AND ANGLE CALCULATION ENGINE"
    )

    print("=" * 70)

    verify_prerequisites()

    initial_hashes = (
        verify_protected_files()
    )

    engine = JointAngleEngine()

    records = []

    test_known_angles(
        engine,
        records
    )

    test_degenerate_vectors(
        engine,
        records
    )

    test_geometric_invariance(
        engine,
        records
    )

    test_reliability(
        engine,
        records
    )

    test_image_geometry(
        engine,
        records
    )

    test_torso_independence(
        engine,
        records
    )

    test_feature_output(
        engine,
        records
    )

    test_invalid_inputs(
        engine,
        records
    )

    frame = pd.DataFrame(records)

    total_tests = len(frame)

    passed_tests = int(
        frame["passed"].sum()
    )

    failed_tests = (
        total_tests - passed_tests
    )

    numeric_errors = (
        frame["absolute_error"]
        .dropna()
    )

    maximum_error = float(
        numeric_errors.max()
    )

    category_results = {}

    for category, group in frame.groupby(
        "category"
    ):

        category_results[category] = {

            "total": len(group),

            "passed": int(
                group["passed"].sum()
            ),

            "failed": int(
                (~group["passed"]).sum()
            )
        }

    print("\nTEST CATEGORY SUMMARY")

    for category, result in (
        category_results.items()
    ):

        print(

            f"{category:30s}: "

            f"{result['passed']}/"

            f"{result['total']} passed"
        )

    frame.to_csv(

        JOINT_ANGLE_ENGINE_TEST_REPORT_PATH,

        index=False
    )

    create_figures(frame)

    final_hashes = (
        verify_protected_files()
    )

    require(

        initial_hashes == final_hashes,

        "Protected files changed."
    )

    validation_passed = (

        failed_tests == 0

        and maximum_error
        <= JOINT_ANGLE_ENGINE_TOLERANCE
    )

    summary = {

        "phase": "8.3",

        "phase_name":
            "Reusable Vector and Angle Calculation Engine",

        "engine_version":
            JOINT_ANGLE_ENGINE_VERSION,

        "validation_method":
            "synthetic_known_geometry_and_invariance_tests",

        "total_synthetic_tests":
            total_tests,

        "passed_tests":
            passed_tests,

        "failed_tests":
            failed_tests,

        "test_pass_percentage":
            100.0 * passed_tests / total_tests,

        "test_category_results":
            category_results,

        "maximum_absolute_angle_error_degrees":
            maximum_error,

        "numerical_tolerance_degrees":
            JOINT_ANGLE_ENGINE_TOLERANCE,

        "proposed_vector_epsilon":
            engine.epsilon,

        "visibility_threshold":
            engine.visibility_threshold,

        "presence_threshold":
            engine.presence_threshold,

        "image_2d_angles_supported": True,

        "world_3d_angles_supported": True,

        "joint_definitions": 10,

        "total_angle_features": 20,

        "availability_masks": 20,

        "known_angle_tests_passed":

            category_results[
                "known_angles"
            ]["failed"] == 0,

        "degenerate_vector_tests_passed":

            category_results[
                "degenerate_vectors"
            ]["failed"] == 0,

        "geometric_invariance_tests_passed":

            category_results[
                "geometric_invariance"
            ]["failed"] == 0,

        "reliability_tests_passed":

            category_results[
                "landmark_reliability"
            ]["failed"] == 0,

        "aspect_ratio_tests_passed":

            category_results[
                "image_geometry"
            ]["failed"] == 0,

        "torso_independence_tests_passed":

            category_results[
                "torso_independence"
            ]["failed"] == 0,

        "feature_output_tests_passed":

            category_results[
                "feature_output"
            ]["failed"] == 0,

        "invalid_input_tests_passed":

            category_results[
                "invalid_input_handling"
            ]["failed"] == 0,

        "protected_files_verified":
            len(initial_hashes),

        "protected_files_unchanged": True,

        "protected_file_sha256":
            final_hashes,

        "dataset_images_processed": 0,

        "training_feature_values_analyzed": 0,

        "validation_feature_values_analyzed": 0,

        "test_feature_values_analyzed": 0,

        "preprocessing_parameters_fitted": False,

        "imputation_applied": False,

        "models_trained": 0,

        "primary_records_removed": 0,

        "recovered_landmarks_merged": False,

        "feature_definitions_frozen": False,

        "vector_epsilon_frozen": False,

        "anatomical_accuracy_established": False,

        "joint_angle_engine_validation_passed":
            validation_passed,

        "ready_for_2d_angle_extraction":
            validation_passed
    }

    JOINT_ANGLE_ENGINE_SUMMARY_PATH.write_text(

        json.dumps(
            summary,
            indent=4,
            allow_nan=False
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("JOINT-ANGLE ENGINE VALIDATION SUMMARY")

    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    if failed_tests:

        print("\nFAILED TESTS")

        print(

            frame[
                ~frame["passed"]
            ].to_string(index=False)
        )

    require(

        validation_passed,

        "Joint-angle engine validation failed."
    )

    print(
        "\nPHASE 8.3 COMPLETED SUCCESSFULLY"
    )

    print(
        "READY FOR PHASE 8.4: "
        "2D JOINT-ANGLE EXTRACTION"
    )


if __name__ == "__main__":

    main()