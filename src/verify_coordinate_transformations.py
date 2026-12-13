"""
Phase 6B.27:
Comprehensive Coordinate Transformation Verification
"""

import json
import numpy as np

from pose_recovery import PoseRecovery
from config import REPORTS_DIR


IMAGE_DIMENSIONS = [
    (120, 200),
    (200, 120),
    (256, 256),
    (480, 640),
    (640, 480),
    (121, 203)
]

ROTATIONS = [0, 90, 180, 270]

PADDING_RATIOS = [
    0.0,
    0.05,
    0.1,
    0.2,
    0.3
]

TOLERANCE = 1e-8

OUTPUT_PATH = (
    REPORTS_DIR
    / "coordinate_transformation_verification.json"
)


def create_test_points(height, width):

    return np.array(
        [
            [0, 0],
            [width - 1, 0],
            [0, height - 1],
            [width - 1, height - 1],
            [width // 2, height // 2],
            [width // 4, height // 4],
            [3 * width // 4, 3 * height // 4],
            [width // 3, height // 5]
        ],
        dtype=np.float64
    )


def verify_pixel_mapping(
    height,
    width,
    rotation,
    padding
):

    image = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    points = create_test_points(
        height,
        width
    )

    # Assign a unique color to every test point.

    for index, (x, y) in enumerate(points):

        image[int(y), int(x)] = [
            index + 1,
            200,
            250
        ]

    transformed, metadata = (
        PoseRecovery.transform_image(
            image,
            rotation,
            padding
        )
    )

    maximum_error = 0.0

    for index, original_point in enumerate(points):

        color = np.array(
            [index + 1, 200, 250],
            dtype=np.uint8
        )

        matches = np.argwhere(
            np.all(
                transformed == color,
                axis=2
            )
        )

        assert len(matches) == 1, (
            f"Pixel marker missing or duplicated: "
            f"{index}"
        )

        transformed_y, transformed_x = matches[0]

        transformed_point = np.array(
            [
                transformed_x,
                transformed_y,
                1.0
            ]
        )

        restored_point = (
            metadata["inverse_matrix"]
            @ transformed_point
        )

        error = float(
            np.max(
                np.abs(
                    restored_point
                    - original_point
                )
            )
        )

        maximum_error = max(
            maximum_error,
            error
        )

        assert error <= TOLERANCE, (
            f"Pixel mapping failed: "
            f"rotation={rotation}, "
            f"padding={padding}, "
            f"error={error}"
        )

    return maximum_error


def verify_normalized_landmarks(
    height,
    width,
    rotation,
    padding
):

    rng = np.random.default_rng(42)

    image = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    _, metadata = (
        PoseRecovery.transform_image(
            image,
            rotation,
            padding
        )
    )

    original = np.zeros(
        (33, 5),
        dtype=np.float64
    )

    original[:, :2] = rng.uniform(
        0.1,
        0.9,
        size=(33, 2)
    )

    original[:, 2] = rng.uniform(
        -0.5,
        0.5,
        size=33
    )

    original[:, 3:] = rng.uniform(
        0.5,
        1.0,
        size=(33, 2)
    )

    transformed = original.copy()

    x = original[:, 0] * width
    y = original[:, 1] * height

    # Independently calculate forward rotation.

    if rotation == 0:

        tx = x.copy()
        ty = y.copy()

        rotated_width = width
        rotated_height = height

    elif rotation == 90:

        tx = height - 1 - y
        ty = x.copy()

        rotated_width = height
        rotated_height = width

    elif rotation == 180:

        tx = width - 1 - x
        ty = height - 1 - y

        rotated_width = width
        rotated_height = height

    elif rotation == 270:

        tx = y.copy()
        ty = width - 1 - x

        rotated_width = height
        rotated_height = width

    else:

        raise ValueError(rotation)

    pad_x = int(
        rotated_width * padding
    )

    pad_y = int(
        rotated_height * padding
    )

    transformed_width = (
        rotated_width + 2 * pad_x
    )

    transformed_height = (
        rotated_height + 2 * pad_y
    )

    assert (
        transformed_width
        == metadata["transformed_width"]
    )

    assert (
        transformed_height
        == metadata["transformed_height"]
    )

    transformed[:, 0] = (
        (tx + pad_x)
        / transformed_width
    )

    transformed[:, 1] = (
        (ty + pad_y)
        / transformed_height
    )

    transformed[:, 2] = (
        original[:, 2]
        * width
        / transformed_width
    )

    restored = (
        PoseRecovery.restore_normalized_landmarks(
            transformed,
            metadata
        )
    )

    errors = np.abs(
        restored - original
    )

    assert np.allclose(
        restored,
        original,
        atol=TOLERANCE,
        rtol=0
    ), (
        f"Normalized landmark restoration failed: "
        f"rotation={rotation}, "
        f"padding={padding}"
    )

    assert np.array_equal(
        restored[:, 3:],
        original[:, 3:]
    ), "Confidence values changed."

    return {
        "xy_error": float(
            errors[:, :2].max()
        ),
        "z_error": float(
            errors[:, 2].max()
        ),
        "confidence_error": float(
            errors[:, 3:].max()
        )
    }


def verify_world_landmarks(
    height,
    width,
    rotation,
    padding
):

    rng = np.random.default_rng(42)

    image = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    _, metadata = (
        PoseRecovery.transform_image(
            image,
            rotation,
            padding
        )
    )

    original = np.zeros(
        (33, 5),
        dtype=np.float64
    )

    original[:, :3] = rng.uniform(
        -1,
        1,
        size=(33, 3)
    )

    original[:, 3:] = rng.uniform(
        0.5,
        1,
        size=(33, 2)
    )

    transformed = original.copy()

    x = original[:, 0]
    y = original[:, 1]

    # Independent forward world rotation.

    if rotation == 0:

        transformed[:, 0] = x
        transformed[:, 1] = y

    elif rotation == 90:

        transformed[:, 0] = -y
        transformed[:, 1] = x

    elif rotation == 180:

        transformed[:, 0] = -x
        transformed[:, 1] = -y

    elif rotation == 270:

        transformed[:, 0] = y
        transformed[:, 1] = -x

    restored = (
        PoseRecovery.restore_world_landmarks(
            transformed,
            metadata
        )
    )

    assert np.allclose(
        restored,
        original,
        atol=TOLERANCE,
        rtol=0
    ), "World landmark restoration failed."

    original_distances = np.linalg.norm(

        original[:, None, :3]
        - original[None, :, :3],

        axis=2
    )

    transformed_distances = np.linalg.norm(

        transformed[:, None, :3]
        - transformed[None, :, :3],

        axis=2
    )

    restored_distances = np.linalg.norm(

        restored[:, None, :3]
        - restored[None, :, :3],

        axis=2
    )

    assert np.allclose(
        original_distances,
        transformed_distances,
        atol=TOLERANCE,
        rtol=0
    ), "Rotation changed skeletal distances."

    assert np.allclose(
        original_distances,
        restored_distances,
        atol=TOLERANCE,
        rtol=0
    ), "Restoration changed skeletal distances."

    assert np.array_equal(
        restored[:, 3:],
        original[:, 3:]
    ), "World confidence values changed."

    return {
        "world_error": float(
            np.abs(
                restored - original
            ).max()
        ),
        "distance_error": float(
            np.abs(
                restored_distances
                - original_distances
            ).max()
        )
    }


def main():

    print("=" * 70)
    print("PHASE 6B.27: COORDINATE TRANSFORMATION VERIFICATION")
    print("=" * 70)

    completed_cases = 0

    pixel_errors = []
    xy_errors = []
    z_errors = []
    confidence_errors = []
    world_errors = []
    distance_errors = []

    for height, width in IMAGE_DIMENSIONS:

        print(
            f"\nTesting image dimensions: "
            f"{width} x {height}"
        )

        for rotation in ROTATIONS:

            for padding in PADDING_RATIOS:

                pixel_error = verify_pixel_mapping(
                    height,
                    width,
                    rotation,
                    padding
                )

                normalized_result = (
                    verify_normalized_landmarks(
                        height,
                        width,
                        rotation,
                        padding
                    )
                )

                world_result = (
                    verify_world_landmarks(
                        height,
                        width,
                        rotation,
                        padding
                    )
                )

                pixel_errors.append(
                    pixel_error
                )

                xy_errors.append(
                    normalized_result["xy_error"]
                )

                z_errors.append(
                    normalized_result["z_error"]
                )

                confidence_errors.append(
                    normalized_result[
                        "confidence_error"
                    ]
                )

                world_errors.append(
                    world_result["world_error"]
                )

                distance_errors.append(
                    world_result["distance_error"]
                )

                completed_cases += 1

        print(
            f"PASSED: {width} x {height}"
        )

    expected_cases = (
        len(IMAGE_DIMENSIONS)
        * len(ROTATIONS)
        * len(PADDING_RATIOS)
    )

    assert completed_cases == expected_cases

    summary = {

        "image_dimension_configurations":
            len(IMAGE_DIMENSIONS),

        "rotation_configurations":
            len(ROTATIONS),

        "padding_configurations":
            len(PADDING_RATIOS),

        "expected_test_cases":
            expected_cases,

        "completed_test_cases":
            completed_cases,

        "pixel_mapping_tests":
            completed_cases,

        "normalized_landmark_tests":
            completed_cases,

        "world_landmark_tests":
            completed_cases,

        "total_verification_tests":
            completed_cases * 3,

        "landmarks_per_test":
            33,

        "maximum_pixel_mapping_error":
            max(pixel_errors),

        "maximum_normalized_xy_error":
            max(xy_errors),

        "maximum_normalized_z_error":
            max(z_errors),

        "maximum_confidence_error":
            max(confidence_errors),

        "maximum_world_coordinate_error":
            max(world_errors),

        "maximum_skeletal_distance_error":
            max(distance_errors),

        "numerical_tolerance":
            TOLERANCE,

        "pixel_mapping_verified":
            True,

        "normalized_restoration_verified":
            True,

        "world_restoration_verified":
            True,

        "confidence_preservation_verified":
            True,

        "synthetic_coordinate_verification_passed":
            True,

        "real_image_inference_verified":
            False,

        "anatomical_accuracy_established":
            False,

        "configuration_frozen":
            False,

        "raw_images_modified":
            0,

        "baseline_landmarks_modified":
            0,

        "recovered_landmarks_modified":
            0,

        "test_images_processed":
            0
    }

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_PATH.write_text(

        json.dumps(
            summary,
            indent=4
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print(
        "\nReport saved:",
        OUTPUT_PATH
    )

    print(
        "\nALL SYNTHETIC COORDINATE "
        "TRANSFORMATION TESTS PASSED"
    )


if __name__ == "__main__":

    main()