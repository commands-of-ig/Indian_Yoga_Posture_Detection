
from config import (
    IMAGE_DIR,
    IMAGE_EXTENSIONS,
    ASANA_CLASSES,
    EXPECTED_COUNTS,
    EXPECTED_TOTAL_IMAGES
)


def inspect_dataset():

    print("=" * 70)
    print("INDIAN YOGA POSTURE DETECTION")
    print("DATASET INSPECTION")
    print("=" * 70)

    print(f"\nDataset location:\n{IMAGE_DIR}")

    if not IMAGE_DIR.exists():
        print("\nERROR: Dataset directory not found.")
        return

    total_images = 0
    total_right = 0
    total_wrong = 0
    total_unlabelled = 0

    print("\nCLASS-WISE IMAGE DISTRIBUTION")
    print("-" * 85)

    print(
        f"{'Asana':25}"
        f"{'Right':>10}"
        f"{'Wrong':>10}"
        f"{'Total':>10}"
        f"{'Expected':>12}"
        f"{'Diff':>8}"
    )

    print("-" * 85)

    for asana in ASANA_CLASSES:

        asana_dir = IMAGE_DIR / asana

        if not asana_dir.exists():
            print(f"{asana}: DIRECTORY NOT FOUND")
            continue

        right_count = 0
        wrong_count = 0
        unlabelled_count = 0

        images = [
            path
            for path in asana_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        for image_path in images:

            relative_path = image_path.relative_to(
                asana_dir
            )

            path_words = set(
                " ".join(
                    relative_path.parts[:-1]
                ).lower().split()
            )

            has_right = "right" in path_words
            has_wrong = "wrong" in path_words

            if has_right and not has_wrong:
                right_count += 1

            elif has_wrong and not has_right:
                wrong_count += 1

            else:
                unlabelled_count += 1

        actual_total = len(images)

        expected_total = sum(
            EXPECTED_COUNTS[asana].values()
        )

        difference = actual_total - expected_total

        total_images += actual_total
        total_right += right_count
        total_wrong += wrong_count
        total_unlabelled += unlabelled_count

        print(
            f"{asana:25}"
            f"{right_count:>10}"
            f"{wrong_count:>10}"
            f"{actual_total:>10}"
            f"{expected_total:>12}"
            f"{difference:>+8}"
        )

    print("-" * 85)

    print("\nDATASET SUMMARY")

    print(f"Total asana classes : {len(ASANA_CLASSES)}")
    print(f"Expected images     : {EXPECTED_TOTAL_IMAGES}")
    print(f"Actual images       : {total_images}")
    print(f"Right images        : {total_right}")
    print(f"Wrong images        : {total_wrong}")
    print(f"Unlabelled images   : {total_unlabelled}")

    print(
        f"Difference          : "
        f"{total_images - EXPECTED_TOTAL_IMAGES:+d}"
    )

    print("\nSAMPLE IMAGE PATHS")

    sample_images = [
        path
        for path in sorted(IMAGE_DIR.rglob("*"))
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    for image_path in sample_images[:5]:
        print(image_path.relative_to(IMAGE_DIR))

    unexpected_folders = [
        path.name
        for path in IMAGE_DIR.iterdir()
        if path.is_dir()
        and path.name not in ASANA_CLASSES
    ]

    print("\nUnexpected folders:", unexpected_folders)

    print("\nDataset inspection completed.")
    print("=" * 70)


if __name__ == "__main__":
    inspect_dataset()
