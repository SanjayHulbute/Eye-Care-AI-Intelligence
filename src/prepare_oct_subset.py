
from pathlib import Path
import random
import shutil

# CHANGE THIS to the location of your extracted OCT2017 folder
SOURCE_ROOT = Path(r"C:\Users\jyoti\Downloads\OCT2017\OCT2017")

# Destination inside your AI project
DEST_ROOT = Path("data/oct")

CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]

TRAIN_COUNT = 100
VAL_COUNT = 25
TEST_COUNT = 25

random.seed(42)

def get_images(folder):
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )

def copy_random_images(source, destination, count):
    destination.mkdir(parents=True, exist_ok=True)

    images = get_images(source)

    if len(images) < count:
        raise ValueError(
            f"Not enough images in {source}. "
            f"Found {len(images)}, need {count}."
        )

    selected = random.sample(images, count)

    for image_path in selected:
        shutil.copy2(image_path, destination / image_path.name)

    return len(selected)

def main():
    source_train = SOURCE_ROOT / "train"
    source_test = SOURCE_ROOT / "test"
    source_val = SOURCE_ROOT / "val"

    if not source_train.is_dir() or not source_test.is_dir():
        raise FileNotFoundError(
            "Could not find train and test folders. "
            "Check SOURCE_ROOT."
        )

    total = 0

    for class_name in CLASSES:
        print(f"\nPreparing {class_name}...")

        train_source = source_train / class_name
        test_source = source_test / class_name

        if not train_source.is_dir() or not test_source.is_dir():
            raise FileNotFoundError(
                f"Missing class folder: {class_name}"
            )

        # Use original validation images when available.
        val_source = source_val / class_name

        if val_source.is_dir():
            copy_random_images(
                train_source,
                DEST_ROOT / "train" / class_name,
                TRAIN_COUNT
            )
            copy_random_images(
                val_source,
                DEST_ROOT / "val" / class_name,
                VAL_COUNT
            )
        else:
            # Otherwise split 125 images from original training data.
            images = get_images(train_source)

            if len(images) < TRAIN_COUNT + VAL_COUNT:
                raise ValueError(
                    f"Not enough training images for {class_name}"
                )

            selected = random.sample(
                images, TRAIN_COUNT + VAL_COUNT
            )

            for image_path in selected[:TRAIN_COUNT]:
                dest = DEST_ROOT / "train" / class_name
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_path, dest / image_path.name)

            for image_path in selected[TRAIN_COUNT:]:
                dest = DEST_ROOT / "val" / class_name
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_path, dest / image_path.name)

        copy_random_images(
            test_source,
            DEST_ROOT / "test" / class_name,
            TEST_COUNT
        )

        total += TRAIN_COUNT + VAL_COUNT + TEST_COUNT

        print("Train: 100 | Validation: 25 | Test: 25")

    print("\nDataset preparation completed!")
    print("Total images:", total)
    print("Destination:", DEST_ROOT.resolve())

if __name__ == "__main__":
    main()
