import os
import shutil
import random
from pathlib import Path
from collections import defaultdict

# =========================
# CONFIGURATION
# =========================
RAW_DATASET_DIR = Path("dataset/raw")
PROCESSED_DATASET_DIR = Path("dataset/processed")

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

SUPPORTED_CROPS = ["wheat", "cotton"]


# =========================
# UTILITY FUNCTIONS
# =========================
def create_dir(path: Path):
    """Create directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


def get_images(class_dir: Path):
    """Return all image file paths in a class directory."""
    return [
        img for img in class_dir.iterdir()
        if img.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]


# =========================
# SPLITTING LOGIC
# =========================
def split_class_images(images):
    """Split images into train, val, test."""
    random.shuffle(images)

    total = len(images)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train_imgs = images[:train_end]
    val_imgs = images[train_end:val_end]
    test_imgs = images[val_end:]

    return train_imgs, val_imgs, test_imgs


def process_crop(crop_name):
    print(f"\n📌 Processing crop: {crop_name}")

    raw_crop_dir = RAW_DATASET_DIR / crop_name
    processed_crop_dir = PROCESSED_DATASET_DIR / crop_name

    if not raw_crop_dir.exists():
        print(f"❌ Raw dataset not found for {crop_name}")
        return

    # Create train/val/test directories
    for split in ["train", "val", "test"]:
        create_dir(processed_crop_dir / split)

    # Iterate over disease classes
    for class_dir in raw_crop_dir.iterdir():
        if not class_dir.is_dir():
            continue

        class_name = class_dir.name
        print(f"  ➜ Class: {class_name}")

        images = get_images(class_dir)
        if len(images) == 0:
            print(f"    ⚠️ No images found, skipping.")
            continue

        train_imgs, val_imgs, test_imgs = split_class_images(images)

        # Create class directories
        for split in ["train", "val", "test"]:
            create_dir(processed_crop_dir / split / class_name)

        # Copy images
        for img in train_imgs:
            shutil.copy(img, processed_crop_dir / "train" / class_name / img.name)

        for img in val_imgs:
            shutil.copy(img, processed_crop_dir / "val" / class_name / img.name)

        for img in test_imgs:
            shutil.copy(img, processed_crop_dir / "test" / class_name / img.name)

        print(
            f"    ✅ Train: {len(train_imgs)} | "
            f"Val: {len(val_imgs)} | "
            f"Test: {len(test_imgs)}"
        )


# =========================
# MAIN
# =========================
def main():
    print("🚀 Starting dataset split...")
    for crop in SUPPORTED_CROPS:
        process_crop(crop)
    print("\n✅ Dataset splitting completed successfully!")


if __name__ == "__main__":
    main()
