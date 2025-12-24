import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

INPUT_DIR = Path("dataset/processed")
OUTPUT_DIR = Path("dataset/enhanced")

CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)
GAMMA = 1.1

SUPPORTED_CROPS = ["wheat", "cotton"]
IMAGE_EXTS = [".jpg", ".jpeg", ".png"]


def apply_clahe_lab(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP,
        tileGridSize=CLAHE_TILE
    )
    l_clahe = clahe.apply(l)

    lab = cv2.merge((l_clahe, a, b))
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    if GAMMA is not None:
        inv_gamma = 1.0 / GAMMA
        table = np.array([
            ((i / 255.0) ** inv_gamma) * 255
            for i in range(256)
        ]).astype("uint8")
        enhanced = cv2.LUT(enhanced, table)

    return enhanced


def process_crop(crop):
    for split in ["train", "val", "test"]:
        in_dir = INPUT_DIR / crop / split
        out_dir = OUTPUT_DIR / crop / split

        for cls in in_dir.iterdir():
            out_cls = out_dir / cls.name
            out_cls.mkdir(parents=True, exist_ok=True)

            imgs = [p for p in cls.iterdir() if p.suffix.lower() in IMAGE_EXTS]

            for img_path in tqdm(imgs, desc=f"{crop}-{split}-{cls.name}"):
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                enhanced = apply_clahe_lab(img)
                cv2.imwrite(str(out_cls / img_path.name), enhanced)


def main():
    for crop in SUPPORTED_CROPS:
        process_crop(crop)
    print("✅ CLAHE-based enhancement completed")


if __name__ == "__main__":
    main()
