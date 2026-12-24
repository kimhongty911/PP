"""STEP 0 - Get the data ready and check it.

1. Downloads the Ultralytics Carparts Segmentation dataset (automatic).
2. Checks the Kaggle "50 Types of Car Parts" folder (you download this one by hand).

Run:  python scripts/00_get_datasets.py
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from PIL import Image

from car_part_retrieval.config import KAGGLE_50, RAW, ensure_dirs
from car_part_retrieval.utils import class_name, list_images, split_name


def prepare_carparts_seg():
    print("\n=== Ultralytics Carparts Segmentation ===")
    try:
        from ultralytics import settings
        from ultralytics.data.utils import check_det_dataset

        settings.update({"datasets_dir": str(RAW)})      # download into data/raw
        info = check_det_dataset("carparts-seg.yaml")    # downloads if missing
        print("Location :", info["path"])
        print("Classes  :", len(info["names"]))
        print("Names    :", list(info["names"].values()))
    except Exception as e:                               # noqa: BLE001
        print("Could not download automatically:", e)
        print("Fix: check your internet connection, then run this script again.")


def check_kaggle_50():
    print("\n=== Kaggle: 50 Types of Car Parts ===")
    images = list_images(KAGGLE_50) if KAGGLE_50.exists() else []
    if not images:
        print(f"No images found in: {KAGGLE_50}")
        print("Do this:")
        print("  1. Download the dataset from Kaggle (search '50 Types of Car Parts').")
        print(f"  2. Unzip it so the train/valid/test folders are inside {KAGGLE_50}")
        print("  3. Run this script again.")
        return

    rows = [{"path": str(p), "cls": class_name(p), "split": split_name(p, KAGGLE_50)}
            for p in images]
    df = pd.DataFrame(rows)

    print("Total images :", len(df))
    print("Classes      :", df["cls"].nunique())
    print("Per split    :", dict(Counter(df["split"])))
    train_counts = df[df["split"] == "train"].groupby("cls").size()
    if len(train_counts):
        print(f"Train images per class: min={train_counts.min()}, max={train_counts.max()}")
    if (df["split"] == "unknown").any():
        print("WARNING: some images are not inside a train/valid/test folder."
              " Check the folder layout and adjust split_name() in car_part_retrieval/utils.py.")

    sizes = Counter(Image.open(p).size for p in images[:50])
    print("Image sizes (first 50):", dict(sizes))
    print("NOTE: small images (e.g. 224x224) are too low-resolution for good OCR.")


if __name__ == "__main__":
    ensure_dirs()
    prepare_carparts_seg()
    check_kaggle_50()
