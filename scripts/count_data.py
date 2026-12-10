"""
Part 1: count and check the Kaggle 50 Types of Car Parts dataset.

Run from the project root (car-part-retrieval) with .venv active:
    python scripts/count_data.py

Expected layout: data/raw/kaggle_50_car_parts/<split>/<class>/<image>
Splits expected: train, valid, test
Output: outputs/member1/labels.csv  (relative paths, one label per image)
"""

from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "kaggle_50_car_parts"
OUT = ROOT / "outputs" / "member1"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# From the Progress 3 report. A mismatch prints a warning, it does not stop the run.
EXPECTED = {"train": 8739, "valid": 250, "test": 250}
EXPECTED_CLASSES = 50


def main():
    if not DATA.exists():
        raise SystemExit(f"Folder not found: {DATA}")

    rows, skipped = [], []
    for p in sorted(DATA.rglob("*")):
        if not (p.is_file() and p.suffix.lower() in EXTS):
            continue
        rel = p.relative_to(DATA)
        if len(rel.parts) != 3:  # must be split/class/image
            skipped.append(rel.as_posix())
            continue
        rows.append({"path": rel.as_posix(), "split": rel.parts[0], "class": rel.parts[1]})

    if not rows:
        raise SystemExit("No images found. Check the folder layout (split/class/image).")
    df = pd.DataFrame(rows)

    print("Images per split:")
    counts = df["split"].value_counts()
    print(counts.to_string())
    for split, n in EXPECTED.items():
        got = int(counts.get(split, 0))
        if got != n:
            print(f"WARNING: {split} has {got} images, report says {n}")
    print(f"Total images: {len(df)} (report says {sum(EXPECTED.values())})")

    n_classes = df["class"].nunique()
    print(f"\nClasses: {n_classes} (report says {EXPECTED_CLASSES})")
    class_sets = {s: set(g["class"]) for s, g in df.groupby("split")}
    all_classes = set(df["class"])
    for s, cs in class_sets.items():
        if cs != all_classes:
            print(f"WARNING: split '{s}' is missing classes: {sorted(all_classes - cs)}")

    if "train" in class_sets:
        per_class = df[df.split == "train"].groupby("class").size()
        print("\nTrain images per class (report says about 110 to 200):")
        print(per_class.describe().round(1).to_string())

    if skipped:
        print(f"\nWARNING: {len(skipped)} images not in split/class/image layout, e.g. {skipped[:3]}")

    print("\nChecking every image can be opened...")
    broken = []
    for rel in df["path"]:
        try:
            with Image.open(DATA / rel) as im:
                im.verify()
        except Exception as e:
            broken.append((rel, str(e)))
    print(f"Broken images: {len(broken)}")
    for rel, err in broken[:10]:
        print("  ", rel, err)

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "labels.csv", index=False)
    print(f"\nSaved {OUT / 'labels.csv'}")


if __name__ == "__main__":
    main()