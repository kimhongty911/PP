"""STEP 6 - Check and clean the image dataset (run this BEFORE your experiments).

What it looks for:
  1. Broken images        (cannot be opened)
  2. Tiny images          (too small to be useful)
  3. Duplicate images     (exact copies). A copy in BOTH train and test is
                          "data leakage": the model sees the test answer
                          while learning, so the results look better than they are.
  4. Class counts         (how many images per class in train / valid / test)

By default it only REPORTS. Add --fix to MOVE bad files into data/quarantine
(nothing is deleted, so you can always move them back).

Run:  python scripts/06_photo_check.py              # report only
      python scripts/06_photo_check.py --fix        # report + move bad files
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from PIL import Image
from tqdm import tqdm

from car_part_retrieval.config import DATA, KAGGLE_50, OUTPUTS, ensure_dirs
from car_part_retrieval.utils import class_name, list_images, split_name

SPLIT_RANK = {"train": 0, "val": 1, "test": 2, "unknown": 3}   # which copy we keep


def file_hash(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect(path):
    """Return (ok, width, height, mode)."""
    try:
        with Image.open(path) as im:
            im.verify()                       # quick integrity check
        with Image.open(path) as im:
            im.load()                         # really decode the pixels
            return True, im.size[0], im.size[1], im.mode
    except Exception:                         # noqa: BLE001
        return False, 0, 0, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", default=str(KAGGLE_50))
    ap.add_argument("--min-size", type=int, default=64, help="smallest allowed side, in pixels")
    ap.add_argument("--fix", action="store_true", help="move bad files to the quarantine folder")
    ap.add_argument("--quarantine-dir", default=str(DATA / "quarantine"))
    ap.add_argument("--out-dir", default=str(OUTPUTS / "photo_check"))
    args = ap.parse_args()

    ensure_dirs()
    root = Path(args.images_dir)
    images = list_images(root) if root.exists() else []
    if not images:
        sys.exit(f"No images found in {root}\nCheck KAGGLE_50 in car_part_retrieval/config.py.")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for p in tqdm(images, desc="Checking images"):
        ok, w, h, mode = inspect(p)
        rows.append({"path": str(p), "rel": str(p.relative_to(root)), "cls": class_name(p),
                     "split": split_name(p, root), "ok": ok, "width": w, "height": h,
                     "mode": mode, "hash": file_hash(p) if ok else ""})
    df = pd.DataFrame(rows)

    # ---- 1. broken + 2. tiny ----
    broken = df[~df["ok"]]
    tiny = df[df["ok"] & (df[["width", "height"]].min(axis=1) < args.min_size)]

    # ---- 3. duplicates ----
    good = df[df["ok"]].copy()
    good["rank"] = good["split"].map(SPLIT_RANK)
    good = good.sort_values(["rank", "path"])
    good["is_dup"] = good.duplicated("hash", keep="first")      # first = best split kept
    dups = good[good["is_dup"]]
    first = good[~good["is_dup"]].set_index("hash")
    dups = dups.assign(kept_in=dups["hash"].map(first["split"]),
                       kept_class=dups["hash"].map(first["cls"]))
    leak = dups[(dups["split"] != dups["kept_in"])]
    label_conflict = dups[dups["cls"] != dups["kept_class"]]

    # ---- 4. class counts ----
    counts = df[df["ok"]].pivot_table(index="cls", columns="split", values="path",
                                      aggfunc="count", fill_value=0)
    counts["total"] = counts.sum(axis=1)

    # ---- print summary ----
    lines = [
        f"Folder checked        : {root}",
        f"Total images          : {len(df)}",
        f"Classes               : {df['cls'].nunique()}",
        f"Images per split      : {df['split'].value_counts().to_dict()}",
        f"Image size (w x h)    : min {df[df.ok]['width'].min()}x{df[df.ok]['height'].min()}, "
        f"max {df[df.ok]['width'].max()}x{df[df.ok]['height'].max()}",
        f"Broken images         : {len(broken)}",
        f"Tiny images (<{args.min_size}px)  : {len(tiny)}",
        f"Duplicate images      : {len(dups)}",
        f"  of which LEAKAGE    : {len(leak)}   (same image in different splits)",
        f"  same image, 2 labels: {len(label_conflict)}",
        f"Smallest class (train): {counts['train'].min() if 'train' in counts else 'n/a'}",
        f"Largest class (train) : {counts['train'].max() if 'train' in counts else 'n/a'}",
    ]
    for need in ("train", "test"):
        if need not in counts.columns:
            lines.append(f"WARNING: no '{need}' images found. Check folder names.")
    if df["split"].eq("unknown").any():
        lines.append("WARNING: some images are not inside train/valid/test folders.")
    summary = "\n".join(lines)
    print("\n" + summary)

    df.drop(columns=["hash"]).to_csv(out_dir / "file_report.csv", index=False)
    counts.to_csv(out_dir / "class_counts.csv")
    dups.drop(columns=["rank"]).to_csv(out_dir / "duplicates.csv", index=False)
    (out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print("\nReports saved in:", out_dir)

    # ---- optional fix ----
    to_move = pd.concat([broken["path"], tiny["path"], dups["path"]]).drop_duplicates().tolist()
    if not args.fix:
        print(f"\n{len(to_move)} files would be moved. Run again with --fix to move them.")
        return
    q = Path(args.quarantine_dir)
    for p in to_move:
        dest = q / Path(p).relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(p, dest)
    print(f"\nMoved {len(to_move)} files to {q}")
    print("Now run this script again: all counts should be 0 except the class sizes.")


if __name__ == "__main__":
    main()
