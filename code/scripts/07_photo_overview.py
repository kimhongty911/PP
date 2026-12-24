"""STEP 7 - Understand the data.

Part A (no model needed, runs in about a minute)
  - counts: how many images, how many classes, images per class
  - picture sheets: 8 random train images per class, so YOU can SEE the data
    (look for: same part from different angles, look-alike classes, bad photos)

Part B (needs the results of step 03)
  - finds test images that have a near-copy in train (same part, other angle).
    If there are many, your Recall score looks better than the real world.

Run:  python scripts/07_photo_overview.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from PIL import Image, ImageDraw

from car_part_retrieval.config import KAGGLE_50, OUTPUTS, ensure_dirs
from car_part_retrieval.utils import class_name, list_images, split_name


def sheet(rows, out_path, thumb):
    """rows = [(label, [image paths])] -> one picture, one row per label."""
    n_cols = max(len(r[1]) for r in rows)
    row_h = thumb + 14
    canvas = Image.new("RGB", (n_cols * thumb, len(rows) * row_h), "white")
    draw = ImageDraw.Draw(canvas)
    for r, (label, paths) in enumerate(rows):
        y = r * row_h
        draw.text((2, y + 1), str(label)[:60], fill="black")
        for c, p in enumerate(paths):
            canvas.paste(Image.open(p).convert("RGB").resize((thumb, thumb)), (c * thumb, y + 14))
    canvas.save(out_path)


def part_a(args, out_dir):
    root = Path(args.images_dir)
    images = list_images(root)
    if not images:
        sys.exit(f"No images in {root}. Check KAGGLE_50 in car_part_retrieval/config.py")
    df = pd.DataFrame({"path": [str(p) for p in images],
                       "cls": [class_name(p) for p in images],
                       "split": [split_name(p, root) for p in images]})

    print("=== PART A: counts ===")
    print("Total images :", len(df))
    print("Classes      :", df["cls"].nunique())
    print("Per split    :", df["split"].value_counts().to_dict())
    train = df[df["split"] == "train"].groupby("cls").size().sort_values()
    print(f"Train per class: min={train.min()}, median={int(train.median())}, max={train.max()}")
    print("Smallest classes:", train.head(5).to_dict())
    print("Largest classes :", train.tail(5).to_dict())
    counts = df.pivot_table(index="cls", columns="split", values="path",
                            aggfunc="count", fill_value=0)
    counts.to_csv(out_dir / "class_counts.csv")

    classes = sorted(df["cls"].unique())
    tr = df[df["split"] == "train"]
    rows = []
    for c in classes:
        pool = tr[tr["cls"] == c]["path"]
        pick = pool.sample(min(args.per_class, len(pool)), random_state=0).tolist()
        rows.append((f"{c}  (train: {len(pool)})", pick))
    for i in range(0, len(rows), 25):                         # 25 classes per picture
        f = out_dir / f"overview_{i // 25 + 1}.png"
        sheet(rows[i:i + 25], f, args.thumb)
        print("Saved picture sheet:", f)


def part_b(args, out_dir):
    print("\n=== PART B: near-copies between test and train ===")
    res_path = Path(args.results)
    if not res_path.exists():
        print(f"Not available yet. Run step 03 first (needs {res_path}).")
        return
    res = pd.read_csv(res_path)
    if "top1_path" not in res.columns:
        print("results.csv has no 'top1_path'. Use the updated 03_build_photo_index.py and run it again.")
        return

    s = res["top1_score"]
    print("Similarity of each test image to its closest train image (1.0 = identical):")
    print(f"  median={s.median():.3f}  90%={s.quantile(.9):.3f}  99%={s.quantile(.99):.3f}  max={s.max():.3f}")
    close = res[res["top1_score"] >= args.threshold].sort_values("top1_score", ascending=False)
    same = (close["true_cls"] == close["pred_top1"]).sum()
    print(f"Test images with score >= {args.threshold}: {len(close)} of {len(res)} "
          f"({100 * len(close) / len(res):.1f}%), same class: {same}")
    close.to_csv(out_dir / "near_copies.csv", index=False)

    top = res.sort_values("top1_score", ascending=False).head(args.pairs)
    rows = [(f"score {r.top1_score:.3f} | true: {r.true_cls} | closest train: {r.pred_top1}",
             [r.query, r.top1_path]) for r in top.itertuples()]
    sheet(rows, out_dir / "near_copy_pairs.png", 160)
    print("Saved:", out_dir / "near_copy_pairs.png",
          "<- LOOK at it: left = test image, right = its closest train image.")
    print("If the pairs show the same part from another angle, say so in your report.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", default=str(KAGGLE_50))
    ap.add_argument("--per-class", type=int, default=8)
    ap.add_argument("--thumb", type=int, default=96)
    ap.add_argument("--results", default=str(OUTPUTS / "photo_index" / "original" / "results.csv"))
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--pairs", type=int, default=12)
    ap.add_argument("--out-dir", default=str(OUTPUTS / "photo_overview"))
    args = ap.parse_args()

    ensure_dirs()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    part_a(args, out_dir)
    part_b(args, out_dir)


if __name__ == "__main__":
    main()
