"""STEP 2 - YOLOv8: detect the part and crop it.

Saves one crop per image (same folder layout as the input) so the next steps
(CLIP, OCR) can run on the crops. If nothing is detected, the FULL image is
kept and flagged `used_fallback=True`. Look at that number: the Kaggle set has
engine/suspension parts, but the detector was trained on BODY parts, so many
images will fall back. That is a finding worth reporting, not a bug.

Run:  python scripts/02_yolo_detect_crop.py
      python scripts/02_yolo_detect_crop.py --limit 50
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

from src.config import CROPS, KAGGLE_50, OUTPUTS, ensure_dirs
from src.utils import list_images, sample_images


def main():
    default_weights = OUTPUTS / "yolo" / "carparts_seg" / "weights" / "best.pt"
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(default_weights))
    ap.add_argument("--source", default=str(KAGGLE_50))
    ap.add_argument("--out", default=str(CROPS))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--pad", type=float, default=0.05, help="extra margin around the box")
    ap.add_argument("--limit", type=int, default=0, help="0 = all images")
    args = ap.parse_args()

    ensure_dirs()
    source, out = Path(args.source), Path(args.out)
    if not Path(args.weights).exists():
        sys.exit(f"Weights not found: {args.weights}\nRun scripts/01_yolo_train.py first.")

    model = YOLO(args.weights)
    images = sample_images(list_images(source), args.limit)
    if not images:
        sys.exit(f"No images in {source}")

    rows = []
    for img_path in tqdm(images, desc="YOLOv8 detect + crop"):
        res = model.predict(str(img_path), conf=args.conf, verbose=False)[0]
        im = Image.open(img_path).convert("RGB")
        w, h = im.size
        n = len(res.boxes)

        if n > 0:
            i = int(res.boxes.conf.argmax())                  # most confident box
            x1, y1, x2, y2 = res.boxes.xyxy[i].tolist()
            label = res.names[int(res.boxes.cls[i])]
            conf = float(res.boxes.conf[i])
            px, py = (x2 - x1) * args.pad, (y2 - y1) * args.pad
            box = (max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py))
            crop, fallback = im.crop(tuple(int(v) for v in box)), False
        else:
            crop, label, conf, fallback = im, "", 0.0, True

        out_path = out / img_path.relative_to(source).with_suffix(".jpg")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(out_path, quality=95)
        rows.append({"image": str(img_path), "crop": str(out_path), "n_detections": n,
                     "best_label": label, "best_conf": round(conf, 3),
                     "used_fallback": fallback})

    df = pd.DataFrame(rows)
    csv_path = OUTPUTS / "yolo" / "detections.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    print(f"\nImages processed : {len(df)}")
    print(f"Detected a part  : {(~df['used_fallback']).sum()}  "
          f"({100 * (~df['used_fallback']).mean():.1f}%)")
    print(f"Fallback (full)  : {df['used_fallback'].sum()}")
    print("Crops saved to   :", out)
    print("Log saved to     :", csv_path)


if __name__ == "__main__":
    main()
