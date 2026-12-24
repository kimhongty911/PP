"""STEP 1 - YOLOv8: fine-tune on the Carparts Segmentation dataset.

The default YOLOv8 weights know COCO objects (cars, people...), NOT car parts,
so we fine-tune first. It needs a graphics card (Google Colab is fine).

Member 4's recipe (Colab notebook "yolo_train_colab", T4 GPU): yolov8n-seg.pt, 50 epochs,
image size 640, batch 16, seed 0. The same recipe on our own GPU:
  python scripts/01_train_part_detector.py --epochs 50 --name carparts_seg_50ep_rerun --workers 4

After training, best.pt is scored on the val AND test splits (like Member 4's notebook) and
the numbers are saved next to the weights: outputs/part_detector/<name>/final_metrics.csv.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from ultralytics import YOLO, settings

from car_part_retrieval.config import OUTPUTS, RAW, YOLO_BASE, ensure_dirs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--model", default=YOLO_BASE)
    ap.add_argument("--name", default="carparts_seg_50ep_rerun", help="run folder in outputs/part_detector/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="0 = first GPU, cpu = CPU (default: GPU if there is one)")
    ap.add_argument("--workers", type=int, default=8,
                    help="photo-loading processes; use 4 on a laptop with little free memory")
    args = ap.parse_args()

    ensure_dirs()
    settings.update({"datasets_dir": str(RAW)})

    model = YOLO(args.model)
    model.train(
        data="carparts-seg.yaml",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        device=args.device,
        workers=args.workers,
        project=str(OUTPUTS / "part_detector"),
        name=args.name,
        exist_ok=True,
    )
    best_path = Path(model.trainer.best)
    best = YOLO(str(best_path))
    rows = []
    for split in ("val", "test"):
        m = best.val(data="carparts-seg.yaml", split=split, imgsz=args.imgsz, device=args.device,
                     plots=False, verbose=False)
        rows.append({"split": split, "box mAP50": round(m.box.map50, 3), "box mAP50-95": round(m.box.map, 3),
                     "mask mAP50": round(m.seg.map50, 3), "mask mAP50-95": round(m.seg.map, 3)})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(best_path.parent.parent / "final_metrics.csv", index=False)
    print("\n" + metrics.to_string(index=False))
    print("Best weights :", best_path)


if __name__ == "__main__":
    main()
