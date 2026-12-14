"""STEP 1 - YOLOv8: fine-tune on the Carparts Segmentation dataset.

The default YOLOv8 weights know COCO objects (cars, people...), NOT car parts,
so we fine-tune first. Use a GPU if you can (Google Colab is fine); on CPU use
--epochs 5 just to see it work.

Run:  python scripts/01_yolo_train.py --epochs 20
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO, settings

from src.config import OUTPUTS, RAW, YOLO_BASE, ensure_dirs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--model", default=YOLO_BASE)
    args = ap.parse_args()

    ensure_dirs()
    settings.update({"datasets_dir": str(RAW)})

    model = YOLO(args.model)
    model.train(
        data="carparts-seg.yaml",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(OUTPUTS / "yolo"),
        name="carparts_seg",
        exist_ok=True,
    )
    metrics = model.val()
    print("\nBox mAP50    :", metrics.box.map50)
    print("Best weights :", model.trainer.best)


if __name__ == "__main__":
    main()
