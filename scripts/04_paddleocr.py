"""STEP 3 - PaddleOCR: read text and pull out part-number candidates.

Reads text from images, keeps only lines with confidence >= --min-conf
(low-confidence text is ignored, as in your slides), and extracts strings that
look like part numbers (5+ characters with at least one digit).

NOTE: OCR needs resolution. The Kaggle set is 224x224, so expect poor results
there. That is a useful finding. Real label photos work much better.

Run:  python scripts/04_paddleocr.py --images-dir data/processed/crops --limit 50
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from tqdm import tqdm

from src.config import CROPS, KAGGLE_50, OCR_LANG, OCR_MIN_CONF, OUTPUTS, ensure_dirs
from src.utils import list_images, part_candidates, sample_images


def build_ocr(lang):
    """enable_mkldnn=False avoids a crash seen on Windows CPU
    ("ConvertPirAttribute2RuntimeAttribute not support ...")."""
    from paddleocr import PaddleOCR
    base = dict(lang=lang, use_doc_orientation_classify=False,
                use_doc_unwarping=False, use_textline_orientation=False)
    for extra in ({"enable_mkldnn": False}, {}):          # PaddleOCR 3.x
        try:
            return PaddleOCR(**base, **extra)
        except (TypeError, ValueError):
            continue
    return PaddleOCR(lang=lang, use_angle_cls=True)        # older 2.x


def read_text(ocr, path):
    """Return a list of (text, confidence). Works with PaddleOCR 3.x and 2.x."""
    items = []
    if hasattr(ocr, "predict"):                            # 3.x
        for res in ocr.predict(str(path)):
            for t, s in zip(res["rec_texts"], res["rec_scores"]):
                items.append((str(t), float(s)))
    else:                                                  # 2.x
        for page in ocr.ocr(str(path), cls=True) or []:
            for line in page or []:
                _, (t, s) = line
                items.append((str(t), float(s)))
    return items


def main():
    ap = argparse.ArgumentParser()
    default_dir = CROPS if CROPS.exists() and any(CROPS.rglob("*.jpg")) else KAGGLE_50
    ap.add_argument("--images-dir", default=str(default_dir))
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--min-conf", type=float, default=OCR_MIN_CONF)
    ap.add_argument("--lang", default=OCR_LANG)
    args = ap.parse_args()

    ensure_dirs()
    images = sample_images(list_images(args.images_dir), args.limit)
    if not images:
        sys.exit(f"No images in {args.images_dir}")
    print(f"Running PaddleOCR on {len(images)} images from {args.images_dir}")
    ocr = build_ocr(args.lang)

    rows = []
    n_failed, first_error = 0, None
    for p in tqdm(images, desc="PaddleOCR"):
        try:
            items = read_text(ocr, p)
        except Exception as e:                             # noqa: BLE001
            n_failed += 1
            first_error = first_error or str(e).strip().splitlines()[0]
            items = []
        kept = [(t, s) for t, s in items if s >= args.min_conf]
        texts = [t for t, _ in kept]
        rows.append({"image": str(p),
                     "n_lines_found": len(items),
                     "n_lines_kept": len(kept),
                     "text_all": " ".join(texts),
                     "part_candidates": "|".join(part_candidates(texts)),
                     "raw": json.dumps([{"text": t, "conf": round(s, 3)} for t, s in items],
                                       ensure_ascii=False)})

    if n_failed == len(images):
        sys.exit("\nOCR CRASHED on every image, so there is NO result to report.\n"
                 f"Error: {first_error}\n"
                 "Do not write '0% text found'. Send this error to your helper, "
                 "or run this step on Google Colab.")
    if n_failed:
        print(f"\nWARNING: OCR crashed on {n_failed} of {len(images)} images "
              f"({first_error}). Those are NOT counted as 'no text'.")

    df = pd.DataFrame(rows)
    out_dir = OUTPUTS / "ocr"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "ocr_results.csv", index=False)

    ok = len(df) - n_failed
    print(f"\nImages OCR actually ran on   : {ok} of {len(df)}")
    with_text = (df["n_lines_kept"] > 0).mean()
    with_pn = (df["part_candidates"] != "").mean()
    print(f"\nImages with any trusted text : {100 * with_text:.1f}%")
    print(f"Images with a part-number-like string: {100 * with_pn:.1f}%")
    print("Saved:", out_dir / "ocr_results.csv")
    print("\nExamples:")
    print(df[df["n_lines_kept"] > 0][["image", "text_all", "part_candidates"]]
          .head(5).to_string(max_colwidth=50))


if __name__ == "__main__":
    main()
