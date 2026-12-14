"""DEMO - Car Part Retrieval: photo in -> part out, or an honest "No Match".

    python demo.py path/to/photo.jpg                  # image path, CLIP + adapter (v2)
    python demo.py path/to/photo.jpg --ocr            # + read the label and check the catalogue
    python demo.py path/to/photo.jpg --no-adapter     # Progress 4 version (plain CLIP, v1)
    python demo.py path/to/photo.jpg --threshold 0.85 # override the No Match cut-off
    python demo.py path/to/photo.jpg --tag vitl14     # bigger CLIP ViT-L/14 (slower, see README)
    python demo.py path/to/photo.jpg --detect         # YOLOv8 finds and crops the part first

What happens:
  0. With --detect, YOLOv8 crops the part (no confident box -> the whole photo, src/detect.py).
  1. CLIP turns the photo into numbers; the adapter (scripts/11_adapter.py) sharpens them.
  2. FAISS finds the most similar catalogue photos.
  3. With --ocr, PaddleOCR reads the label and src/fusion.py decides in this order:
     exact part number -> close part number that the image agrees with -> image -> No Match.
  4. On No Match it explains why and how to take a better photo.

Needs once: python scripts/03_clip_faiss.py (gallery), scripts/11_adapter.py (adapter),
            scripts/12_compare.py (adapter threshold in config.yaml).
Live demo tip: set HF_HUB_OFFLINE=1 so a weak connection cannot stall the model load.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import faiss
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.adapter import apply_adapter, load_adapter
from src.config import CATALOGUE, OCR_MIN_CONF, OUTPUTS
from src.embed import embed_pils, has_split, load_clip, load_split, model_info, open_rgb
from src.fusion import decide, match_part_numbers
from src.no_match import load_config
from src.quality import photo_tips


# made-up demo catalogue (scripts/15_hybrid_test.py) if present, else the small template
DEFAULT_CATALOGUE = next((p for p in (CATALOGUE / "catalogue.csv", CATALOGUE / "demo_catalogue.csv",
                                      CATALOGUE / "catalogue_template.csv") if p.exists()),
                         CATALOGUE / "catalogue_template.csv")


def thresholds_for(tag):
    """(v2 threshold, v1 threshold). 'original' reads config.yaml; another tag (e.g. vitl14)
    reads outputs/compare/thresholds.json, written by scripts/12_compare.py."""
    if tag == "original":
        cfg = load_config()
        return cfg.get("adapter_threshold"), cfg.get("no_match_threshold")
    f = OUTPUTS / "compare" / "thresholds.json"
    th = json.loads(f.read_text()) if f.exists() else {}
    return th.get(f"{tag}:CLIP + adapter (v2)"), th.get(f"{tag}:plain CLIP (v1)")


def flat_index(x):
    index = faiss.IndexFlatIP(x.shape[1])
    index.add(x)
    return index


def build_gallery(tag, use_adapter):
    """Returns (index, labels, paths, adapter or None, threshold, version name)."""
    t_v2, t_v1 = thresholds_for(tag)
    ad_path = OUTPUTS / "adapter" / tag / "adapter.pt"
    if use_adapter and ad_path.exists() and t_v2 is not None:
        emb, labels, meta = load_split(tag, "train")
        adapter, _ = load_adapter(ad_path)
        return flat_index(apply_adapter(adapter, emb)), labels, meta["path"].tolist(), adapter, \
            float(t_v2), "v2: CLIP + adapter"
    if use_adapter:
        print("(No adapter or adapter threshold found - using plain CLIP. "
              "Run scripts/11_adapter.py and scripts/12_compare.py.)")
    if t_v1 is None:
        sys.exit("No plain-CLIP threshold found. Run scripts/08_no_match.py or scripts/12_compare.py.")
    base = OUTPUTS / "clip_faiss" / tag
    if (base / "gallery.index").exists():
        meta = pd.read_csv(base / "gallery_meta.csv")
        return faiss.read_index(str(base / "gallery.index")), meta["cls"].str.upper().to_numpy(), \
            meta["path"].tolist(), None, float(t_v1), "v1: plain CLIP"
    if has_split(tag, "train"):
        emb, labels, meta = load_split(tag, "train")
        return flat_index(emb), labels, meta["path"].tolist(), None, float(t_v1), "v1: plain CLIP"
    sys.exit(f"Gallery not found in {base}. Build it once:  python scripts/03_clip_faiss.py")


def read_label(photo, catalogue_csv):
    from src.ocr import build_ocr, read_text
    cat = pd.read_csv(catalogue_csv).fillna("")
    lines = [t for t, s in read_text(build_ocr(), photo) if s >= OCR_MIN_CONF]
    part_type = {}
    if "category" in cat.columns:
        part_type = dict(zip(cat["part_number"].astype(str), cat["category"].astype(str).str.upper()))
    return lines, match_part_numbers(lines, cat["part_number"].astype(str)), part_type


def save_result_image(query_img, matches, title, out_path, thumb=200):
    canvas = Image.new("RGB", ((1 + len(matches)) * thumb, thumb + 46), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), title[:100], fill="black")
    tiles = [(query_img, "YOUR PHOTO")] + [(open_rgb(p), f"{c} {s:.2f}") for c, s, p in matches]
    for i, (img, label) in enumerate(tiles):
        canvas.paste(img.resize((thumb, thumb)), (i * thumb, 28))
        draw.text((i * thumb + 4, thumb + 30), label[:30], fill="black")
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="path to the car-part photo (jpg/png/webp...)")
    ap.add_argument("--tag", default="original", help="embedding sub-folder in outputs/clip_faiss")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=None, help="override the No Match cut-off")
    ap.add_argument("--no-adapter", action="store_true", help="use the Progress 4 version (plain CLIP)")
    ap.add_argument("--ocr", action="store_true", help="also read the label (PaddleOCR) and check the catalogue")
    ap.add_argument("--catalogue", default=str(DEFAULT_CATALOGUE),
                    help="CSV with part_number (+ category = class name, to check photo and label agree)")
    ap.add_argument("--detect", action="store_true", help="crop the part with YOLOv8 first")
    ap.add_argument("--weights", default=str(OUTPUTS / "yolo" / "carparts_seg" / "weights" / "best.pt"),
                    help="YOLOv8 weights for --detect (Member 4's best.pt)")
    ap.add_argument("--no-image", action="store_true", help="do not save the result picture")
    args = ap.parse_args()

    qpath = Path(args.image)
    if not qpath.exists():
        sys.exit(f"Image not found: {qpath}")
    try:
        photo = open_rgb(qpath, exif=True)
    except Exception as e:                                   # noqa: BLE001
        sys.exit(f"Could not read the image: {e}")

    query_img = photo
    if args.detect:
        if not Path(args.weights).exists():
            sys.exit(f"YOLO weights not found: {args.weights}\n"
                     "Put Member 4's best.pt there, or pass --weights path/to/best.pt.")
        from src.detect import crop_part, load_detector
        query_img, found = crop_part(load_detector(args.weights), photo)
        print(f"YOLO: found {found['class']} (confidence {found['conf']:.2f}) -> searching with the crop"
              if found["found"] else "YOLO: no confident box -> searching with the whole photo")

    index, labels, paths, adapter, t, version = build_gallery(args.tag, not args.no_adapter)
    if args.threshold is not None:
        t = args.threshold
    info = model_info(args.tag)
    version += f" ({info['model']})"
    print(f"Loading CLIP... {version}")
    model, preprocess, device = load_clip(info["model"], info["pretrained"])
    q = embed_pils([query_img], model, preprocess, device)
    if adapter is not None:
        q = apply_adapter(adapter, q)
    scores, ids = index.search(q, min(args.topk, index.ntotal))
    matches = [(str(labels[j]), float(s), paths[j]) for j, s in zip(ids[0], scores[0])]

    hits, part_type, lines = [], {}, []
    if args.ocr:
        print("Reading the label with PaddleOCR...")
        lines, hits, part_type = read_label(qpath, args.catalogue)

    dec = decide([(c, s) for c, s, _ in matches], t, hits, part_type)

    print("\n=== Car Part Retrieval - Demo ===")
    print(f"Photo   : {qpath}")
    print(f"Version : {version} | gallery {index.ntotal} photos, {len(set(labels))} part types | t = {t:.3f}")
    print("\nMost similar catalogue photos:")
    for rank, (c, s, _) in enumerate(matches, 1):
        print(f"  {rank}. {c:<24} similarity {s:.3f}")
    if args.ocr:
        print(f"\nText read (confidence >= {OCR_MIN_CONF}): {lines if lines else 'none'}")
        print(f"Catalogue numbers found: {[f'{h.part_number} ({h.kind})' for h in hits] or 'none'}")

    print(f"\nDecision: [ {dec.status} ]  route: {dec.route}")
    print(f"  {dec.message}")
    if dec.needs_check:
        print("  !! Flagged for a human check.")
    if dec.status == "NO MATCH":
        for tip in photo_tips(photo):
            print(f"  Tip: {tip}")
    elif dec.route == "image":
        print("  (Image route gives the part TYPE. The exact part number needs the label: use --ocr.)")

    if not args.no_image:
        out_dir = OUTPUTS / "demo"
        out_dir.mkdir(parents=True, exist_ok=True)
        title = f"{dec.status}: {dec.answer}" if dec.status == "MATCH" else \
            f"NO MATCH (best {matches[0][1]:.2f} < t {t:.2f})"
        save_result_image(query_img, matches, title, out_dir / "demo_result.png")
        print(f"\nSaved picture: {out_dir / 'demo_result.png'}")


if __name__ == "__main__":
    main()
