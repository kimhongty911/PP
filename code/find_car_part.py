"""FIND A CAR PART on the command line: a photo or typed text in -> a part out, or an honest "No Match".

Project: Data Analysis and Machine Learning for Car Part Retrieval (Group 7).

    python find_car_part.py path/to/photo.jpg                  # the complete workflow
    python find_car_part.py path/to/photo.jpg --no-yolo        # search with the whole photo
    python find_car_part.py path/to/photo.jpg --no-label       # do not read the label
    python find_car_part.py path/to/photo.jpg --tag original   # the smaller, faster CLIP (ViT-B/32)
    python find_car_part.py path/to/photo.jpg --no-adapter     # CLIP without our adapter
    python find_car_part.py path/to/photo.jpg --threshold 0.85 # one own No Match limit
    python find_car_part.py --text "plaquettes de frein avant" # typed search: part number or words, any language

The workflow for a photo, the same as in the web app:
  1. YOLOv8 finds and crops the part (car_part_retrieval/part_detector.py).
  2. Image branch: CLIP turns the photo into numbers, our adapter sharpens them, FAISS finds the most similar photos.
     Text branch:  PaddleOCR reads the label. A part number is looked up in the catalogue; the words go through
                   BGE-M3, and FAISS finds the catalogue text with the same meaning.
  3. Both branches are combined, and the candidate parts are put in order (car_part_retrieval/hybrid_decision.py).
  4. The answer is a part number, a part type with its parts, or "No Match" with tips for a better photo.
With --text: part number first (exact, then one slip away), then a known name, then the meaning (BGE-M3 and FAISS).

Catalogue: data/catalogue/real_shop_catalogue.csv (real Amazon listings, scripts/19_get_real_data.py) if it exists,
else the made-up data/catalogue/shop_catalogue.csv. Another one: --catalogue.
Live demo tip: set HF_HUB_OFFLINE=1 so a weak connection cannot stall the model load.
"""
import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from car_part_retrieval.clip_adapter import apply_adapter, load_adapter
from car_part_retrieval.config import CATALOGUE, OCR_MIN_CONF, OUTPUTS, catalogue_photo_file
from car_part_retrieval.hybrid_decision import decide, match_part_numbers, rank_parts
from car_part_retrieval.no_match import low_threshold_for, text_threshold_for, thresholds_for
from car_part_retrieval.photo_embeddings import embed_pils, has_split, load_clip, load_split, model_info, open_rgb
from car_part_retrieval.photo_tips import photo_tips
from car_part_retrieval.vector_search import VectorIndex

TITLE = "Data Analysis and Machine Learning for Car Part Retrieval"
DEFAULT_CATALOGUE = next((p for p in (CATALOGUE / "real_shop_catalogue.csv", CATALOGUE / "shop_catalogue.csv")
                          if p.exists()), CATALOGUE / "shop_catalogue.csv")
MAX_ROWS = 5          # parts shown per answer; the real catalogue has up to 40 parts per type


# ------------------------------------------------------------------ the two branches
class ImageBranch:
    """CLIP (+ adapter) and FAISS: photo -> the most similar photos of the gallery."""

    def __init__(self, tag, use_adapter=True):
        if not has_split(tag, "train"):
            sys.exit(f"No photo index for '{tag}'. Build it once:  python scripts/10_embed_all_photos.py")
        vectors, labels, meta = load_split(tag, "train")
        file, (sure, plain) = OUTPUTS / "clip_adapter" / tag / "adapter.pt", thresholds_for(tag)
        self.adapter = load_adapter(file)[0] if use_adapter and file.exists() and sure is not None else None
        self.sure = sure if self.adapter is not None else plain                       # from here on we are sure
        self.low = low_threshold_for(tag) if self.adapter is not None else None       # from here on "probably"
        if self.sure is None:
            sys.exit("No limit found. Run scripts/12_senior_vs_ours.py once.")
        info = model_info(tag)
        self.name = f"{info['model']}{' + adapter' if self.adapter is not None else ''}"
        self.index = VectorIndex(self._sharpen(vectors), np.arange(len(labels)))
        self.labels, self.paths = labels, meta["path"]
        self.clip = load_clip(info["model"], info["pretrained"])

    def _sharpen(self, vectors):
        return vectors if self.adapter is None else apply_adapter(self.adapter, vectors)

    def look(self, photo, k=5):
        """(CLIP vector of the photo, [(part type, similarity, gallery photo)] best first)"""
        vector = embed_pils([photo], *self.clip)[0]
        near = self.index.nearest(self._sharpen(vector[None]), k)
        return vector, [(str(self.labels[i]), s, self.paths[i]) for i, s in near]


@dataclass
class Label:
    """What the text branch found on the photo."""
    lines: list = field(default_factory=list)
    hits: list = field(default_factory=list)          # part numbers of the catalogue
    meant: tuple | None = None                        # (part type, similarity) of the words
    words: object = None                              # similarity of the words to every catalogue row


def read_label(photo, cat):
    """PaddleOCR -> part numbers, and BGE-M3 + FAISS -> the meaning of the words."""
    from car_part_retrieval.label_reader import get_reader_files, load_reader, read_image
    from car_part_retrieval.typed_search import TextSearcher, label_words
    get_reader_files()                                       # only the first time (31 MB)
    label = Label([text for text, conf in read_image(load_reader(), photo) if conf >= OCR_MIN_CONF])
    label.hits = match_part_numbers(label.lines, cat["part_number"])
    if label_words(label.lines) and "category" in cat:
        label.words = TextSearcher(cat).similarity(label_words(label.lines))
        best = int(label.words.argmax())
        label.meant = (cat.at[best, "category"].upper(), float(label.words[best]))
    return label


# ------------------------------------------------------------------ the candidate parts
def parts_in_order(cat, dec, look=None, words=None, tag="vitl14"):
    """The catalogue rows of the answer, best first: photo and text most like the customer's photo."""
    if dec.status != "MATCH":
        return cat.iloc[:0]
    if "part number" in dec.route:
        return cat[cat["part_number"] == dec.answer]
    if "category" not in cat:
        return cat.iloc[:0]
    rows = cat[cat["category"].str.upper() == str(dec.answer).upper()]
    alike = np.full(len(rows), np.nan)
    if look is not None and "product_id" in cat and catalogue_photo_file(tag).exists():
        saved = np.load(catalogue_photo_file(tag))
        vector_of = dict(zip(saved["product_id"], saved["vectors"], strict=True))
        alike = np.array([vector_of[p] @ look if p in vector_of else np.nan for p in rows["product_id"]])
    popular = pd.to_numeric(rows["n_ratings"], errors="coerce").fillna(0) if "n_ratings" in rows else None
    return rows.iloc[rank_parts(alike, None if words is None else words[rows.index], popular)]


def row_lines(rows, max_rows=MAX_ROWS):
    """One line per catalogue row: number, name, brand, price, stock (+ fitting cars if there is only one row)."""
    out = []
    for r in rows.head(max_rows).to_dict("records"):
        stock = r.get("stock_quantity", "")
        rating = f"{r['rating']} stars ({r['n_ratings']} ratings)" if r.get("n_ratings") else ""
        bits = [r.get("brand", ""),
                f"${float(r['price_usd']):.2f}" if r.get("price_usd") else "",
                "" if stock == "" else "out of stock" if int(stock) == 0 else f"{stock} in stock", rating]
        bits = [b for b in bits if b]
        name = r.get("name", "")
        name = name if len(name) <= 70 else name[:67] + "..."
        out.append(f"  {r['part_number']:<14} {name}" + (f" | {' | '.join(bits)}" if bits else ""))
        if len(rows) == 1 and r.get("fits"):
            out.append(f"  {'':<14} fits: {r['fits']}")
    if len(rows) > max_rows:
        out.append(f"  ... and {len(rows) - max_rows} more of this type in the catalogue")
    return out


def save_result_image(photo, box, matches, title, out_path, thumb=200):
    """One picture of the answer: the photo, the part that YOLOv8 cut out (box, or None), the nearest photos."""
    tiles = [(photo, "YOUR PHOTO")]
    if box:
        marked = photo.copy()
        ImageDraw.Draw(marked).rectangle(box, outline="red", width=max(3, photo.width // 100))
        tiles = [(marked, "YOUR PHOTO"), (photo.crop(tuple(int(v) for v in box)), "FOUND BY YOLOv8")]
    tiles += [(open_rgb(p), f"{c} {s:.2f}") for c, s, p in matches]
    canvas = Image.new("RGB", (len(tiles) * thumb, thumb + 46), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), title[:100], fill="black")
    for i, (img, label) in enumerate(tiles):
        canvas.paste(ImageOps.pad(img, (thumb - 4, thumb - 4), Image.Resampling.BICUBIC, "white"), (i * thumb + 2, 30))
        draw.text((i * thumb + 4, thumb + 30), label[:30], fill="black")
    canvas.save(out_path)


# ------------------------------------------------------------------ typed text
def text_search(query, cat, catalogue_csv):
    """--text: part number first, then a known name, then the meaning with its own No Match limit."""
    from car_part_retrieval.typed_search import TextSearcher
    t, key = text_threshold_for(catalogue_csv)
    if t is None:
        script = "scripts/20_real_typed_search_test.py" if key.endswith("_real") else "scripts/17_typed_search_test.py"
        sys.exit(f"No {key} in config.yaml. Run once:  python {script}")
    print("Loading BGE-M3 (text model)...")
    ans = TextSearcher(cat).search(query, float(t))
    print(f"\n=== {TITLE} - Text search ===")
    print(f"Query    : {query}")
    print(f"Catalogue: {Path(catalogue_csv).name}, {len(cat)} parts | BGE-M3 limit {float(t):.3f}")
    print(f"\nDecision: [ {ans.status} ]  route: {ans.route}")
    print(f"  {ans.message}")
    if ans.status == "MATCH":
        rows = ans.rows[:3]
        if ans.route in ("part name", "meaning (BGE-M3)") and "category" in cat.columns:   # the type, best row first
            kind = ans.part_type or cat.at[ans.rows[0], "category"]
            same = cat.index[cat["category"] == kind].tolist()
            first = next((i for i in ans.rows if i in same), same[0])
            rest = cat.loc[[i for i in same if i != first]]
            if "n_ratings" in cat.columns:                                     # the most-rated next
                rest = rest.iloc[np.argsort(-pd.to_numeric(rest["n_ratings"], errors="coerce").fillna(0)
                                            .to_numpy(), kind="stable")]
            rows = [first] + rest.index.tolist()
        print(f"\nIn the shop catalogue ({Path(catalogue_csv).name}):")
        print("\n".join(row_lines(cat.loc[rows])))
    elif ans.rows:
        print("  Closest rows (not trusted): " + ", ".join(
            f"{cat.at[i, 'part_number']} {cat.at[i, 'name']}" for i in ans.rows))


# ------------------------------------------------------------------ photo
def find_view(photo, branch, weights=None):
    """Step 1 and the image branch: (box of the part or None, vector, nearest photos, one line about it)"""
    from car_part_retrieval.part_detector import crop_is_better, default_weights, find_part, load_detector
    vector, near = branch.look(photo)
    weights = Path(weights) if weights else default_weights()
    if weights is None or not weights.exists():
        return None, vector, near, "no trained weights (scripts/01_train_part_detector.py) -> whole photo"
    crop, found = find_part(load_detector(weights), photo)
    if not found:
        return None, vector, near, "no light, mirror or wheel found -> searching with the whole photo"
    said = f"found {found['type']} ({found['conf']:.0%} sure)"
    crop_vector, crop_near = branch.look(crop)
    if crop_is_better(found["type"], crop_near[0], near[0]):
        return found["box"], crop_vector, crop_near, f"{said} -> searching with the crop"
    return None, vector, near, f"{said}, but the whole photo is the better view -> searching with the whole photo"


def photo_search(photo, args, cat):
    print("Loading the models...")
    branch = ImageBranch(args.tag, not args.no_adapter)
    if args.threshold is not None:
        branch.sure, branch.low = args.threshold, None
    box = None
    if args.no_yolo:
        look, near = branch.look(photo)
        step1 = "not used (--no-yolo)"
    else:
        box, look, near, step1 = find_view(photo, branch, args.weights)
    label = Label() if args.no_label else read_label(photo, cat)
    part_type = dict(zip(cat["part_number"], cat["category"].str.upper(), strict=True)) if "category" in cat else {}
    dec = decide([(c, s) for c, s, _ in near], branch.sure, label.hits, part_type, t_low=branch.low,
                 words=label.meant, t_words=text_threshold_for(args.catalogue)[0], cropped=box is not None)
    parts = parts_in_order(cat, dec, look, label.words, args.tag)

    print(f"\n=== {TITLE} - Find a car part ===")
    print(f"Photo: {args.image}")
    print(f"\n1. Find the part (YOLOv8): {step1}")
    size = f"{len(branch.index)} photos of {len(set(branch.labels))} part types"
    print(f"\n2. Image branch ({branch.name} -> FAISS, {size})")
    for rank, (c, s, _) in enumerate(near, 1):
        print(f"   {rank}. {c:<24} similarity {s:.3f}")
    print(f"   We are sure from {branch.sure:.3f}" + (f", an answer needs {branch.low:.3f}" if branch.low else ""))
    if not args.no_label:
        print("   Text branch (PaddleOCR -> BGE-M3 -> FAISS)")
        print(f"   Text read     : {label.lines or 'none'}")
        print(f"   Part numbers  : {[f'{h.part_number} ({h.kind})' for h in label.hits] or 'none of the catalogue'}")
        if label.meant:
            print(f"   Words mean    : {label.meant[0]} (similarity {label.meant[1]:.3f})")
    print(f"\n3. Combine: route \"{dec.route}\"")
    print(f"   {dec.message}")
    if dec.needs_check:
        print("   !! Flagged for a human check.")
    print(f"\n4. Answer: [ {dec.status} ]" + (f" {dec.answer}" if dec.answer else ""))
    if len(parts):
        print("\n".join(row_lines(parts)))
    for tip in photo_tips(photo) if dec.status == "NO MATCH" else []:
        print(f"   Tip: {tip}")

    if not args.no_image:
        out_dir = OUTPUTS / "find_car_part"
        out_dir.mkdir(parents=True, exist_ok=True)
        title = f"{dec.status}: {dec.answer}" if dec.status == "MATCH" else \
            f"NO MATCH (best {near[0][1]:.2f} < {branch.low or branch.sure:.2f})"
        save_result_image(photo, box, near, title, out_dir / "result.png")
        print(f"\nSaved picture: {out_dir / 'result.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", help="path to the car-part photo (jpg/png/webp...)")
    ap.add_argument("--text", default=None, help="typed search instead of a photo: part number or words")
    ap.add_argument("--no-yolo", action="store_true", help="do not look for the part with YOLOv8, use the whole photo")
    ap.add_argument("--no-label", action="store_true", help="do not read the label")
    ap.add_argument("--no-adapter", action="store_true", help="CLIP without our adapter")
    ap.add_argument("--tag", default="vitl14", help="CLIP model: vitl14 (as in the web app) or original (ViT-B/32)")
    ap.add_argument("--threshold", type=float, default=None, help="one own No Match limit")
    ap.add_argument("--catalogue", default=str(DEFAULT_CATALOGUE), help="CSV with part_number (+ category = part type)")
    ap.add_argument("--weights", default=None, help="other YOLOv8 weights than those of the app")
    ap.add_argument("--no-image", action="store_true", help="do not save the result picture")
    args = ap.parse_args()

    if not args.text and not args.image:
        ap.error("give a photo, or --text \"what you are looking for\"")
    cat = pd.read_csv(args.catalogue, dtype=str).fillna("")
    if args.text:
        text_search(args.text, cat, args.catalogue)
        return
    if not Path(args.image).exists():
        sys.exit(f"Image not found: {args.image}")
    try:
        photo = open_rgb(args.image, exif=True)
    except Exception as e:                                   # noqa: BLE001
        sys.exit(f"Could not read the image: {e}")
    photo_search(photo, args, cat)


if __name__ == "__main__":
    main()
