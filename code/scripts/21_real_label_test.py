"""STEP 21 - Photo + label on REAL photos: image-only vs hybrid, with real part numbers.

Step 15 tested the hybrid rule with labels pasted onto photos by our code (made-up numbers). This
step uses REAL product photos instead: the main photo of every listing in the real catalogue
(data/catalogue/real_shop_catalogue.csv, photos from scripts/19_get_real_data.py). The part
number printed on the part or its box, when the photo shows it, is the REAL one, and the
catalogue holds the REAL Manufacturer Part Numbers of up to 40 parts per type, so look-alike
numbers of the same brand really occur.

For every photo:
  - CLIP ViT-B/32 + adapter (v2) searches the 8,739 catalogue photos (image route)
  - PaddleOCR reads the photo (lines with confidence >= OCR_MIN_CONF), and
    car_part_retrieval/hybrid_decision.py decides: exact number -> close number + image agrees
    -> image -> No Match (the same rule as find_car_part.py at that time)
Rules fixed before running: photo shrunk to at most 1024 px (a phone-size photo); folds and
thresholds as in scripts/12 and 15 (10 folds, every type "not in stock" once: its gallery photos
and its catalogue rows are removed, and those photos must get No Match); a photo whose CLIP vector
is >= 0.97 similar to a gallery photo is a near-copy (the same picture is in the Kaggle data) and
is left out of the main numbers (reported apart).

Per system (image only vs hybrid), on photos of parts the shop HAS:
  right number   the exact catalogue row of this product (only the label can give this)
  right type     the right part type, but no number (image route)
  wrong          a wrong type, or a wrong part number
  no match       asks for a better photo
and FAR on photos of parts the shop does NOT have. Also: on how many photos the label shows the
product's own number (OCR finds it), and the senior regex vs our catalogue matching.
Outputs: outputs/real_label/{summary.csv, reading.csv, per_photo.csv, examples.png}
Run:     python scripts/21_real_label_test.py         (first run: OCR of ~1,900 photos, about 1 h 45 min on CPU)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from car_part_retrieval.config import CATALOGUE, OCR_MIN_CONF, OUTPUTS, RAW
from car_part_retrieval.utils import normalize_part_number

OUT = OUTPUTS / "real_label"
PHOTOS = RAW / "amazon_photos"
SMALL = OUT / "photos_1024"
MAX_SIDE = 1024
NEAR_COPY = 0.97


def shrink(src, dst):
    if dst.exists():
        return True
    try:
        im = Image.open(src).convert("RGB")
    except Exception:                                          # noqa: BLE001
        return False
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    im.save(dst, quality=92)
    return True


def outcome(dec, true_type, true_pn):
    if dec.status == "NO MATCH":
        return "no match"
    if dec.route in ("exact part number", "close part number + image"):
        return "right number" if dec.answer == true_pn else "wrong"
    return "right type" if dec.answer == true_type else "wrong"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4, help="OCR processes (each loads PaddleOCR)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    SMALL.mkdir(parents=True, exist_ok=True)

    from car_part_retrieval import senior_rules as S
    from car_part_retrieval.clip_adapter import apply_adapter, load_adapter, train_adapter
    from car_part_retrieval.evaluation import class_groups, load_data, search
    from car_part_retrieval.hybrid_decision import decide, match_part_numbers
    from car_part_retrieval.label_reader import ocr_many
    from car_part_retrieval.photo_embeddings import embed_paths, load_clip

    cat = pd.read_csv(CATALOGUE / "real_shop_catalogue.csv", dtype=str).fillna("")
    cat["photo"] = [str(SMALL / f"{p}.jpg") for p in cat["product_id"]]
    ok = [shrink(PHOTOS / f"{p}.jpg", SMALL / f"{p}.jpg") for p in cat["product_id"]]
    photos = cat[ok].reset_index(drop=True)
    print(f"{len(photos)} real product photos ({len(cat) - len(photos)} listings without a readable photo)")

    # OCR (cached in outputs/real_label/ocr.csv; only photos not read before are read)
    f_ocr = OUT / "ocr.csv"
    raw, failed = {}, {}
    if f_ocr.exists():
        o = pd.read_csv(f_ocr)
        raw = dict(zip(o["photo"], [json.loads(x) for x in o["texts"]]))
        failed = dict(zip(o["photo"], o["ocr_failed"]))
    todo = [p for p in photos["photo"] if p not in raw]
    if todo:
        print(f"OCR of {len(todo)} photos with {args.workers} processes (long, once) ...", flush=True)
        res = ocr_many(todo, OUT / "ocr_work", workers=args.workers)
        raw.update({p: r["texts"] for p, r in res.items()})
        failed.update({p: r["failed"] for p, r in res.items()})
        pd.DataFrame({"photo": list(raw), "texts": [json.dumps(raw[p]) for p in raw],
                      "ocr_failed": [bool(failed[p]) for p in raw]}).to_csv(f_ocr, index=False)
    lines = [[t for t, s in raw[p] if s >= OCR_MIN_CONF] for p in photos["photo"]]
    n_failed = sum(bool(failed[p]) for p in photos["photo"])
    if n_failed:
        print(f"OCR crashed on {n_failed} photos (counted as 'no text read')")

    # image embeddings (same CLIP as v2), cached with the list of photos they belong to
    f_emb, f_ids = OUT / "emb_real.npy", OUT / "emb_real_photos.txt"
    if not (f_emb.exists() and f_ids.exists() and f_ids.read_text(encoding="utf-8").splitlines() == photos["photo"].tolist()):
        np.save(f_emb, embed_paths(photos["photo"].tolist(), *load_clip(), desc="CLIP"))
        f_ids.write_text("\n".join(photos["photo"]), encoding="utf-8")
    emb = np.load(f_emb)

    d = load_data("original")
    classes = sorted(set(d["train"]["lab"]))
    g_all, lab_all = d["train"]["emb"], d["train"]["lab"]
    near = (emb @ g_all.T).max(axis=1)
    photos["near_copy"] = near >= NEAR_COPY
    true_type = photos["category"].to_numpy()
    true_pn = photos["part_number"].to_numpy()

    # how often the photo shows the product's OWN number, and senior regex vs catalogue matching
    own = np.array([bool(match_part_numbers(l, [pn])) and match_part_numbers(l, [pn])[0].kind == "exact"
                    for l, pn in zip(lines, true_pn)])
    ours = np.array([bool(h) and h[0].part_number == pn for h, pn in
                     ((match_part_numbers(l, cat["part_number"]), pn) for l, pn in zip(lines, true_pn))])
    sen = np.array([(lambda got: got is not None and normalize_part_number(got) == normalize_part_number(pn))(
        S.senior_extract_part_number(" ".join(l))) for l, pn in zip(lines, true_pn)])
    clean_m = ~photos["near_copy"].to_numpy()
    reading = pd.DataFrame([{
        "photos": name, "n": int(m.sum()),
        "any text read": float(np.mean([bool(l) for l, k in zip(lines, m) if k])),
        "own number visible (OCR finds it)": float(own[m].mean()),
        "senior regex: right number": float(sen[m].mean()),
        "ours (catalogue matching): right number": float(ours[m].mean())}
        for name, m in (("all", np.ones(len(photos), bool)), ("no near-copy", clean_m))])
    reading.to_csv(OUT / "reading.csv", index=False)

    # 10 folds exactly as scripts/12 and 15 (v2, ViT-B/32)
    cv = pd.read_csv(OUTPUTS / "senior_vs_ours" / "nomatch_cv.csv")
    cv = cv[(cv.system == "CLIP + adapter (v2)") & (cv.model == "ViT-B-32-quickgelu")]
    t_fold = dict(zip(cv.fold, cv.t))
    _, ck = load_adapter(OUTPUTS / "clip_adapter" / "original" / "adapter.pt")
    groups = class_groups(classes)
    per_photo, counts = [], {}
    for i, grp in enumerate(groups):
        t = float(t_fold[f"cv{i + 1}"])
        keep = ~np.isin(lab_all, grp)
        g_raw, g_lab = g_all[keep], lab_all[keep]
        ad = train_adapter(g_raw, g_lab, ratio=ck["ratio"], scale=ck["scale"], epochs=ck["epochs"],
                           hidden=ck["hidden"], seed=0)
        sc, ids = search(apply_adapter(ad, g_raw), apply_adapter(ad, emb), 5)
        cat_i = cat[~cat["category"].isin(grp)]
        numbers_i = cat_i["part_number"].tolist()
        part_type = dict(zip(cat_i["part_number"], cat_i["category"]))
        hidden = np.isin(true_type, grp)
        for j in range(len(photos)):
            top = [(g_lab[k], float(s)) for k, s in zip(ids[j], sc[j])]
            hits = match_part_numbers(lines[j], numbers_i) if lines[j] else []
            for system, h in (("image only", []), ("hybrid (ours)", hits)):
                dec = decide(top, t, h, part_type)
                res = ("false accept" if dec.status == "MATCH" else "rejected") if hidden[j] else \
                    outcome(dec, true_type[j], true_pn[j])
                for subset in (("all", "no near-copy") if clean_m[j] else ("all", "near-copy")):
                    c = counts.setdefault((subset, system), {"known": [], "hidden": [], "check": 0, "match": 0})
                    (c["hidden"] if hidden[j] else c["known"]).append(res)
                    c["match"] += dec.status == "MATCH"
                    c["check"] += dec.needs_check
                if system == "hybrid (ours)":
                    per_photo.append({"fold": i + 1, "product_id": photos.at[j, "product_id"],
                                      "category": true_type[j], "part_number": true_pn[j], "hidden": bool(hidden[j]),
                                      "near_copy": bool(photos.at[j, "near_copy"]), "route": dec.route,
                                      "answer": dec.answer, "outcome": res, "image_top1": top[0][0],
                                      "image_score": round(top[0][1], 4), "ocr_lines": " | ".join(lines[j])[:200]})
        print(f"fold {i + 1}/10 done (t = {t:.3f})", flush=True)

    rows = []
    for (subset, system), c in sorted(counts.items()):
        k, h = pd.Series(c["known"], dtype=object), pd.Series(c["hidden"], dtype=object)
        rows.append({"photos": subset, "system": system,
                     **{o: float((k == o).mean()) for o in ("right number", "right type", "wrong", "no match")},
                     "FAR": float((h == "false accept").mean()), "flagged for check": c["check"] / max(c["match"], 1),
                     "n_known": len(k), "n_hidden": len(h)})
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(per_photo).to_csv(OUT / "per_photo.csv", index=False)
    examples(photos, lines, own, OUT / "examples.png")

    print("\n===== REAL photos, REAL part numbers (Amazon listings) =====")
    print(reading.round(3).to_string(index=False))
    print("\nDecision, 10 folds pooled (right/wrong/no match = parts in stock; FAR = parts not in stock):")
    print(summ.round(3).to_string(index=False))
    print("\nSaved to", OUT)


def examples(photos, lines, own, path, n=6, thumb=220):
    """Photos where OCR found the product's own number (top) and where it did not (bottom)."""
    yes = [j for j in range(len(photos)) if own[j]][:n]
    no = [j for j in range(len(photos)) if not own[j] and lines[j]][:n]
    canvas = Image.new("RGB", (n * thumb, 2 * (thumb + 34)), "white")
    draw = ImageDraw.Draw(canvas)
    for r, sel in enumerate((yes, no)):
        for k, j in enumerate(sel):
            im = Image.open(photos.at[j, "photo"]).convert("RGB")
            im.thumbnail((thumb - 6, thumb - 6))
            canvas.paste(im, (k * thumb + 3, r * (thumb + 34)))
            draw.text((k * thumb + 4, r * (thumb + 34) + thumb - 4),
                      f"{photos.at[j, 'category'][:16]} | {photos.at[j, 'part_number'][:14]}", fill="#191919")
            draw.text((k * thumb + 4, r * (thumb + 34) + thumb + 9), f"OCR: {' '.join(lines[j])[:34]}", fill="#555555")
    canvas.save(path)


if __name__ == "__main__":
    main()
