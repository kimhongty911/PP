"""STEP 15 - Image-only vs hybrid (photo + part-number label). First deck: "A comparison between
image-only and hybrid retrieval" and "Prioritize reliable exact part-number matches".

We have no real label photos yet, so this test is SIMULATED, and every output says so:
  - data/catalogue/made_up_part_numbers.csv: 4 MADE-UP part numbers for each of the 50 classes
    (200 rows, brand DEMOBRAND) in 4 real-world formats: 90915-YZZD2 style, Bosch-style
    10 digits printed with spaces (0 986 xxx xxx), BKR6EIX style, 15400-PLM-A02 style.
    Same part type = same look but different numbers: the "similar parts, different part
    numbers" problem from the first deck.
  - Each of the 185 clean test photos gets a printed label with one of its class's numbers,
    pasted onto the photo (upscaled to 640 px, like a phone photo). Conditions:
      clear label | small tilted label | clear label, bad photo | small tilted label, bad photo | no label
  - PaddleOCR reads the label (lines with confidence >= OCR_MIN_CONF);
    car_part_retrieval/hybrid_decision.py decides:
    exact number -> close number + image agrees -> image -> No Match.
Rules fixed before running: numbers, labels and positions from fixed seeds; image model =
CLIP ViT-B/32 + adapter (v2); folds and thresholds = scripts/12_senior_vs_ours.py (10 folds, every class
"not in stock" once, t tuned on clean valid of the other folds). A class that is not in stock
also loses its catalogue rows.

Per condition, image-only vs hybrid, on photos of parts the shop HAS:
  right number   the exact part number (only the label can give this)
  right type     the right part type, but no number (image route)
  wrong          a wrong part type or a wrong number
  no match       asks for a better photo
and FAR: parts the shop does NOT have that still get an answer.
Also: from the same OCR text, how often the senior regex vs our catalogue matching finds the
right number.

Outputs: outputs/photo_label/{summary.csv, reading.csv, examples.png, ocr_*.csv, emb_*.npy}
Run:     python scripts/15_photo_label_test.py          (first run: OCR of 740 photos, ~15 min)
"""
import argparse
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from car_part_retrieval.config import CATALOGUE, OCR_MIN_CONF, OUTPUTS, PROCESSED
from car_part_retrieval.utils import normalize_part_number

CAT = CATALOGUE / "made_up_part_numbers.csv"
OUT = OUTPUTS / "photo_label"
PHOTOS = PROCESSED / "label_photos"
SIZE = 640
CONDITIONS = {                       # name: (label style or None, bad photo)
    "clear label": ("clear", False),
    "small tilted label": ("small", False),
    "clear label, bad photo": ("clear", True),
    "small tilted label, bad photo": ("small", True),
    "no label": (None, False),
}
DIGITS, LETTERS = "0123456789", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# ---------------------------------------------------------------- made-up catalogue
def make_catalogue(classes, seed=0):
    from car_part_retrieval.hybrid_decision import fold
    rng = np.random.default_rng(seed)

    def pick(chars, n):
        return "".join(rng.choice(list(chars), n))

    formats = [lambda: f"{pick(DIGITS, 5)}-{pick(LETTERS + DIGITS, 5)}",                 # 90915-YZZD2
               lambda: "0986" + pick(DIGITS, 6),                                         # 0 986 424 720
               lambda: f"{pick(LETTERS, 3)}{pick(DIGITS, 1)}{pick(LETTERS, 3)}",         # BKR6EIX
               lambda: f"{pick(DIGITS, 5)}-{pick(LETTERS, 3)}-{pick(LETTERS, 1)}{pick(DIGITS, 2)}"]  # 15400-PLM-A02
    rows, seen = [], set()
    for c in classes:
        for k, make in enumerate(formats):
            pn = make()
            while fold(pn) in seen:
                pn = make()
            seen.add(fold(pn))
            rows.append({"part_number": pn, "brand": "DEMOBRAND", "name": f"{c.title()} (type {k + 1})",
                         "category": c, "description": "MADE-UP number for the simulated label test "
                                                       "(scripts/15_photo_label_test.py)", "image_path": ""})
    return pd.DataFrame(rows)


def printed(pn):
    """How the number is printed on the label (Bosch style is printed with spaces)."""
    if len(pn) == 10 and pn.isdigit():
        return f"{pn[0]} {pn[1:4]} {pn[4:7]} {pn[7:]}"
    return pn


# ---------------------------------------------------------------- label photos
def font_path():
    from matplotlib import font_manager
    return font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))


def make_label(pn, style, rng, font_file):
    size = 40 if style == "clear" else 22
    font = ImageFont.truetype(font_file, size)
    lines = ["DEMOBRAND", printed(pn)]
    boxes = [font.getbbox(t) for t in lines]
    w = max(b[2] - b[0] for b in boxes)
    h = max(b[3] - b[1] for b in boxes)
    pad = size // 2
    lab = Image.new("RGBA", (w + 2 * pad, 2 * h + 3 * pad), (255, 255, 255, 255))
    draw = ImageDraw.Draw(lab)
    for k, t in enumerate(lines):
        draw.text((pad, pad + k * (h + pad) - boxes[k][1]), t, font=font, fill=(20, 20, 20, 255))
    draw.rectangle([0, 0, lab.width - 1, lab.height - 1], outline=(20, 20, 20, 255), width=2)
    if style == "small":
        lab = lab.rotate(float(rng.uniform(-12, 12)), Image.Resampling.BICUBIC, expand=True)
    return lab


def bad_photo(im, rng):
    im = ImageEnhance.Brightness(im).enhance(0.6).filter(ImageFilter.GaussianBlur(1.5))
    a = np.asarray(im, dtype=np.float32) + rng.normal(0, 12, (im.size[1], im.size[0], 3))
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=30)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def render_all(paths, numbers, font_file):
    """Writes data/processed/label_photos/<condition>/<i>.jpg once; returns {condition: [paths]}."""
    out = {}
    for ci, (cond, (style, bad)) in enumerate(CONDITIONS.items()):
        folder = PHOTOS / cond.replace(",", "").replace(" ", "_")
        folder.mkdir(parents=True, exist_ok=True)
        files = []
        for i, (p, pn) in enumerate(zip(paths, numbers)):
            f = folder / f"{i:03d}.jpg"
            if not f.exists():
                rng = np.random.default_rng(10_000 * (ci + 1) + i)
                im = Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC)
                if style:
                    lab = make_label(pn, style, rng, font_file)
                    x = int(rng.integers(0, SIZE - lab.width + 1))
                    y = int(rng.integers(0, SIZE - lab.height + 1))
                    im.paste(lab, (x, y), lab)
                if bad:
                    im = bad_photo(im, rng)
                im.save(f, quality=95)
            files.append(str(f))
        out[cond] = files
    return out


# ---------------------------------------------------------------- OCR (several processes)
# PaddleOCR sometimes crashes the whole process on Windows (segmentation fault). So each worker
# is its own process that appends every result to a .jsonl file at once; a crashed worker is
# started again and skips what is done. A photo that crashes OCR twice in a row is recorded as
# "no text read" (counted in the output).
def ocr_worker(list_file, out_file):
    from car_part_retrieval.label_reader import build_ocr, read_text
    done = set()
    if Path(out_file).exists():
        done = {json.loads(x)["path"] for x in Path(out_file).read_text(encoding="utf-8").splitlines() if x}
    todo = [x for x in Path(list_file).read_text(encoding="utf-8").splitlines() if x and x not in done]
    if not todo:
        return
    ocr = build_ocr()
    with open(out_file, "a", encoding="utf-8") as f:
        for path in todo:
            f.write(json.dumps({"path": path, "texts": read_text(ocr, path)}) + "\n")
            f.flush()


def _done(out_file):
    if not Path(out_file).exists():
        return []
    return [json.loads(x) for x in Path(out_file).read_text(encoding="utf-8").splitlines() if x]


def ocr_cached(cond, files, workers):
    import os
    import subprocess
    safe = cond.replace(",", "").replace(" ", "_")
    f = OUT / f"ocr_{safe}.csv"
    if f.exists():
        return [json.loads(x) for x in pd.read_csv(f)["texts"]]
    print(f"OCR: {cond} ({len(files)} photos, {workers} worker processes)...", flush=True)
    work = OUT / "ocr_work"
    work.mkdir(exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    chunks = [files[k::workers] for k in range(workers)]
    jobs = []
    for k, chunk in enumerate(chunks):
        lst, out = work / f"{safe}_{k}.txt", work / f"{safe}_{k}.jsonl"
        lst.write_text("\n".join(chunk), encoding="utf-8")
        jobs.append((chunk, lst, out))
    stuck = [0] * workers
    while True:
        running = []
        for k, (chunk, lst, out) in enumerate(jobs):
            if len(_done(out)) < len(chunk):
                running.append((k, len(_done(out)), subprocess.Popen(
                    [sys.executable, __file__, "--ocr-worker", str(lst), str(out)], env=env,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)))
        if not running:
            break
        for k, before, proc in running:
            proc.wait()
            chunk, lst, out = jobs[k]
            n = len(_done(out))
            stuck[k] = stuck[k] + 1 if n == before else 0
            if n < len(chunk) and stuck[k] >= 2:          # same photo crashed OCR twice: skip it
                with open(out, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"path": chunk[n], "texts": [], "failed": True}) + "\n")
                stuck[k] = 0
            if n < len(chunk):
                print(f"  worker {k} stopped at {n}/{len(chunk)}; starting it again", flush=True)
    res = {}
    for _, _, out in jobs:
        for r in _done(out):
            res[r["path"]] = r
    failed = sum(bool(res[x].get("failed")) for x in files)
    pd.DataFrame({"path": files, "texts": [json.dumps(res[x]["texts"]) for x in files],
                  "ocr_failed": [bool(res[x].get("failed")) for x in files]}).to_csv(f, index=False)
    print(f"  done ({failed} photos where OCR crashed twice, counted as 'no text read')", flush=True)
    return [res[x]["texts"] for x in files]


# ---------------------------------------------------------------- main
def outcome(dec, true_class, true_pn):
    if dec.status == "NO MATCH":
        return "no match"
    if dec.route in ("exact part number", "close part number + image"):
        return "right number" if dec.answer == true_pn else "wrong"
    return "right type" if dec.answer == true_class else "wrong"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4, help="OCR processes (each loads PaddleOCR)")
    ap.add_argument("--ocr-worker", nargs=2, metavar=("LIST", "OUT"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.ocr_worker:
        ocr_worker(*args.ocr_worker)
        return
    OUT.mkdir(parents=True, exist_ok=True)

    from car_part_retrieval import senior_rules as S
    from car_part_retrieval.clip_adapter import apply_adapter, load_adapter, train_adapter
    from car_part_retrieval.photo_embeddings import embed_paths, load_clip
    from car_part_retrieval.evaluation import class_groups, load_data, search
    from car_part_retrieval.hybrid_decision import decide, match_part_numbers

    d = load_data("original")
    classes = sorted(set(d["train"]["lab"]))
    if not CAT.exists():
        make_catalogue(classes).to_csv(CAT, index=False)
        print(f"Wrote {CAT} (200 MADE-UP part numbers)")
    cat = pd.read_csv(CAT, dtype=str)

    m = d["test"]["clean"]
    paths = d["test"]["meta"]["path"].to_numpy()[m]
    q_lab = d["test"]["lab"][m]
    pick = np.random.default_rng(0)
    true_pn = np.array([pick.choice(cat.loc[cat.category == c, "part_number"].to_numpy()) for c in q_lab])
    files = render_all(paths, true_pn, font_path())

    # OCR text (confidence filter as in find_car_part.py)
    lines = {}
    for cond, (style, _) in CONDITIONS.items():
        if style is None:
            lines[cond] = [[] for _ in files[cond]]
            continue
        raw = ocr_cached(cond, files[cond], args.workers)
        lines[cond] = [[t for t, s in r if s >= OCR_MIN_CONF] for r in raw]

    # reading the number from the label: senior regex vs our catalogue matching (all 200 numbers)
    reading = []
    for cond, (style, _) in CONDITIONS.items():
        if style is None:
            continue
        ours = sen = 0
        for txt, pn in zip(lines[cond], true_pn):
            hits = match_part_numbers(txt, cat["part_number"])
            ours += bool(hits) and hits[0].part_number == pn
            got = S.senior_extract_part_number(" ".join(txt))
            sen += got is not None and normalize_part_number(got) == normalize_part_number(pn)
        reading.append({"condition": cond, "senior regex": sen / len(true_pn),
                        "ours (catalogue matching)": ours / len(true_pn), "n": len(true_pn)})
    reading = pd.DataFrame(reading)
    reading.to_csv(OUT / "reading.csv", index=False)

    # image embeddings of the label photos (same CLIP as v2)
    model = None
    emb = {}
    for cond, fl in files.items():
        f = OUT / f"emb_{cond.replace(',', '').replace(' ', '_')}.npy"
        if not f.exists():
            model = model or load_clip()
            np.save(f, embed_paths(fl, *model, desc=cond))
        emb[cond] = np.load(f)

    # 10 folds exactly as scripts/12_senior_vs_ours.py (v2, ViT-B/32)
    cv = pd.read_csv(OUTPUTS / "senior_vs_ours" / "nomatch_cv.csv")
    cv = cv[(cv.system == "CLIP + adapter (v2)") & (cv.model == "ViT-B-32-quickgelu")]
    t_fold = dict(zip(cv.fold, cv.t))
    _, ck = load_adapter(OUTPUTS / "clip_adapter" / "original" / "adapter.pt")
    groups = class_groups(classes)
    counts = {}
    for i, g in enumerate(groups):
        t = float(t_fold[f"cv{i + 1}"])
        keep = ~np.isin(d["train"]["lab"], g)
        g_raw, g_lab = d["train"]["emb"][keep], d["train"]["lab"][keep]
        ad = train_adapter(g_raw, g_lab, ratio=ck["ratio"], scale=ck["scale"], epochs=ck["epochs"],
                           hidden=ck["hidden"], seed=0)
        gal = apply_adapter(ad, g_raw)
        cat_i = cat[~cat.category.isin(g)]
        part_type = dict(zip(cat_i.part_number, cat_i.category))
        hidden = np.isin(q_lab, g)
        for cond in CONDITIONS:
            sc, ids = search(gal, apply_adapter(ad, emb[cond]), 5)
            for j in range(len(q_lab)):
                top = [(g_lab[k], float(s)) for k, s in zip(ids[j], sc[j])]
                hits = match_part_numbers(lines[cond][j], cat_i["part_number"]) if lines[cond][j] else []
                for system, h in (("image only", []), ("hybrid (ours)", hits)):
                    dec = decide(top, t, h, part_type)
                    c = counts.setdefault((cond, system), {"known": [], "hidden": [], "check": 0, "match": 0})
                    if hidden[j]:
                        c["hidden"].append(dec.status == "MATCH")
                    else:
                        c["known"].append(outcome(dec, q_lab[j], true_pn[j]))
                    c["match"] += dec.status == "MATCH"
                    c["check"] += dec.needs_check
        print(f"fold {i + 1}/10 done (t = {t:.3f})", flush=True)

    rows = []
    for (cond, system), c in counts.items():
        k = pd.Series(c["known"])
        rows.append({"condition": cond, "system": system,
                     **{o: float((k == o).mean()) for o in ("right number", "right type", "wrong", "no match")},
                     "FAR": float(np.mean(c["hidden"])), "flagged for check": c["check"] / max(c["match"], 1),
                     "n_known": len(k), "n_hidden": len(c["hidden"])})
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "summary.csv", index=False)
    examples(files, true_pn, OUT / "examples.png")

    print("\n===== SIMULATED label test (made-up numbers, labels pasted by code) =====")
    print("Reading the right number from the label (all 185 photos):")
    print(reading.round(3).to_string(index=False))
    print("\nDecision, 10 folds pooled (right/wrong/no match = parts in stock; FAR = parts not in stock):")
    print(summ.round(3).to_string(index=False))
    print("\nSaved to", OUT)


def examples(files, numbers, path, n=5, thumb=200):
    conds = [c for c in CONDITIONS if c != "no label"]
    canvas = Image.new("RGB", (n * thumb, len(conds) * (thumb + 20)), "white")
    draw = ImageDraw.Draw(canvas)
    for r, cond in enumerate(conds):
        for k in range(n):
            i = k * 37
            canvas.paste(Image.open(files[cond][i]).resize((thumb - 4, thumb - 4)), (k * thumb + 2, r * (thumb + 20)))
            draw.text((k * thumb + 4, r * (thumb + 20) + thumb - 2), f"{cond}: {printed(numbers[i])}"[:48],
                      fill="#191919")
    canvas.save(path)


if __name__ == "__main__":
    main()
