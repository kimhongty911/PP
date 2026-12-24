"""STEP 29 - The complete photo workflow of the app, step by step:

    1. YOLOv8 finds and crops the part
    2. image branch: CLIP -> FAISS          text branch: PaddleOCR -> part numbers, and BGE-M3 -> FAISS
    3. combine both branches and put the candidate parts in order
    4. a part number, a part type, or "No Match"

It asks what each new step brings, compared with the search of step 24 (whole photo + part numbers):
  - YOLOv8 crop       find_part() and crop_is_better() of car_part_retrieval/part_detector.py
  - words             when the look alone is not enough, but the words on the label mean the same part type
  - order             the parts of the found type: most popular first (before) or most similar first (now)

Phone photos: the photos, the two halves and the 10 shops of step 24. The rules were chosen on the TUNING half and on
the street photos. The TEST half is only scored with the finished rules. One thing was added after that: a crop never
gives a sure answer. The tuning half shows the reason (sure answers from the look: 96% right without crops, 94% with
them). It changes no answer, only the word "Probably".
Street photos: the carparts-seg TEST photos of step 18, cut loosely around one part (all parts of the shop, and 290
others drawn at random). Every part in them is outlined, so we can check if the answer names a part that is there.
Clean photos: the 185 clean test photos of step 12. They show one part and nothing else, so the crop should change
nothing. This was only checked at the end, with the finished rules.

    python scripts/29_photo_workflow_test.py --catalogue-photos    # once: the catalogue photos as CLIP vectors
    python scripts/29_photo_workflow_test.py --street
    python scripts/29_photo_workflow_test.py --half tuning
    python scripts/29_photo_workflow_test.py --half test
    python scripts/29_photo_workflow_test.py --clean

Outputs: outputs/photo_workflow/ (git-ignored like step 24: the photos belong to the customers who took them)
"""
import argparse
import gc
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from tqdm import tqdm

from car_part_retrieval.config import CATALOGUE, OUTPUTS, catalogue_photo_file
from car_part_retrieval.hybrid_decision import decide, match_part_numbers, rank_parts
from car_part_retrieval.part_detector import PART_TYPES, crop_is_better, default_weights, find_part, load_detector
from car_part_retrieval.photo_embeddings import embed_paths, embed_pils, load_clip, load_split, model_info, open_rgb
from car_part_retrieval.typed_search import embed_texts, label_words, load_text_model, row_text, vector_file

step18, step24 = import_module("18_part_crop_test"), import_module("24_label_photo_test")
OUT = OUTPUTS / "photo_workflow"
TAG = step24.TAG
BEFORE, CROP, FULL = "whole photo + part number (step 24)", "+ YOLOv8 crop", "+ words of the label = the complete workflow"
SHOWN = 6                           # parts on the answer page of the web app
DIM = 768


def photo_model():
    """CLIP without its text half: that saves memory."""
    info = model_info(TAG)
    clip = load_clip(info["model"], info["pretrained"])
    for name in ("transformer", "token_embedding", "ln_final"):
        if hasattr(clip[0], name):
            delattr(clip[0], name)
    return clip


def catalogue():
    return pd.read_csv(CATALOGUE / "real_shop_catalogue.csv", dtype=str).fillna("")


def catalogue_photos():
    """One CLIP vector per catalogue photo. The web app reads this file too (webapp/backend/manage.py)."""
    folder = step24.RAW / "amazon_photos"
    ids = [p for p in catalogue()["product_id"] if (folder / f"{p}.jpg").exists()]
    vectors = embed_paths([folder / f"{p}.jpg" for p in ids], *photo_model(), batch_size=16)
    np.savez(catalogue_photo_file(TAG), product_id=np.array(ids), vectors=vectors)
    print(f"{len(ids)} photos -> {catalogue_photo_file(TAG)}")


def views(name, photos, n, whole=False):
    """Step 1 for every photo, made once: what YOLOv8 finds (type, confidence) and the CLIP vector of the crop.
    whole: also the vector of the whole photo (step 24 keeps those of the phone photos)."""
    file = OUT / f"views_{name}.npz"
    if not file.exists():
        detector, clip = load_detector(default_weights()), photo_model()
        out = {"type": np.full(n, "", dtype="U12"), "conf": np.zeros(n), "crop": np.zeros((n, DIM), "float32"),
               "whole": np.zeros((n, DIM), "float32")}
        for j, photo in enumerate(tqdm(photos, total=n, desc=f"YOLOv8 and CLIP, {name}")):
            crop, found = find_part(detector, photo)
            if found:
                out["type"][j], out["conf"][j], out["crop"][j] = found["type"], found["conf"], embed_pils([crop], *clip)[0]
            if whole:
                out["whole"][j] = embed_pils([photo], *clip)[0]
        np.savez(file, **out)
        del detector, clip
        gc.collect()
    return dict(np.load(file))


def word_vectors(name, lines):
    """The BGE-M3 vector of the words on each label, made once. No words: zeros."""
    file = OUT / f"words_{name}.npy"
    if not file.exists():
        texts = [label_words(x) for x in lines]
        use = [j for j, t in enumerate(texts) if t]
        model = load_text_model()
        out = np.zeros((len(texts), model.get_sentence_embedding_dimension()), "float32")
        out[use] = embed_texts(model, [texts[j] for j in use])
        np.save(file, out)
        del model
        gc.collect()
    return np.load(file)


def nearest(vectors, gallery, labels, k=5):
    """[[(part type, similarity), ...], ...] of the k most similar photos of the shop."""
    scores, ids = step18.search(gallery, vectors, k)
    return [[(labels[i], float(s)) for i, s in zip(a, b, strict=True)] for a, b in zip(ids, scores, strict=True)]


# ------------------------------------------------------------------ phone photos
def phone(half):
    from car_part_retrieval.no_match import load_config
    from car_part_retrieval.no_match import low_threshold_for
    d, cat = step24.marked(half), catalogue()
    read = step24.read_many(d["path"], step24.OUT / ("read_small.jsonl" if half == "tuning" else "final.jsonl"))
    lines, whole = step24.lines_of(read, d), step24.photo_vectors(d)
    view = views(half, (open_rgb(p, exif=True) for p in d["path"]), len(d))
    texts = np.load(vector_file([row_text(r) for r in cat.to_dict("records")], OUTPUTS / "typed_search"))
    words = word_vectors(half, lines)
    meaning = words @ texts.T                                       # label text x catalogue text
    types, popular = cat["category"].to_numpy(), pd.to_numeric(cat["n_ratings"], errors="coerce").fillna(0).to_numpy()
    t_low, t_words = low_threshold_for(TAG), float(load_config()["text_threshold_real"])
    outcome = import_module("21_real_label_test").outcome
    place = places(d, cat, types, popular, whole, view, words, meaning)

    rows = []
    for shop in step24.shops():
        near = nearest(shop["vector"](whole), shop["gallery"], shop["labels"])
        near_crop = nearest(shop["vector"](view["crop"]), shop["gallery"], shop["labels"])
        here = np.flatnonzero(~np.isin(types, shop["missing"]))
        best = here[meaning[:, here].argmax(axis=1)]
        for j, r in enumerate(d.itertuples()):
            hits = match_part_numbers(lines[j], shop["numbers"]) if lines[j] else []
            sold = view["type"][j] and view["type"][j] not in shop["missing"]
            use_crop = bool(sold and crop_is_better(view["type"][j], near_crop[j][0], near[j][0]))
            meant = (types[best[j]], float(meaning[j, best[j]])) if words[j].any() else None
            hidden = r.category in shop["missing"]
            for name, top, w in ((BEFORE, near[j], None), (CROP, near_crop[j] if use_crop else near[j], None),
                                 (FULL, near_crop[j] if use_crop else near[j], meant)):
                dec = decide(top, shop["limit"], hits, shop["type_of"], t_low=t_low, words=w, t_words=t_words,
                             cropped=use_crop and name != BEFORE)
                result = outcome(dec, r.category, r.part_number) if not hidden else \
                    "false answer" if dec.status == "MATCH" else "rejected"
                order = place["popular"][j] if name == BEFORE else place["crop" if use_crop else "whole"][j]
                rows.append({"shop": shop["no"], "system": name, "product_id": r.product_id, "photo_id": r.photo_id,
                             "category": r.category, "label": r.label, "number": r.number, "visible": r.visible,
                             "hidden": hidden, "route": dec.route, "outcome": result, "yolo": view["type"][j],
                             "crop_used": use_crop and name != BEFORE, "first": top[0][0] == r.category,
                             "exact_shown": result == "right number" or (result == "right type" and order <= SHOWN)})
    rows = pd.DataFrame(rows)
    rows.to_csv(OUT / f"{half}_per_photo.csv", index=False)
    summary = []
    for name, group in step24.GROUPS.items():
        if group(rows).any():
            stock = rows[group(rows) & ~rows["hidden"]].groupby("system")
            summary.append(step24.table(rows, group).assign(
                right_type_first=lambda x, s=stock: x["system"].map(s["first"].mean()),
                exact_part_shown=lambda x, s=stock: x["system"].map(s["exact_shown"].mean()), group=name))
    summary = pd.concat(summary)
    summary.to_csv(OUT / f"{half}.csv", index=False)
    spread = step24.ranges(rows)
    spread.to_csv(OUT / f"{half}_ranges.csv", index=False)
    order = order_table(d, place)
    order.to_csv(OUT / f"{half}_order.csv", index=False)
    new = rows[(rows["system"] == FULL) & (rows["route"] == "label words + image") & ~rows["hidden"]]
    print(f"\n{half}: {len(d)} photos, YOLOv8 finds a part of the shop on {np.mean(view['type'] != ''):.1%}, the crop is "
          f"used for {rows.loc[rows['system'] == FULL, 'crop_used'].mean():.1%}")
    print(f"answers by 'label words + image': {len(new)} (photo x shop), right {np.mean(new['outcome'] == 'right type'):.1%}")
    print(summary.round(3).to_string(index=False), order.round(3).to_string(index=False), sep="\n\n")


def places(d, cat, types, popular, whole, view, words, meaning):
    """Where the customer's own part stands among the parts of its type (1 = first), for each way to order them."""
    saved = np.load(catalogue_photo_file(TAG))
    row = dict(zip(saved["product_id"], saved["vectors"], strict=True))
    photos = np.stack([row.get(p, np.full(DIM, np.nan, "float32")) for p in cat["product_id"]])
    own = {p: i for i, p in enumerate(cat["product_id"])}
    out = {name: np.zeros(len(d), int) for name in ("popular", "whole", "crop", "look only")}
    for j, r in enumerate(d.itertuples()):
        same = np.flatnonzero(types == r.category)
        me, text = np.flatnonzero(same == own[r.product_id])[0], meaning[j, same] if words[j].any() else None
        for name, look, w in (("popular", np.zeros(len(same)), None), ("whole", photos[same] @ whole[j], text),
                              ("crop", photos[same] @ view["crop"][j], text), ("look only", photos[same] @ whole[j], None)):
            out[name][j] = rank_parts(look, w, popular[same]).index(me) + 1
    return out


def order_table(d, place):
    """The right type is given. How often is the customer's own part the first, in the first 3, in the first 6?"""
    rows = []
    for group, use in (("all photos", np.ones(len(d), bool)), ("a label is in the photo", (d["label"] == "yes").to_numpy())):
        for name, key in (("most popular first (before)", "popular"), ("look (CLIP)", "look only"),
                          ("look (CLIP) + words (BGE-M3)", "whole")):
            p = place[key][use]
            rows.append({"group": group, "photos": int(use.sum()), "order": name, "first": np.mean(p <= 1),
                         "first 3": np.mean(p <= 3), "first 6": np.mean(p <= SHOWN)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ street photos
def street():
    """All 50 part types are in stock. Photos of other car parts should get No Match, but a wide photo often shows a
    light or a wheel as well: then an answer that names it is not false."""
    from car_part_retrieval.clip_adapter import apply_adapter, load_adapter
    from car_part_retrieval.no_match import low_threshold_for, thresholds_for
    parts = step18.street_parts()
    parts = pd.concat([parts[parts["known"]], parts[~parts["known"]].sample(290, random_state=0)]).reset_index(drop=True)
    view = views("street", (open_rgb(r.photo).crop(r.loose) for r in parts.itertuples()), len(parts), whole=True)
    base, labels, _ = load_split(TAG, "train")
    adapter = load_adapter(OUTPUTS / "clip_adapter" / TAG / "adapter.pt")[0]
    gallery = apply_adapter(adapter, base)
    near = nearest(apply_adapter(adapter, view["whole"]), gallery, labels)
    near_crop = nearest(apply_adapter(adapter, view["crop"]), gallery, labels)
    strict, low = float(thresholds_for(TAG)[0]), low_threshold_for(TAG)
    rows = []
    for j, r in enumerate(parts.itertuples()):
        there = types_in(r)
        use = bool(view["type"][j]) and crop_is_better(view["type"][j], near_crop[j][0], near[j][0])
        for name, top in (("whole photo", near[j]), ("YOLOv8 crop when it is better", near_crop[j] if use else near[j])):
            dec = decide(top, strict, t_low=low, cropped=use and "crop" in name)
            rows.append({"photo": Path(r.photo).name, "part": r.part, "taken of": r.src_class, "sold": r.known,
                         "system": name, "crop_used": use and "crop" in name, "answer": dec.answer or "",
                         "first": top[0][0] == r.label, "right": dec.answer == r.label,
                         "in the photo": dec.answer in there})
    rows = pd.DataFrame(rows)
    rows.to_csv(OUT / "street_per_photo.csv", index=False)
    rows["answered"] = rows["answer"] != ""
    out = []
    for (sold, system), g in rows.groupby(["sold", "system"], sort=False):
        out.append({"photo of": "a part of the shop" if sold else "another car part", "system": system, "photos": len(g),
                    "right type first": g["first"].mean() if sold else np.nan, "answers": int(g["answered"].sum()),
                    "right": int(g["right"].sum()), "names a part that is in the photo": int(g["in the photo"].sum()),
                    "crop used": int(g["crop_used"].sum())})
    out = pd.DataFrame(out)
    out.to_csv(OUT / "street.csv", index=False)
    print(out.round(3).to_string(index=False))


# ------------------------------------------------------------------ clean photos
def clean_photos():
    """The clean test photos in the 10 shops, both limits. Text branch: product photos without a label, so not used."""
    from car_part_retrieval.evaluation import clean, load_data
    from car_part_retrieval.no_match import low_threshold_for
    d, t_low = load_data(TAG), low_threshold_for(TAG)
    vectors, truth = clean(d, "test")
    paths = d["test"]["meta"]["path"][d["test"]["clean"]]
    view = views("clean", (open_rgb(p) for p in paths), len(truth))
    base, labels, _ = load_split(TAG, "train")
    rows = []

    def add(shop, gallery, names, vector, limit, missing=()):
        near = nearest(vector(vectors), gallery, names)
        near_crop = nearest(vector(view["crop"]), gallery, names)
        for j, right in enumerate(truth):
            use = bool(view["type"][j]) and view["type"][j] not in missing and \
                crop_is_better(view["type"][j], near_crop[j][0], near[j][0])
            for name, crop in (("whole photo", False), ("YOLOv8 crop when it is better", use)):
                top = near_crop[j] if crop else near[j]
                dec = decide(top, limit, t_low=t_low, cropped=crop)
                rows.append({"shop": shop, "system": name, "photo": j, "hidden": right in missing, "crop_used": crop,
                             "first": top[0][0] == right, "right": dec.answer == right,
                             "wrong": dec.answer not in (None, right), "answered": dec.answer is not None})

    from car_part_retrieval.clip_adapter import apply_adapter, load_adapter
    adapter = load_adapter(OUTPUTS / "clip_adapter" / TAG / "adapter.pt")[0]
    add("all types", apply_adapter(adapter, base), labels, lambda x: apply_adapter(adapter, x), 1.0)
    for shop in step24.shops():
        add(shop["no"], shop["gallery"], shop["labels"], shop["vector"], shop["limit"], shop["missing"])
    rows = pd.DataFrame(rows)
    every, ten = rows[rows["shop"] == "all types"], rows[rows["shop"] != "all types"]
    out = pd.DataFrame([{
        "system": name, "photos": len(truth), "right type first (50 types)": every[every["system"] == name]["first"].mean(),
        "crop used": int(every[every["system"] == name]["crop_used"].sum()),
        "right": g[~g["hidden"]]["right"].mean(), "wrong": g[~g["hidden"]]["wrong"].mean(),
        "no match": 1 - g[~g["hidden"]]["answered"].mean(), "false answers (FAR)": g[g["hidden"]]["answered"].mean(),
    } for name, g in ten.groupby("system", sort=False)])
    out.to_csv(OUT / "clean.csv", index=False)
    print(f"YOLOv8 finds a part of the shop on {np.mean(view['type'] != ''):.1%} of the clean photos")
    print(out.round(3).to_string(index=False))


def types_in(r):
    """The part types of the shop that are in this loose photo: at least half of the outlined part is inside."""
    import yaml
    from PIL import Image
    names = yaml.safe_load((step18.CARPARTS / "carparts-seg.yaml").read_text(encoding="utf-8"))["names"]
    w, h = Image.open(r.photo).size
    left, top, right, bottom = r.loose
    out = set()
    for line in (step18.CARPARTS / "labels" / "test" / f"{Path(r.photo).stem}.txt").read_text().splitlines():
        v = line.split()
        if len(v) < 5 or names[int(v[0])] not in PART_TYPES:
            continue
        x, y = np.array(v[1::2], float) * w, np.array(v[2::2], float) * h
        inside = max(0, min(x.max(), right) - max(x.min(), left)) * max(0, min(y.max(), bottom) - max(y.min(), top))
        if inside >= 0.5 * (x.max() - x.min()) * (y.max() - y.min()) > 0:
            out.add(PART_TYPES[names[int(v[0])]])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalogue-photos", action="store_true")
    ap.add_argument("--street", action="store_true")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--half", choices=("tuning", "test"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.catalogue_photos:
        catalogue_photos()
    if args.street:
        street()
    if args.clean:
        clean_photos()
    if args.half:
        phone(args.half)


if __name__ == "__main__":
    main()
