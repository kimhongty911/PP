"""STEP 18 - Does the YOLOv8 crop help? The same photos searched whole and cropped by YOLO.

Progress 3 plan (9.3) and Progress 4 "still to finish": run YOLOv8 on the Kaggle engine parts,
record how often it finds a part, and compare Recall with and without the YOLO crop.

Needs the trained best.pt (car_part_retrieval/part_detector.py looks for it): the Colab run of the team
(unzip yolo_carparts_seg_50ep.zip into outputs/part_detector/), or the same recipe on our GPU
(scripts/01_train_part_detector.py --epochs 50 --name carparts_seg_50ep_rerun), or pass --weights.

The simple rule: always search with the most confident box. Its result (section 6 of docs/RESULTS.md) led to the
better rule that the app uses, tested in scripts/29_photo_workflow_test.py.

For the 185 clean test photos, with crop_part() of car_part_retrieval/part_detector.py:
  - does YOLO find a part (confidence >= 0.5)? which YOLO class? how big is the box?
  - search the WHOLE photo vs the YOLO CROP (no box -> whole photo), CLIP + adapter v2, same
    gallery: R@1, R@5, and right / wrong / No Match at the deployed threshold t
    (all 50 part types in stock here; the No Match test with hidden types is step 12).
Writes outputs/part_crop/<tag>/summary.csv and detections.csv.

PART B - real street photos, where a crop SHOULD matter. Kaggle photos are already cut tight
around the part; a customer's photo of a car is not. From the carparts-seg TEST photos (real
cars in the street, never used to train YOLO), every outlined part of at least 64 px becomes a
"customer photo": a square 2.5 times the part's size around it (other parts and background in the
frame). Rules fixed before running. Three ways to search, same CLIP + adapter v2 and gallery:
  customer photo   the whole loose photo
  YOLO crop        the app's rule on the loose photo (no confident box -> the whole photo)
  hand-cut crop    the outline from the dataset, 10% context (step 14's crop, a best case)
In stock (No Match is wrong): headlights, taillights, side mirrors, rims (the 4 of our 50 types
in this data). Not in stock (No Match is right): bumpers, doors, glass, hood, tailgate, trunk.
Also: did YOLO's box land on the part the photo was taken of (box overlap IoU >= 0.5)?
Writes outputs/part_crop/<tag>/street_summary.csv and street_detections.csv.

Run:  python scripts/18_part_crop_test.py               (about 5 min on CPU)
      python scripts/18_part_crop_test.py --tag vitl14  (ViT-L/14, slower)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from car_part_retrieval.no_match import thresholds_for
from car_part_retrieval.clip_adapter import apply_adapter, load_adapter
from car_part_retrieval.config import OUTPUTS, RAW
from car_part_retrieval.part_detector import CONF_MIN, PART_TYPES, WEIGHTS_CANDIDATES, crop_part, default_weights, \
    load_detector, square_crop_box
from car_part_retrieval.photo_embeddings import embed_pils, load_clip, model_info, open_rgb
from car_part_retrieval.evaluation import load_data, recall, search


CARPARTS = RAW / "carparts-seg"
LOOSE, TIGHT, MIN_SIDE = 2.5, 1.10, 64
KNOWN = PART_TYPES                                                                    # the same 4 types as in step 14
UNKNOWN = {"back_bumper", "front_bumper", "back_door", "back_left_door", "back_right_door", "front_door",
           "front_left_door", "front_right_door", "back_glass", "front_glass", "hood", "tailgate", "trunk"}


def scores(name, q, g, g_lab, q_lab, t):
    s, ids = search(g, q, 5)
    r = recall(g_lab, q_lab, ids)
    top_ok, ok = g_lab[ids[:, 0]] == q_lab, s[:, 0] >= t
    return {"query": name, "R@1": r["R@1"], "R@5": r["R@5"], "right": float((ok & top_ok).mean()),
            "wrong": float((ok & ~top_ok).mean()), "no_match": float((~ok).mean()), "t": t}, ids[:, 0], s[:, 0]


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def street_parts():
    """Every outlined part of the carparts-seg TEST photos (>= 64 px), with its loose and tight box."""
    import yaml
    names = yaml.safe_load((CARPARTS / "carparts-seg.yaml").read_text(encoding="utf-8"))["names"]
    rows = []
    for lbl in sorted((CARPARTS / "labels" / "test").glob("*.txt")):
        imgs = list((CARPARTS / "images" / "test").glob(lbl.stem + ".*"))
        if not imgs:
            continue
        w, h = Image.open(imgs[0]).size
        for k, line in enumerate(lbl.read_text().split("\n")):
            vals = line.split()
            if len(vals) < 5:
                continue
            src = names[int(vals[0])]
            if src not in KNOWN and src not in UNKNOWN:
                continue
            pts = np.array(vals[1:], dtype=float)
            x0, x1, y0, y1 = pts[0::2].min() * w, pts[0::2].max() * w, pts[1::2].min() * h, pts[1::2].max() * h
            if min(x1 - x0, y1 - y0) < MIN_SIDE:
                continue
            rows.append({"photo": str(imgs[0]), "part": k, "src_class": src, "label": KNOWN.get(src, "UNKNOWN"),
                         "known": src in KNOWN,
                         "loose": square_crop_box(x0, y0, x1, y1, w, h, LOOSE),
                         "tight": square_crop_box(x0, y0, x1, y1, w, h, TIGHT)})
    return pd.DataFrame(rows)


def street_test(detector, clip, adapter, g, g_lab, t, out, chunk=64):
    parts = street_parts()
    model, preprocess, device = clip
    names = ("customer photo (whole)", "YOLO crop", "hand-cut crop (best case)")
    embs, det, last = {n: [] for n in names}, [], (None, None)
    todo = list(parts.itertuples())
    for start in tqdm(range(0, len(todo), chunk), desc="street photos"):      # small batches: little memory
        ims = {n: [] for n in names}
        for r in todo[start:start + chunk]:
            if last[0] != r.photo:
                last = (r.photo, open_rgb(r.photo))
            img = last[1]
            lp = img.crop(r.loose)
            crop, info = crop_part(detector, lp, CONF_MIN)
            for n, im in zip(names, (lp, crop, img.crop(r.tight))):
                ims[n].append(im)
            hit = False
            if info["found"]:                          # both boxes are squares made by the same rule (10% margin)
                b = info["box"]
                box = (b[0] + r.loose[0], b[1] + r.loose[1], b[2] + r.loose[0], b[3] + r.loose[1])
                hit = iou(box, r.tight) >= 0.5
            det.append({"found": info["found"], "yolo_class": info.get("class", ""),
                        "conf": round(info.get("conf", 0.0), 3), "box_on_the_part": hit})
        for n in names:
            q = embed_pils(ims[n], model, preprocess, device)
            embs[n].append(apply_adapter(adapter, q) if adapter is not None else q)
    det = pd.concat([parts.drop(columns=["loose", "tight"]), pd.DataFrame(det)], axis=1)
    rows = []
    known, lab = det["known"].to_numpy(bool), det["label"].to_numpy()
    for name in names:
        q = np.concatenate(embs[name])
        s, ids = search(g, q, 5)
        top1, acc = g_lab[ids[:, 0]], s[:, 0] >= t
        det[f"top1 {name}"], det[f"score {name}"] = top1, s[:, 0].round(4)
        rows.append({"query": name, "R@1": float((top1 == lab)[known].mean()),
                     "R@5": float((g_lab[ids] == lab[:, None]).any(axis=1)[known].mean()),
                     "right": float((acc & (top1 == lab))[known].mean()), "wrong": float((acc & (top1 != lab))[known].mean()),
                     "no_match": float((~acc)[known].mean()), "FAR_not_in_stock": float(acc[~known].mean()),
                     "n_in_stock": int(known.sum()), "n_not_in_stock": int((~known).sum()), "t": t})
    summ = pd.DataFrame(rows)
    summ["yolo_found_box"] = float(det["found"].mean())
    summ["yolo_box_on_the_part"] = float(det["box_on_the_part"].mean())
    summ.to_csv(out / "street_summary.csv", index=False)
    det.to_csv(out / "street_detections.csv", index=False)
    print(f"\nPART B - {len(det)} street 'customer photos' ({known.sum()} in stock, {(~known).sum()} not in stock)")
    print(f"YOLO found a box on {det['found'].mean():.1%}; the box was on the photographed part (IoU >= 0.5) "
          f"on {det['box_on_the_part'].mean():.1%}")
    for _, r in summ.iterrows():
        print(f"  {r['query']:<28} R@1 {r['R@1']:.3f}  R@5 {r['R@5']:.3f}  right {r['right']:.1%}  wrong {r['wrong']:.1%}"
              f"  No Match {r['no_match']:.1%}  | FAR (not in stock) {r['FAR_not_in_stock']:.1%}")
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None,
                    help="default: the first 50-epoch best.pt found (car_part_retrieval/part_detector.py)")
    ap.add_argument("--tag", default="original", help="CLIP embeddings (original = ViT-B/32, vitl14)")
    args = ap.parse_args()

    weights = Path(args.weights) if args.weights else default_weights()
    if weights is None or not weights.exists():
        sys.exit(f"YOLO weights not found. Unzip yolo_carparts_seg_50ep.zip into outputs/part_detector/ "
                 f"(-> {WEIGHTS_CANDIDATES[0]}), train the same model with scripts/01_train_part_detector.py "
                 f"--epochs 50 --name carparts_seg_50ep_rerun, or pass --weights.")
    print(f"YOLO weights: {weights}")

    d = load_data(args.tag)
    m = d["test"]["clean"]
    paths = d["test"]["meta"]["path"][m].tolist()
    q_lab = d["test"]["lab"][m]
    g, g_lab = d["train"]["emb"], d["train"]["lab"]
    t_v2, t_v1 = thresholds_for(args.tag)
    ad_path = OUTPUTS / "clip_adapter" / args.tag / "adapter.pt"
    adapter = load_adapter(ad_path)[0] if ad_path.exists() and t_v2 is not None else None
    t = float(t_v2 if adapter is not None else t_v1)
    version = "CLIP + adapter (v2)" if adapter is not None else "plain CLIP (v1)"

    detector = load_detector(weights)
    whole, crops, rows = [], [], []
    for p, lab in tqdm(list(zip(paths, q_lab)), desc="YOLO"):
        img = open_rgb(p)
        crop, info = crop_part(detector, img, CONF_MIN)
        whole.append(img)
        crops.append(crop)
        box = info.get("box")
        area = (box[2] - box[0]) * (box[3] - box[1]) / (img.size[0] * img.size[1]) if box else np.nan
        rows.append({"path": p, "class": str(lab), "found": info["found"], "yolo_class": info.get("class", ""),
                     "conf": round(info.get("conf", 0.0), 3), "crop_area_share": round(float(area), 3)})

    info = model_info(args.tag)
    model, preprocess, device = load_clip(info["model"], info["pretrained"])
    q_whole = embed_pils(whole, model, preprocess, device)
    q_crop = embed_pils(crops, model, preprocess, device)
    if adapter is not None:
        g, q_whole, q_crop = (apply_adapter(adapter, x) for x in (g, q_whole, q_crop))

    det = pd.DataFrame(rows)
    res_w, top_w, s_w = scores("whole photo", q_whole, g, g_lab, q_lab, t)
    res_c, top_c, s_c = scores("YOLO crop", q_crop, g, g_lab, q_lab, t)
    found = det["found"].to_numpy()
    res_f = scores("YOLO crop, only photos where YOLO found a box", q_crop[found], g, g_lab, q_lab[found], t)[0] \
        if found.any() else None
    res_fw = scores("whole photo, the same photos", q_whole[found], g, g_lab, q_lab[found], t)[0] \
        if found.any() else None
    det["top1_whole"], det["score_whole"] = g_lab[top_w], s_w.round(4)
    det["top1_crop"], det["score_crop"] = g_lab[top_c], s_c.round(4)

    summary = pd.DataFrame([r for r in (res_w, res_c, res_fw, res_f) if r is not None])
    summary.insert(1, "photos", [len(det), len(det)] + ([int(found.sum())] * 2 if found.any() else []))
    summary["clip"], summary["system"] = info["model"], version
    summary["yolo_weights"] = str(weights)

    out = OUTPUTS / "part_crop" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    det.to_csv(out / "detections.csv", index=False)

    print(f"\nYOLO found a part in {found.sum()} of {len(det)} clean test photos ({found.mean():.1%}); "
          f"median box = {det.loc[found, 'crop_area_share'].median():.0%} of the photo" if found.any()
          else f"\nYOLO found no part in any of the {len(det)} clean test photos.")
    if found.any():
        print("YOLO classes:", det.loc[found, "yolo_class"].value_counts().to_dict())
        print("Kaggle types with a box:", det.loc[found, "class"].value_counts().head(10).to_dict())
    print(f"\n{version}, {info['model']}, t = {t:.3f}")
    for _, r in summary.iterrows():
        print(f"  {r['query']:<48} n={r['photos']:<4} R@1 {r['R@1']:.3f}  R@5 {r['R@5']:.3f}  "
              f"right {r['right']:.1%}  wrong {r['wrong']:.1%}  No Match {r['no_match']:.1%}")
    street = street_test(detector, (model, preprocess, device), adapter, g, g_lab, t, out)
    street["clip"], street["system"], street["yolo_weights"] = info["model"], version, str(weights)
    street.to_csv(out / "street_summary.csv", index=False)
    print(f"\nSaved: {out / 'summary.csv'}, {out / 'detections.csv'}")


if __name__ == "__main__":
    main()
