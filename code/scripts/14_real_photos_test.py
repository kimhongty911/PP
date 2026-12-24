"""STEP 14 - Real-photo test: street photos of real cars, not catalogue-style photos.

Why: every number so far uses Kaggle photos (clean, centred, white background). Real
queries look different. The carparts-seg dataset (Member 4's YOLO data) has REAL street
photos with every part outlined, so we can cut out real parts:

  in stock (4 of our 50 classes)   front lights -> HEADLIGHTS, back lights -> TAILLIGHTS,
                                   mirrors -> SIDE MIRROR, wheels -> RIM
  NOT in stock (No Match expected) bumpers, doors, glass, hood, tailgate, trunk

Rules fixed before looking at any result: skip parts smaller than 64 px; crop a square
around the part with 10% extra context; skip the "object" class.
Calibration uses the carparts-seg VAL photos; results are reported on its TEST photos.

For each system: Recall@1/@5 on in-stock parts, and the No Match outcome
  (a) with the threshold tuned on Kaggle photos (what we have today), and
  (b) with a threshold re-tuned on the real VAL photos (FAR <= 10%).
Two gallery scenarios:
  A  catalogue photos only (the Kaggle train images, as everywhere else)
  B  + real photos of the in-stock parts (carparts-seg TRAIN crops): what a partner shop
     would add. The three systems are NOT retrained: the new photos only go into the FAISS
     index. One extra system, "adapter retrained with shop photos", trains the adapter again
     on catalogue + shop photos (same settings as step 11, a few seconds) and is also
     checked on the Kaggle clean test, so we see that the catalogue results do not get worse.

--folder PATH evaluates YOUR OWN phone photos instead: PATH/<CLASS NAME>/*.jpg for parts
in the 50 classes, PATH/_unknown/*.jpg for parts the shop does not stock.

--tag vitl14 runs everything with the ViT-L/14 embeddings and adapter (the senior's CLIP size);
its files get the suffix _vitl14.

Outputs: outputs/real_photos/{summary.csv, per_class.csv, leaks.csv, examples_A.png, examples_B.png}
Run:     python scripts/14_real_photos_test.py
         python scripts/14_real_photos_test.py --tag vitl14
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

from car_part_retrieval import senior_rules as S
from car_part_retrieval.clip_adapter import apply_adapter, load_adapter, train_adapter
from car_part_retrieval.config import OUTPUTS, PROCESSED, RAW
from car_part_retrieval.photo_embeddings import embed_paths, load_clip, model_info
from car_part_retrieval.evaluation import auroc, choose_t, clean, load_data, recall, search
from car_part_retrieval.utils import list_images

CARPARTS = RAW / "carparts-seg"
CROPS = PROCESSED / "real_crops"
OUT = OUTPUTS / "real_photos"
MIN_SIDE, CONTEXT = 64, 1.10
KNOWN = {"front_light": "HEADLIGHTS", "front_left_light": "HEADLIGHTS", "front_right_light": "HEADLIGHTS",
         "back_light": "TAILLIGHTS", "back_left_light": "TAILLIGHTS", "back_right_light": "TAILLIGHTS",
         "left_mirror": "SIDE MIRROR", "right_mirror": "SIDE MIRROR", "wheel": "RIM"}
UNKNOWN = {"back_bumper", "front_bumper", "back_door", "back_left_door", "back_right_door", "front_door",
           "front_left_door", "front_right_door", "back_glass", "front_glass", "hood", "tailgate", "trunk"}


# ---------------------------------------------------------------- crops
def square_box(xs, ys, w, h):
    x0, x1, y0, y1 = xs.min() * w, xs.max() * w, ys.min() * h, ys.max() * h
    side = min(max(x1 - x0, y1 - y0) * CONTEXT, w, h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = min(max(cx - side / 2, 0), w - side)
    top = min(max(cy - side / 2, 0), h - side)
    return (x1 - x0, y1 - y0), (int(left), int(top), int(left + side), int(top + side))


def build_crops(split, known_only=False):
    csv = CROPS / f"{split}.csv"
    if csv.exists():
        return pd.read_csv(csv)
    names = yaml.safe_load((CARPARTS / "carparts-seg.yaml").read_text(encoding="utf-8"))["names"]
    (CROPS / split).mkdir(parents=True, exist_ok=True)
    rows = []
    for lbl in sorted((CARPARTS / "labels" / split).glob("*.txt")):
        imgs = [p for p in (CARPARTS / "images" / split).glob(lbl.stem + ".*")]
        if not imgs:
            continue
        img = Image.open(imgs[0]).convert("RGB")
        w, h = img.size
        for k, line in enumerate(lbl.read_text().split("\n")):
            vals = line.split()
            if len(vals) < 5:
                continue
            src = names[int(vals[0])]
            if src not in KNOWN and (known_only or src not in UNKNOWN):
                continue
            pts = np.array(vals[1:], dtype=float)
            (bw, bh), box = square_box(pts[0::2], pts[1::2], w, h)
            if min(bw, bh) < MIN_SIDE:
                continue
            out = CROPS / split / f"{lbl.stem}_{k}.jpg"
            img.crop(box).save(out, quality=95)
            rows.append({"path": str(out), "source": imgs[0].name, "src_class": src,
                         "label": KNOWN.get(src, "UNKNOWN"), "known": src in KNOWN})
    df = pd.DataFrame(rows)
    df.to_csv(csv, index=False)
    return df


def folder_set(folder, classes):
    rows = []
    for p in list_images(folder):
        name = p.parent.name.upper()
        known = name in classes
        rows.append({"path": str(p), "source": p.name, "src_class": p.parent.name,
                     "label": name if known else "UNKNOWN", "known": known})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- evaluation
def scores_for(g, g_lab, q, score_fn=None):
    sc, ids = search(g, q, 5)
    s = sc[:, 0] if score_fn is None else score_fn(sc[:, 0])
    return s, ids


def outcome(s, ids, g_lab, meta, t):
    known, lab = meta["known"].to_numpy(bool), meta["label"].to_numpy()
    hit1 = g_lab[ids[:, 0]] == lab
    hit5 = (g_lab[ids] == lab[:, None]).any(axis=1)
    acc = s >= t
    k = known
    per = pd.DataFrame({"label": lab[k], "hit1": hit1[k], "hit5": hit5[k]}).groupby("label").mean()
    return {"t": round(float(t), 3),
            "R@1": float(hit1[k].mean()), "R@5": float(hit5[k].mean()),
            "R@1_macro": float(per["hit1"].mean()), "R@5_macro": float(per["hit5"].mean()),
            "right": float((acc & hit1)[k].mean()), "wrong": float((acc & ~hit1)[k].mean()),
            "no_match_known": float((~acc)[k].mean()), "FAR_unknown": float(acc[~k].mean()),
            "AUROC": auroc(s[k], s[~k]), "n_known": int(k.sum()), "n_unknown": int((~k).sum())}, per


def montage(meta, preds, scores, t, path, n=6, thumb=150):
    rng = np.random.default_rng(0)
    pick = list(rng.choice(np.flatnonzero(meta["known"].to_numpy(bool)), n, replace=False)) + \
        list(rng.choice(np.flatnonzero(~meta["known"].to_numpy(bool)), n, replace=False))
    canvas = Image.new("RGB", (n * thumb, 2 * (thumb + 36)), "white")
    draw = ImageDraw.Draw(canvas)
    for k, i in enumerate(pick):
        x, y = (k % n) * thumb, (k // n) * (thumb + 36)
        canvas.paste(Image.open(meta["path"].iloc[i]).convert("RGB").resize((thumb - 6, thumb - 6)), (x + 3, y + 3))
        verdict = preds[i] if scores[i] >= t else "NO MATCH"
        draw.text((x + 4, y + thumb), f"is: {meta['src_class'].iloc[i]}"[:24], fill="#191919")
        draw.text((x + 4, y + thumb + 14), f"says: {verdict}"[:24], fill="#191919")
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=None, help="your own photos: PATH/<CLASS NAME>/*.jpg and PATH/_unknown/*.jpg")
    ap.add_argument("--tag", default="original", help="embedding set: original (ViT-B/32) or vitl14")
    args = ap.parse_args()
    sfx = "" if args.tag == "original" else f"_{args.tag}"
    OUT.mkdir(parents=True, exist_ok=True)

    d = load_data(args.tag)
    tr, trl = d["train"]["emb"], d["train"]["lab"]
    th = json.loads((OUTPUTS / "senior_vs_ours" / "thresholds.json").read_text())
    adapter, ck = load_adapter(OUTPUTS / "clip_adapter" / args.tag / "adapter.pt")
    info = model_info(args.tag)
    model = load_clip(info["model"], info["pretrained"])

    if args.folder:
        sets = {"test": folder_set(args.folder, set(trl.tolist()))}
        tag = "folder"
    else:
        sets = {s: build_crops(s) for s in ("val", "test")}
        tag = "carparts"
    for s, m in sets.items():
        print(f"{tag}/{s}: {int(m.known.sum())} in-stock parts "
              f"({m[m.known].label.value_counts().to_dict()}), {int((~m.known).sum())} not-in-stock parts")

    def emb(split, kind):
        f = OUT / f"{tag}_{split}_{kind}{sfx}.npy"
        if not f.exists():
            fn = S.query_full if kind == "senior" else None
            np.save(f, embed_paths(sets[split]["path"].tolist(), *model, transform=fn, desc=f"{split} {kind}"))
        return np.load(f)

    # Gallery scenarios. B = what a partner shop would add: its OWN real photos of the parts it
    # stocks (here: carparts-seg TRAIN crops of the in-stock parts). For the first three systems
    # the new photos simply go through CLIP (+ the same adapter) into the index.
    scenarios = {"A: catalogue photos only": (tr, trl)}
    if not args.folder:
        rg = build_crops("train", known_only=True)
        f = OUT / f"carparts_train_gallery_raw{sfx}.npy"
        if not f.exists():
            np.save(f, embed_paths(rg["path"].tolist(), *model, desc="real gallery"))
        scenarios["B: + real shop photos in gallery"] = (np.vstack([tr, np.load(f)]),
                                                         np.concatenate([trl, rg["label"].to_numpy()]))
        print(f"Scenario B adds {len(rg)} real photos to the gallery: {rg.label.value_counts().to_dict()}")

    rows, per_rows, leaks = [], [], []
    meta = sets["test"]
    for scen, (g_raw, g_lab) in scenarios.items():
        systems = {   # name: (gallery, query maker, score_fn, Kaggle-tuned t or None)
            "senior rules": (g_raw, lambda sp: emb(sp, "senior"), S.senior_score, S.NO_MATCH_THRESHOLD),
            "plain CLIP (v1)": (g_raw, lambda sp: emb(sp, "raw"), None, th[f"{args.tag}:plain CLIP (v1)"]),
            "CLIP + adapter (v2)": (apply_adapter(adapter, g_raw), lambda sp: apply_adapter(adapter, emb(sp, "raw")),
                                    None, th[f"{args.tag}:CLIP + adapter (v2)"]),
        }
        if scen.startswith("B"):
            # the shop's photos also go into the adapter's training (same settings, a few seconds)
            ad_b = train_adapter(g_raw, g_lab, ratio=ck["ratio"], scale=ck["scale"], epochs=ck["epochs"],
                                 hidden=ck["hidden"], seed=0)
            systems["adapter retrained with shop photos"] = (
                apply_adapter(ad_b, g_raw), lambda sp: apply_adapter(ad_b, emb(sp, "raw")), None, None)
            te_k, tel_k = clean(d, "test")
            _, ids_k = search(apply_adapter(ad_b, g_raw), apply_adapter(ad_b, te_k), 5)
            r_k = recall(g_lab, tel_k, ids_k)
            print(f"Adapter retrained with shop photos, on the Kaggle clean test: "
                  f"R@1 {r_k['R@1']:.3f}  R@5 {r_k['R@5']:.3f}")
        for name, (g, qf, sfn, t_kaggle) in systems.items():
            s, ids = scores_for(g, g_lab, qf("test"), sfn)
            if t_kaggle is not None:
                r, per = outcome(s, ids, g_lab, meta, t_kaggle)
                rows.append({"scenario": scen, "system": name, "threshold": "tuned on Kaggle photos", **r})
            else:
                _, per = outcome(s, ids, g_lab, meta, np.inf)
            per_rows.append(per.assign(scenario=scen, system=name).reset_index())
            if "val" in sets and name != "senior rules":
                sv, _ = scores_for(g, g_lab, qf("val"), sfn)
                kv = sets["val"]["known"].to_numpy(bool)
                t_real = choose_t(sv[kv], sv[~kv])
                r2, _ = outcome(s, ids, g_lab, meta, t_real)
                rows.append({"scenario": scen, "system": name, "threshold": "re-tuned on real VAL photos", **r2})
                acc = s >= t_real
                unk = ~meta["known"].to_numpy(bool)
                leaks.append(pd.DataFrame({"src_class": meta["src_class"][unk], "accepted": acc[unk]})
                             .groupby("src_class")["accepted"].agg(["sum", "count"])
                             .assign(scenario=scen, system=name).reset_index())
                if name == "CLIP + adapter (v2)":
                    montage(meta, g_lab[ids[:, 0]], s, t_real, OUT / f"examples_{scen[0]}{sfx}.png")

    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / f"summary{sfx}.csv", index=False)
    pd.concat(per_rows).to_csv(OUT / f"per_class{sfx}.csv", index=False)
    if leaks:
        pd.concat(leaks).to_csv(OUT / f"leaks{sfx}.csv", index=False)
    cols = ["scenario", "system", "threshold", "t", "R@1", "R@5", "right", "wrong", "no_match_known",
            "FAR_unknown", "AUROC"]
    print("\n================ REAL STREET PHOTOS (test split) ================")
    print(summ[cols].round(3).to_string(index=False))
    print("\nPer class (in stock):")
    print(pd.concat(per_rows).round(3).to_string(index=False))
    print("\nSaved to", OUT)


if __name__ == "__main__":
    main()
