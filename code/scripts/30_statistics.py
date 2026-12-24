"""STEP 30 - Statistics: how sure are the main numbers, is the comparison fair, and what makes a photo easy or hard?

This step only analyses. It trains nothing and it changes no limit and no rule of the system. It uses the saved
vectors of steps 10, 11, 12 and 24. Only the first run needs an AI model: it makes the baseline's vectors of the 998
tuning photos (about 8 minutes on a CPU).

    python scripts/30_statistics.py                    # all parts, about 2 minutes
    python scripts/30_statistics.py --only map         # one part

  clean       185 clean test photos, all systems on the same photos: Recall@1 with 95% ranges (Wilson), and the exact
              McNemar test on the photos where only one of two systems is right
  same_rule   customer photos, search by the look: the baseline and plain CLIP also get a limit, chosen with the same
              rule on the tuning half (the lowest limit with FAR <= 10%); then the test half is scored
  trade_off   test half: when only the most similar photos get an answer, how many of these answers are right?
  ranges      95% ranges for the results of steps 12 (sure answers on clean photos), 13 (bad photos) and 20 (words)
  map         clean photos that were never used for the training, before and after the adapter: a map (t-SNE), and how
              much closer a photo is to its own part type than to the nearest wrong type
  mistakes    test half: which part type is taken for which
  photos      all 1,992 customer photos: do light, sharpness, size and text in the photo decide if the answer is right?

The three pairs of look-alike parts on the map are the ones of the introduction of the report; they were chosen before
this step was written.

Outputs: outputs/statistics/*.csv (numbers only, no photo of a customer)
"""
import argparse
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.stats import binomtest

from car_part_retrieval import senior_rules
from car_part_retrieval.clip_adapter import apply_adapter, load_adapter
from car_part_retrieval.config import OUTPUTS
from car_part_retrieval.evaluation import auroc, choose_t, clean, load_data, search
from car_part_retrieval.no_match import low_threshold_for
from car_part_retrieval.photo_embeddings import load_split, model_info
from car_part_retrieval.photo_tips import measure

step24 = import_module("24_label_photo_test")
OUT = OUTPUTS / "statistics"
TAG = step24.TAG
BASELINE, PLAIN, OURS = "Baseline", "Plain CLIP", "CLIP + adapter (ours)"
PAIRS = (("IDLER ARM", "LOWER CONTROL ARM"), ("OXYGEN SENSOR", "SPARK PLUG"), ("CLUTCH PLATE", "PRESSURE PLATE"))
DRAWS = 2000


def save(rows, name, digits=3):
    t = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n--- {name}\n{t.head(40).round(digits).to_string(index=False)}")
    return t


# ------------------------------------------------------------------ clean photos
def clean_photos():
    ranges, pairs = [], []
    for tag in ("vitl14", "original"):
        d, size = load_data(tag), model_info(tag)["model"]
        gallery, labels, (photos, true) = d["train"]["emb"], d["train"]["lab"], clean(d, "test")
        own = np.load(OUTPUTS / "senior_vs_ours" / f"{tag}_senior_full_test.npy")[d["test"]["clean"]]
        adapter = load_adapter(OUTPUTS / "clip_adapter" / tag / "adapter.pt")[0]
        views = {BASELINE: (gallery, own), PLAIN: (gallery, photos),
                 OURS: (apply_adapter(adapter, gallery), apply_adapter(adapter, photos))}
        right = {name: labels[search(g, q, 1)[1][:, 0]] == true for name, (g, q) in views.items()}
        for name, r in right.items():
            ci = binomtest(int(r.sum()), len(r)).proportion_ci(method="wilson")
            ranges.append({"model": size, "system": name, "photos": len(r), "right first": int(r.sum()),
                           "R@1": r.mean(), "low": ci.low, "high": ci.high})
        for other in (BASELINE, PLAIN):
            a, b = int((right[OURS] & ~right[other]).sum()), int((right[other] & ~right[OURS]).sum())
            pairs.append({"model": size, "ours against": other, "only ours right": a, "only the other right": b,
                          "p (exact McNemar)": binomtest(a, a + b).pvalue if a + b else 1.0})
    save(ranges, "clean_ranges")
    save(pairs, "clean_pairs", digits=7)


# ------------------------------------------------------------------ customer photos, search by the look
def nearest(half):
    """The most similar part type of each photo in each of the 10 shops, for the three systems."""
    d = step24.marked(half)
    own = step24.photo_vectors(d, prepare=senior_rules.query_full, name="baseline")
    plain, true = step24.photo_vectors(d), d["category"].to_numpy()
    (base, labels, _), parts = load_split(TAG, "train"), []
    for shop in step24.shops():
        keep = ~np.isin(labels, shop["missing"])
        for name, gallery, photos in ((BASELINE, base[keep], own), (PLAIN, base[keep], plain),
                                      (OURS, shop["gallery"], shop["vector"](plain))):
            sims = photos @ gallery.T
            best = sims.argmax(axis=1)
            parts.append(pd.DataFrame({
                "system": name, "shop": shop["no"], "path": d["path"], "product_id": d["product_id"], "category": true,
                "visible": d["visible"], "hidden": np.isin(true, shop["missing"]), "first": shop["labels"][best],
                "score": sims[np.arange(len(best)), best]}))
    t = pd.concat(parts, ignore_index=True)
    return t.assign(right=t["first"] == t["category"], half=half)


def redraw(hit, listing, draws=DRAWS):
    """Share of hits when the listings are drawn again: two photos of one listing are not independent. The same
    seed gives the same draws for each system, so differences between two systems are paired."""
    t = pd.DataFrame({"listing": listing, "hit": hit}).groupby("listing")["hit"].agg(["sum", "count"])
    a, b = t["sum"].to_numpy(float), t["count"].to_numpy(float)
    pick = np.random.default_rng(0).integers(0, len(t), (draws, len(t)))
    return a[pick].sum(axis=1) / b[pick].sum(axis=1)


def same_rule(tuning, test):
    rows, drawn, limits = [], {}, {}
    for name in (BASELINE, PLAIN, OURS):
        choose = tuning[(tuning["system"] == name) & tuning["hidden"]]["score"]
        limits[name] = choose_t(None, choose)
        for half in (tuning, test):
            t = half[half["system"] == name]
            yes, stock = t["score"] >= limits[name], ~t["hidden"]
            hits = {"right type first": t["right"][stock], "right": (yes & t["right"])[stock],
                    "wrong": (yes & ~t["right"])[stock], "no match": ~yes[stock], "FAR": yes[t["hidden"]]}
            row = {"half": t["half"].iloc[0], "system": name, "limit": limits[name],
                   "AUROC": auroc(t["score"][stock], t["score"][t["hidden"]])}
            for measure_name, hit in hits.items():
                again = redraw(hit, t.loc[hit.index, "product_id"])
                low, high = np.quantile(again, [0.025, 0.975])
                row |= {measure_name: hit.mean(), f"{measure_name}, low": low, f"{measure_name}, high": high}
                drawn[row["half"], name, measure_name] = again, hit.mean()
            rows.append(row)
    save(rows, "same_rule")
    gaps = []
    for other in (BASELINE, PLAIN):
        for m in ("right type first", "right", "wrong", "FAR"):
            (a, ours), (b, theirs) = drawn["test", OURS, m], drawn["test", other, m]
            low, high = np.quantile(a - b, [0.025, 0.975])
            gaps.append({"ours minus": other, "measure": m, "difference": ours - theirs, "low": low, "high": high})
    save(gaps, "same_rule_differences")
    return limits


def trade_off(test):
    rows, stock = [], test[~test["hidden"]]
    for name, t in stock.groupby("system", sort=False):
        t = t.sort_values("score", ascending=False)
        right = t["right"].to_numpy().cumsum()
        for share in range(1, 101):
            k = max(1, round(len(t) * share / 100))
            rows.append({"system": name, "photos with an answer": share / 100, "answers that are right": right[k - 1] / k,
                         "limit": t["score"].iloc[k - 1]})
    t = pd.DataFrame(rows)
    save(t, "trade_off")
    print(t[(t["photos with an answer"] * 100).round() % 10 == 0].pivot(
        index="photos with an answer", columns="system", values="answers that are right").round(3).to_string())


# ------------------------------------------------------------------ ranges for the results of other steps
def ranges():
    """The same numbers as in steps 12, 13 and 20, now with 95% ranges: the photos (or the searches) are drawn again."""
    rows = []

    def add(name, system, hit, unit):
        hit, n = np.asarray(hit, float), len(set(unit))
        low, high = np.quantile(redraw(hit, np.asarray(unit)), [0.025, 0.975])
        if not hit.any():                                           # nothing to draw: the exact range of 0 out of n
            high = binomtest(0, n).proportion_ci(method="wilson").high
        rows.append({"measure": name, "system": system, "checks": len(hit), "photos or searches": n,
                     "share": hit.mean(), "low": low, "high": high})
    # step 12: ten shops, sure answers only
    d = load_data(TAG)
    photos, true = clean(d, "test")
    parts = []
    for shop in step24.shops():
        sims = shop["vector"](photos) @ shop["gallery"].T
        best = sims.argmax(axis=1)
        parts.append(pd.DataFrame({"photo": np.arange(len(true)), "hidden": np.isin(true, shop["missing"]),
                                   "right": shop["labels"][best] == true, "given": sims.max(axis=1) >= shop["limit"]}))
    t = pd.concat(parts)
    stock, missing = t[~t["hidden"]], t[t["hidden"]]
    add("clean photos: right", OURS, stock["given"] & stock["right"], stock["photo"])
    add("clean photos: wrong", OURS, stock["given"] & ~stock["right"], stock["photo"])
    add("clean photos: FAR", OURS, missing["given"], missing["photo"])
    # step 13: the 11 bad conditions together
    adapter = load_adapter(OUTPUTS / "clip_adapter" / TAG / "adapter.pt")[0]
    gallery, labels = d["train"]["emb"], d["train"]["lab"]
    ours, first = apply_adapter(adapter, gallery), {BASELINE: [], OURS: []}
    for file in sorted((OUTPUTS / "bad_photos" / "cache").glob(f"{TAG}_*_raw.npy")):
        if "original_raw" in file.name:                             # the photos without a change
            continue
        own = np.load(file.with_name(file.name.replace("_raw", "_senior")))
        first[BASELINE].append(labels[(own @ gallery.T).argmax(axis=1)] == true)
        first[OURS].append(labels[(apply_adapter(adapter, np.load(file)) @ ours.T).argmax(axis=1)] == true)
    print(f"bad photos: {len(first[OURS])} conditions")
    unit = np.tile(np.arange(len(true)), len(first[OURS]))
    for name, hits in first.items():
        add("bad photos: right type first", name, np.concatenate(hits), unit)
    gap = np.concatenate(first[OURS]).astype(float) - np.concatenate(first[BASELINE])
    add("bad photos: right type first", "ours minus baseline", gap, unit)
    # step 20: real searches by words, test half
    q = pd.read_csv(OUTPUTS / "real_typed_search" / "per_query.csv")
    q = q[(q["half"] == "test") & q["kind"].isin(["real_en", "real_es", "not_stock"])]
    stock, refuse = q[~q["must_reject"]], q[q["must_reject"]]
    for name in ("right", "wrong"):
        add(f"searches by words: {name}", "ours", stock["outcome"] == name, stock["query"])
    add("searches by words: FAR", "ours", refuse["outcome"] == "false accept", refuse["query"])
    save(rows, "more_ranges")


# ------------------------------------------------------------------ the map of the vectors
def vector_map():
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    d = load_data(TAG)
    adapter = load_adapter(OUTPUTS / "clip_adapter" / TAG / "adapter.pt")[0]
    parts = [(clean(d, split), split) for split in ("valid", "test")]
    photos, true = np.concatenate([p[0] for p, _ in parts]), np.concatenate([p[1] for p, _ in parts])
    split = np.concatenate([[s] * len(p[1]) for p, s in parts])
    gallery, labels = d["train"]["emb"], d["train"]["lab"]
    group = {kind: f"{a} / {b}" for a, b in PAIRS for kind in (a, b)}
    points, numbers = [], []
    for name, change in ((PLAIN, lambda x: x), (OURS, lambda x: apply_adapter(adapter, x))):
        q, sims = change(photos), change(photos) @ change(gallery).T
        same = labels[None] == true[:, None]
        own, other = np.where(same, sims, -1).max(axis=1), np.where(same, -1, sims).max(axis=1)
        xy = TSNE(2, perplexity=15, metric="cosine", init="random", random_state=0).fit_transform(q)
        points.append(pd.DataFrame({"system": name, "x": xy[:, 0], "y": xy[:, 1], "part type": true, "split": split,
                                    "pair": [group.get(k, "") for k in true]}))
        for part, use in (("test", split == "test"), ("validation and test", split != "")):
            gap = (own - other)[use]
            numbers.append({"system": name, "photos": part, "n": int(use.sum()),
                            "own type, nearest photo": np.median(own[use]),
                            "wrong type, nearest photo": np.median(other[use]), "gap (median)": np.median(gap),
                            "gap above 0 (= Recall@1)": (gap > 0).mean(), "gap above 0.1": (gap > 0.1).mean(),
                            "silhouette": silhouette_score(q[use], true[use], metric="cosine")})
    save(pd.concat(points), "map_points")
    save(numbers, "map_numbers")


# ------------------------------------------------------------------ mistakes and photos
def mistakes(test):
    """Answers of our search (look only, two limits) for parts that the shop has. Each photo is asked in 9 shops, so
    the number of photos is the number of answers divided by 9."""
    t = test[(test["system"] == OURS) & ~test["hidden"]]
    given = t[t["score"] >= low_threshold_for(TAG)]
    wrong = given[~given["right"]].groupby(["category", "first"]).agg(answers=("path", "size"), photos=("path", "nunique"))
    wrong = wrong.sort_values("answers", ascending=False).reset_index()
    wrong["share of all wrong answers"] = wrong["answers"] / wrong["answers"].sum()
    wrong["photos of this type"] = wrong["category"].map(t.groupby("category")["path"].nunique())
    save(wrong, "mistakes")
    print(f"{len(wrong)} different mistakes, {given['right'].mean():.1%} of {len(given)} answers are right; the 10 most "
          f"common mistakes are {wrong['share of all wrong answers'].head(10).sum():.0%} of all wrong answers")


def photo_facts(paths):
    """Light, contrast and sharpness like the photo tips of the app (measured at 512 pixels), and the size."""
    file = step24.OUT / "photo_facts.csv"               # one row for each customer photo: stays on this computer
    if not file.exists():
        rows = []
        for path in paths:
            img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            side = min(img.size)
            img.thumbnail((512, 512), Image.Resampling.LANCZOS)
            m = measure(img)
            rows.append({"path": path, "brightness": m["brightness"], "contrast": m["contrast"],
                         "sharpness": m["sharpness"], "size": side})
        pd.DataFrame(rows).to_csv(file, index=False)
    return pd.read_csv(file)


def photos(tuning, test):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict
    both = pd.concat([tuning, test])
    both = both[(both["system"] == OURS) & ~both["hidden"]]
    low = low_threshold_for(TAG)
    both = both.assign(answer_right=both["right"] & (both["score"] >= low), answer_wrong=~both["right"] & (both["score"] >= low))
    t = both.groupby("path").agg(half=("half", "first"), product_id=("product_id", "first"), category=("category", "first"),
                                 visible=("visible", "first"), first=("right", "mean"), right=("answer_right", "mean"),
                                 wrong=("answer_wrong", "mean")).reset_index()
    t = t.merge(photo_facts(t["path"]), on="path")
    text = pd.read_csv(step24.OUT / "sample.csv", dtype=str).set_index("path")["text"] == "True"
    t["text"] = t["path"].map(text).astype(float)
    facts = ("brightness", "contrast", "sharpness", "size", "text")
    rows = []
    for fact in facts:
        for half, h in [("both", t), *t.groupby("half")]:
            part = pd.qcut(t[fact], 4, labels=False, duplicates="drop") if fact != "text" else t[fact].astype(int)
            for k, g in h.groupby(part[h.index]):
                rows.append({"fact": fact, "half": half, "part": int(k) + 1, "from": g[fact].min(), "to": g[fact].max(),
                             "photos": len(g), "right type first": g["first"].mean(), "right": g["right"].mean(),
                             "wrong": g["wrong"].mean()})
    save(rows, "photo_facts")
    # all facts together. The AUROC is measured on photos of listings that the model has not seen (10 folds).
    x = t[list(facts)].copy()
    x[["sharpness", "size"]] = np.log(x[["sharpness", "size"]])
    x = ((x - x.mean()) / x.std()).to_numpy()
    y = (t["first"] > 0.5).to_numpy()
    kinds = pd.get_dummies(t["category"]).to_numpy(float)
    in_view = t["visible"].isin(["yes", "no"]).to_numpy()          # the 240 photos that were marked by eye
    rows = []
    for name, columns, use in (("light, contrast, sharpness, size, text", x, y >= 0), ("part type", kinds, y >= 0),
                               ("part type and the facts", np.hstack([x, kinds]), y >= 0),
                               ("240 marked photos: the facts", x, in_view),
                               ("240 marked photos: the part is in view", (t["visible"] == "yes").to_numpy(float)[:, None],
                                in_view)):
        guess = cross_val_predict(LogisticRegression(max_iter=2000), columns[use], y[use], cv=GroupKFold(10),
                                  groups=t["product_id"][use], method="predict_proba")[:, 1]
        rows.append({"what the model knows": name, "photos": int(use.sum()), "AUROC": auroc(guess[y[use]], guess[~y[use]])})
    save(rows, "photo_model")
    seen = t[in_view].groupby("visible")[["first", "right", "wrong"]].mean()
    save(seen.assign(photos=t[in_view].groupby("visible").size()).reset_index(), "photo_in_view")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    names = ("clean", "ranges", "same_rule", "trade_off", "map", "mistakes", "photos")
    ap.add_argument("--only", choices=names, nargs="+", default=names)
    only = ap.parse_args().only
    if "clean" in only:
        clean_photos()
    if "ranges" in only:
        ranges()
    if "map" in only:
        vector_map()
    if {"same_rule", "trade_off", "mistakes", "photos"} & set(only):
        tuning, test = nearest("tuning"), nearest("test")
        if "same_rule" in only:
            same_rule(tuning, test)
        if "trade_off" in only:
            trade_off(test)
        if "mistakes" in only:
            mistakes(test)
        if "photos" in only:
            photos(tuning, test)


if __name__ == "__main__":
    main()
