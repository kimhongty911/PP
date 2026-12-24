"""STEP 24 - Label photos taken by real customers: does the whole system find the right part?

We found no partner shop in Phnom Penh. This test takes its place: phone photos that customers took of
the part they received (scripts/23_get_label_photos.py). The true part type and the true part number of
every photo are known from its listing. The catalogue is the real one of step 19.

How the test stays fair
  - At most 2 photos of each listing, picked at random before any photo was read.
  - Listings are split into a TUNING half and a TEST half by a fixed random draw. Every choice
    (which reader, which settings) is made on the tuning half. The test half is scored once.
  - Every photo on which a reader finds any text was looked at on contact sheets, WITHOUT seeing what was
    read. data/catalogue/label_photo_marks.csv says if it shows a label, a box or a number on the part.
  - "Parts the shop does not have": 10 folds as in steps 12, 15 and 21. Every part type is taken out of
    the gallery and the catalogue once, and its photos must then get No Match.

    python scripts/24_label_photo_test.py --get-models     # once: the label reader files, 31 MB (needs internet)
    python scripts/24_label_photo_test.py --listing        # old and new reader on the photos of step 21
    python scripts/24_label_photo_test.py --sheets         # read with the small reader, make contact sheets
    python scripts/24_label_photo_test.py --tune           # tuning half: compare the readers (+ 139 MB)
    python scripts/24_label_photo_test.py --limit          # tuning half: the lower limit for phone photos
    python scripts/24_label_photo_test.py --clean-photos   # the lower limit on the clean photos of step 12
    python scripts/24_label_photo_test.py --part-sheets    # 240 random test photos, to mark if the part is visible
    python scripts/24_label_photo_test.py --final          # test half with the chosen reader and limits
    python scripts/24_label_photo_test.py --baseline       # test half with the pipeline we started from
    python scripts/24_label_photo_test.py --more-photos    # what 1 to 20 own photos per part type bring

Outputs: outputs/label_photos/ (git-ignored: the photos belong to the customers who took them)
"""
import argparse
import csv
import json
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from car_part_retrieval.config import CATALOGUE, OCR_MIN_CONF, OUTPUTS, RAW
from car_part_retrieval.label_reader import get_reader_files, read_many

IN = RAW / "label_photos"
OUT = OUTPUTS / "label_photos"
MARKS = CATALOGUE / "label_photo_marks.csv"
PART_MARKS = CATALOGUE / "part_photo_marks.csv"
PER_LISTING = 2
TAG = "vitl14"                      # the photo model of the web app
SHEET = (8, 6)                      # photos across and down one contact sheet


def photo_file(r):
    return IN / "photos" / f"{r['product_id']}_{r['photo_id'].replace('+', 'p').replace('%', '_')}.jpg"


def sample():
    """At most PER_LISTING photos of each listing, and the half its listing belongs to."""
    step23 = import_module("23_get_label_photos")
    with (IN / "index.csv").open(encoding="utf-8", newline="") as f:
        rows = step23.choose(list(csv.DictReader(f)), PER_LISTING)
    rows = [{**r, "path": str(photo_file(r))} for r in rows if photo_file(r).exists()]
    listings = sorted({r["product_id"] for r in rows})
    np.random.default_rng(24).shuffle(listings)
    tuning = set(listings[:len(listings) // 2])
    d = pd.DataFrame(rows)
    d["half"] = ["tuning" if p in tuning else "test" for p in d["product_id"]]
    return d


def has_text(lines):
    return any(conf >= 0.5 and len(text.strip()) >= 2 for text, conf, _ in lines)


def sheets(d):
    """Contact sheets of the photos with any text (the reading itself is not shown), and of 96 random
    photos WITHOUT text, to see how many labels the reader did not notice at all."""
    read = read_many(d["path"], OUT / "read_small.jsonl", size="small")
    d = d.assign(text=[has_text(read[p]) for p in d["path"]])
    print(f"{len(d)} photos of {d['product_id'].nunique()} listings; text found on {int(d['text'].sum())}")
    d.to_csv(OUT / "sample.csv", index=False)
    with_text = d[d["text"]].sample(frac=1, random_state=1)
    without = d[~d["text"]].sample(min(96, int((~d["text"]).sum())), random_state=1)
    for name, group in (("text", with_text), ("notext", without)):
        size = SHEET[0] * SHEET[1]
        for k in range(0, len(group), size):
            sheet(group.iloc[k:k + size], k, OUT / "sheets" / f"{name}_{k // size + 1:02d}.jpg")
        group[["product_id", "photo_id"]].to_csv(OUT / "sheets" / f"{name}_order.csv", index_label="tile")


def sheet(group, first, path, side=190, names=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (SHEET[0] * side, SHEET[1] * side), "white")
    draw = ImageDraw.Draw(canvas)
    for i, file in enumerate(group["path"]):
        im = Image.open(file).convert("RGB")
        im.thumbnail((side - 4, side - 4), Image.Resampling.LANCZOS)
        x, y = i % SHEET[0] * side, i // SHEET[0] * side
        canvas.paste(im, (x + (side - im.width) // 2, y + (side - im.height) // 2))
        draw.rectangle((x, y, x + 34, y + 15), fill="black")
        draw.text((x + 4, y + 2), str(first + i + 1), fill="yellow")
        if names:
            draw.rectangle((x + 36, y, x + side - 2, y + 15), fill="black")
            draw.text((x + 40, y + 2), group["category"].iloc[i][:24], fill="white")
    canvas.save(path, quality=88)


def old_reading():
    """What PaddleOCR read on the 1,892 catalogue photos in step 21: {path: [(text, confidence), ...]}"""
    old = pd.read_csv(OUTPUTS / "real_label" / "ocr.csv")
    return {p: [tuple(x) for x in json.loads(t)] for p, t in zip(old["photo"], old["texts"], strict=True)}


# ------------------------------------------------------------------ the 10 shops and their decisions
def marked(half):
    """The photos of one half with their marks. label: the photo shows a label, a box or a number on the part.
    number: a person can read the listing's own part number in the photo. visible (only the 240 photos of
    --part-sheets): the part itself is the main thing in the photo."""
    d = pd.read_csv(OUT / "sample.csv", dtype=str)
    for file in (MARKS, PART_MARKS):
        if file.exists():
            marks = pd.read_csv(file, dtype=str).drop(columns="sheet_tile")
            d = d.merge(marks, how="left", on=["product_id", "photo_id"])
    d = d.reindex(columns=dict.fromkeys([*d.columns, "label", "number", "visible"]))
    d[["label", "number"]] = d[["label", "number"]].fillna("no")
    d["visible"] = d["visible"].fillna("not marked")
    return d[d["half"] == half].reset_index(drop=True)


def photo_vectors(d, tag=TAG, prepare=None, name=None):
    """CLIP vectors of these photos, made once. prepare: a change of the photo before CLIP (--baseline)."""
    from car_part_retrieval.photo_embeddings import embed_paths, load_clip, model_info
    file = OUT / f"vectors_{name or tag}.npz"
    known = dict(np.load(file)) if file.exists() else {}
    todo = [p for p in d["path"] if Path(p).stem not in known]
    if todo:
        info = model_info(tag)
        new = embed_paths(todo, *load_clip(info["model"], info["pretrained"]), batch_size=16, exif=True,
                          transform=prepare)
        known.update({Path(p).stem: v for p, v in zip(todo, new, strict=True)})
        np.savez(file, **known)
    return np.stack([known[Path(p).stem] for p in d["path"]])


def shops(tag=TAG):
    """10 shops, the same folds as in steps 12, 15 and 21. In each one 5 of the 50 part types are missing:
    their gallery photos, their catalogue rows, and the adapter is trained without them. The limit for No Match
    of each shop was chosen on the validation photos in step 12."""
    from car_part_retrieval.clip_adapter import apply_adapter, load_adapter, save_adapter, train_adapter
    from car_part_retrieval.evaluation import class_groups
    from car_part_retrieval.photo_embeddings import load_split, model_info
    base, labels, _ = load_split(tag, "train")
    catalogue = pd.read_csv(CATALOGUE / "real_shop_catalogue.csv", dtype=str).fillna("")
    cv = pd.read_csv(OUTPUTS / "senior_vs_ours" / "nomatch_cv.csv")
    cv = cv[(cv["system"] == "CLIP + adapter (v2)") & (cv["model"] == model_info(tag)["model"])]
    limit = dict(zip(cv["fold"], cv["t"], strict=True))
    _, was = load_adapter(OUTPUTS / "clip_adapter" / tag / "adapter.pt")
    settings = {k: was[k] for k in ("ratio", "scale", "epochs", "hidden")}
    for i, missing in enumerate(class_groups(sorted(set(labels))), 1):
        keep, file = ~np.isin(labels, missing), OUT / "shops" / f"{tag}_{i}.pt"
        if not file.exists():
            file.parent.mkdir(exist_ok=True)
            save_adapter(train_adapter(base[keep], labels[keep], seed=0, **settings), file)
        adapter = load_adapter(file)[0]
        rows = catalogue[~catalogue["category"].isin(missing)]
        yield {"no": i, "missing": missing, "limit": float(limit[f"cv{i}"]), "labels": labels[keep],
               "gallery": apply_adapter(adapter, base[keep]), "vector": lambda x, a=adapter: apply_adapter(a, x),
               "numbers": rows["part_number"].tolist(),
               "type_of": dict(zip(rows["part_number"], rows["category"], strict=True))}


def decisions(d, vectors, systems, shop):
    """What one shop answers for every photo. systems: {name: (lines read on each photo, or None = photo only;
    the lower limit for phone photos, or None = only the strict limit)}"""
    from car_part_retrieval.evaluation import search
    from car_part_retrieval.hybrid_decision import decide, match_part_numbers
    outcome = import_module("21_real_label_test").outcome
    scores, ids = search(shop["gallery"], shop["vector"](vectors), 5)
    rows = []
    for j, r in enumerate(d.itertuples()):
        top = [(shop["labels"][k], float(s)) for k, s in zip(ids[j], scores[j], strict=True)]
        for name, (lines, t_low) in systems.items():
            hits = match_part_numbers(lines[j], shop["numbers"]) if lines and lines[j] else []
            dec = decide(top, shop["limit"], hits, shop["type_of"], t_low=t_low)
            hidden = r.category in shop["missing"]
            result = outcome(dec, r.category, r.part_number) if not hidden else \
                "false answer" if dec.status == "MATCH" else "rejected"
            rows.append({"shop": shop["no"], "system": name, "product_id": r.product_id, "photo_id": r.photo_id,
                         "category": r.category, "part_number": r.part_number, "label": r.label, "number": r.number,
                         "visible": r.visible, "hidden": hidden, "route": dec.route, "answer": dec.answer,
                         "outcome": result, "image_top1": top[0][0], "image_score": round(top[0][1], 4)})
    return rows


def table(rows, group):
    """Shares of the answers for each system, on the photos of this group."""
    r = rows[group(rows)]
    stock, missing = r[~r["hidden"]], r[r["hidden"]]
    t = pd.crosstab(stock["system"], stock["outcome"], normalize="index").reindex(
        columns=["right number", "right type", "wrong", "no match"], fill_value=0.0)
    t["false answers (FAR)"] = missing.groupby("system")["outcome"].agg(lambda x: (x == "false answer").mean())
    probably = stock[stock["route"] == "image, not sure"]        # part of "right type" and "wrong"
    for name in ("right type", "wrong"):
        t[f"{name}, said probably"] = (probably[probably["outcome"] == name].groupby("system").size()
                                       / stock.groupby("system").size()).reindex(t.index).fillna(0.0)
    t["photos"] = stock.groupby("system").size() // 9            # every photo is in stock in 9 of the 10 shops
    return t.reset_index()


def lines_of(read, d, least=None):
    """The lines of each photo that are certain enough."""
    least = OCR_MIN_CONF if least is None else least
    return [[text for text, conf, *_ in read[p] if conf >= least] for p in d["path"]]


# ------------------------------------------------------------------ the stages
READERS = {"small": ("small", False), "small, both ways up": ("small", True),
           "medium": ("medium", False), "medium, both ways up": ("medium", True)}


def tune():
    """TUNING half, photos with a label: which reader finds the right part number most often, and how long
    does one photo take when the reader works alone with 8 threads, as in the web app?"""
    from time import perf_counter

    from car_part_retrieval.label_reader import load_reader, read_boxes
    d = marked("tuning")
    d = d[d["label"] == "yes"].reset_index(drop=True)
    systems, seconds = {"photo only": (None, None)}, {}
    for name, (size, both_ways) in READERS.items():
        get_reader_files(size)
        file = OUT / f"tune_{size}{'_both' if both_ways else ''}.jsonl"
        systems[name] = lines_of(read_many(d["path"], file, size=size, both_ways=both_ways), d), None
        reader = load_reader(size)
        times = []
        for path in d["path"].sample(21, random_state=0):
            begin = perf_counter()
            read_boxes(reader, Image.open(path), both_ways)
            times.append(perf_counter() - begin)
        seconds[name] = np.median(times[1:])                 # the first photo also loads the model
    vectors, rows = photo_vectors(d), []
    for shop in shops():
        rows += decisions(d, vectors, systems, shop)
    t = table(pd.DataFrame(rows), lambda r: r["label"] == "yes")
    t["seconds"] = t["system"].map(seconds)
    t.to_csv(OUT / "tuning.csv", index=False)
    print(t.round(3).to_string(index=False))


GROUPS = {"all photos": lambda r: r["label"].notna(),
          "a label is in the photo": lambda r: r["label"] == "yes",
          "the own number can be read": lambda r: r["number"] == "yes",
          "240 random photos: the part is clearly visible": lambda r: r["visible"] == "yes",
          "240 random photos: it is not": lambda r: r["visible"] == "no"}
STRICT = " (strict limit only)"


def limit():
    """TUNING half: the lower limit for phone photos, for both CLIP models. The rule is the one of step 12: the lowest
    limit that lets at most 10% of the photos of missing part types through. Photo route, all photos, 10 shops."""
    import yaml

    from car_part_retrieval.evaluation import GRID, TARGET_FAR
    d, curves, chosen = marked("tuning"), [], {}
    true = d["category"].to_numpy()
    for tag in ("original", "vitl14"):
        vectors, best, right, hidden, strict = photo_vectors(d, tag), [], [], [], []
        for shop in shops(tag):
            sims = shop["vector"](vectors) @ shop["gallery"].T
            best.append(sims.max(axis=1))
            right.append(shop["labels"][sims.argmax(axis=1)] == true)
            hidden.append(np.isin(true, shop["missing"]))
            strict.append(best[-1] >= shop["limit"])
        best, right, hidden, strict = map(np.concatenate, (best, right, hidden, strict))

        def shares(yes, right=right, hidden=hidden):
            return {"right type": (yes & right)[~hidden].mean(), "wrong": (yes & ~right)[~hidden].mean(),
                    "no match": (~yes)[~hidden].mean(), "FAR": yes[hidden].mean()}
        curve = pd.DataFrame([{"model": tag, "limit": t, **shares(best >= t)} for t in GRID])
        chosen[tag] = curve[curve["FAR"] <= TARGET_FAR].iloc[0]
        curves += [curve, pd.DataFrame([{"model": tag, "limit": "strict", **shares(strict)}])]
        print(f"{tag}: right type first on {right[~hidden].mean():.1%}")
    pd.concat(curves).to_csv(OUT / "limit.csv", index=False)
    config = Path(__file__).resolve().parents[1] / "config.yaml"
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    for tag, row in chosen.items():
        cfg[f"real_photo_threshold_{tag}"] = float(row["limit"])
    cfg["real_photo_status"] = (f"lower limit for phone photos: lowest t with FAR <= 10% on {len(d)} customer photos "
                                "of the tuning half (scripts/24_label_photo_test.py --limit)")
    config.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    strict_rows = [c[c["limit"] == "strict"] for c in curves]
    print(pd.concat([*strict_rows, pd.DataFrame(chosen.values())]).to_string(index=False))


def clean_photos():
    """The lower limit on the 185 clean studio photos of step 12: what does it do to photos that were easy before?"""
    from car_part_retrieval.evaluation import clean, load_data
    from car_part_retrieval.no_match import low_threshold_for
    rows = []
    for tag in ("original", "vitl14"):
        photos, true = clean(load_data(tag), "test")
        for shop in shops(tag):
            sims = shop["vector"](photos) @ shop["gallery"].T
            best, right = sims.max(axis=1), shop["labels"][sims.argmax(axis=1)] == true
            for name, t in (("strict limit", shop["limit"]), ("with the lower limit", low_threshold_for(tag))):
                rows += [{"model": tag, "limits": name, "hidden": h, "right": r, "answer": a}
                         for h, r, a in zip(np.isin(true, shop["missing"]), right, best >= t, strict=True)]
    d, by = pd.DataFrame(rows), ["model", "limits"]
    d["right type"], d["wrong"], d["no match"] = d["right"] & d["answer"], ~d["right"] & d["answer"], ~d["answer"]
    out = d[~d["hidden"]].groupby(by)[["right type", "wrong", "no match"]].mean()
    out["FAR"] = d[d["hidden"]].groupby(by)["answer"].mean()
    out.to_csv(OUT / "clean_photos.csv")
    print(out.round(3).to_string())


def part_sheets(n=240):
    """Contact sheets of random photos of the TEST half with the name of the part, to mark if the part itself is
    clearly in the photo (data/catalogue/part_photo_marks.csv). What the system answered is not shown."""
    group = marked("test").sample(n, random_state=7)
    size = SHEET[0] * SHEET[1]
    for k in range(0, n, size):
        sheet(group.iloc[k:k + size], k, OUT / "sheets" / f"part_{k // size + 1}.jpg", names=True)
    group[["product_id", "photo_id"]].to_csv(OUT / "sheets" / "part_order.csv", index=False)


def ranges(rows, draws=2000):
    """95% ranges: the listings are drawn again and again with replacement, because two photos of one listing
    are not independent."""
    rng, out = np.random.default_rng(0), []
    measures = {"right number": ["right number"], "right number or type": ["right number", "right type"],
                "wrong": ["wrong"], "false answers (FAR)": ["false answer"]}
    for name, group in GROUPS.items():
        for measure, outcomes in measures.items():
            hit = rows[group(rows) & (rows["hidden"] == (outcomes == ["false answer"]))].copy()
            hit["hit"] = hit["outcome"].isin(outcomes)
            hit = hit.pivot_table(index="product_id", columns="system", values="hit", aggfunc=["sum", "count"])
            if hit.empty:
                continue
            pick = rng.integers(0, len(hit), (draws, len(hit)))
            for system in hit["sum"].columns:
                a, b = hit["sum"][system].to_numpy(float), hit["count"][system].to_numpy(float)
                share = a[pick].sum(axis=1) / b[pick].sum(axis=1)
                out.append({"photos": name, "measure": measure, "system": system, "share": a.sum() / b.sum(),
                            "low": np.quantile(share, 0.025), "high": np.quantile(share, 0.975)})
    return pd.DataFrame(out)


def final():
    """TEST half with the reader and the limits that --tune and --limit chose. The strict limit alone was scored first;
    it answered so few phone photos that --limit was added. Nothing was chosen on the test half."""
    from car_part_retrieval.no_match import low_threshold_for
    d, low = marked("test"), low_threshold_for(TAG)
    lines = lines_of(read_many(d["path"], OUT / "final.jsonl"), d)
    systems = {f"{name}{extra}": (x, t) for name, x in (("photo only", None), ("photo + label", lines))
               for extra, t in ((STRICT, None), ("", low))}
    vectors, rows = photo_vectors(d), []
    for shop in shops():
        rows += decisions(d, vectors, systems, shop)
    rows = pd.DataFrame(rows)
    rows.to_csv(OUT / "final_per_photo.csv", index=False)
    summary = pd.concat([table(rows, group).assign(group=name) for name, group in GROUPS.items() if group(rows).any()])
    summary.to_csv(OUT / "final.csv", index=False)
    spread = ranges(rows)
    spread.to_csv(OUT / "final_ranges.csv", index=False)
    first = rows[~rows["hidden"] & (rows["system"] == "photo only")]
    print(f"right type first (Recall@1): {(first['image_top1'] == first['category']).mean():.3f}")
    print(summary.round(3).to_string(index=False), spread.round(3).to_string(index=False), sep="\n\n")


def baseline():
    """TEST half with the pipeline we started from: the same CLIP model, its photo preparation, no adapter, always
    the most similar part type, and part numbers found with a fixed pattern (as in steps 12 and 21)."""
    from car_part_retrieval import senior_rules
    from car_part_retrieval.evaluation import class_groups
    from car_part_retrieval.photo_embeddings import load_split
    d = marked("test")
    lines = lines_of(read_many(d["path"], OUT / "final.jsonl"), d)
    vectors = photo_vectors(d, prepare=senior_rules.query_full, name="baseline")
    gallery, labels, _ = load_split(TAG, "train")
    true, sims, rows = d["category"].to_numpy(), vectors @ gallery.T, []
    for missing in class_groups(sorted(set(labels))):
        keep = ~np.isin(labels, missing)
        stock = ~np.isin(true, missing)
        rows.append(pd.DataFrame({"visible": d["visible"], "label": d["label"],
                                  "right": labels[keep][sims[:, keep].argmax(axis=1)] == true})[stock])
    rows = pd.concat(rows)
    found = [any(senior_rules.senior_extract_part_number(text) == number.upper() for text in texts)
             for texts, number in zip(lines, d["part_number"], strict=True)]
    readable = (d["number"] == "yes").to_numpy()
    groups = {"all photos": rows, "a label is in the photo": rows[rows["label"] == "yes"],
              "the part is clearly visible": rows[rows["visible"] == "yes"]}
    out = pd.DataFrame([{"photos": name, "right type (always answers)": r["right"].mean(),
                         "wrong": 1 - r["right"].mean()} for name, r in groups.items()])
    out.to_csv(OUT / "baseline.csv", index=False)
    print(out.round(3).to_string(index=False))
    print(f"own number found by the fixed pattern: {np.mean(found):.1%} of all photos, "
          f"{np.mean(np.array(found)[readable]):.1%} of the {readable.sum()} where a person can read it")


def more_photos(counts=(0, 1, 3, 5, 10, 20), draws=10):
    """What does it bring when a shop adds its own photos (FR-16)? 0 to 20 customer photos of each part type,
    drawn at random from the TUNING half, go into the gallery; the TEST half asks. Nothing is trained again.
    Photo route only. As in the web app, a shop photo counts only from the strict limit on; the study photos count
    from the lower limit on. A drawn photo that is almost the same picture as a test photo is left out."""
    from car_part_retrieval.no_match import low_threshold_for
    test, shop_photos, low = marked("test"), marked("tuning"), low_threshold_for(TAG)
    ask, extra = photo_vectors(test), photo_vectors(shop_photos)
    fresh = (extra @ ask.T).max(axis=1) < 0.97
    print(f"{int((~fresh).sum())} tuning photos left out: almost the same picture as a test photo")
    kinds, true, rng = shop_photos["category"].to_numpy(), test["category"].to_numpy(), np.random.default_rng(0)
    order = [rng.permutation(len(kinds)) for _ in range(draws)]
    rows = []
    for shop in shops():
        q, usable = shop["vector"](ask), fresh & ~np.isin(kinds, shop["missing"])
        base, more = q @ shop["gallery"].T, q @ shop["vector"](extra).T
        first, score = shop["labels"][base.argmax(axis=1)], base.max(axis=1)
        hidden = np.isin(true, shop["missing"])
        for draw, mixed in enumerate(order):
            place = pd.Series(usable[mixed]).groupby(kinds[mixed]).cumsum().to_numpy()       # 1st, 2nd, ... of its type
            for n in counts:
                chosen, best, answer = mixed[usable[mixed] & (place <= n)], score, first
                if len(chosen):
                    near = more[:, chosen].max(axis=1)
                    best = np.where(near >= shop["limit"], np.maximum(score, near), score)
                    answer = np.where(best > score, kinds[chosen][more[:, chosen].argmax(axis=1)], first)
                sure, given = best >= shop["limit"], best >= low
                rows.append({"photos per type": n, "shop": shop["no"], "draw": draw,
                             "right type": (given & (answer == true))[~hidden].mean(),
                             "wrong": (given & (answer != true))[~hidden].mean(), "no match": (~given)[~hidden].mean(),
                             "FAR": given[hidden].mean(), "right type, sure": (sure & (answer == true))[~hidden].mean(),
                             "wrong, sure": (sure & (answer != true))[~hidden].mean(), "FAR, sure": sure[hidden].mean(),
                             "n": (~hidden).sum(), "n_hidden": hidden.sum()})
    weight = {"right type": "n", "wrong": "n", "no match": "n", "FAR": "n_hidden", "right type, sure": "n",
              "wrong, sure": "n", "FAR, sure": "n_hidden"}
    t = pd.DataFrame([{"photos per type": n, **{c: np.average(r[c], weights=r[w]) for c, w in weight.items()}}
                      for n, r in pd.DataFrame(rows).groupby("photos per type")])
    t.to_csv(OUT / "more_photos.csv", index=False)
    print(t.round(3).to_string(index=False))


def read_listing():
    """The old reader (PaddleOCR, as in step 21) and the new one on the same 1,892 catalogue photos. The numbers are
    compared with the whole catalogue, so a number of another part counts as wrong."""
    from car_part_retrieval.hybrid_decision import match_part_numbers
    old = old_reading()
    new = read_many(old, OUT / "listing.jsonl")
    catalogue = pd.read_csv(CATALOGUE / "real_shop_catalogue.csv", dtype=str).fillna("")
    numbers = catalogue["part_number"].tolist()
    own = dict(zip(catalogue["product_id"], numbers, strict=True))
    rows = []
    for name, read in (("PaddleOCR (step 21)", old), ("ONNX Runtime (now)", new)):
        lines = {p: [t for t, c, *_ in read[p] if c >= OCR_MIN_CONF] for p in old}
        best = {p: next(iter(match_part_numbers(x, numbers)), None) for p, x in lines.items()}
        exact = {p: h.part_number for p, h in best.items() if h and h.kind == "exact"}
        rows.append({"reader": name, "photos": len(old), "text found": sum(bool(x) for x in lines.values()),
                     "own number": sum(own[Path(p).stem] == n for p, n in exact.items()),
                     "number of another part": sum(own[Path(p).stem] != n for p, n in exact.items())})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "listing.csv", index=False)
    print(t.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    stages = {"get-models": get_reader_files, "listing": read_listing,
              "sheets": lambda: sheets(sample()), "tune": tune, "limit": limit, "clean-photos": clean_photos,
              "part-sheets": part_sheets, "final": final, "baseline": baseline,
              "more-photos": more_photos}
    for name in stages:
        ap.add_argument(f"--{name}", action="store_true")
    args = vars(ap.parse_args())
    OUT.mkdir(parents=True, exist_ok=True)
    for name, stage in stages.items():
        if args[name.replace("-", "_")]:
            stage()


if __name__ == "__main__":
    main()
