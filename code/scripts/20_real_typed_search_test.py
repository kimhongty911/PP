"""STEP 20 - Typed search on REAL data: real customer searches against a real shop catalogue.

Step 17 tested typed search on made-up data (our own queries, a synthetic catalogue). This step
repeats it on real data from scripts/19_get_real_data.py:
  catalogue  data/catalogue/real_shop_catalogue.csv   real Amazon.com listings (up to 40 per type)
  searches   data/catalogue/real_queries.csv          real Amazon.com customer searches, labelled
                                                     with the help of human Exact labels:
     in_stock   (English, Spanish)  asks for one of our part types -> right = an answer of that type
     not_stock  mentions a part word but asks for something else -> right = No Match
  numbers    every catalogue part number as printed, and with ONE slip (made by us from the real
             numbers, like step 17)            -> right = that exact catalogue row
No Match test: the same 10 folds as steps 12, 15 and 17 hide 5 part types each; searches about
hidden types (or a type the catalogue does not carry) must get No Match. not_stock searches are
scored once, on the full catalogue.
Tuning vs testing: groups 1, 3, 5, 7, 9 choose t_text_real (lowest t with FAR <= 10% on their
real searches that must get No Match: hidden in_stock + half of the not_stock searches); the
other half is scored ONCE with that t. t_text_real goes to config.yaml as text_threshold_real
(find_car_part.py --text uses it with the real catalogue).

Methods, same searches and folds:
  exact / exact + close   part-number layers only (car_part_retrieval/hybrid_decision.py)
  keyword (TF-IDF)        classic word search, nearest row, always answers (a baseline)
  BGE-M3 alone            nearest row by meaning, always answers
  Member 3 design         exact -> close -> BGE-M3 nearest, always answers: Member 3's
                          text_match() as described in the Progress 4 slides (their own code was
                          not shared, so this is our rebuild of their design)
  BGE-M3 + line           nearest row only if cosine >= t
  ours without names      exact -> close -> BGE-M3 + line
  ours                    exact -> close -> known part name -> BGE-M3 + line
                          (car_part_retrieval/typed_search.py and part_names.py)
Writes outputs/real_typed_search/{summary.csv, per_query.csv, threshold_sweep.csv}.
Run:  python scripts/20_real_typed_search_test.py     (about 10 min on CPU)
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

from car_part_retrieval.config import CATALOGUE, OUTPUTS, ROOT
from car_part_retrieval.evaluation import GRID, TARGET_FAR, auroc, class_groups
from car_part_retrieval.hybrid_decision import find_part_numbers
from car_part_retrieval.part_names import load_names, name_key, name_table
from car_part_retrieval.typed_search import Layers, catalogue_vectors, combine, embed_texts, load_text_model, \
    ocr_slip, row_text

OUT = OUTPUTS / "real_typed_search"
REAL = ["real_en", "real_es"]
NUM = ["number", "number_slip"]
KIND_NAME = {"real_en": "Real searches, English", "real_es": "Real searches, Spanish",
             "not_stock": "Real searches for things not sold", "number": "Part number as printed",
             "number_slip": "Part number with one slip"}
METHODS = ["exact", "exact + close", "keyword (TF-IDF)", "BGE-M3 alone", "Member 3 design", "BGE-M3 + line",
           "ours without names", "ours"]


def build_queries(cat, real, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for r in real.itertuples():
        kind = "not_stock" if r.kind == "not_stock" else f"real_{r.language}"
        rows.append(dict(kind=kind, query=r.query, category=r.category if r.kind == "in_stock" else "", target=""))
    for r in cat.itertuples():
        rows.append(dict(kind="number", query=r.part_number, category=r.category, target=r.part_number))
        rows.append(dict(kind="number_slip", query=ocr_slip(r.part_number, rng), category=r.category,
                         target=r.part_number))
    return pd.DataFrame(rows)


class Hits:
    """Part-number hits of one query against ALL catalogue rows, filtered per fold later
    (same answer as matching only the visible rows, but computed once)."""

    def __init__(self, query, numbers, names, types):
        self.named = names.get(name_key(query))               # the text is exactly the name of this part type
        self.types = types
        exact, close = find_part_numbers([query], numbers, always_close=True)
        row = {n: i for i, n in enumerate(numbers)}
        self.exact = [row[h.part_number] for h in exact]
        self.close = [(row[h.part_number], h.score) for h in close]

    def layers(self, sims, visible, k=5):
        ex = [i for i in self.exact if visible[i]]
        cl = [] if ex else [(i, s) for i, s in self.close if visible[i]]
        vis = np.flatnonzero(visible)
        order = vis[np.argsort(-sims[vis], kind="stable")][:k]
        return Layers(exact=ex, close=[i for i, _ in cl], close_score=max((s for _, s in cl), default=0.0),
                      meaning=[int(j) for j in order], meaning_score=float(sims[order[0]]),
                      named=self.named if self.named in set(self.types[vis]) else None)

    def named_row(self, L, sims, visible):
        """The closest row of the named part type (any row of the type gives the same score here)."""
        if L.named is None:
            return None
        rows = np.flatnonzero(visible & (self.types == L.named))
        return int(rows[np.argmax(sims[rows])])


def answer_row(method, L, t, kw_row, named_row=None):
    if method == "exact":
        return L.exact[0] if L.exact else None
    if method == "exact + close":
        return (L.exact or L.close or [None])[0]
    if method == "keyword (TF-IDF)":
        return kw_row
    if method == "BGE-M3 alone":
        return L.meaning[0]
    if method == "Member 3 design":
        return (L.exact or L.close or L.meaning)[0]
    if method == "BGE-M3 + line":
        return L.meaning[0] if L.meaning_score >= t else None
    if method == "ours without names":
        L = replace(L, named=None)
    a = combine(L, t)
    if a.route == "part name":
        return named_row
    return a.rows[0] if a.status == "MATCH" else None


def outcome(q, reject, row, cat):
    if reject:
        return "false accept" if row is not None else "rejected"
    if row is None:
        return "no answer"
    ok = cat.at[row, "part_number"] == q.target if q.kind in NUM else cat.at[row, "category"] == q.category
    return "right" if ok else "wrong"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalogue", default=str(CATALOGUE / "real_shop_catalogue.csv"))
    ap.add_argument("--queries", default=str(CATALOGUE / "real_queries.csv"))
    ap.add_argument("--no-config", action="store_true", help="do not write text_threshold_real to config.yaml")
    args = ap.parse_args()

    cat = pd.read_csv(args.catalogue, dtype=str).fillna("").reset_index(drop=True)
    real = pd.read_csv(args.queries, dtype=str).fillna("")
    queries = build_queries(cat, real)
    from car_part_retrieval.evaluation import load_data
    classes = sorted(set(load_data("original")["train"]["lab"]))
    groups = class_groups(classes)
    half_of = {c: ("tune" if g % 2 == 0 else "test") for g, grp in enumerate(groups) for c in grp}
    stocked = set(cat["category"])            # a search for a type the catalogue does not carry must get No Match
    ns = queries.index[queries.kind == "not_stock"]
    ns_half = {i: ("tune" if k % 2 == 0 else "test") for k, i in enumerate(ns)}
    print(f"Catalogue {len(cat)} real listings, {cat['category'].nunique()} part types | searches: "
          + ", ".join(f"{KIND_NAME[k]} {n}" for k, n in queries.kind.value_counts().items()))

    print("Loading BGE-M3 ...")
    model = load_text_model()
    sims = embed_texts(model, queries["query"]) @ catalogue_vectors(model, cat).T
    texts = [row_text(r) for r in cat.to_dict("records")]
    tfidf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1).fit(texts)
    kw = (tfidf.transform(queries["query"]) @ tfidf.transform(texts).T).toarray()

    numbers = cat["part_number"].tolist()
    types, names = cat["category"].to_numpy(), name_table(load_names())
    hits = [Hits(q, numbers, names, types) for q in tqdm(queries["query"], desc="part numbers")]

    def record(fold, i, half, reject, visible, kw_row):
        L = hits[i].layers(sims[i], visible)
        return {"fold": fold, "q": i, "half": half, "reject": reject, "L": L, "kw": kw_row,
                "named": hits[i].named_row(L, sims[i], visible)}
    recs = []
    full = np.ones(len(cat), bool)
    for i in ns:                                              # not_stock: once, full catalogue
        recs.append(record("all", i, ns_half[i], True, full, int(np.argmax(kw[i]))))
    for k, hidden in enumerate(groups):
        visible = ~cat["category"].isin(hidden).to_numpy()
        vis = np.flatnonzero(visible)
        for i, q in queries[queries.kind != "not_stock"].iterrows():
            recs.append(record(k, i, half_of[q.category], q.category in hidden or q.category not in stocked, visible,
                               int(vis[np.argmax(kw[i][vis])])))

    kind_of = queries["kind"].to_dict()
    tune_rej = [r for r in recs if r["half"] == "tune" and r["reject"] and kind_of[r["q"]] in REAL + ["not_stock"]]
    tune_ok = [r for r in recs if r["half"] == "tune" and not r["reject"] and kind_of[r["q"]] in REAL]
    sweep = []
    for t in GRID:
        far = np.mean([combine(r["L"], t).status == "MATCH" for r in tune_rej])
        right = np.mean([outcome(queries.loc[r["q"]], False, answer_row("ours", r["L"], t, r["kw"], r["named"]), cat) == "right"
                         for r in tune_ok])
        sweep.append({"t": t, "FAR": far, "right": right})
    sweep = pd.DataFrame(sweep)
    t_text = float(sweep.loc[sweep["FAR"] <= TARGET_FAR, "t"].min())
    print(f"\nt_text_real = {t_text:.3f} (lowest t with FAR <= {TARGET_FAR:.0%} on {len(tune_rej)} real searches "
          f"of the tuning half that must get No Match)")

    out_rows = []
    for half in ("tune", "test"):
        for kind in REAL + ["not_stock"] + NUM + ["all real searches"]:
            kinds = REAL + ["not_stock"] if kind == "all real searches" else [kind]
            sel = [r for r in recs if r["half"] == half and kind_of[r["q"]] in kinds]
            for m in METHODS:
                res = pd.Series([outcome(queries.loc[r["q"]], r["reject"], answer_row(m, r["L"], t_text, r["kw"], r["named"]),
                                         cat)
                                 for r in sel], dtype=object)
                known, rej = res[res.isin(["right", "wrong", "no answer"])], res[res.isin(["false accept", "rejected"])]
                out_rows.append({"half": half, "queries": KIND_NAME.get(kind, kind), "method": m,
                                 "known_checks": len(known), "right": (known == "right").mean(),
                                 "wrong": (known == "wrong").mean(), "no_answer": (known == "no answer").mean(),
                                 "reject_checks": len(rej), "FAR": (rej == "false accept").mean()})
    summary = pd.DataFrame(out_rows)

    test_real = [r for r in recs if r["half"] == "test" and kind_of[r["q"]] in REAL + ["not_stock"]]
    auc = auroc([r["L"].meaning_score for r in test_real if not r["reject"]],
                [r["L"].meaning_score for r in test_real if r["reject"]])
    per_query = []
    for r in recs:
        q, L = queries.loc[r["q"]], r["L"]
        a, row = combine(L, t_text), answer_row("ours", L, t_text, r["kw"], r["named"])
        per_query.append({"fold": r["fold"], "half": r["half"], "kind": q.kind, "query": q.query,
                          "category": q.category, "target": q.target, "must_reject": r["reject"],
                          "route": a.route, "answer": cat.at[row, "part_number"] if row is not None else "",
                          "answer_type": cat.at[row, "category"] if row is not None else "",
                          "bge_top_type": cat.at[L.meaning[0], "category"], "bge_score": round(L.meaning_score, 4),
                          "outcome": outcome(q, r["reject"], row, cat)})
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(per_query).to_csv(OUT / "per_query.csv", index=False)
    sweep.to_csv(OUT / "threshold_sweep.csv", index=False)
    if not args.no_config:
        path = ROOT / "config.yaml"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cfg["text_threshold_real"] = round(t_text, 3)
        cfg["text_real_status"] = (f"BGE-M3 line for the real catalogue: lowest t with FAR <= 10% on "
                                   f"{len(tune_rej)} real searches of the tuning half that must get No Match "
                                   f"(scripts/20_real_typed_search_test.py)")
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    pct = lambda x: f"{100 * x:5.1f}%" if x == x else "    -"                    # noqa: E731
    print(f"\nTEST half (part types never used to choose t). AUROC of the BGE-M3 score, real searches "
          f"to answer vs to reject: {auc:.3f}")
    print(f"{'queries':<36}{'method':<18}{'right':>8}{'wrong':>8}{'no ans':>8}{'FAR':>8}  (answer / reject checks)")
    for _, r in summary[summary["half"] == "test"].iterrows():
        print(f"{r.queries:<36}{r.method:<18}{pct(r.right):>8}{pct(r.wrong):>8}{pct(r.no_answer):>8}"
              f"{pct(r.FAR):>8}  ({r.known_checks} / {r.reject_checks})")
    print(f"\nSaved: {OUT / 'summary.csv'}, per_query.csv, threshold_sweep.csv"
          + ("" if args.no_config else f"; text_threshold_real {t_text:.3f} -> config.yaml"))


if __name__ == "__main__":
    main()
