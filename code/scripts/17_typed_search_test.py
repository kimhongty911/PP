"""STEP 17 - Text search test: part numbers first, then BGE-M3 meaning with its OWN No Match line.

Progress 4 plan: "give BGE-M3 its own threshold". Progress 3 plan: "BGE-M3 results for English,
French and exact part-number queries on a realistic catalogue". This test is SIMULATED: the
catalogue is the synthetic one (step 16) and the queries were written by us, not by customers.

Queries
  data/catalogue/typed_queries.csv  per part type (50): an English name, an English description,
                                   a French name and a French description (written by us)
  made here                        per catalogue row (200): the part number as printed, and the
                                   number with ONE slip (look-alike swap, dropped or wrong character)
No Match: the same 10 folds as the photo test (car_part_retrieval/evaluation.class_groups).
Fold k removes 5 part types from the catalogue; queries about them must get No Match.
Tuning vs testing: the 10 groups are split into two halves of 25 part types. Queries about the
first half choose t_text (lowest t with FAR <= 10% on their description queries). Queries about
the other half are scored ONCE with that t.

Methods (same queries, same folds)
  exact            part number, exact after cleaning (car_part_retrieval/hybrid_decision.py)
  exact + close    + numbers one slip away (similarity >= 90)
  BGE-M3 alone     nearest row by meaning, always answers (as tested in Progress 4)
  Member 3 design  exact -> close -> BGE-M3 nearest, always answers: Member 3's text_match() as
                   described in the Progress 4 slides (their code was not shared; our rebuild)
  BGE-M3 + line    nearest row only if cosine >= t_text
  ours             exact -> close -> BGE-M3 + line (car_part_retrieval/typed_search.py,
                   used by find_car_part.py --text)
A description query is RIGHT when the answer has the right part type. A number query is RIGHT
only for the exact catalogue row.

Writes outputs/typed_search/summary.csv, per_query.csv, threshold_sweep.csv and text_threshold
in config.yaml.
Run:  python scripts/17_typed_search_test.py     (a few minutes on CPU; BGE-M3 is ~2 GB on first run)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from car_part_retrieval.config import CATALOGUE, OUTPUTS, ROOT
from car_part_retrieval.evaluation import GRID, TARGET_FAR, auroc, class_groups
from car_part_retrieval.typed_search import catalogue_vectors, combine, embed_texts, load_text_model, ocr_slip, text_layers

DESC = ["en_name", "en_desc", "fr_name", "fr_desc"]
NUM = ["number", "number_slip"]
KIND_NAME = {"en_name": "English name", "en_desc": "English description", "fr_name": "French name",
             "fr_desc": "French description", "number": "Part number as printed",
             "number_slip": "Part number with one slip"}
METHODS = ["exact", "exact + close", "BGE-M3 alone", "Member 3 design", "BGE-M3 + line", "ours"]


def build_queries(cat, written, seed=0):
    rng = np.random.default_rng(seed)
    rows = [dict(kind=r.kind, query=r.query, category=r.category, target="") for r in written.itertuples()]
    for r in cat.itertuples():
        rows.append(dict(kind="number", query=r.part_number, category=r.category, target=r.part_number))
        rows.append(dict(kind="number_slip", query=ocr_slip(r.part_number, rng), category=r.category,
                         target=r.part_number))
    return pd.DataFrame(rows)


def answer_row(method, L, t):
    if method == "exact":
        return L.exact[0] if L.exact else None
    if method == "exact + close":
        return (L.exact or L.close or [None])[0]
    if method == "BGE-M3 alone":
        return L.meaning[0] if L.meaning else None
    if method == "Member 3 design":
        return (L.exact or L.close or L.meaning or [None])[0]
    if method == "BGE-M3 + line":
        return L.meaning[0] if L.meaning and L.meaning_score >= t else None
    a = combine(L, t)
    return a.rows[0] if a.status == "MATCH" else None


def outcome(q, hidden, row, cat):
    if hidden:
        return "false accept" if row is not None else "rejected"
    if row is None:
        return "no answer"
    ok = cat.at[row, "category"] == q.category if q.kind in DESC else cat.at[row, "part_number"] == q.target
    return "right" if ok else "wrong"


def summarise(recs, queries, cat, t):
    out = []
    for half in ("tune", "test"):
        for kind in DESC + NUM + ["all descriptions", "all numbers"]:
            kinds = DESC if kind == "all descriptions" else NUM if kind == "all numbers" else [kind]
            sel = [r for r in recs if r["half"] == half and queries.at[r["q"], "kind"] in kinds]
            for m in METHODS:
                res = pd.Series([outcome(queries.loc[r["q"]], r["hidden"], answer_row(m, r["L"], t), cat)
                                 for r in sel])
                known, hid = res[res.isin(["right", "wrong", "no answer"])], res[res.isin(["false accept", "rejected"])]
                out.append({"half": half, "queries": KIND_NAME.get(kind, kind), "method": m,
                            "known_checks": len(known), "right": (known == "right").mean(),
                            "wrong": (known == "wrong").mean(), "no_answer": (known == "no answer").mean(),
                            "hidden_checks": len(hid), "FAR": (hid == "false accept").mean()})
    return pd.DataFrame(out)


def save_config(t):
    path = ROOT / "config.yaml"
    cfg = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}
    cfg["text_threshold"] = round(float(t), 3)
    cfg["text_status"] = "BGE-M3 line, tuned on 25 part types, FAR <= 10% (scripts/17_typed_search_test.py)"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalogue", default=str(CATALOGUE / "shop_catalogue.csv"))
    ap.add_argument("--queries", default=str(CATALOGUE / "typed_queries.csv"))
    ap.add_argument("--no-config", action="store_true", help="do not write text_threshold to config.yaml")
    args = ap.parse_args()

    cat = pd.read_csv(args.catalogue, dtype=str).fillna("")
    queries = build_queries(cat, pd.read_csv(args.queries, dtype=str))
    groups = class_groups(sorted(cat["category"].unique()))
    half_of = {c: ("tune" if g % 2 == 0 else "test") for g, grp in enumerate(groups) for c in grp}
    print(f"Catalogue {len(cat)} rows, {cat['category'].nunique()} part types | {len(queries)} queries "
          f"({len(queries[queries.kind.isin(DESC)])} written, {len(queries[queries.kind.isin(NUM)])} part numbers)")

    print("Loading BGE-M3 ...")
    model = load_text_model()
    sims = embed_texts(model, queries["query"]) @ catalogue_vectors(model, cat).T

    numbers = cat["part_number"].tolist()
    recs = []
    for k, hidden in enumerate(tqdm(groups, desc="10 folds")):
        visible = ~cat["category"].isin(hidden).to_numpy()
        for i, q in queries.iterrows():
            recs.append({"fold": k, "q": i, "half": half_of[q.category], "hidden": q.category in hidden,
                         "L": text_layers(q.query, numbers, sims[i], visible)})

    # ---- choose t_text on the TUNE half, description queries: lowest t with FAR <= 10%
    tune_hidden = [r for r in recs if r["half"] == "tune" and r["hidden"] and queries.at[r["q"], "kind"] in DESC]
    tune_known = [r for r in recs if r["half"] == "tune" and not r["hidden"] and queries.at[r["q"], "kind"] in DESC]
    sweep = []
    for t in GRID:
        far = np.mean([combine(r["L"], t).status == "MATCH" for r in tune_hidden])
        right = np.mean([outcome(queries.loc[r["q"]], False, answer_row("ours", r["L"], t), cat) == "right"
                         for r in tune_known])
        sweep.append({"t": t, "FAR": far, "right": right})
    sweep = pd.DataFrame(sweep)
    t_text = float(sweep.loc[sweep["FAR"] <= TARGET_FAR, "t"].min())
    print(f"\nt_text = {t_text:.3f} (lowest t with FAR <= {TARGET_FAR:.0%} on {len(tune_hidden)} hidden "
          f"description queries of the tuning half)")

    summary = summarise(recs, queries, cat, t_text)
    test_desc = [r for r in recs if r["half"] == "test" and queries.at[r["q"], "kind"] in DESC]
    auc = auroc([r["L"].meaning_score for r in test_desc if not r["hidden"]],
                [r["L"].meaning_score for r in test_desc if r["hidden"]])

    per_query = []
    for r in recs:
        q, L = queries.loc[r["q"]], r["L"]
        a = combine(L, t_text)
        per_query.append({"fold": r["fold"], "half": r["half"], "kind": q.kind, "query": q.query,
                          "category": q.category, "target": q.target, "hidden": r["hidden"],
                          "route": a.route, "answer": cat.at[a.rows[0], "part_number"] if a.status == "MATCH" else "",
                          "answer_type": cat.at[a.rows[0], "category"] if a.status == "MATCH" else "",
                          "bge_top_type": cat.at[L.meaning[0], "category"], "bge_score": round(L.meaning_score, 4),
                          "outcome": outcome(q, r["hidden"], answer_row("ours", L, t_text), cat)})

    out = OUTPUTS / "typed_search"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(per_query).to_csv(out / "per_query.csv", index=False)
    sweep.to_csv(out / "threshold_sweep.csv", index=False)
    if not args.no_config:
        save_config(t_text)

    test = summary[summary["half"] == "test"]
    pct = lambda x: f"{100 * x:5.1f}%"                                          # noqa: E731
    print(f"\nTEST half (25 part types never used to choose t). AUROC of the BGE-M3 score, "
          f"known vs hidden descriptions: {auc:.3f}")
    print(f"{'queries':<28}{'method':<16}{'right':>8}{'wrong':>8}{'no ans':>8}{'FAR':>8}  (known / hidden checks)")
    for _, r in test.iterrows():
        print(f"{r.queries:<28}{r.method:<16}{pct(r.right):>8}{pct(r.wrong):>8}{pct(r.no_answer):>8}"
              f"{pct(r.FAR):>8}  ({r.known_checks} / {r.hidden_checks})")
    print(f"\nSaved: {out / 'summary.csv'}, per_query.csv, threshold_sweep.csv"
          + ("" if args.no_config else f"; text_threshold {t_text:.3f} -> config.yaml"))


if __name__ == "__main__":
    main()
