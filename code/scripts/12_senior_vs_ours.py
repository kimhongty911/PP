"""STEP 12 - Senior vs ours: the SAME clean test images and the SAME No Match protocol for everyone.

Methods:
  senior   The senior's rules (car_part_retrieval/senior_rules.py): their query preprocessing, their score
           0.75 / (1 + squared L2) and their FIXED thresholds (0.35 "no confident match",
           0.6 "low confidence"). Run with our ViT-B/32 (same model as ours, so only the rules
           differ) and with ViT-L/14 (their model), when all three ViT-L/14 splits are
           embedded (scripts/10_embed_all_photos.py --tag vitl14). v1 and v2 then also get
           ViT-L/14 rows (v2 needs scripts/11_train_clip_adapter.py --tag vitl14).
           Note: their validator rejects images under 320 px, i.e. every image in this
           dataset (224 x 224). We skip that check so their rules can be measured at all.
  v1       Ours, Progress 4: plain CLIP + cosine, t tuned on valid.
  v2       Ours, new: CLIP + adapter (scripts/11_train_clip_adapter.py), t tuned on valid.

No Match protocol (car_part_retrieval/evaluation.py): MAIN = 10 folds, every class "not in stock" once,
t tuned on clean valid of the other folds, reported on clean test. CHECK = the Progress 4
sets A/B (2 folds).
Outputs: outputs/senior_vs_ours/
  recall.csv          Recall@1/@5 on the clean test set (full 50-class gallery)
  nomatch_cv.csv      10-fold No Match, per fold + pooled           (main result)
  nomatch_ab.csv      A/B No Match, per fold + pooled               (continuity with Progress 4)
  summary.csv         one row per system: recall + pooled 10-fold No Match
  thresholds.json     deploy thresholds (tuned on all valid folds) for find_car_part.py / config.yaml

Run:  python scripts/12_senior_vs_ours.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from car_part_retrieval import senior_rules as S
from car_part_retrieval.clip_adapter import apply_adapter, load_adapter, train_adapter
from car_part_retrieval.config import OUTPUTS
from car_part_retrieval.photo_embeddings import embed_paths, has_split, load_clip, model_info
from car_part_retrieval.evaluation import clean, identity_prep, load_data, nomatch_cv, nomatch_folds, recall, search

OUT = OUTPUTS / "senior_vs_ours"


def senior_query_embs(tag, d):
    """Test-split embeddings made the senior's way (two query paths). Cached."""
    paths = d["test"]["meta"]["path"].tolist()
    out, model = {}, None
    for name, fn in (("full", S.query_full), ("crop70", S.query_no_detection)):
        f = OUT / f"{tag}_senior_{name}_test.npy"
        if not f.exists():
            if model is None:
                info = model_info(tag)
                model = load_clip(info["model"], info["pretrained"])
            m, pre, dev = model
            np.save(f, embed_paths(paths, m, pre, dev, transform=fn, desc=f"{tag} senior {name}"))
        out[name] = np.load(f)
    return out


def adapter_prep(cfg):
    def prep(g_raw, g_lab):
        model = train_adapter(g_raw, g_lab, ratio=cfg["ratio"], scale=cfg["scale"],
                              epochs=cfg["epochs"], hidden=cfg["hidden"], seed=0)
        return lambda x: apply_adapter(model, x)
    return prep


def update_config(**values):
    """Add/replace keys in config.yaml, keeping the others (same style as 08_no_match_test.py)."""
    path = Path(__file__).resolve().parents[1] / "config.yaml"
    cfg = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}
    cfg.update(values)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Wrote {', '.join(f'{k} = {v}' for k, v in values.items())} to {path.name}")


def with_test_emb(d, emb):
    d2 = dict(d)
    d2["test"] = dict(d["test"], emb=emb)
    return d2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tags = ["original"] + (["vitl14"] if all(has_split("vitl14", s) for s in ("train", "valid", "test")) else [])
    recall_rows, cv_rows, ab_rows, summary, thresholds = [], [], [], [], {}

    for tag in tags:
        d = load_data(tag)
        mname = model_info(tag)["model"]
        tr, trl = d["train"]["emb"], d["train"]["lab"]
        te, tel = clean(d, "test")
        print(f"\n=== {tag}: {mname} | gallery {len(tr)} | clean test {len(te)} ===")

        def run(system, q, g, prep, d_used=d, fixed_t=None, score_fn=None, extra=None):
            _, ids = search(g, q, 5)
            r = recall(trl, tel, ids)
            recall_rows.append({"system": system, "model": mname, **r})
            cv, t_dep = nomatch_cv(prep, d_used, fixed_t=fixed_t, score_fn=score_fn)
            ab = nomatch_folds(prep, d_used, fixed_t=fixed_t, score_fn=score_fn)
            for res, bucket in ((cv, cv_rows), (ab, ab_rows)):
                res.insert(0, "model", mname)
                res.insert(0, "system", system)
                bucket.append(res)
            p, pa = cv.iloc[-1], ab.iloc[-1]
            summary.append({"system": system, "model": mname, "R@1": r["R@1"], "R@5": r["R@5"],
                            "FAR": p.FAR, "CRR": p.CRR, "FRR": p.FRR,
                            "correct_answers_known": p.known_correct_answer,
                            "wrong_answers_known": p.known_wrong_answer, "AUROC": p.AUROC,
                            "deploy_t": t_dep, "AB_FAR": pa.FAR, "AB_FRR": pa.FRR, **(extra or {})})
            thresholds[f"{tag}:{system}"] = t_dep
            print(f"  {system:<34} R@1 {r['R@1']:.3f} R@5 {r['R@5']:.3f} | 10-fold FAR {p.FAR:.3f} "
                  f"CRR {p.CRR:.3f} FRR {p.FRR:.3f} correct {p.known_correct_answer:.3f} "
                  f"wrong {p.known_wrong_answer:.3f} AUROC {p.AUROC:.3f} | A/B FAR {pa.FAR:.3f} FRR {pa.FRR:.3f}")

        # ---- senior rules: their query processing, their score, their fixed thresholds
        sq = senior_query_embs(tag, d)
        mask = d["test"]["clean"]
        _, ids = search(tr, sq["crop70"][mask], 5)
        crop = recall(trl, tel, ids)
        dS = with_test_emb(d, sq["full"])
        for t, label in ((S.NO_MATCH_THRESHOLD, "0.35"), (S.LOW_CONFIDENCE, "0.6")):
            run(f"senior rules (warn < {label})", sq["full"][mask], tr, identity_prep, dS,
                fixed_t=t, score_fn=S.senior_score,
                extra={"R@1_if_yolo_misses": crop["R@1"], "R@5_if_yolo_misses": crop["R@5"]})

        # ---- ours v1: plain CLIP, t tuned on valid
        run("plain CLIP (v1)", te, tr, identity_prep)

        # ---- ours v2: CLIP + adapter, t tuned on valid
        ad_path = OUTPUTS / "clip_adapter" / tag / "adapter.pt"
        if ad_path.exists():
            model, ck = load_adapter(ad_path)
            cfg = {"ratio": ck["ratio"], "scale": ck["scale"], "epochs": ck["epochs"], "hidden": ck["hidden"]}
            run("CLIP + adapter (v2)", apply_adapter(model, te), apply_adapter(model, tr), adapter_prep(cfg))
        else:
            print(f"  (no adapter for {tag}: run scripts/11_train_clip_adapter.py --tag {tag})")

    pd.DataFrame(recall_rows).to_csv(OUT / "recall.csv", index=False)
    pd.concat(cv_rows, ignore_index=True).to_csv(OUT / "nomatch_cv.csv", index=False)
    pd.concat(ab_rows, ignore_index=True).to_csv(OUT / "nomatch_ab.csv", index=False)
    summ = pd.DataFrame(summary)
    summ.to_csv(OUT / "summary.csv", index=False)
    (OUT / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    key = "original:CLIP + adapter (v2)"
    if key in thresholds:
        update_config(adapter_threshold=round(float(thresholds[key]), 3),
                      adapter_status="tuned on clean valid, 10 folds, target FAR <= 10% (scripts/12_senior_vs_ours.py)")
    print("\n================ SUMMARY (clean test; No Match = 10 folds pooled) ================")
    print(summ.drop(columns=["AB_FAR", "AB_FRR"]).round(3).to_string(index=False))
    print("\nSaved to", OUT)


if __name__ == "__main__":
    main()
