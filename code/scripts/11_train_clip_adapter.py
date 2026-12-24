"""STEP 11 - Train a small adapter on top of frozen CLIP (first deck: "Fine-Tune: contrastive adapter").

1. Tune ratio / scale / epochs on the CLEAN VALID split only.
2. Train the final adapter on the train images with the chosen settings, 3 seeds.
3. Report Recall@1 / Recall@5 on the CLEAN TEST split (used once, at the very end).

Saves outputs/clip_adapter/<tag>/: adapter.pt (seed 0, used by find_car_part.py and 12_senior_vs_ours.py),
tuning.csv (every setting tried) and test_results.csv.

Needs: scripts/10_embed_all_photos.py (valid embeddings).
Run:   python scripts/11_train_clip_adapter.py
       python scripts/11_train_clip_adapter.py --tag vitl14
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
import pandas as pd

from car_part_retrieval.clip_adapter import apply_adapter, save_adapter, train_adapter
from car_part_retrieval.config import OUTPUTS
from car_part_retrieval.evaluation import clean, load_data, recall, search

GRID_RATIO = [0.2, 0.4, 0.6, 0.8]
GRID_SCALE = [10.0, 20.0]
MAX_EPOCHS, EVERY = 60, 5
HIDDEN = 256
SEEDS = [0, 1, 2]


def retrieval(g_emb, g_lab, q_emb, q_lab):
    _, ids = search(g_emb, q_emb, 5)
    return recall(g_lab, q_lab, ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="original")
    args = ap.parse_args()

    out = OUTPUTS / "clip_adapter" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    d = load_data(args.tag)
    tr, trl = d["train"]["emb"], d["train"]["lab"]
    va, val = clean(d, "valid")
    te, tel = clean(d, "test")
    print(f"Train {len(tr)} | clean valid {len(va)} | clean test {len(te)}")

    base_v = retrieval(tr, trl, va, val)
    print(f"Plain CLIP on clean valid: R@1 {base_v['R@1']:.3f}  R@5 {base_v['R@5']:.3f}")

    # ---------------- 1. tune on valid ----------------
    rows = []
    for ratio in GRID_RATIO:
        for scale in GRID_SCALE:
            def cb(ep, model, ratio=ratio, scale=scale):
                r = retrieval(apply_adapter(model, tr), trl, apply_adapter(model, va), val)
                rows.append({"ratio": ratio, "scale": scale, "epochs": ep, **r})
            train_adapter(tr, trl, ratio=ratio, scale=scale, epochs=MAX_EPOCHS, hidden=HIDDEN,
                          seed=0, callback=cb, every=EVERY)
            last = rows[-1]
            print(f"  ratio {ratio} scale {scale:>4}: valid R@1 at epoch {MAX_EPOCHS} = {last['R@1']:.3f}")
    tuning = pd.DataFrame(rows)
    tuning.to_csv(out / "tuning.csv", index=False)
    # best valid R@1, then R@5; ties -> smaller ratio (closer to plain CLIP), then fewer epochs
    best = tuning.sort_values(["R@1", "R@5", "ratio", "epochs"],
                              ascending=[False, False, True, True]).iloc[0]
    cfg = {"ratio": float(best.ratio), "scale": float(best.scale), "epochs": int(best.epochs),
           "hidden": HIDDEN}
    print(f"\nChosen on valid: {cfg} -> valid R@1 {best['R@1']:.3f}  R@5 {best['R@5']:.3f}")

    # ---------------- 2+3. final training, report on test ----------------
    base_t = retrieval(tr, trl, te, tel)
    res = []
    for seed in SEEDS:
        model = train_adapter(tr, trl, seed=seed, **cfg)
        r = retrieval(apply_adapter(model, tr), trl, apply_adapter(model, te), tel)
        res.append({"seed": seed, **r})
        if seed == 0:
            save_adapter(model, out / "adapter.pt", tag=args.tag, seed=0,
                         scale=cfg["scale"], epochs=cfg["epochs"],
                         valid_R1=float(best["R@1"]), classes=sorted(set(trl.tolist())))
    res = pd.DataFrame(res)
    res.to_csv(out / "test_results.csv", index=False)
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    print("\n================ CLEAN TEST (used once) ================")
    print(f"Plain CLIP      : R@1 {base_t['R@1']:.3f}  R@5 {base_t['R@5']:.3f}")
    print(f"CLIP + adapter  : R@1 {res['R@1'].mean():.3f} (sd {res['R@1'].std(ddof=0):.3f})  "
          f"R@5 {res['R@5'].mean():.3f} (sd {res['R@5'].std(ddof=0):.3f})  over seeds {SEEDS}")
    print(res.to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
