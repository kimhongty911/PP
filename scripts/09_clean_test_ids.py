"""STEP 9 (Member 1) - Build clean_test_ids.csv: test images WITHOUT a near-duplicate in train.

For every test image we find its most similar TRAIN image (cosine similarity,
using the CLIP embeddings saved by 03_clip_faiss.py). If that similarity is at
or above the cutoff, the test image is a "close copy" and is removed.

Definition of "close copy":
  default       : best similarity to ANY train image (any class)
  --same-class  : best similarity to a train image of the SAME class only
                  (recommended: a test image that merely looks like a different
                  class is not a duplicate, and removing it hides hard cases)

Cutoff:
  --cutoff 0.97            use this value directly
  (default) --flag-frac 0.26   pick the cutoff that flags 26% of test images,
                               matching the team's "26% have a very close match"

!! Agree the cutoff with Member 1 so the whole team uses ONE definition.
!! If Member 1 already has an official clean_test_ids.csv, use theirs instead.

Output: data/clean_test_ids.csv   (first column = test_idx, row in test_emb.npy)
        outputs/no_match/.../near_duplicate_report.csv   (every test image)

Run:  python scripts/09_clean_test_ids.py
      python scripts/09_clean_test_ids.py --cutoff 0.97
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import OUTPUTS

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="original")
    ap.add_argument("--cutoff", type=float, default=None,
                    help="flag test images whose best train similarity >= this")
    ap.add_argument("--flag-frac", type=float, default=0.26,
                    help="used only if --cutoff is not given")
    ap.add_argument("--same-class", action="store_true",
                    help="only count train images of the same class as the test image")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "clean_test_ids.csv"))
    args = ap.parse_args()

    base = OUTPUTS / "clip_faiss" / args.tag
    emb = base / "embeddings"
    train_emb = np.load(emb / "train_emb.npy")
    test_emb = np.load(emb / "test_emb.npy")
    qmeta = pd.read_csv(emb / "queries_meta.csv")
    gmeta = pd.read_csv(base / "gallery_meta.csv")
    assert len(train_emb) == len(gmeta) and len(test_emb) == len(qmeta), "order mismatch"

    sims = test_emb @ train_emb.T                      # (250, 8739) cosine similarities
    if args.same_class:
        same_mask = gmeta["cls"].to_numpy()[None, :] == qmeta["cls"].to_numpy()[:, None]
        sims = np.where(same_mask, sims, -1.0)         # ignore other classes
    best_idx = sims.argmax(axis=1)
    best_sim = sims.max(axis=1)

    print("Best train similarity per test image:")
    print(pd.Series(best_sim).describe().round(4).to_string())
    print("\nShare of test images flagged at different cutoffs:")
    for c in (0.93, 0.95, 0.96, 0.97, 0.98, 0.99):
        print(f"  cutoff {c:.2f}: {(best_sim >= c).mean():5.1%}  ({int((best_sim >= c).sum())} images)")

    if args.cutoff is not None:
        cutoff = args.cutoff
        how = "given by --cutoff"
    else:
        cutoff = float(np.quantile(best_sim, 1 - args.flag_frac))
        how = f"chosen so that {args.flag_frac:.0%} of test images are flagged"
    flagged = best_sim >= cutoff
    print(f"\nCutoff = {cutoff:.4f} ({how})")
    print(f"Flagged as close copies: {flagged.sum()} of {len(flagged)} ({flagged.mean():.1%})")
    print(f"Clean test images kept:  {(~flagged).sum()}")

    same_class = (gmeta["cls"].to_numpy()[best_idx] == qmeta["cls"].to_numpy())
    report = pd.DataFrame({
        "test_idx": np.arange(len(qmeta)),
        "path": qmeta["path"],
        "cls": qmeta["cls"],
        "best_train_sim": best_sim.round(4),
        "best_train_cls": gmeta["cls"].to_numpy()[best_idx],
        "best_train_path": gmeta["path"].to_numpy()[best_idx],
        "same_class": same_class,
        "flagged_close_copy": flagged,
    })
    rep_dir = OUTPUTS / "no_match" / args.tag
    rep_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(rep_dir / "near_duplicate_report.csv", index=False)

    clean = report.loc[~flagged, ["test_idx", "path", "cls", "best_train_sim"]]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out, index=False)

    # per-class check: hidden sets need enough clean images left
    print("\nClean test images per class (lowest 8):")
    print(clean["cls"].value_counts().sort_values().head(8).to_string())
    print(f"\nSaved {len(clean)} clean ids -> {out}")
    print(f"Saved full report       -> {rep_dir / 'near_duplicate_report.csv'}")
    print("\nNext: python scripts/08_no_match.py --clean-ids", out)


if __name__ == "__main__":
    main()
