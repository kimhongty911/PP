"""STEP 8 (Member 2) - No Match test with CLIP + FAISS.

Idea: hide 5 classes from the gallery (simulating "not in stock"), query with the
test images, and find a similarity threshold t that separates real matches from
"nothing here".

  Round A: hide set A, sweep t, CHOOSE t (tuning).
  Round B: hide set B, apply the SAME t, REPORT FAR / CRR / false rejection.

Needs the embeddings saved by scripts/03_build_photo_index.py.

Run:
  python scripts/08_no_match_test.py --list-classes            # see the exact class names
  python scripts/08_no_match_test.py                            # provisional, full test set
  python scripts/08_no_match_test.py --clean-ids path/to/clean_test_ids.csv   # final
  python scripts/08_no_match_test.py --target-far 0.05          # stricter rule
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from car_part_retrieval.config import OUTPUTS

# ----------------------------------------------------------------------------
# EDIT THESE after running --list-classes. Names must match exactly (upper case).
# Mix look-alike classes and distinct ones. Sets must not overlap.
# ----------------------------------------------------------------------------
HIDDEN_A = ["IGNITION COIL", "CYLINDER HEAD", "BATTERY", "RIM", "WATER PUMP"]
HIDDEN_B = ["TORQUE CONVERTER", "CAMSHAFT", "MUFFLER", "SPARK PLUG", "RADIATOR"]

THRESHOLDS = np.round(np.arange(0.50, 1.0001, 0.01), 2)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


# ----------------------------------------------------------------------------
def load_embeddings(tag):
    d = OUTPUTS / "photo_index" / tag / "embeddings"
    if not d.exists():
        sys.exit(f"Embeddings folder not found: {d}\nRun scripts/03_build_photo_index.py first.")
    train_emb = np.load(d / "train_emb.npy")
    test_emb = np.load(d / "test_emb.npy")
    train_labels = np.char.upper(np.load(d / "train_labels.npy"))
    test_labels = np.char.upper(np.load(d / "test_labels.npy"))
    queries_meta = pd.read_csv(d / "queries_meta.csv")
    return train_emb, train_labels, test_emb, test_labels, queries_meta


def clean_mask(csv_path, queries_meta):
    """Boolean mask over the test set from Member 1's clean_test_ids.csv.

    Accepts either row indices (numbers) or image file names/paths in the first column.
    """
    df = pd.read_csv(csv_path)
    col = df.iloc[:, 0]
    n = len(queries_meta)
    if pd.api.types.is_numeric_dtype(col):
        mask = np.zeros(n, dtype=bool)
        mask[col.astype(int).to_numpy()] = True
    else:
        names = {Path(str(p)).name for p in col}
        mask = queries_meta["path"].map(lambda p: Path(p).name in names).to_numpy()
    print(f"Clean test images: {mask.sum()} of {n} (CSV has {len(df)} rows)")
    if mask.sum() == 0:
        sys.exit("No clean IDs matched the test set. Check the ID format with Member 1.")
    return mask


def check_sets(classes):
    for name, s in (("A", HIDDEN_A), ("B", HIDDEN_B)):
        missing = [c for c in s if c not in classes]
        if missing:
            print(f"Hidden set {name} has unknown class names: {missing}")
            print("Available classes:\n  " + "\n  ".join(classes))
            sys.exit(1)
        if len(s) != 5:
            print(f"Warning: hidden set {name} has {len(s)} classes (sheet says 5).")
    overlap = set(HIDDEN_A) & set(HIDDEN_B)
    if overlap:
        sys.exit(f"Sets A and B overlap: {sorted(overlap)}")


def run_set(hidden, train_emb, train_labels, test_emb, test_labels, keep_test):
    """Rebuild the index without hidden classes, search the test images, record top-1."""
    keep = ~np.isin(train_labels, hidden)
    index = faiss.IndexFlatIP(train_emb.shape[1])
    index.add(np.ascontiguousarray(train_emb[keep]))
    kept_labels = train_labels[keep]

    te, tl = test_emb[keep_test], test_labels[keep_test]
    scores, ids = index.search(np.ascontiguousarray(te), 2)
    df = pd.DataFrame({
        "label": tl,
        "group": np.where(np.isin(tl, hidden), "hidden", "known"),
        "top1": scores[:, 0],
        "gap": scores[:, 0] - scores[:, 1],
        "pred": kept_labels[ids[:, 0]],
    })
    df["correct"] = df["pred"] == df["label"]
    return df, index.ntotal


def sweep(df):
    known = df.loc[df.group == "known", "top1"].to_numpy()
    hidden = df.loc[df.group == "hidden", "top1"].to_numpy()
    rows = []
    for t in THRESHOLDS:
        far = float((hidden >= t).mean())
        rows.append({"t": t, "FAR": far, "CRR": 1 - far,
                     "FalseReject": float((known < t).mean()),
                     "hidden_accepted": int((hidden >= t).sum()), "hidden_total": len(hidden),
                     "known_rejected": int((known < t).sum()), "known_total": len(known)})
    return pd.DataFrame(rows)


def choose_t(table, target_far):
    """Lowest t with FAR <= target. FAR only falls as t rises, so this gives the
    fewest false rejections for that FAR."""
    ok = table[table["FAR"] <= target_far]
    if ok.empty:
        print(f"Warning: no t reached FAR <= {target_far}. Using the highest t in the sweep.")
        return float(table["t"].iloc[-1])
    return float(ok.iloc[0]["t"])


def report(df, t):
    k, h = df[df.group == "known"], df[df.group == "hidden"]
    far = float((h.top1 >= t).mean())
    accepted_known = k[k.top1 >= t]
    return {
        "t": t,
        "FAR": far, "CRR": 1 - far,
        "FalseReject": float((k.top1 < t).mean()),
        "hidden_accepted": int((h.top1 >= t).sum()), "hidden_total": len(h),
        "known_rejected": int((k.top1 < t).sum()), "known_total": len(k),
        "known_accepted_but_wrong_class": int((~accepted_known.correct).sum()),
    }


def plot_hist(df, title, path, t=None):
    plt.figure(figsize=(7, 4))
    bins = np.linspace(df.top1.min() - 0.01, df.top1.max() + 0.01, 30)
    plt.hist(df.loc[df.group == "known", "top1"], bins=bins, alpha=0.6,
             label="Known (should match)")
    plt.hist(df.loc[df.group == "hidden", "top1"], bins=bins, alpha=0.6,
             label="Hidden (should reject)")
    if t is not None:
        plt.axvline(t, color="k", linestyle="--", label=f"t = {t:.2f}")
    plt.xlabel("Top-1 cosine similarity")
    plt.ylabel("Queries")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def write_config(t, status):
    cfg = {}
    if CONFIG_PATH.exists():
        cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    cfg["no_match_threshold"] = round(float(t), 2)
    cfg["no_match_status"] = status
    CONFIG_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Wrote no_match_threshold = {cfg['no_match_threshold']} ({status}) to {CONFIG_PATH}")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="original", help="sub-folder of outputs/photo_index")
    ap.add_argument("--clean-ids", default=None, help="Member 1's clean_test_ids.csv")
    ap.add_argument("--target-far", type=float, default=0.10,
                    help="choose the lowest t with FAR <= this on set A")
    ap.add_argument("--list-classes", action="store_true")
    args = ap.parse_args()

    train_emb, train_labels, test_emb, test_labels, qmeta = load_embeddings(args.tag)
    classes = sorted(set(train_labels))

    if args.list_classes:
        print(f"{len(classes)} classes:")
        for c in classes:
            print("  ", c)
        return
    check_sets(classes)

    if args.clean_ids:
        keep_test = clean_mask(args.clean_ids, qmeta)
        status, label = "final", "clean test set"
    else:
        keep_test = np.ones(len(test_labels), dtype=bool)
        status, label = "provisional", "FULL test set (provisional)"
    print(f"Test set used: {label} | {keep_test.sum()} queries")

    out = OUTPUTS / "no_match" / args.tag / ("clean" if args.clean_ids else "full")
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- Round A: tune t ----------------
    dfA, nA = run_set(HIDDEN_A, train_emb, train_labels, test_emb, test_labels, keep_test)
    print(f"\n[A] hidden = {HIDDEN_A}")
    print(f"[A] index size = {nA} | known = {(dfA.group == 'known').sum()} "
          f"| hidden = {(dfA.group == 'hidden').sum()}")
    if (dfA.group == "hidden").sum() == 0:
        sys.exit("No hidden-class queries found in set A. Check the class names.")
    tableA = sweep(dfA)
    t = choose_t(tableA, args.target_far)
    print(f"[A] chosen t = {t:.2f}  (rule: lowest t with FAR <= {args.target_far:.0%} on set A)")
    dfA.to_csv(out / "scores_A.csv", index=False)
    tableA.to_csv(out / "sweep_A.csv", index=False)
    plot_hist(dfA, f"Set A (tuning) - {label}", out / "hist_A.png", t)
    repA = report(dfA, t)

    # ---------------- Round B: report, NO re-tuning ----------------
    dfB, nB = run_set(HIDDEN_B, train_emb, train_labels, test_emb, test_labels, keep_test)
    print(f"\n[B] hidden = {HIDDEN_B}")
    print(f"[B] index size = {nB} | known = {(dfB.group == 'known').sum()} "
          f"| hidden = {(dfB.group == 'hidden').sum()}")
    if (dfB.group == "hidden").sum() == 0:
        sys.exit("No hidden-class queries found in set B. Check the class names.")
    tableB = sweep(dfB)
    dfB.to_csv(out / "scores_B.csv", index=False)
    tableB.to_csv(out / "sweep_B.csv", index=False)
    plot_hist(dfB, f"Set B (final report) - {label}", out / "hist_B.png", t)
    repB = report(dfB, t)

    summary = pd.DataFrame([{"set": "A (tuning)", **repA}, {"set": "B (final)", **repB}])
    summary.to_csv(out / "summary.csv", index=False)

    # per-class leak on B: which hidden classes slip through?
    h = dfB[dfB.group == "hidden"].copy()
    h["accepted"] = h.top1 >= t
    leak = h.groupby("label")["accepted"].agg(["sum", "count"])
    leak.columns = ["accepted", "queries"]
    leak.to_csv(out / "hidden_leak_B.csv")

    print("\n================ RESULTS ================")
    print(f"Test set: {label}")
    for name, r in (("A (tuning)", repA), ("B (final) ", repB)):
        print(f"{name}: t={r['t']:.2f} | "
              f"FAR={r['FAR']:.3f} ({r['hidden_accepted']}/{r['hidden_total']}) | "
              f"CRR={r['CRR']:.3f} | "
              f"FalseReject={r['FalseReject']:.3f} ({r['known_rejected']}/{r['known_total']}) | "
              f"known accepted but wrong class={r['known_accepted_but_wrong_class']}")
    print("\nHidden classes in B accepted (leaked) at this t:")
    print(leak.to_string())
    print(f"\nFiles saved to {out}")

    write_config(t, status)
    print("\nTest it:  python car_part_retrieval/no_match.py")


if __name__ == "__main__":
    main()
