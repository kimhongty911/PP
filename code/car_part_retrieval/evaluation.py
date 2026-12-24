"""One evaluation protocol for every method, so all versions are compared under the same conditions.

Recall@k   class-level: a hit if one of the top-k gallery images has the query's class.
           Gallery = TRAIN split. Queries = the CLEAN TEST split (near-duplicates removed).

No Match   Hide 5 classes from the gallery (= parts the shop does not stock).
           MAIN (nomatch_cv): 10 folds, every class hidden exactly once. Fold i is reported
             on the clean TEST split with t tuned on the clean VALID split of the other 9 folds.
           CHECK (nomatch_folds): the Progress 4 sets, tune hidden A on valid -> report
             hidden B on test, and the reverse. Only ~20 hidden queries per fold, so noisy.
           Rule for t: the lowest t with FAR <= 10% on the tuning data (same rule as
           scripts/08_no_match_test.py, which tuned on test set A instead of valid).

Clean sets test : data/clean_test_ids.csv (Member 1, same-class similarity >= 0.9494 removed)
           valid: the same rule, written once to data/clean_valid_ids.csv using our
                  ViT-B/32 embeddings, then reused for every model (same images for all).
"""
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from .config import DATA
from .photo_embeddings import load_split

HIDDEN_A = ["IGNITION COIL", "CYLINDER HEAD", "BATTERY", "RIM", "WATER PUMP"]      # = 08_no_match_test.py
HIDDEN_B = ["TORQUE CONVERTER", "CAMSHAFT", "MUFFLER", "SPARK PLUG", "RADIATOR"]  # = 08_no_match_test.py
FOLDS = (("fold1", "A", HIDDEN_A, "B", HIDDEN_B), ("fold2", "B", HIDDEN_B, "A", HIDDEN_A))
CLEAN_CUTOFF = 0.9494
TARGET_FAR = 0.10
GRID = np.round(np.arange(0.0, 1.0001, 0.005), 3)
CLEAN_TEST_CSV = DATA / "clean_test_ids.csv"
CLEAN_VALID_CSV = DATA / "clean_valid_ids.csv"


# ---------------------------------------------------------------- search + recall
def search(gallery, queries, k):
    index = faiss.IndexFlatIP(gallery.shape[1])
    index.add(np.ascontiguousarray(gallery, dtype="float32"))
    return index.search(np.ascontiguousarray(queries, dtype="float32"), k)


def recall(g_labels, q_labels, ids, ks=(1, 5)):
    top = g_labels[ids]
    return {f"R@{k}": float((top[:, :k] == q_labels[:, None]).any(axis=1).mean()) for k in ks}


# ---------------------------------------------------------------- clean subsets
def _names(paths):
    return [Path(str(p)).parent.name + "/" + Path(str(p)).name for p in paths]


def mask_from_csv(csv_path, meta):
    keep = set(_names(pd.read_csv(csv_path)["path"]))
    return np.array([n in keep for n in _names(meta["path"])])


def clean_valid_mask(valid_meta):
    """Same-class near-duplicate rule on the valid split (computed once with ViT-B/32)."""
    if not CLEAN_VALID_CSV.exists():
        tr, trl, _ = load_split("original", "train")
        va, val, vam = load_split("original", "valid")
        sims = va @ tr.T
        sims = np.where(trl[None, :] == val[:, None], sims, -1.0)
        best = sims.max(axis=1)
        keep = best < CLEAN_CUTOFF
        out = vam.loc[keep, ["path", "cls"]].copy()
        out["best_train_sim"] = best[keep].round(4)
        out.to_csv(CLEAN_VALID_CSV, index=False)
        print(f"Wrote {CLEAN_VALID_CSV.name}: kept {keep.sum()} of {len(keep)} valid images "
              f"(removed {(~keep).sum()} near-duplicates, cutoff {CLEAN_CUTOFF})")
    return mask_from_csv(CLEAN_VALID_CSV, valid_meta)


def load_data(tag):
    """All three splits of one embedding tag + the clean masks (same images for every tag)."""
    d = {}
    for split in ("train", "valid", "test"):
        emb, lab, meta = load_split(tag, split)
        d[split] = {"emb": emb, "lab": lab, "meta": meta}
    d["valid"]["clean"] = clean_valid_mask(d["valid"]["meta"])
    d["test"]["clean"] = mask_from_csv(CLEAN_TEST_CSV, d["test"]["meta"])
    return d


def clean(d, split):
    m = d[split]["clean"]
    return d[split]["emb"][m], d[split]["lab"][m]


# ---------------------------------------------------------------- No Match helpers
def auroc(pos, neg):
    """P(score of a known query > score of a hidden query); 0.5 = no separation, 1 = perfect."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def choose_t(known, hidden, target_far=TARGET_FAR, grid=GRID):
    """Lowest t on the grid with FAR <= target (fewest false rejections for that FAR)."""
    hidden = np.asarray(hidden)
    for t in grid:
        if (hidden >= t).mean() <= target_far:
            return float(t)
    return float(grid[-1])


def nomatch_metrics(known_score, known_correct, hidden_score, t):
    known_score, hidden_score = np.asarray(known_score), np.asarray(hidden_score)
    acc = known_score >= t
    far = float((hidden_score >= t).mean())
    return {
        "t": round(float(t), 4), "FAR": far, "CRR": 1 - far, "FRR": float((~acc).mean()),
        "known_correct_answer": float((acc & known_correct).mean()),
        "known_wrong_answer": float((acc & ~known_correct).mean()),
        "hidden_accepted": int((hidden_score >= t).sum()), "hidden_total": len(hidden_score),
        "known_rejected": int((~acc).sum()), "known_total": len(known_score),
        "AUROC": auroc(known_score, hidden_score),
    }


def top1_without(prep, d, hidden, splits, score_fn=None):
    """Gallery = train minus hidden classes; prep(train_emb, train_lab) -> f(raw) -> unit vectors
    is fitted ONCE on that gallery. For each split returns (score, predicted, true, is_hidden)
    for its clean queries. `splits` may be one name or a tuple of names."""
    keep = ~np.isin(d["train"]["lab"], hidden)
    g_raw, g_lab = d["train"]["emb"][keep], d["train"]["lab"][keep]
    f = prep(g_raw, g_lab)
    g = f(g_raw)
    out = []
    for split in ((splits,) if isinstance(splits, str) else splits):
        q_raw, q_lab = clean(d, split)
        scores, ids = search(g, f(q_raw), 1)
        s = scores[:, 0] if score_fn is None else score_fn(scores[:, 0])
        out.append((s, g_lab[ids[:, 0]], q_lab, np.isin(q_lab, hidden)))
    return out[0] if isinstance(splits, str) else out


def _pooled_row(df, auroc_value, label):
    ha, ht = df.hidden_accepted.sum(), df.hidden_total.sum()
    kr, kt = df.known_rejected.sum(), df.known_total.sum()
    return {"fold": "pooled", "reported_on": label, "t": float(df["t"].mean()),
            "FAR": ha / ht, "CRR": 1 - ha / ht, "FRR": kr / kt,
            "known_correct_answer": float((df.known_correct_answer * df.known_total).sum() / kt),
            "known_wrong_answer": float((df.known_wrong_answer * df.known_total).sum() / kt),
            "hidden_accepted": int(ha), "hidden_total": int(ht),
            "known_rejected": int(kr), "known_total": int(kt), "AUROC": auroc_value}


def nomatch_folds(prep, d, target_far=TARGET_FAR, fixed_t=None, score_fn=None):
    """The Progress 4 hidden sets A and B (2 folds). fixed_t: use this threshold, no tuning."""
    rows, k_all, h_all = [], [], []
    for fold, tune_name, tune_hidden, rep_name, rep_hidden in FOLDS:
        if fixed_t is None:
            s, _, _, hid = top1_without(prep, d, tune_hidden, "valid", score_fn)
            t = choose_t(s[~hid], s[hid], target_far)
            tuned = f"valid, hidden {tune_name}"
        else:
            t, tuned = fixed_t, "fixed (not tuned)"
        s, pred, lab, hid = top1_without(prep, d, rep_hidden, "test", score_fn)
        m = nomatch_metrics(s[~hid], (pred == lab)[~hid], s[hid], t)
        rows.append({"fold": fold, "tuned_on": tuned, "reported_on": f"clean test, hidden {rep_name}", **m})
        k_all.append(s[~hid])
        h_all.append(s[hid])
    df = pd.DataFrame(rows)
    pooled = _pooled_row(df, auroc(np.concatenate(k_all), np.concatenate(h_all)), "both folds")
    return pd.concat([df, pd.DataFrame([pooled])], ignore_index=True)


# ---------------------------------------------------------------- 10-fold version (main result)
def class_groups(classes, seed=0):
    """10 groups of 5 classes covering all 50: sets A and B + 8 random groups of the rest."""
    rest = sorted(set(classes) - set(HIDDEN_A) - set(HIDDEN_B))
    np.random.default_rng(seed).shuffle(rest)
    return [list(HIDDEN_A), list(HIDDEN_B)] + [sorted(rest[i:i + 5]) for i in range(0, len(rest), 5)]


def nomatch_cv(prep, d, target_far=TARGET_FAR, fixed_t=None, score_fn=None):
    """Every class is 'not in stock' exactly once (10 folds of 5 hidden classes).

    Fold i is REPORTED on the clean test split with a threshold tuned on the clean valid
    split of the OTHER 9 folds, so the hidden classes being reported were never used to
    pick their own threshold. Returns (per-fold table + pooled row, deploy_t), where
    deploy_t is tuned on the valid split of all 10 folds (the value to put in config.yaml).
    """
    groups = class_groups(sorted(set(d["train"]["lab"])))
    per = [top1_without(prep, d, g, ("valid", "test"), score_fn) for g in groups]
    rows, k_all, h_all = [], [], []
    for i, g in enumerate(groups):
        if fixed_t is None:
            sv = np.concatenate([per[j][0][0] for j in range(len(groups)) if j != i])
            hv = np.concatenate([per[j][0][3] for j in range(len(groups)) if j != i])
            t = choose_t(sv[~hv], sv[hv], target_far)
        else:
            t = fixed_t
        s, pred, lab, hid = per[i][1]
        m = nomatch_metrics(s[~hid], (pred == lab)[~hid], s[hid], t)
        rows.append({"fold": f"cv{i + 1}", "hidden": ", ".join(g), **m})
        k_all.append(s[~hid])
        h_all.append(s[hid])
    df = pd.DataFrame(rows)
    pooled = _pooled_row(df, auroc(np.concatenate(k_all), np.concatenate(h_all)), "10 folds, clean test")
    if fixed_t is None:
        sv = np.concatenate([p[0][0] for p in per])
        hv = np.concatenate([p[0][3] for p in per])
        deploy_t = choose_t(sv[~hv], sv[hv], target_far)
    else:
        deploy_t = fixed_t
    return pd.concat([df, pd.DataFrame([pooled])], ignore_index=True), deploy_t


def identity_prep(g_raw, g_lab):
    return lambda x: x
