"""STEP 13 - Condition breakdown: how each system copes with bad photos.

Both the senior deck ("condition breakdown") and our first deck ("test bright and dark,
blurry and angled, dirty and partly hidden") promised this; nobody had measured it.
We make controlled, repeatable versions of the 185 clean test photos (the gallery stays
the clean catalogue photos, like a real shop) and measure for every condition:

  R@1, R@5                      full 50-class gallery
  right / wrong / No Match      share of photos at each system's deploy threshold
                                (all 50 classes are in stock here, so every No Match
                                 is a missed answer and every wrong answer is a bad order)

Systems: senior rules (their preprocessing + fixed 0.35 warning, counted as No Match),
ours v1 (plain CLIP), ours v2 (CLIP + adapter). Thresholds: outputs/senior_vs_ours/thresholds.json
(run 12_senior_vs_ours.py first). --with-vitl14 adds the senior system as built (ViT-L/14) and
ours on the same ViT-L/14 model (+ its adapter, scripts/11_train_clip_adapter.py --tag vitl14), with
their own charts *_vitl14.png. Slow on CPU: about 30 minutes for the first run (cached after).

Outputs: outputs/bad_photos/ robustness.csv, examples.png, recall_by_condition.png,
         wrong_by_condition.png (+ recall/wrong_by_condition_vitl14.png)
Run:     python scripts/13_bad_photos_test.py
"""
import argparse
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from car_part_retrieval import senior_rules as S
from car_part_retrieval.clip_adapter import apply_adapter, load_adapter
from car_part_retrieval.config import OUTPUTS
from car_part_retrieval.photo_embeddings import embed_pils, has_split, load_clip, open_rgb
from car_part_retrieval.evaluation import load_data, recall, search

OUT = OUTPUTS / "bad_photos"
SIZE = 224


# ---------------------------------------------------------------- conditions
def _noise(im, rng, sigma):
    a = np.asarray(im, dtype=np.float32) + rng.normal(0, sigma, (im.size[1], im.size[0], 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _jpeg(im, q):
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _occlude(im, rng):
    im = im.copy()
    w, h = im.size
    ow, oh = w // 2, h // 2                                   # covers 25% of the photo
    x, y = int(rng.integers(0, w - ow + 1)), int(rng.integers(0, h - oh + 1))
    ImageDraw.Draw(im).rectangle([x, y, x + ow, y + oh], fill=(128, 128, 128))
    return im


def _clutter(im, rng, bg_path):
    bg = open_rgb(bg_path).resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    s = int(SIZE * 0.6)
    part = im.resize((s, s), Image.Resampling.BICUBIC)
    x, y = int(rng.integers(0, SIZE - s + 1)), int(rng.integers(0, SIZE - s + 1))
    bg.paste(part, (x, y))
    return bg


CONDITIONS = {
    "original":      lambda im, rng, bg: im,
    "dark":          lambda im, rng, bg: ImageEnhance.Brightness(im).enhance(0.35),
    "overexposed":   lambda im, rng, bg: ImageEnhance.Brightness(im).enhance(1.9),
    "low contrast":  lambda im, rng, bg: ImageEnhance.Contrast(im).enhance(0.35),
    "blurry":        lambda im, rng, bg: im.filter(ImageFilter.GaussianBlur(2.5)),
    "noisy":         lambda im, rng, bg: _noise(im, rng, 25),
    "low resolution": lambda im, rng, bg: im.resize((56, 56), Image.Resampling.BILINEAR)
                                            .resize((SIZE, SIZE), Image.Resampling.BILINEAR),
    "heavy JPEG":    lambda im, rng, bg: _jpeg(im, 8),
    "angled (35°)":  lambda im, rng, bg: im.rotate(35, Image.Resampling.BICUBIC, expand=True,
                                                   fillcolor=(255, 255, 255)).resize((SIZE, SIZE)),
    "partly hidden": lambda im, rng, bg: _occlude(im, rng),
    "cluttered":     lambda im, rng, bg: _clutter(im, rng, bg),
    "bad phone photo": lambda im, rng, bg: _jpeg(_noise(ImageEnhance.Brightness(im).enhance(0.6)
                                                         .filter(ImageFilter.GaussianBlur(1.2)), rng, 12), 30),
}


def corrupted_set(cond_idx, name, paths, labels, bg_paths, bg_labels):
    fn, out = CONDITIONS[name], []
    for i, (p, lab) in enumerate(zip(paths, labels)):
        rng = np.random.default_rng(1000 * cond_idx + i)
        others = np.flatnonzero(bg_labels != lab)
        bg = bg_paths[others[int(rng.integers(len(others)))]]
        out.append(fn(open_rgb(p), rng, bg))
    return out


# ---------------------------------------------------------------- evaluation
def outcome(g, g_lab, q, q_lab, t, score_fn=None):
    scores, ids = search(g, q, 5)
    r = recall(g_lab, q_lab, ids)
    s = scores[:, 0] if score_fn is None else score_fn(scores[:, 0])
    answered = s >= t
    right = answered & (g_lab[ids[:, 0]] == q_lab)
    return {**r, "right": float(right.mean()), "wrong": float((answered & ~right).mean()),
            "no_match": float((~answered).mean())}


def cached(path, make):
    if path.exists():
        return np.load(path)
    arr = make()
    np.save(path, arr)
    return arr


# ---------------------------------------------------------------- charts
SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES = {"CLIP + adapter (v2)": "#257de0", "senior rules": "#f47230", "plain CLIP (v1)": "#00b894",
          "ours: ViT-L/14 + adapter": "#257de0", "senior as built (ViT-L/14)": "#f47230"}


def dot_chart(df, metric, title, xlabel, path, systems):
    conds = list(CONDITIONS)[::-1]
    fig, ax = plt.subplots(figsize=(9, 6.4), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    y = np.arange(len(conds))
    dodge = np.linspace(0.16, -0.16, len(systems))      # small vertical offset: equal values stay visible
    for k, sysname in enumerate(systems):
        sub = df[df.system == sysname].set_index("condition").reindex(conds)
        ax.scatter(sub[metric] * 100, y + dodge[k], s=70, color=SERIES[sysname], edgecolors=SURFACE,
                   linewidths=2, zorder=3 + k, label=sysname)
    ax.set_yticks(y, conds, color=INK, fontsize=10)
    ax.set_xlim(-2, 102)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.tick_params(axis="x", colors=INK2, labelsize=9)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    ax.set_title(title, color=INK, fontsize=13, loc="left", pad=28)
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(systems), frameon=False,
                    fontsize=9.5, handletextpad=0.3, columnspacing=1.4)
    for txt in leg.get_texts():
        txt.set_color(INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def examples_strip(images, path, thumb=150):
    names = list(CONDITIONS)
    cols = 6
    rows = int(np.ceil(len(names) / cols))
    canvas = Image.new("RGB", (cols * thumb, rows * (thumb + 22)), "white")
    draw = ImageDraw.Draw(canvas)
    for k, (name, im) in enumerate(zip(names, images)):
        x, y = (k % cols) * thumb, (k // cols) * (thumb + 22)
        canvas.paste(im.resize((thumb - 6, thumb - 6)), (x + 3, y + 3))
        draw.text((x + 4, y + thumb + 2), name, fill=INK)
    canvas.save(path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-vitl14", action="store_true",
                    help="also run the senior system as built and ours on the same ViT-L/14 model")
    args = ap.parse_args()
    (OUT / "cache").mkdir(parents=True, exist_ok=True)

    th = json.loads((OUTPUTS / "senior_vs_ours" / "thresholds.json").read_text())
    t_v1, t_v2 = th["original:plain CLIP (v1)"], th["original:CLIP + adapter (v2)"]
    print(f"Deploy thresholds: v1 {t_v1} | v2 {t_v2} | senior fixed {S.NO_MATCH_THRESHOLD}")

    d = load_data("original")
    tr, trl = d["train"]["emb"], d["train"]["lab"]
    m = d["test"]["clean"]
    paths = d["test"]["meta"]["path"].to_numpy()[m]
    labels = d["test"]["lab"][m]
    bg_paths = d["valid"]["meta"]["path"].to_numpy()
    bg_labels = d["valid"]["lab"]
    adapter, _ = load_adapter(OUTPUTS / "clip_adapter" / "original" / "adapter.pt")
    g_v2 = apply_adapter(adapter, tr)

    models = {"original": load_clip()}
    tags = ["original"]
    if args.with_vitl14 and all(has_split("vitl14", s) for s in ("train", "valid", "test")):
        info = json.loads((OUTPUTS / "photo_index" / "vitl14" / "embeddings" / "model.json").read_text())
        models["vitl14"] = load_clip(info["model"], info["pretrained"])
        tags.append("vitl14")
        d14 = load_data("vitl14")
        tr14, trl14 = d14["train"]["emb"], d14["train"]["lab"]
        ad14_path = OUTPUTS / "clip_adapter" / "vitl14" / "adapter.pt"
        t14_v2 = th.get("vitl14:CLIP + adapter (v2)")
        ad14 = load_adapter(ad14_path)[0] if ad14_path.exists() and t14_v2 is not None else None
        g14_v2 = apply_adapter(ad14, tr14) if ad14 is not None else None

    rows, first_images = [], []
    for ci, name in enumerate(CONDITIONS):
        imgs = corrupted_set(ci, name, paths, labels, bg_paths, bg_labels)
        first_images.append(imgs[0])
        safe = name.replace(" ", "_").replace("(", "").replace(")", "").replace("°", "")
        mdl = models["original"]
        raw = cached(OUT / "cache" / f"original_{safe}_raw.npy", lambda: embed_pils(imgs, *mdl))
        sen = cached(OUT / "cache" / f"original_{safe}_senior.npy",
                     lambda: embed_pils([S.query_full(im) for im in imgs], *mdl))
        res = {
            "senior rules": outcome(tr, trl, sen, labels, S.NO_MATCH_THRESHOLD, S.senior_score),
            "plain CLIP (v1)": outcome(tr, trl, raw, labels, t_v1),
            "CLIP + adapter (v2)": outcome(g_v2, trl, apply_adapter(adapter, raw), labels, t_v2),
        }
        if "vitl14" in tags:
            m14 = models["vitl14"]
            sen14 = cached(OUT / "cache" / f"vitl14_{safe}_senior.npy",
                           lambda: embed_pils([S.query_full(im) for im in imgs], *m14))
            res["senior as built (ViT-L/14)"] = outcome(tr14, trl14, sen14, labels,
                                                        S.NO_MATCH_THRESHOLD, S.senior_score)
            if ad14 is not None:
                raw14 = cached(OUT / "cache" / f"vitl14_{safe}_raw.npy", lambda: embed_pils(imgs, *m14))
                res["ours: ViT-L/14 + adapter"] = outcome(g14_v2, trl14, apply_adapter(ad14, raw14),
                                                          labels, t14_v2)
        for sysname, r in res.items():
            rows.append({"condition": name, "system": sysname, **r})
        print(f"{name:<16} " + " | ".join(f"{k.split(' (')[0][:14]}: R@1 {v['R@1']:.2f} wrong {v['wrong']:.2f}"
                                          for k, v in res.items()))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "robustness.csv", index=False)
    examples_strip(first_images, OUT / "examples.png")

    systems = ["senior rules", "plain CLIP (v1)", "CLIP + adapter (v2)"]
    dot_chart(df, "R@1", "Right part at rank 1, by photo condition",
              "Recall@1 on 185 clean test photos (higher is better)", OUT / "recall_by_condition.png", systems)
    dot_chart(df, "wrong", "Wrong part given as the answer, by photo condition",
              "Share of photos answered with a WRONG part (lower is better)", OUT / "wrong_by_condition.png", systems)
    sys14 = [x for x in ("senior as built (ViT-L/14)", "ours: ViT-L/14 + adapter") if x in set(df.system)]
    if len(sys14) == 2:
        dot_chart(df, "R@1", "Right part at rank 1 - both on ViT-L/14 (the senior's model)",
                  "Recall@1 on 185 clean test photos (higher is better)",
                  OUT / "recall_by_condition_vitl14.png", sys14)
        dot_chart(df, "wrong", "Wrong part given as the answer - both on ViT-L/14 (the senior's model)",
                  "Share of photos answered with a WRONG part (lower is better)",
                  OUT / "wrong_by_condition_vitl14.png", sys14)

    avg = df[df.condition != "original"].groupby("system")[["R@1", "R@5", "right", "wrong", "no_match"]].mean()
    print("\nAverage over the 11 hard conditions:")
    print(avg.round(3).to_string())
    print("\nSaved to", OUT)


if __name__ == "__main__":
    main()
