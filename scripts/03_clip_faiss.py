"""STEP 3 - CLIP + FAISS: image embeddings and visual similarity search.

Mode A (default): build a FAISS index from the TRAIN images (the "gallery"),
    search with the TEST images (the "queries"), and report Recall@1 / Recall@5.
    A hit means: one of the top-k results has the same class as the query.
    (This is class-level retrieval. Part-number-level needs your own catalogue.)

Mode B (--query path/to/image.jpg): search ONE image against the saved index.

Run:  python scripts/03_clip_faiss.py                       # original images
      python scripts/03_clip_faiss.py --images-dir data/processed/crops --tag crops
      python scripts/03_clip_faiss.py --query some_photo.jpg --tag original
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import faiss
import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

from src.config import CLIP_MODEL, CLIP_PRETRAINED, KAGGLE_50, OUTPUTS, ensure_dirs
from src.utils import class_name, list_images, pick_device, split_name


def load_clip(device):
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL, pretrained=CLIP_PRETRAINED)
    return model.to(device).eval(), preprocess


@torch.no_grad()
def embed_images(paths, model, preprocess, device, batch_size=64):
    feats = []
    for i in tqdm(range(0, len(paths), batch_size), desc="CLIP embeddings"):
        batch = torch.stack([preprocess(Image.open(p).convert("RGB"))
                             for p in paths[i:i + batch_size]]).to(device)
        f = model.encode_image(batch)
        f = f / f.norm(dim=-1, keepdim=True)              # unit length -> inner product = cosine
        feats.append(f.cpu().numpy())
    return np.ascontiguousarray(np.concatenate(feats).astype("float32"))


def make_montage(rows, out_path, thumb=160):
    """Picture of: query | top-5 matches, one row per query."""
    cols = 1 + len(rows[0][2])
    canvas = Image.new("RGB", (cols * thumb, len(rows) * (thumb + 18)), "white")
    draw = ImageDraw.Draw(canvas)
    for r, (qpath, qcls, matches) in enumerate(rows):
        y = r * (thumb + 18)
        items = [(qpath, f"QUERY: {qcls}")] + [(p, f"{c} {s:.2f}") for p, c, s in matches]
        for c, (p, label) in enumerate(items):
            canvas.paste(Image.open(p).convert("RGB").resize((thumb, thumb)), (c * thumb, y))
            draw.text((c * thumb + 2, y + thumb + 2), label[:24], fill="black")
    canvas.save(out_path)


def evaluate(args, out_dir, model, preprocess, device):
    root = Path(args.images_dir)
    images = list_images(root)
    if not images:
        sys.exit(f"No images in {root}")
    meta = pd.DataFrame({"path": [str(p) for p in images],
                         "cls": [class_name(p) for p in images],
                         "split": [split_name(p, root) for p in images]})
    print("Split sizes:", meta["split"].value_counts().to_dict())

    gallery = meta[meta["split"] == "train"].reset_index(drop=True)
    query_split = "test" if (meta["split"] == "test").any() else "val"
    queries = meta[meta["split"] == query_split].reset_index(drop=True)
    if gallery.empty or queries.empty:
        sys.exit("Need train images and test (or valid) images. Check the folder layout.")
    print(f"Gallery: {len(gallery)} train images | Queries: {len(queries)} {query_split} images")

    g_emb = embed_images(gallery["path"].tolist(), model, preprocess, device, args.batch_size)
    q_emb = embed_images(queries["path"].tolist(), model, preprocess, device, args.batch_size)

    # ------------------------------------------------------------------
    # NEW: save embeddings + labels so the No Match test (and others)
    # never has to recompute CLIP. Row i of each .npy file matches row i
    # of gallery_meta.csv / queries_meta.csv.
    # ------------------------------------------------------------------
    emb_dir = out_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_dir / "train_emb.npy", g_emb)
    np.save(emb_dir / "test_emb.npy", q_emb)
    np.save(emb_dir / "train_labels.npy", gallery["cls"].to_numpy(dtype=str))
    np.save(emb_dir / "test_labels.npy", queries["cls"].to_numpy(dtype=str))
    queries.to_csv(emb_dir / "queries_meta.csv", index=False)   # test image order + paths
    print(f"Saved embeddings to {emb_dir}")
    print("  train_emb", g_emb.shape, "| test_emb", q_emb.shape,
          "| norm check", float(np.linalg.norm(g_emb[0])))
    # ------------------------------------------------------------------

    index = faiss.IndexFlatIP(g_emb.shape[1])             # exact search, fine for small data
    index.add(g_emb)
    k = min(args.topk, len(gallery))
    scores, ids = index.search(q_emb, k)

    top_cls = [[gallery.loc[j, "cls"] for j in row] for row in ids]
    hit1 = np.array([t[0] == c for t, c in zip(top_cls, queries["cls"])])
    hitk = np.array([c in t for t, c in zip(top_cls, queries["cls"])])
    print(f"\nRecall@1 = {hit1.mean():.3f}")
    print(f"Recall@{k} = {hitk.mean():.3f}")

    per_class = pd.DataFrame({"cls": queries["cls"], "hit1": hit1}).groupby("cls")["hit1"].mean()
    print("\nWorst 5 classes (Recall@1):")
    print(per_class.sort_values().head(5).to_string())

    # save everything
    faiss.write_index(index, str(out_dir / "gallery.index"))
    gallery.to_csv(out_dir / "gallery_meta.csv", index=False)
    pd.DataFrame({"query": queries["path"], "true_cls": queries["cls"],
                  "pred_top1": [t[0] for t in top_cls],
                  "top1_path": [gallery.loc[row[0], "path"] for row in ids],
                  "top_classes": ["|".join(t) for t in top_cls],
                  "top1_score": scores[:, 0].round(4), "hit@1": hit1, f"hit@{k}": hitk}
                 ).to_csv(out_dir / "results.csv", index=False)

    rng = np.random.default_rng(0)
    pick = rng.choice(len(queries), size=min(args.montage, len(queries)), replace=False)
    rows = [(queries.loc[i, "path"], queries.loc[i, "cls"],
             [(gallery.loc[j, "path"], gallery.loc[j, "cls"], float(s))
              for j, s in zip(ids[i], scores[i])]) for i in pick]
    make_montage(rows, out_dir / "examples.png")
    print("\nSaved to", out_dir, "(results.csv, examples.png, gallery.index, embeddings/)")


def search_one(args, out_dir, model, preprocess, device):
    idx_path = out_dir / "gallery.index"
    if not idx_path.exists():
        sys.exit(f"No saved index at {idx_path}. Run without --query first.")
    index = faiss.read_index(str(idx_path))
    gallery = pd.read_csv(out_dir / "gallery_meta.csv")
    emb = embed_images([args.query], model, preprocess, device)
    scores, ids = index.search(emb, args.topk)
    print(f"\nTop {args.topk} matches for {args.query}")
    for rank, (j, s) in enumerate(zip(ids[0], scores[0]), 1):
        print(f"{rank}. {gallery.loc[j, 'cls']:<25} score={s:.3f}  {gallery.loc[j, 'path']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", default=str(KAGGLE_50))
    ap.add_argument("--tag", default="original", help="name of the output sub-folder")
    ap.add_argument("--query", default=None, help="search a single image")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--montage", type=int, default=12, help="example rows in examples.png")
    args = ap.parse_args()

    ensure_dirs()
    out_dir = OUTPUTS / "clip_faiss" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    print("Device:", device)
    model, preprocess = load_clip(device)

    if args.query:
        search_one(args, out_dir, model, preprocess, device)
    else:
        evaluate(args, out_dir, model, preprocess, device)


if __name__ == "__main__":
    main()