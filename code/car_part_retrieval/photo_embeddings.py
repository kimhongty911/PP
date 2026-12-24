"""Shared CLIP helpers: load a model, embed images, and load/save embeddings per split.

Embeddings live in outputs/photo_index/<tag>/embeddings/:
    <split>_emb.npy      float32, unit length (so inner product = cosine)
    <split>_labels.npy   class name per row
    <split>_meta.csv     path, cls, split  (row i = row i of the .npy files)

The "original" tag was written by scripts/03_build_photo_index.py (train + test). Its train
meta is ../gallery_meta.csv and its test meta is queries_meta.csv; load_split() knows that.
"""
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from .config import CLIP_MODEL, CLIP_PRETRAINED, KAGGLE_50, OUTPUTS
from .utils import class_name, list_images, pick_device

EMB_ROOT = OUTPUTS / "photo_index"
SPLITS = ("train", "valid", "test")


def load_clip(model_name=CLIP_MODEL, pretrained=CLIP_PRETRAINED, device=None):
    import open_clip
    device = device or pick_device()
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    return model.to(device).eval(), preprocess, device


def open_rgb(path, exif=False):
    """exif=False matches 03_build_photo_index.py (dataset images). Use exif=True for phone photos."""
    img = Image.open(path)
    if exif:
        img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


@torch.no_grad()
def embed_pils(images, model, preprocess, device, batch_size=64):
    feats = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack([preprocess(im) for im in images[i:i + batch_size]]).to(device)
        f = model.encode_image(batch)
        f = f / f.norm(dim=-1, keepdim=True)
        feats.append(f.float().cpu().numpy())
    return np.ascontiguousarray(np.concatenate(feats).astype("float32"))


def embed_paths(paths, model, preprocess, device, batch_size=64, transform=None,
                exif=False, desc="CLIP"):
    """Embed image files. transform(PIL) -> PIL is applied before CLIP's own preprocessing."""
    from tqdm import tqdm
    out = []
    for i in tqdm(range(0, len(paths), batch_size), desc=desc):
        ims = [open_rgb(p, exif) for p in paths[i:i + batch_size]]
        if transform is not None:
            ims = [transform(im) for im in ims]
        out.append(embed_pils(ims, model, preprocess, device, batch_size))
    return np.ascontiguousarray(np.concatenate(out))


def split_meta(split):
    paths = list_images(KAGGLE_50 / split)
    return pd.DataFrame({"path": [str(p) for p in paths],
                         "cls": [class_name(p) for p in paths],
                         "split": split})


def emb_dir(tag):
    return EMB_ROOT / tag / "embeddings"


def model_info(tag):
    """The CLIP model a tag was embedded with (model.json; default = car_part_retrieval/config.py)."""
    p = emb_dir(tag) / "model.json"
    return json.loads(p.read_text()) if p.exists() else {"model": CLIP_MODEL, "pretrained": CLIP_PRETRAINED}


def has_split(tag, split):
    return (emb_dir(tag) / f"{split}_emb.npy").exists()


def load_split(tag, split):
    """Return (emb, labels_upper, meta) for one split of one embedding tag."""
    d = emb_dir(tag)
    emb = np.load(d / f"{split}_emb.npy")
    labels = np.char.upper(np.load(d / f"{split}_labels.npy").astype(str))
    meta_path = d / f"{split}_meta.csv"
    if not meta_path.exists():                      # files written by 03_build_photo_index.py
        meta_path = (EMB_ROOT / tag / "gallery_meta.csv") if split == "train" \
            else d / "queries_meta.csv"
    meta = pd.read_csv(meta_path)
    if len(meta) != len(emb):
        raise ValueError(f"{tag}/{split}: {len(meta)} meta rows but {len(emb)} embeddings")
    return emb, labels, meta


def save_split(tag, split, emb, meta, info=None):
    d = emb_dir(tag)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{split}_emb.npy", emb)
    np.save(d / f"{split}_labels.npy", meta["cls"].to_numpy(dtype=str))
    meta.to_csv(d / f"{split}_meta.csv", index=False)
    if info:
        (d / "model.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
