"""STEP 31 - Is CLIP a good choice for this project? Other image models on the same photos.

The project uses CLIP, and this step does not change that. It checks the choice on our own photos, so that there is a
measured answer to the question "Why CLIP?". The same for every model:
  - the photos: 8,739 known photos, the clean validation and test photos of step 12, the customer photos of step 24
  - the size (224 x 224 pixels) and the exact nearest-neighbour search
  - our adapter with the tuning of step 11: 96 settings, the best one on the clean validation photos is taken
The test photos are only used to report.

    python scripts/31_image_model_check.py --embed   # once: downloads 0.8 GB, makes the vectors (30 min on a CPU)
    python scripts/31_image_model_check.py           # the tables (about 15 minutes, most of it is the tuning)

Outputs: outputs/model_check/ (summary.csv; ranges.csv: 95% ranges and the difference to the model of the project;
tuning_*.csv; the vectors of the customer photos stay on this computer)
"""
import argparse
import sys
from importlib import import_module
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

from car_part_retrieval.clip_adapter import apply_adapter, train_adapter
from car_part_retrieval.config import OUTPUTS
from car_part_retrieval.evaluation import auroc, class_groups, clean, load_data, recall, search
from car_part_retrieval.photo_embeddings import embed_paths, load_clip, model_info, open_rgb

step11, step24 = import_module("11_train_clip_adapter"), import_module("24_label_photo_test")
redraw = import_module("30_statistics").redraw
OUT = OUTPUTS / "model_check"
# name in the table: (kind of training, name in the library timm, or the tag of our own vectors)
MODELS = {"ResNet-50": ("CNN, trained on labels of ImageNet", "resnet50.tv_in1k"),
          "DINOv2 ViT-B/14": ("pictures only, no text", "vit_base_patch14_dinov2.lvd142m"),
          "SigLIP ViT-B/16": ("pictures with texts", "vit_base_patch16_siglip_224.webli"),
          "CLIP ViT-B/32": ("pictures with texts", "original"),
          "CLIP ViT-L/14": ("pictures with texts", "vitl14")}
OWN = ("original", "vitl14")
PROJECT = "CLIP ViT-L/14"


class Encoder(torch.nn.Module):
    """A model of the library timm with the two things that embed_pils() needs."""

    def __init__(self, name):
        super().__init__()
        import timm
        from torchvision import transforms as T
        size = {} if name.startswith("resnet") else {"img_size": 224}
        self.net = timm.create_model(name, pretrained=True, num_classes=0, cache_dir=str(OUT / "weights"), **size)
        self.net.eval()
        mean, std = self.net.pretrained_cfg["mean"], self.net.pretrained_cfg["std"]
        self.prepare = T.Compose([T.Resize(224, T.InterpolationMode.BICUBIC, antialias=True), T.CenterCrop(224),
                                  T.ToTensor(), T.Normalize(mean, std)])

    def encode_image(self, batch):
        return self.net(batch)


def file(name):
    return OUT / f"{name.replace(' ', '_').replace('/', '-')}.npz"


def photo_paths(d):
    return {**{s: d[s]["meta"]["path"].tolist() for s in ("train", "valid", "test")},
            "customers": step24.marked("test")["path"].tolist()}


def embed():
    """The vectors of the models that the project does not use."""
    OUT.mkdir(parents=True, exist_ok=True)
    paths = photo_paths(load_data(step24.TAG))
    for name, (_, source) in MODELS.items():
        if source in OWN or file(name).exists():
            continue
        net = Encoder(source)
        np.savez(file(name), **{part: embed_paths(p, net, net.prepare, "cpu", batch_size=32, exif=part == "customers",
                                                  desc=f"{name} {part}") for part, p in paths.items()})


def vectors(name, source):
    """(data like load_data, vectors of the customer photos)"""
    if source in OWN:
        return load_data(source), step24.photo_vectors(step24.marked("test"), source)
    d, new = load_data(step24.TAG), np.load(file(name))
    for split in ("train", "valid", "test"):
        d[split] = {**d[split], "emb": new[split]}
    return d, new["customers"]


def seconds(source, paths):
    """Time for one photo, one after the other with 8 threads like in the web app (median of 20)."""
    if source in OWN:
        info = model_info(source)
        net, prepare, _ = load_clip(info["model"], info["pretrained"], "cpu")
    else:
        net = Encoder(source)
        prepare = net.prepare
    before, times = torch.get_num_threads(), []
    torch.set_num_threads(8)
    with torch.no_grad():
        for p in paths[:21]:
            photo = open_rgb(p, exif=True)
            begin = perf_counter()
            net.encode_image(prepare(photo)[None])
            times.append(perf_counter() - begin)
    torch.set_num_threads(before)
    return float(np.median(times[1:]))


def tune(d, name):
    """The tuning of step 11 on the clean validation photos."""
    out = OUT / f"tuning_{file(name).stem}.csv"
    if not out.exists():
        x, labels, (photos, true), rows = d["train"]["emb"], d["train"]["lab"], clean(d, "valid"), []
        for ratio in step11.GRID_RATIO:
            for scale in step11.GRID_SCALE:
                def note(epoch, model, ratio=ratio, scale=scale):
                    r = step11.retrieval(apply_adapter(model, x), labels, apply_adapter(model, photos), true)
                    rows.append({"ratio": ratio, "scale": scale, "epochs": epoch, **r})
                train_adapter(x, labels, ratio=ratio, scale=scale, epochs=step11.MAX_EPOCHS, hidden=step11.HIDDEN,
                              seed=0, callback=note, every=step11.EVERY)
        pd.DataFrame(rows).to_csv(out, index=False)
    t = pd.read_csv(out).sort_values(["R@1", "R@5", "ratio", "epochs"], ascending=[False, False, True, True]).iloc[0]
    return {"ratio": float(t.ratio), "scale": float(t.scale), "epochs": int(t.epochs), "hidden": step11.HIDDEN}


def score(d, customers, settings=None):
    """Recall@1 on clean and on customer photos, and how well the similarity separates parts that the shop has from
    parts that it does not have (10 shops that each miss 5 part types). Also gives the hits photo by photo."""
    x, labels, (photos, true) = d["train"]["emb"], d["train"]["lab"], clean(d, "test")
    marked = step24.marked("test")
    kinds, listings = marked["category"].to_numpy(), marked["product_id"].to_numpy()

    def change(keep):
        if settings is None:
            return lambda v: v
        model = train_adapter(x[keep], labels[keep], seed=0, **settings)
        return lambda v: apply_adapter(model, v)
    whole = change(np.ones(len(x), bool))
    found = search(whole(x), whole(photos), 5)[1]
    result, stock, missing, first, listing = recall(labels, true, found), [], [], [], []
    for group in class_groups(sorted(set(labels))):
        keep = ~np.isin(labels, group)
        f = change(keep)
        scores, _ = search(f(x[keep]), f(photos), 1)
        hidden = np.isin(true, group)
        stock.append(scores[~hidden, 0])
        missing.append(scores[hidden, 0])
        nearest = labels[keep][search(f(x[keep]), f(customers), 1)[1][:, 0]]
        here = ~np.isin(kinds, group)
        first.append((nearest == kinds)[here])
        listing.append(listings[here])
    first = np.concatenate(first)
    result = {**result, "AUROC": auroc(np.concatenate(stock), np.concatenate(missing)),
              "customer photos R@1": first.mean()}
    return result, labels[found[:, 0]] == true, first, np.concatenate(listing)


def ranges(hits):
    """95% ranges with the adapter, and the difference to the model of the project (paired: the same photos)."""
    rows, (clean_ours, customer_ours, _) = [], hits[PROJECT]
    base = redraw(*hits[PROJECT][1:])
    for name, (clean_hits, customer_hits, listing) in hits.items():
        n, k = len(clean_hits), int(clean_hits.sum())
        ci = binomtest(k, n).proportion_ci(method="wilson")
        only, other = int((clean_hits & ~clean_ours).sum()), int((~clean_hits & clean_ours).sum())
        draws = redraw(customer_hits, listing)
        low, high = np.percentile(draws, [2.5, 97.5])
        less, more = np.percentile(draws - base, [2.5, 97.5])
        rows.append({
            "model": name, "clean R@1": k / n, "clean, low": ci.low, "clean, high": ci.high,
            "only this one right": only, f"only {PROJECT} right": other,
            "p (exact McNemar)": binomtest(only, only + other).pvalue if only + other else 1.0,
            "customer photos R@1": customer_hits.mean(), "customers, low": low, "customers, high": high,
            f"minus {PROJECT}": customer_hits.mean() - customer_ours.mean(), "minus, low": less, "minus, high": more})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embed", action="store_true")
    if ap.parse_args().embed:
        embed()
        return
    rows, hits = [], {}
    for name, (kind, source) in MODELS.items():
        d, customers = vectors(name, source)
        settings = tune(d, name)
        plain, (ours, *hits[name]) = score(d, customers)[0], score(d, customers, settings)
        rows.append({"model": name, "training": kind, "numbers": d["train"]["emb"].shape[1],
                     "seconds": seconds(source, d["test"]["meta"]["path"].tolist()),
                     **{f"plain {k}": v for k, v in plain.items()}, **{f"adapter {k}": v for k, v in ours.items()},
                     "ratio": settings["ratio"], "scale": settings["scale"], "epochs": settings["epochs"]})
        print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False), flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "summary.csv", index=False)
    print(t.round(3).to_string(index=False))
    r = ranges(hits)
    r.to_csv(OUT / "ranges.csv", index=False)
    print(r.round(4).T.to_string())


if __name__ == "__main__":
    main()
