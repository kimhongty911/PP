"""Small residual adapter on top of FROZEN CLIP image embeddings (CLIP-Adapter style).

    z = normalize((1 - r) * x + r * MLP(x))        x = CLIP embedding (unit length)

Training: a cosine classifier (one learnable "proxy" vector per class) + cross-entropy.
After training the classifier is thrown away; we keep z and still do nearest-neighbour
search in FAISS. So the system stays a RETRIEVAL system: a new part can be added to
the gallery by embedding its photos, without retraining.

The last MLP layer starts at zero, so before training z == x (plain CLIP).
CLIP itself is never changed, and training takes seconds on a CPU.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualAdapter(nn.Module):
    def __init__(self, dim=512, hidden=256, ratio=0.5):
        super().__init__()
        self.dim, self.hidden, self.ratio = dim, hidden, ratio
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, dim))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x):
        return F.normalize((1 - self.ratio) * x + self.ratio * self.mlp(x), dim=-1)


def train_adapter(x, labels, ratio=0.5, epochs=40, hidden=256, lr=1e-3, weight_decay=1e-4,
                  scale=16.0, smoothing=0.1, batch_size=256, seed=0, callback=None, every=5):
    """x: (n, d) unit CLIP embeddings, labels: class names. callback(epoch, model) every `every` epochs."""
    torch.manual_seed(seed)
    classes = np.array(sorted(set(labels)))
    y = np.searchsorted(classes, labels)
    X = torch.from_numpy(np.ascontiguousarray(x, dtype="float32"))
    Y = torch.from_numpy(y).long()

    model = ResidualAdapter(x.shape[1], hidden, ratio)
    means = np.stack([x[y == c].mean(axis=0) for c in range(len(classes))])
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    proxies = nn.Parameter(torch.from_numpy(means.astype("float32")))
    opt = torch.optim.AdamW(list(model.parameters()) + [proxies], lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X), generator=gen)
        for i in range(0, len(X), batch_size):
            b = perm[i:i + batch_size]
            logits = scale * model(X[b]) @ F.normalize(proxies, dim=-1).T
            loss = F.cross_entropy(logits, Y[b], label_smoothing=smoothing)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if callback is not None and ep % every == 0:
            model.eval()
            callback(ep, model)
    model.eval()
    return model


@torch.no_grad()
def apply_adapter(model, x, batch=4096):
    out = [model(torch.from_numpy(np.ascontiguousarray(x[i:i + batch], dtype="float32"))).numpy()
           for i in range(0, len(x), batch)]
    return np.ascontiguousarray(np.concatenate(out).astype("float32"))


def save_adapter(model, path, **info):
    torch.save({"state_dict": model.state_dict(), "dim": model.dim, "hidden": model.hidden,
                "ratio": model.ratio, **info}, path)


def load_adapter(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = ResidualAdapter(ck["dim"], ck["hidden"], ck["ratio"])
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck
