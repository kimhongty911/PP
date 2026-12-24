"""Small stand-in models for tests, CI and a first look at the pages. No model files, no waiting.

A test photo carries its own answer in its first pixels (test_photo() writes it), so a test decides what the
"models" see: which part type, how similar, and what is printed on the label. Any other photo gives
a low similarity, which means No Match.
"""
import hashlib
import json

import numpy as np
from PIL import Image

MARK = b"CPF1"
TYPES = ("BATTERY", "BRAKE PAD", "OIL FILTER", "SPARK PLUG", "STARTER") * 5      # 5 photos of each type
DIM = 256


def test_photo(type_code="BATTERY", score=0.95, label=(), size=(320, 240), colour=(120, 130, 140), found=None):
    """A photo the fake engines understand. Save it without loss (PNG).
    found: {"type", "conf", "box"}, the part that "YOLOv8" finds in it."""
    data = json.dumps({"type": type_code, "score": score, "label": list(label), "found": found}).encode()
    data = MARK + len(data).to_bytes(4, "big") + data
    img = np.full((size[1], size[0], 3), colour, dtype="uint8")
    img[::7, ::5] = (30, 30, 30)                               # some contrast, like a real photo
    flat = img.reshape(-1)
    flat[:len(data)] = np.frombuffer(data, dtype="uint8")
    return Image.fromarray(img)


test_photo.__test__ = False                                    # a helper, not a test (pytest)


def _message(image):
    raw = np.asarray(image.convert("RGB")).reshape(-1)[:4096].tobytes()
    if raw[:4] != MARK:
        return None
    n = int.from_bytes(raw[4:8], "big")
    return json.loads(raw[8:8 + n])


def _slot(text, n):
    """The same place for the same text on every computer (Python's hash() changes at each start)."""
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % n


def _type_vector(code):
    v = np.zeros(DIM, dtype="float32")
    v[_slot(code, DIM - 1)] = 1.0
    return v


class FakePhotoEngine:
    version, clip_tag, threshold, low_threshold = "stand-in photo model", "fake", 0.8, 0.65

    def __init__(self):
        self.set_shop_photos(None, [])

    def set_shop_photos(self, vectors, codes):
        base = np.stack([_type_vector(c) for c in TYPES])
        self._codes = [*TYPES, *codes]
        self._vectors = base if vectors is None or not len(vectors) else np.concatenate([base, vectors])

    def embed(self, image):
        m = _message(image) or {"type": "?", "score": 0.3}
        v = _type_vector(m["type"]) * m["score"]
        v[DIM - 1] = np.sqrt(max(0.0, 1.0 - m["score"] ** 2))  # unit length; similarity to its type = score
        return v

    def nearest(self, vector, k=5):
        sims = self._vectors @ np.asarray(vector, dtype="float32")
        sims[len(TYPES):][sims[len(TYPES):] < self.threshold] = -1.0        # shop photos: only the sure ones
        return [(self._codes[i], float(sims[i])) for i in np.argsort(-sims, kind="stable")[:k] if sims[i] > -1.0]

    def find_part(self, image):
        found = (_message(image) or {}).get("found")
        return (image.crop(found["box"]), found) if found else (None, None)


class FakeLabelEngine:
    def read(self, image):
        """A line that starts with "?" was hard to read."""
        return [(str(t).lstrip("?"), 0.3 if str(t).startswith("?") else 0.99)
                for t in (_message(image) or {}).get("label", [])]


class FakeTextEngine:
    """Similar = shares words. Good enough to test the order of the search steps."""
    name, threshold = "stand-in text model", 0.6

    def embed(self, texts):
        out = np.zeros((len(texts), DIM), dtype="float32")
        for row, text in zip(out, texts, strict=True):
            for word in str(text).lower().split():
                row[_slot(word.strip(".,"), DIM)] = 1.0
            row /= max(float(np.linalg.norm(row)), 1e-9)
        return out
