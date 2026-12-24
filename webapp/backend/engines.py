"""The AI models behind three small interfaces (strategy pattern).

    PhotoEngine   photo -> the part in it, cut out            YOLOv8
                  photo -> most similar part types            CLIP + our adapter + FAISS
    LabelEngine   photo -> text on the label                  PaddleOCR: PP-OCRv6 (ONNX Runtime)
    TextEngine    text  -> vector of its meaning              BGE-M3 (+ FAISS)

The search service only knows these interfaces. Tests and CI use webapp/backend/fake_engines.py, which needs no
model files. The real engines load on first use, and a lock lets one photo at a time use a model.
"""
import os
import threading
from typing import Protocol

import numpy as np

from car_part_retrieval.vector_search import VectorIndex


class PhotoEngine(Protocol):
    version: str
    clip_tag: str
    threshold: float                                           # from here on we are sure
    low_threshold: float                                       # from here on the answer is "probably"

    def embed(self, image) -> np.ndarray: ...
    def set_shop_photos(self, vectors, codes) -> None: ...
    def nearest(self, vector, k=5) -> list: ...
    def find_part(self, image) -> tuple: ...


class LabelEngine(Protocol):
    def read(self, image) -> list: ...


class TextEngine(Protocol):
    name: str
    threshold: float

    def embed(self, texts) -> np.ndarray: ...


class ClipPhotoEngine:
    """CLIP + adapter (v2). Gallery = the training photos + the photos the shop added."""

    def __init__(self, clip_tag="vitl14"):
        from car_part_retrieval.clip_adapter import apply_adapter, load_adapter
        from car_part_retrieval.config import OUTPUTS
        from car_part_retrieval.no_match import low_threshold_for, thresholds_for
        from car_part_retrieval.part_detector import default_weights, load_detector
        from car_part_retrieval.photo_embeddings import load_clip, load_split, model_info
        self.clip_tag = clip_tag
        self.threshold = float(thresholds_for(clip_tag)[0])
        self.low_threshold = float(low_threshold_for(clip_tag) or self.threshold)
        info = model_info(clip_tag)
        self.version = f"CLIP {info['model'].replace('-quickgelu', '')} + adapter"
        self._apply = apply_adapter
        self._adapter, _ = load_adapter(OUTPUTS / "clip_adapter" / clip_tag / "adapter.pt")
        base, labels, _ = load_split(clip_tag, "train")
        self._base = VectorIndex(apply_adapter(self._adapter, base), labels)
        self._model, self._prepare, self._device = load_clip(info["model"], info["pretrained"])
        self._drop_text_tower()
        self._detector, self._lock = load_detector(default_weights()), threading.Lock()
        self.set_shop_photos(None, [])

    def _drop_text_tower(self):
        """We only embed photos: free the memory of CLIP's text half (about 0.5 GB for ViT-L/14)."""
        for name in ("transformer", "token_embedding", "ln_final"):
            if hasattr(self._model, name):
                delattr(self._model, name)

    def set_shop_photos(self, vectors, codes):
        """New shop photos are searched at once; no training is needed."""
        self._shop = None
        if vectors is not None and len(vectors):
            self._shop = VectorIndex(self._apply(self._adapter, np.asarray(vectors, dtype="float32")), codes)

    def embed(self, image):
        from car_part_retrieval.photo_embeddings import embed_pils
        with self._lock:
            return embed_pils([image], self._model, self._prepare, self._device)[0]

    def nearest(self, vector, k=5):
        """[(part type code, similarity)] of the k most similar photos. Phone photos look alike because of hands,
        floors and boxes, so a shop photo counts only from the strict limit on (measured in scripts/24)."""
        q = self._apply(self._adapter, np.asarray(vector, dtype="float32")[None])
        found = self._base.nearest(q, k)
        if self._shop:
            found += [(code, s) for code, s in self._shop.nearest(q, k) if s >= self.threshold]
        return sorted(found, key=lambda x: -x[1])[:k]

    def find_part(self, image):
        """YOLOv8: (the part cut out, {"type", "conf", "box" in pixels}), or (None, None)."""
        from car_part_retrieval.part_detector import find_part
        with self._lock:
            return find_part(self._detector, image)


class OcrLabelEngine:
    def __init__(self):
        from car_part_retrieval.label_reader import load_reader
        self._reader, self._lock = load_reader(), threading.Lock()

    def read(self, image):
        from car_part_retrieval.label_reader import read_image
        with self._lock:
            return read_image(self._reader, image)


class BgeTextEngine:
    def __init__(self):
        from car_part_retrieval.config import TEXT_MODEL
        from car_part_retrieval.no_match import load_config
        from car_part_retrieval.typed_search import load_text_model
        self.name = TEXT_MODEL
        self.threshold = float(load_config()["text_threshold_real"])
        self._model, self._lock = load_text_model(), threading.Lock()

    def embed(self, texts):
        from car_part_retrieval.typed_search import embed_texts
        with self._lock:
            return embed_texts(self._model, texts)


class Engines:
    """Loads each engine once, on first use (or all of them at the start with warm_up())."""

    def __init__(self, makers):
        self._makers, self._ready, self._lock = dict(makers), {}, threading.Lock()

    def _get(self, name):
        if name not in self._ready:
            with self._lock:
                if name not in self._ready:
                    self._ready[name] = self._makers[name]()
        return self._ready[name]

    photo = property(lambda self: self._get("photo"))
    label = property(lambda self: self._get("label"))
    text = property(lambda self: self._get("text"))

    def warm_up(self):
        for name in self._makers:
            self._get(name)

    def ready(self):
        return {name: name in self._ready for name in self._makers}


def build_engines(settings):
    if settings.fake_models:
        from .fake_engines import FakeLabelEngine, FakePhotoEngine, FakeTextEngine
        return Engines({"photo": FakePhotoEngine, "label": FakeLabelEngine, "text": FakeTextEngine})
    os.environ["HF_HUB_OFFLINE"] = "1"      # the models are on this computer: never ask the internet for them
    return Engines({"photo": lambda: ClipPhotoEngine(settings.clip_tag), "label": OcrLabelEngine,
                    "text": BgeTextEngine})
