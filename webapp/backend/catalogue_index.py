"""The catalogue in memory, as the search needs it. It is read again when the database changed."""
import hashlib
import threading
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from car_part_retrieval.hybrid_decision import MIN_LEN, fold, number_index
from car_part_retrieval.typed_search import row_text
from car_part_retrieval.vector_search import VectorIndex

from .repositories import Gallery, Parts, System

HINT_MIN = 75.0          # "similar numbers" on a No Match page: a hint, never an answer


@dataclass(frozen=True)
class Snapshot:
    version: int
    part_ids: tuple
    numbers: tuple
    types: tuple
    texts: tuple
    names: dict
    popular: tuple                      # number of ratings

    @cached_property
    def type_of_number(self):
        return dict(zip(self.numbers, self.types, strict=True))

    @cached_property
    def _id_of_number(self):
        return dict(zip(self.numbers, self.part_ids, strict=True))

    @cached_property
    def rows_of_type(self):
        """{part type: the places of its parts in the catalogue}"""
        rows = {}
        for i, kind in enumerate(self.types):
            rows.setdefault(kind, []).append(i)
        return rows

    def ids_of(self, numbers):
        return [self._id_of_number[n] for n in numbers if n in self._id_of_number]

    def similar_numbers(self, text, k=3):
        """Catalogue numbers that look like the typed one, for "did you mean" hints."""
        key = fold(text)
        if len(key) < MIN_LEN - 1 or not any(c.isdigit() for c in key):
            return []
        index = number_index(self.numbers)
        found = [(score, n) for near, score in index.near(key, HINT_MIN) for _, n in index.numbers[near]]
        return [n for _, n in sorted(found, key=lambda x: (-x[0], x[1]))][:k]


def text_sha(text):
    return hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()


class CatalogueIndex:
    def __init__(self, db, engines):
        self.db, self.engines = db, engines
        self._lock = threading.RLock()
        self._snapshot, self._gallery_version = None, None
        self._texts, self._photos = (None, None), (None, None)         # (catalogue version, search index)

    def snapshot(self):
        with self._lock, self.db.reading() as conn:
            version = System(conn).counter("catalogue")
            if self._snapshot is None or self._snapshot.version != version:
                rows = Parts(conn).search_rows()
                self._snapshot = Snapshot(version, tuple(r["part_id"] for r in rows),
                                          tuple(r["part_number"] for r in rows), tuple(r["category"] for r in rows),
                                          tuple(row_text(dict(r)) for r in rows), Parts(conn).type_names(),
                                          tuple(r["rating_count"] for r in rows))
            return self._snapshot

    def prepare(self):
        """Make every search index now, so the first customer does not wait for it."""
        self.refresh_gallery()
        snap = self.snapshot()
        self.text_index(snap)
        self.photo_index(snap)

    def text_index(self, snap):
        """FAISS index of the catalogue texts (BGE-M3), in snapshot order. Only new or changed rows are computed."""
        with self._lock:
            if self._texts[0] != snap.version:
                self._texts = snap.version, self._make_text_index(snap)
            return self._texts[1]

    def _make_text_index(self, snap):
        if not snap.part_ids:
            return None
        engine = self.engines.text
        with self.db.reading() as conn:
            saved = Gallery(conn).text_vectors(engine.name)
        shas = [text_sha(t) for t in snap.texts]
        todo = [i for i, (pid, sha) in enumerate(zip(snap.part_ids, shas, strict=True))
                if saved.get(pid, ("", None))[0] != sha]
        if todo:
            new = engine.embed([snap.texts[i] for i in todo])
            with self.db.writing() as conn:
                Gallery(conn).save_text_vectors(
                    engine.name, [(snap.part_ids[i], shas[i], v) for i, v in zip(todo, new, strict=True)])
            saved |= {snap.part_ids[i]: (shas[i], v) for i, v in zip(todo, new, strict=True)}
        return VectorIndex(np.stack([saved[p][1] for p in snap.part_ids]), np.arange(len(snap.part_ids)))

    def photo_index(self, snap):
        """(FAISS index of the catalogue photos (CLIP), {place in the catalogue: place in the index}). Parts without
        a photo are not in it."""
        with self._lock:
            if self._photos[0] != snap.version:
                with self.db.reading() as conn:
                    saved = Gallery(conn).part_photo_vectors(self.engines.photo.clip_tag)
                rows = [i for i, p in enumerate(snap.part_ids) if p in saved]
                index = VectorIndex(np.stack([saved[snap.part_ids[i]] for i in rows]), rows) if rows else None
                self._photos = snap.version, (index, {row: place for place, row in enumerate(rows)})
            return self._photos[1]

    def refresh_gallery(self):
        """Give the shop's own photos to the photo engine when they changed."""
        with self._lock:
            engine = self.engines.photo
            with self.db.reading() as conn:
                version = System(conn).counter("gallery")
                if version != self._gallery_version:
                    engine.set_shop_photos(*Gallery(conn).vectors(engine.clip_tag))
                    self._gallery_version = version
