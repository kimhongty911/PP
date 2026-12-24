"""One search from start to end (facade): the pages, the API and the tests all call this.

Photo: YOLOv8 finds and crops the part, then two branches:
         image  CLIP -> FAISS: the most similar photos
         text   PaddleOCR -> part numbers, and BGE-M3 -> FAISS: the catalogue text with the same meaning
       combine -> part number, part type or No Match; rank -> the best parts of that type
Text:  part number -> known part name -> meaning (BGE-M3 -> FAISS) -> No Match
The decision rules are the ones measured in docs/RESULTS.md; nothing here changes them.
"""
import time

import numpy as np

from car_part_retrieval.config import OCR_MIN_CONF
from car_part_retrieval.hybrid_decision import decide, match_part_numbers, rank_parts
from car_part_retrieval.part_detector import crop_is_better
from car_part_retrieval.photo_tips import photo_tips
from car_part_retrieval.typed_search import combine, label_words, text_layers

from .repositories import Parts, Searches
from .results import SearchResult

SHOWN_PARTS = 6
SHOWN_TYPES = 5
MAX_QUERY = 200


class SearchService:
    def __init__(self, db, engines, catalogue):
        self.db, self.engines, self.catalogue = db, engines, catalogue

    # ------------------------------------------------------------ photo
    def by_photo(self, image, read_label=True, crop=None, photo_file=None):
        """image: PIL RGB. crop: (left, top, right, bottom) in pixels, drawn by the customer."""
        start = time.perf_counter()
        engine = self.engines.photo
        self.catalogue.refresh_gallery()
        snap = self.catalogue.snapshot()

        look, near, found = self._look(engine, snap, image, crop)                       # YOLOv8, then image branch
        lines = self.engines.label.read(image) if read_label else []                    # text branch
        lines = [(text, conf) for text, conf in lines if conf >= OCR_MIN_CONF]          # badly read text is forgotten
        texts = [text for text, _ in lines]
        hits = match_part_numbers(texts, snap.numbers) if texts else []
        words, meant = self._label_meaning(snap, texts)
        dec = decide(near[:5], engine.threshold, hits, snap.type_of_number, t_low=engine.low_threshold,
                     words=meant, t_words=self.engines.text.threshold if meant else None,
                     cropped=bool(found and found["used"]))

        by_number = dec.route in ("exact part number", "close part number + image")
        code = snap.type_of_number.get(dec.answer) if by_number else dec.answer
        result = SearchResult(
            kind="photo", status=dec.status, route=dec.route, message=dec.message, model_version=engine.version,
            type_code=code, score=near[0][1], threshold=engine.low_threshold, needs_check=dec.needs_check,
            part_ids=self._ranked(snap, code, look, words, dec.answer if by_number else None),
            hint_ids=snap.ids_of(dec.hints), candidates=best_per_type(near), label_lines=lines[:40],
            label_meaning=meant, tips=photo_tips(image) if dec.status == "NO MATCH" else [],
            photo_file=photo_file, found=found)
        return self._finish(result, start)

    @staticmethod
    def _look(engine, snap, image, box=None):
        """(vector, most similar photos, what YOLOv8 found) of the best view: the customer's own box, or else the part
        that YOLOv8 cuts out, but only when its look agrees; or else the whole photo."""
        look = engine.embed(image.crop(box) if box else image)
        near = engine.nearest(look, k=60)
        part, found = (None, None) if box else engine.find_part(image)
        if part is None or found["type"] not in snap.rows_of_type:                      # nothing that the shop sells
            return look, near, None
        part_look = engine.embed(part)
        part_near = engine.nearest(part_look, k=60)
        used = crop_is_better(found["type"], part_near[0], near[0])
        left, top, right, bottom = found["box"]
        w, h = image.size
        found = {"type": found["type"], "conf": found["conf"], "used": used,
                 "box": (left / w, top / h, (right - left) / w, (bottom - top) / h)}
        return (part_look, part_near, found) if used else (look, near, found)

    def _label_meaning(self, snap, texts):
        """(vector of the words on the label, (part type they mean, similarity)), or (None, None) without words."""
        words = label_words(texts)
        if not words or not snap.numbers:
            return None, None
        vector = self.engines.text.embed([words])[0]
        row, score = self.catalogue.text_index(snap).nearest(vector, 1)[0]
        return vector, (snap.types[row], score)

    def _ranked(self, snap, type_code, look, words, number=None):
        """The parts of this type, best first: photo and text most like the customer's photo. A part whose number
        was read is always the first one."""
        rows = snap.rows_of_type.get(type_code, [])
        if not rows:
            return []
        index, place = self.catalogue.photo_index(snap)
        with_photo = [row for row in rows if row in place]
        alike = np.full(len(rows), np.nan)
        if with_photo:
            alike[[row in place for row in rows]] = index.similarity(look, [place[row] for row in with_photo])
        meaning = None if words is None else self.catalogue.text_index(snap).similarity(words, rows)
        order = [rows[i] for i in rank_parts(alike, meaning, [snap.popular[row] for row in rows])]
        if number:
            order.sort(key=lambda row: snap.numbers[row] != number)
        return [snap.part_ids[row] for row in order[:SHOWN_PARTS]]

    # ------------------------------------------------------------ typed text
    def by_text(self, text):
        start = time.perf_counter()
        text = " ".join(str(text).split())[:MAX_QUERY]
        snap = self.catalogue.snapshot()
        layers = text_layers(text, snap.numbers, names=snap.names)
        t, version = None, "part number and name search"
        if not (layers.exact or layers.close or layers.named) and snap.numbers:
            near = self.catalogue.text_index(snap).nearest(self.engines.text.embed([text])[0], k=5)
            t, version = self.engines.text.threshold, self.engines.text.name
            layers.meaning, layers.meaning_score = [row for row, _ in near], near[0][1]
        answer = combine(layers, t)
        code, parts = self._text_answer(snap, answer)
        result = SearchResult(
            kind="text", query_text=text, status=answer.status, route=answer.route, message=answer.message,
            model_version=version, type_code=code, threshold=t, part_ids=parts,
            score=answer.score if np.isfinite(answer.score) else None,
            hint_ids=snap.ids_of(snap.similar_numbers(text)) if answer.status == "NO MATCH" else [])
        return self._finish(result, start)

    def _text_answer(self, snap, answer):
        """(part type, parts to show). A number gives that part; a name or a meaning gives the type."""
        if answer.status == "NO MATCH":
            return None, []
        if answer.route == "part name":
            return answer.part_type, self._parts_for(snap, answer.part_type)
        first = answer.rows[0]
        code = snap.types[first]
        if "number" in answer.route:
            return code, [snap.part_ids[i] for i in answer.rows[:SHOWN_PARTS]]
        return code, self._parts_for(snap, code, snap.numbers[first])

    # ------------------------------------------------------------ shared
    def _parts_for(self, snap, type_code, number=None):
        if type_code is None:
            return []
        first = snap.ids_of([number])[0] if number else None
        with self.db.reading() as conn:
            return [r["part_id"] for r in Parts(conn).top_of_type(type_code, SHOWN_PARTS, first)]

    def _finish(self, result, start):
        result.duration_ms = round(1000 * (time.perf_counter() - start))
        with self.db.writing() as conn:
            Searches(conn).save(result)
        return result


def best_per_type(near, k=SHOWN_TYPES):
    """The best similarity of each part type: [(code, score)], best first."""
    best = {}
    for code, score in near:
        best.setdefault(code, score)
    return list(best.items())[:k]
