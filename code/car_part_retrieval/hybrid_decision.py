"""Combine and rank: ONE decision from the image branch (CLIP) and the text branch (PaddleOCR, BGE-M3).

decide()      Which part number or part type is it, or is it "No Match"?
rank_parts()  Which parts of that type come first? The ones whose photo AND text are most like the customer's photo.

The order of decide(). A part number printed on the part is the strongest evidence, so it is checked FIRST:
  1. EXACT part number  An OCR line contains a catalogue part number after removing spaces,
                        dashes and dots and folding OCR look-alikes (O->0, I->1, S->5, B->8).
                        -> MATCH. If the photo confidently shows a different part type,
                        the answer is flagged for a human check (needs_check).
  2. CLOSE part number  One OCR slip away (similarity >= 90).
                        -> MATCH only if the image agrees (that part's type is in the image
                        top-k). Otherwise it is only a hint ("did you mean ...?").
  3. IMAGE only         CLIP (+ adapter) top-1 score >= t  -> MATCH.
                        From the lower limit for phone photos on (t_low)  -> "Probably", please compare.
                        Only a crop was searched (YOLOv8)  -> never sure, at most "Probably": the photo shows more
                        than this part, for example a wheel in front of the brake that the customer needs.
  4. WORDS + IMAGE      The image alone is not enough, but the words on the label mean the same part type
                        (BGE-M3 cosine >= t_words) -> "Probably", please compare.
  5. Otherwise          NO MATCH: ask for a clearer photo or for the part number.

Why not one weighted score? The senior project used final = 0.75*image + 0.25*catalogue,
so a part number read correctly from the label could still lose to a look-alike photo
(their own unit test test_ocr_fallback_scenario_image_only asserts exactly that). Image and
text scores also live on different scales, and calibrating a weighted sum needs many photos
with a readable part number: we have 96 of them (step 24). So: rules.

The text matching: exact on the normalised number, then close (>= 90) after look-alike folding.
"""
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np

from .utils import normalize_part_number

LOOKALIKE = str.maketrans({"O": "0", "I": "1", "S": "5", "B": "8"})
CLOSE_MIN = 90.0
MIN_LEN = 5
MAX_SPAN = 6
_SPLIT = re.compile(r"[\s:;,=#()\[\]]+")
RETAKE = ("Please retake the photo: good light, one part, part fills the frame, "
          "label facing the camera. Or type the part number.")


def fold(s):
    """'ex-bp 10001' -> 'EX8P10001': same key for the catalogue and for OCR text."""
    return normalize_part_number(s).translate(LOOKALIKE)


def similarity(a, b):
    return 100.0 * SequenceMatcher(None, a, b).ratio()


@dataclass
class TextHit:
    part_number: str
    kind: str          # "exact" or "close"
    score: float       # 100 for exact, similarity for close
    evidence: str      # the OCR text it came from


@dataclass
class Decision:
    status: str                    # "MATCH" or "NO MATCH"
    answer: object                 # part number (text route) or gallery label (image route)
    route: str                     # "exact part number" | "close part number + image" | "image" |
                                   # "image, not sure" | "label words + image" | "none"
    message: str
    needs_check: bool = False
    hints: list = field(default_factory=list)


def _spans(lines, max_span=MAX_SPAN):
    """Every run of 1..max_span neighbouring tokens in a line, as (raw text, folded key).
    Joining tokens handles numbers printed with spaces ('0 986 424 720'); comparing whole
    spans (not substrings) stops 'EX-BP-10001' from matching a printed 'EX-BP-100012'."""
    for line in lines:
        toks = [t for t in _SPLIT.split(str(line)) if t]
        for i in range(len(toks)):
            for j in range(i + 1, min(len(toks), i + max_span) + 1):
                yield " ".join(toks[i:j]), fold("".join(toks[i:j]))


def _letter_counts(keys):
    """How often each letter and digit is in each key: one row per key. All keys have the same length."""
    codes = np.frombuffer("".join(keys).encode("ascii"), dtype="uint8").reshape(len(keys), -1) - ord("0")
    rows = np.repeat(np.arange(len(keys)), codes.shape[1])
    return np.bincount(rows * 43 + codes.ravel(), minlength=43 * len(keys)).reshape(-1, 43).astype("uint8")


class NumberIndex:
    """The part numbers of a catalogue, prepared once. Then a label with a lot of text is compared with
    100,000 numbers in about a second instead of minutes. The answers are the same as when every pair is
    compared one by one (tests/test_hybrid_decision.py)."""

    def __init__(self, numbers, min_len=MIN_LEN):
        self.numbers, by_length = {}, {}                       # key -> [(position, part number)]
        for i, number in enumerate(dict.fromkeys(numbers)):
            key = fold(number)
            if len(key) >= min_len:
                if key not in self.numbers:
                    by_length.setdefault(len(key), []).append(key)
                self.numbers.setdefault(key, []).append((i, number))
        self._by_length = [(n, keys, _letter_counts(keys)) for n, keys in by_length.items()]

    def near(self, text, least):
        """[(key, similarity)] of the keys that are at least `least` % like the text. Most pairs are dropped
        early: the letters both have, in any order, already show that they cannot be similar enough."""
        found, mine = [], _letter_counts([text])[0]
        for n, keys, counts in self._by_length:
            total = n + len(text)
            if 200.0 * min(n, len(text)) / total < least:
                continue
            common = np.minimum(counts, mine).sum(axis=1)
            for i in np.flatnonzero(200.0 * common / total >= least - 1e-9):
                score = similarity(keys[i], text)
                if score >= least:
                    found.append((keys[i], score))
        return found


@lru_cache(maxsize=2)
def _prepared(numbers, min_len):
    return NumberIndex(numbers, min_len)


def number_index(numbers, min_len=MIN_LEN):
    """The prepared index of these numbers; the last ones are kept in memory."""
    return _prepared(tuple(map(str, numbers)), min_len)


def find_part_numbers(ocr_lines, catalogue_numbers, close_min=CLOSE_MIN, min_len=MIN_LEN, always_close=False):
    """(exact hits, close hits). Close hits are only searched when nothing is exact, unless
    always_close=True (the tests use that once per query, then hide catalogue rows per fold)."""
    index, spans = number_index(catalogue_numbers, min_len), list(_spans(ocr_lines))
    raw_of = {}
    for raw, key in spans:
        raw_of.setdefault(key, raw)
    exact = sorted((i, number, raw) for key, raw in raw_of.items() for i, number in index.numbers.get(key, ()))
    exact = [TextHit(number, "exact", 100.0, raw) for _, number, raw in exact]
    if exact and not always_close:
        return exact, []

    close, near = {}, {}                                       # (position, part number) -> best hit
    for raw, key in spans:
        if len(key) < min_len or not any(c.isdigit() for c in key):
            continue
        if key not in near:
            near[key] = index.near(key, close_min)
        for found, score in near[key]:
            for place in index.numbers[found]:
                if place not in close or score > close[place].score:
                    close[place] = TextHit(place[1], "close", round(score, 1), raw)
    return exact, [hit for _, hit in sorted(close.items(), key=lambda x: (-x[1].score, x[0]))]


def match_part_numbers(ocr_lines, catalogue_numbers, close_min=CLOSE_MIN, min_len=MIN_LEN):
    """Find catalogue part numbers in OCR text. Exact hits first; close hits only if none is exact."""
    exact, close = find_part_numbers(ocr_lines, catalogue_numbers, close_min, min_len)
    return exact or close


def decide(image_top, t, text_hits=(), part_type=None, agree_k=5, t_low=None, words=None, t_words=None,
           cropped=False):
    """image_top: [(label, score), ...] best first. t: image threshold (strict limit).
    text_hits: from match_part_numbers(). part_type: {part_number: gallery label} (optional),
    used to check that the image and the text point at the same kind of part.
    t_low: a lower limit, measured on phone photos (scripts/24, --limit). Between t_low and t the answer is
    "Probably ...". Without t_low there is only one limit, as in steps 12 to 21.
    words: (part type, cosine) that BGE-M3 finds for the words on the label, t_words: its limit (step 20).
    cropped: image_top comes from the part that YOLOv8 cut out of the photo, not from the whole photo."""
    part_type = part_type or {}
    top_labels = [lab for lab, _ in image_top[:agree_k]]
    best_label, best_score = image_top[0] if image_top else (None, float("-inf"))
    image_ok = best_score >= t and not (cropped and t_low is not None)

    exact = [h for h in text_hits if h.kind == "exact"]
    if exact:
        agree = [h for h in exact if part_type.get(h.part_number) in top_labels]
        h = (agree or exact)[0]
        kind = part_type.get(h.part_number)
        conflict = image_ok and kind is not None and kind not in top_labels
        unsure = len({x.part_number for x in exact}) > 1 and not agree
        msg = f"Part number {h.part_number} read from the label ('{h.evidence}')."
        if conflict:
            msg += f" But the photo looks like {best_label} - please check."
        if unsure:
            msg += " Several catalogue numbers were read - please check."
        return Decision("MATCH", h.part_number, "exact part number", msg, conflict or unsure,
                        [x.part_number for x in exact[1:]])

    close = [h for h in text_hits if h.kind == "close"]
    for h in close:
        if part_type.get(h.part_number) in top_labels:
            return Decision("MATCH", h.part_number, "close part number + image",
                            f"Label reads '{h.evidence}', close to {h.part_number} "
                            f"({h.score:.0f}/100), and the photo agrees.")
    hints = [h.part_number for h in close]

    if image_ok:
        return Decision("MATCH", best_label, "image",
                        f"Looks like {best_label} (similarity {best_score:.3f} >= {t:.3f}).",
                        needs_check=bool(hints), hints=hints)
    if t_low is not None and best_score >= t_low:
        why = "only this part of the photo was searched" if cropped else f"we are sure from {t:.3f}"
        return Decision("MATCH", best_label, "image, not sure",
                        f"Probably {best_label} (similarity {best_score:.3f}; an answer needs {t_low:.3f}, {why}).",
                        needs_check=bool(hints), hints=hints)
    if words and t_words is not None and words[0] == best_label and words[1] >= t_words:
        return Decision("MATCH", best_label, "label words + image",
                        f"Probably {best_label}: the photo alone is not enough (similarity {best_score:.3f}), but the "
                        f"words on the label mean the same (cosine {words[1]:.3f} >= {t_words:.3f}).",
                        needs_check=bool(hints), hints=hints)

    msg = f"Not sure (best guess {best_label} at {best_score:.3f}, below {t if t_low is None else t_low:.3f}). {RETAKE}"
    if hints:
        msg += f" Did you mean {', '.join(hints)}?"
    return Decision("NO MATCH", None, "none", msg, hints=hints)


def rank_parts(look, words=None, popular=None):
    """The order of the candidate parts, best first (positions in these lists).

    look: similarity of the photo to the catalogue photo of each part (CLIP), nan = the part has no photo
    words: similarity of the text on the label to the catalogue text of each part (BGE-M3), None = no text was read
    Both count the same. A part without a photo gets the mean of the others: no photo is no reason to be last.
    popular: number of ratings, it decides when two parts are equal. Measured in scripts/29_photo_workflow_test.py."""
    look = np.asarray(look, dtype=float)
    known = ~np.isnan(look)
    total = np.where(known, look, look[known].mean() if known.any() else 0.0)
    if words is not None:
        total = total + np.asarray(words, dtype=float)
    popular = np.zeros(len(total)) if popular is None else np.asarray(popular, dtype=float)
    return np.lexsort((-popular, -total)).tolist()
