"""Fusion: ONE decision from the image path and the text path (first deck: "Hybrid Retrieval").

Order. A part number printed on the part is the strongest evidence, so it is checked FIRST:
  1. EXACT part number  An OCR line contains a catalogue part number after removing spaces,
                        dashes and dots and folding OCR look-alikes (O->0, I->1, S->5, B->8).
                        -> MATCH. If the photo confidently shows a different part type,
                        the answer is flagged for a human check (needs_check).
  2. CLOSE part number  One OCR slip away (similarity >= 90).
                        -> MATCH only if the image agrees (that part's type is in the image
                        top-k). Otherwise it is only a hint ("did you mean ...?").
  3. IMAGE only         CLIP (+ adapter) top-1 score >= t  -> MATCH.
  4. Otherwise          NO MATCH: ask for a clearer photo or for the part number.

Why not one weighted score? The senior project used final = 0.75*image + 0.25*catalogue,
so a part number read correctly from the label could still lose to a look-alike photo
(their own unit test test_ocr_fallback_scenario_image_only asserts exactly that). Image and
text scores also live on different scales, and calibrating a weighted sum needs labelled
photos WITH readable labels, which we do not have yet. So: rules first, weights later.

The text matching follows Member 3's rules (exact on the normalised number, fuzzy >= 90
after look-alike folding). Swap in Member 3's text_match() here when it is merged.
"""
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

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
    route: str                     # "exact part number" | "close part number + image" | "image" | "none"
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


def match_part_numbers(ocr_lines, catalogue_numbers, close_min=CLOSE_MIN, min_len=MIN_LEN):
    """Find catalogue part numbers in OCR text. Exact hits first; close hits only if none is exact."""
    keys = {pn: fold(pn) for pn in dict.fromkeys(str(p) for p in catalogue_numbers)}
    keys = {pn: k for pn, k in keys.items() if len(k) >= min_len}
    spans = list(_spans(ocr_lines))

    by_key = {}
    for raw, f in spans:
        by_key.setdefault(f, raw)
    exact = [TextHit(pn, "exact", 100.0, by_key[k]) for pn, k in keys.items() if k in by_key]
    if exact:
        return exact

    cands = [(raw, f) for raw, f in spans if len(f) >= min_len and any(c.isdigit() for c in f)]
    close = {}
    for pn, k in keys.items():
        for raw, f in cands:
            s = similarity(k, f)
            if s >= close_min and s > close.get(pn, TextHit(pn, "close", 0.0, "")).score:
                close[pn] = TextHit(pn, "close", round(s, 1), raw)
    return sorted(close.values(), key=lambda h: -h.score)


def decide(image_top, t, text_hits=(), part_type=None, agree_k=5):
    """image_top: [(label, score), ...] best first. t: image threshold.
    text_hits: from match_part_numbers(). part_type: {part_number: gallery label} (optional),
    used to check that the image and the text point at the same kind of part."""
    part_type = part_type or {}
    top_labels = [lab for lab, _ in image_top[:agree_k]]
    best_label, best_score = image_top[0] if image_top else (None, float("-inf"))
    image_ok = best_score >= t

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
                        f"Looks like {best_label} (similarity {best_score:.2f} >= {t:.2f}).",
                        needs_check=bool(hints), hints=hints)

    msg = f"Not sure (best guess {best_label} at {best_score:.2f}, below {t:.2f}). {RETAKE}"
    if hints:
        msg += f" Did you mean {', '.join(hints)}?"
    return Decision("NO MATCH", None, "none", msg, hints=hints)
