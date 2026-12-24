"""Text search over the shop catalogue: what a customer or the shop staff TYPES, in any language.

Four layers, in this order:
  1. EXACT part number  the text contains a catalogue number (case, spaces, dashes and OCR
                        look-alikes O/0 I/1 S/5 B/8 ignored; car_part_retrieval/hybrid_decision.py)
  2. CLOSE part number  one slip away (similarity >= 90): answered as "did you mean ...?"
  3. PART NAME          the whole text is a known name of a part type ("car battery", "filtre à huile";
                        car_part_retrieval/part_names.py). Answer = the part type.
  4. MEANING (BGE-M3)   the text and every catalogue row become BGE-M3 vectors. The most similar
                        row is the answer ONLY if its cosine is >= t_text. Otherwise: No Match.

Why this order: BGE-M3 understands meaning in 100+ languages ("plaquettes de frein" = brake pads)
but not codes, and it always returns a nearest row, even for a part the shop does not have.
So part numbers go first, and BGE-M3 gets its own No Match line t_text, tuned by
scripts/17_typed_search_test.py and saved as text_threshold in config.yaml.
The words on a label use the same vectors; what they decide is in car_part_retrieval/hybrid_decision.py.
"""
import hashlib
from dataclasses import dataclass, field

import numpy as np

from .config import OUTPUTS, TEXT_MODEL
from .hybrid_decision import fold, match_part_numbers
from .part_names import load_names, name_key, name_table
from .vector_search import VectorIndex

LOOKALIKE_SLIP = {"0": "O", "O": "0", "1": "I", "I": "1", "5": "S", "S": "5", "8": "B", "B": "8"}
TYPO_CHARS = "ACDEFGHJKLMNPRTUVWXYZ234679"     # letters/digits that are not OCR look-alikes
TOP_K = 5


def row_text(r):
    """What BGE-M3 reads for one catalogue row (a dict with the catalogue columns)."""
    parts = [str(r.get("category", "")).title(), r.get("name", ""), r.get("brand", ""),
             r.get("description", ""), r.get("part_number", "")]
    return ". ".join(str(p) for p in parts if str(p) not in ("", "nan"))


def ocr_slip(part_number, rng):
    """The part number with ONE slip, like a misread or mistyped label: a look-alike swap
    (0<->O ...), a dropped character, or one wrong character."""
    s = list(str(part_number))
    pos = [i for i, c in enumerate(s) if c.isalnum()]
    i = int(rng.choice(pos))
    kind = rng.choice(["lookalike", "drop", "wrong"])
    if kind == "lookalike" and s[i].upper() in LOOKALIKE_SLIP:
        s[i] = LOOKALIKE_SLIP[s[i].upper()]
    elif kind == "drop":
        del s[i]
    else:
        s[i] = str(rng.choice([c for c in TYPO_CHARS if fold(c) != fold(s[i])]))
    return "".join(s)


def label_words(lines):
    """The text of a label as one search text, or '' when there is too little of it to mean something."""
    text = " ".join(str(line) for line in lines)
    return text if sum(c.isalnum() for c in text) >= 3 else ""


@dataclass
class Layers:
    """What each layer found for one query. Rows are catalogue row positions, best first."""
    exact: list = field(default_factory=list)
    close: list = field(default_factory=list)
    close_score: float = 0.0
    meaning: list = field(default_factory=list)
    meaning_score: float = float("-inf")
    named: object = None           # part type whose name the text is, or None


@dataclass
class TextAnswer:
    status: str          # "MATCH" or "NO MATCH"
    route: str           # "exact part number" | "close part number" | "part name" | "meaning (BGE-M3)" | "none"
    rows: list           # catalogue row positions, best first (on No Match: best guesses)
    score: float
    message: str
    part_type: object = None       # set by the "part name" route


def text_layers(query, numbers, sims=None, visible=None, k=TOP_K, names=None):
    """numbers: catalogue part numbers in row order. sims: cosine of the query to every row
    (BGE-M3, optional). visible: boolean mask of the rows the shop has (the No Match test
    removes some); default all rows. names: part_names.name_table() of the types the shop has."""
    numbers = [str(n) for n in numbers]
    vis = np.arange(len(numbers)) if visible is None else np.flatnonzero(visible)
    row_of = {numbers[i]: int(i) for i in vis}
    hits = match_part_numbers([query], [numbers[i] for i in vis])
    L = Layers(exact=[row_of[h.part_number] for h in hits if h.kind == "exact"],
               close=[row_of[h.part_number] for h in hits if h.kind == "close"],
               close_score=max((h.score for h in hits if h.kind == "close"), default=0.0),
               named=(names or {}).get(name_key(query)))
    if sims is not None and len(vis):
        order = vis[np.argsort(-np.asarray(sims)[vis], kind="stable")][:k]
        L.meaning, L.meaning_score = [int(j) for j in order], float(np.asarray(sims)[order[0]])
    return L


def combine(L, t):
    """Exact number -> close number -> part name -> BGE-M3 meaning if cosine >= t -> No Match."""
    if L.exact:
        return TextAnswer("MATCH", "exact part number", L.exact, 100.0, "Part number found in the catalogue.")
    if L.close:
        return TextAnswer("MATCH", "close part number", L.close, L.close_score,
                          f"No exact number; did you mean this one? (similarity {L.close_score:.0f}/100)")
    if L.named:
        return TextAnswer("MATCH", "part name", L.meaning, 100.0, f"'{L.named.capitalize()}' is a part type we have.",
                          part_type=L.named)
    if L.meaning and t is not None and L.meaning_score >= t:
        return TextAnswer("MATCH", "meaning (BGE-M3)", L.meaning, L.meaning_score,
                          f"Closest meaning, cosine {L.meaning_score:.3f} >= {t:.3f}.")
    best = f" (best guess at cosine {L.meaning_score:.3f}, below {t:.3f})" if L.meaning and t is not None else ""
    return TextAnswer("NO MATCH", "none", L.meaning[:3], L.meaning_score,
                      f"Not in the catalogue{best}. Try the part number, or other words.")


# ------------------------------------------------------------------ BGE-M3 (heavy: loaded on demand)
def load_text_model():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(TEXT_MODEL)
    model.max_seq_length = 128
    return model


def embed_texts(model, texts, batch_size=16):
    v = model.encode(list(texts), normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False)
    return np.asarray(v, dtype="float32")


def vector_file(texts, folder):
    """The cache file for exactly these row texts."""
    key = hashlib.sha1("\n".join(texts).encode("utf-8"), usedforsecurity=False).hexdigest()[:12]
    return folder / f"catalogue_vectors_{key}.npy"


def catalogue_vectors(model, cat):
    """BGE-M3 vectors of the catalogue rows, cached in outputs/typed_search/ (key = the row texts)."""
    texts = [row_text(r) for r in cat.to_dict("records")]
    f = vector_file(texts, OUTPUTS / "typed_search")
    if f.exists():
        return np.load(f)
    v = embed_texts(model, texts)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, v)
    return v


class TextSearcher:
    """search(query, t) on one catalogue (a DataFrame with part_number, category, name, brand...)."""

    def __init__(self, cat, model=None):
        self.cat = cat.reset_index(drop=True)
        self.model = model or load_text_model()
        self.index = VectorIndex(catalogue_vectors(self.model, self.cat), np.arange(len(self.cat)))
        self.names = name_table(load_names(), set(self.cat["category"])) if "category" in self.cat else {}

    def similarity(self, text):
        """The similarity of the text to every catalogue row, in the order of the rows."""
        return self.index.similarity(embed_texts(self.model, [text])[0], np.arange(len(self.cat)))

    def search(self, query, t):
        sims = self.similarity(query)
        return combine(text_layers(query, self.cat["part_number"].astype(str).tolist(), sims, names=self.names), t)
