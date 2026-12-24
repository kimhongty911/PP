"""Known names of the part types: is the search text exactly a part name?

    "car battery"        -> BATTERY
    "filtre à huile"     -> OIL FILTER
    "oil filter wrench"  -> nothing (a word is left over: it is something else)

Why: BGE-M3 gives very short texts a low score, so "car battery" got No Match although the shop has
40 of them. A dictionary is exact, fast and easy to extend by the shop. The WHOLE text must be a name,
so a tool or an accessory that only mentions a part never matches here.

The names (data/catalogue/part_type_names.csv, English and French) were written from general car
knowledge, not from the test searches. On the tuning half of the real searches we also tried to take
away the car first ("2010 toyota corolla alternator" -> "alternator"): it gave no extra right answers
and more false ones, so it is not used (docs/RESULTS.md, section 10).
"""
import csv
import re
import unicodedata
from pathlib import Path

from .config import CATALOGUE

NAMES_CSV = CATALOGUE / "part_type_names.csv"


def _singular(word):
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def name_key(text):
    """'Brake Pads' and 'brake pad' -> 'brake pad': one key for the dictionary and for what people type."""
    plain = unicodedata.normalize("NFKD", str(text).lower()).encode("ascii", "ignore").decode()
    words = re.findall(r"[a-z0-9]+", plain.replace("a/c", "ac").replace("'", " "))
    return " ".join(_singular(w) for w in words)


def load_names(path=NAMES_CSV):
    """[(name, language, category)]"""
    with Path(path).open(encoding="utf-8", newline="") as f:
        return [(r["name"], r["language"], r["category"]) for r in csv.DictReader(f)]


def name_table(rows, stocked=None):
    """{name key: category}; stocked = only the part types the shop has."""
    return {name_key(name): category for name, _, category in rows if stocked is None or category in stocked}
