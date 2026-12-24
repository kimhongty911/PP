"""What one search returns: the answer, and everything that explains it."""
import secrets
from dataclasses import dataclass, field

from .database import now


@dataclass
class SearchResult:
    kind: str                                          # "photo" or "text"
    status: str                                        # "MATCH" or "NO MATCH"
    route: str                                         # which evidence decided
    message: str
    model_version: str
    query_text: str = ""
    type_code: str | None = None
    score: float | None = None
    threshold: float | None = None
    needs_check: bool = False
    part_ids: list = field(default_factory=list)       # catalogue parts shown as the answer
    hint_ids: list = field(default_factory=list)       # "similar numbers", not an answer
    candidates: list = field(default_factory=list)     # [(part type code, similarity)], best first
    label_lines: list = field(default_factory=list)    # [(text, confidence)]
    label_meaning: tuple | None = None                 # (part type code, similarity) of the words on the label
    tips: list = field(default_factory=list)
    found: dict | None = None                          # what YOLOv8 found: {"type", "conf", "box" (0 to 1), "used"}
    photo_file: str | None = None
    duration_ms: int = 0
    search_id: str = field(default_factory=lambda: secrets.token_urlsafe(9))
    created_at: str = field(default_factory=now)
