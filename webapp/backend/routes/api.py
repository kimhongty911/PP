"""JSON API for other programs (a phone app, the shop's cash register). Description: /api/openapi.json"""
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel

from ..pages import limit
from ..repositories import Parts
from ..uploads import BadPhoto, parse_crop, read_photo
from .customer import load_result

router = APIRouter(prefix="/api/v1", tags=["Car Part Finder"])


class PartOut(BaseModel):
    part_id: int
    part_number: str
    part_type: str
    name: str
    brand: str | None
    price_usd: float | None
    stock_quantity: int | None


class CandidateOut(BaseModel):
    part_type: str
    similarity: float


class FoundPartOut(BaseModel):
    part_type: str
    confidence: float
    box: list[float]                   # x, y, width, height from 0 to 1
    used: bool                         # searched with this cut-out (false: with the whole photo)


class SearchOut(BaseModel):
    search_id: str
    status: str
    route: str
    message: str
    part_type: str | None
    score: float | None
    limit: float | None                # the score must reach this, else the answer is NO MATCH
    needs_check: bool
    duration_ms: int
    parts: list[PartOut]
    similar_numbers: list[PartOut]
    candidates: list[CandidateOut]
    label_text: list[str]
    label_meaning: CandidateOut | None = None   # the part type that the words on the label mean
    tips: list[str] = []
    found_part: FoundPartOut | None = None      # what YOLOv8 found in the photo


class PartPage(BaseModel):
    total: int
    page: int
    parts: list[PartOut]


def part_out(r):
    return PartOut(part_id=r["part_id"], part_number=r["part_number"], part_type=r["type_code"], name=r["name"],
                   brand=r["brand"], price_usd=r["price_usd"], stock_quantity=r["stock_quantity"])


def search_out(request, search_id):
    with request.app.state.db.reading() as conn:
        found = load_result(conn, search_id)
    if found is None:
        raise HTTPException(404, "No search with this id.")
    s, f = found["search"], found["found_part"]
    return SearchOut(
        search_id=s["search_id"], status=s["status"], route=s["route"], message=s["message"], part_type=s["type_code"],
        score=s["score"], limit=s["threshold"], needs_check=bool(s["needs_check"]), duration_ms=s["duration_ms"],
        parts=[part_out(p) for p in found["parts"]], similar_numbers=[part_out(p) for p in found["hints"]],
        candidates=[CandidateOut(part_type=c["code"], similarity=c["score"]) for c in found["candidates"]],
        label_text=[line["text"] for line in found["label_lines"]], tips=found["tips"],
        label_meaning=CandidateOut(part_type=s["label_type"], similarity=s["label_score"]) if s["label_type"] else None,
        found_part=f and FoundPartOut(part_type=f["code"], confidence=f["confidence"], used=bool(f["is_used"]),
                                      box=[f["x"], f["y"], f["width"], f["height"]]))


@router.post("/search/photo", response_model=SearchOut, summary="Find a part from a photo")
def api_photo(request: Request, photo: UploadFile = File(...), read_label: bool = Form(True), crop: str = Form("")):
    state = request.app.state
    limit(request, "photo", state.settings.photo_searches_per_minute)
    try:
        image = read_photo(photo.file.read(), state.settings.max_upload_mb)
    except BadPhoto as e:
        raise HTTPException(400, str(e)) from e
    result = state.search.by_photo(image, read_label=read_label, crop=parse_crop(crop, image.size))
    return search_out(request, result.search_id)


@router.get("/search/text", response_model=SearchOut, summary="Find a part from words or a part number")
def api_text(request: Request, q: str = Query(min_length=2, max_length=200)):
    limit(request, "text", request.app.state.settings.text_searches_per_minute)
    return search_out(request, request.app.state.search.by_text(q).search_id)


@router.get("/search/{search_id}", response_model=SearchOut, summary="Read an earlier answer again")
def api_result(request: Request, search_id: str):
    return search_out(request, search_id)


@router.get("/parts", response_model=PartPage, summary="Browse the catalogue")
def api_parts(request: Request, q: str = Query("", max_length=100), part_type: str = "", brand: str = "",
              page: int = Query(1, ge=1, le=10_000), size: int = Query(20, ge=1, le=100)):
    with request.app.state.db.reading() as conn:
        rows, total = Parts(conn).browse(q, part_type, brand, page, size)
    return PartPage(total=total, page=page, parts=[part_out(r) for r in rows])


@router.get("/parts/{part_number:path}", response_model=PartOut, summary="One part by its number")
def api_part(request: Request, part_number: str):
    with request.app.state.db.reading() as conn:
        row = Parts(conn).by_number(part_number)
    if row is None or not row["is_active"]:
        raise HTTPException(404, "No part with this number.")
    return part_out(row)
