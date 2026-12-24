"""What a customer sees: search by photo or text, the answer, the catalogue, help."""
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from PIL import Image

from ..pages import current_user, limit, render, staff_only
from ..repositories import Parts, Searches
from ..uploads import BadPhoto, parse_crop, read_photo, save_photo

router = APIRouter(include_in_schema=False)
PAGE_SIZE = 24
EXAMPLES = ("front brake pads", "car battery", "filtre à huile", "PH4967")


def home_page(request, error="", status_code=200, text=""):
    with request.app.state.db.reading() as conn:
        types = Parts(conn).types(with_parts_only=True)
    return render(request, "home.html", status_code, error=error, examples=EXAMPLES, types=types, q=text,
                  n_parts=sum(t["n_parts"] for t in types), max_mb=request.app.state.settings.max_upload_mb)


@router.get("/", name="home")
def home(request: Request):
    return home_page(request)


@router.post("/search/photo", name="photo search")
def search_photo(request: Request, photo: UploadFile, crop: str = Form(""), read_label: str = Form(""),
                 keep_photo: str = Form("")):
    state = request.app.state
    limit(request, "photo", state.settings.photo_searches_per_minute)
    try:
        image = read_photo(photo.file.read(), state.settings.max_upload_mb)
    except BadPhoto as e:
        return home_page(request, str(e), 400)
    kept = save_photo(image, state.settings.photo_dir) if keep_photo else None
    result = state.search.by_photo(image, read_label=bool(read_label), crop=parse_crop(crop, image.size),
                                   photo_file=kept)
    return RedirectResponse(f"/search/{result.search_id}", 303)


@router.get("/search/text", name="text search")
def search_text(request: Request, q: str = Query("", max_length=400)):
    limit(request, "text", request.app.state.settings.text_searches_per_minute)
    if not any(c.isalnum() for c in q):
        return home_page(request, "Please type a part number or the name of a part.", 400)
    result = request.app.state.search.by_text(q)
    return RedirectResponse(f"/search/{result.search_id}", 303)


def load_result(conn, search_id):
    """Everything the result page and the API show about one search, or None."""
    searches, parts = Searches(conn), Parts(conn)
    row = searches.get(search_id)
    if row is None:
        return None
    return {"search": row, "parts": parts.many(searches.part_ids(search_id)),
            "hints": parts.many(searches.part_ids(search_id, hints=True)),
            "candidates": searches.candidates(search_id), "label_lines": searches.label_lines(search_id),
            "tips": searches.tips(search_id), "found_part": searches.found_part(search_id)}


@router.get("/search/{search_id}", name="result")
def result_page(request: Request, search_id: str, thanks: bool = False):
    with request.app.state.db.reading() as conn:
        found = load_result(conn, search_id)
    if found is None:
        raise HTTPException(404)
    return render(request, "result.html", thanks=thanks, **found)


@router.post("/search/{search_id}/feedback", name="feedback")
def feedback(request: Request, search_id: str, right: bool = Form(...), comment: str = Form("", max_length=2000)):
    limit(request, "feedback", 20)
    with request.app.state.db.writing() as conn:
        searches = Searches(conn)
        if searches.get(search_id) is None:
            raise HTTPException(404)
        searches.give_feedback(search_id, right, comment)
    return RedirectResponse(f"/search/{search_id}?thanks=true#feedback", 303)


@router.get("/search/{search_id}/photo", name="kept photo")
def kept_photo(request: Request, search_id: str):
    """A photo the customer agreed to share. Only the staff can open it."""
    staff_only(request)
    with request.app.state.db.reading() as conn:
        row = Searches(conn).get(search_id)
    file = request.app.state.settings.photo_dir / row["photo_file"] if row and row["photo_file"] else None
    if file is None or not file.is_file():
        raise HTTPException(404)
    return FileResponse(file, media_type="image/jpeg")


# ---------------------------------------------------------------- the catalogue
@router.get("/parts", name="catalogue")
def catalogue(request: Request, q: str = Query("", max_length=100), type: str = Query("", max_length=60),
              brand: str = Query("", max_length=80), page: int = Query(1, ge=1, le=10_000), hidden: bool = False):
    show_hidden = hidden and current_user(request) is not None
    with request.app.state.db.reading() as conn:
        parts = Parts(conn)
        rows, total = parts.browse(q, type, brand, page, PAGE_SIZE, show_hidden)
        types, brands = parts.types(with_parts_only=True), parts.brands()
    return render(request, "parts.html", rows=rows, total=total, types=types, brands=brands, q=q, type=type,
                  brand=brand, page=page, pages=max(1, -(-total // PAGE_SIZE)), hidden=show_hidden)


@router.get("/parts/{part_id}", name="part")
def part_page(request: Request, part_id: int):
    with request.app.state.db.reading() as conn:
        parts = Parts(conn)
        part = parts.get(part_id)
        if part is None or (not part["is_active"] and current_user(request) is None):
            raise HTTPException(404)
        fits, others = parts.fits(part_id), parts.top_of_type(part["type_code"], 5)
    return render(request, "part.html", part=part, fits=fits, others=[p for p in others if p["part_id"] != part_id][:4])


@router.get("/parts/{part_id}/photo", name="part photo")
def part_photo(request: Request, part_id: int):
    """A small product photo when this computer has one, else a neutral picture."""
    with request.app.state.db.reading() as conn:
        part = Parts(conn).get(part_id)
    file = thumbnail(request.app.state.settings, part["external_id"]) if part else None
    if file is None:
        return FileResponse(Path(__file__).parents[1] / "static" / "no-photo.svg", media_type="image/svg+xml")
    return FileResponse(file, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


def thumbnail(settings, external_id, side=360):
    if not external_id or not external_id.isalnum():           # it becomes a file name
        return None
    small, big = settings.folder / "thumbnails" / f"{external_id}.jpg", settings.listing_photos / f"{external_id}.jpg"
    if not small.exists():
        if not big.exists():
            return None
        small.parent.mkdir(parents=True, exist_ok=True)
        image = Image.open(big).convert("RGB")
        image.thumbnail((side, side), Image.Resampling.LANCZOS)
        image.save(small, "JPEG", quality=85)
    return small


@router.get("/help", name="help")
def help_page(request: Request):
    return render(request, "help.html")
