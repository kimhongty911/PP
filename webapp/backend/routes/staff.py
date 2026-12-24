"""What the shop staff does: sign in, dashboard, parts, CSV files, review list, shop photos."""
import json
import secrets
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, Response

from .. import security
from ..catalogue_files import check_file, check_row, export_csv, import_rows
from ..fitment import fits_text
from ..pages import COOKIE, current_user, limit, render, staff_form, staff_only
from ..repositories import Gallery, Parts, Searches, System, Users
from ..repositories.parts import DuplicatePart
from ..uploads import BadPhoto, photo_sha256, read_photo, save_photo

router = APIRouter(include_in_schema=False)
PART_FIELDS = ("part_number", "category", "name", "brand", "fits", "price_usd", "stock_quantity", "description")


# ---------------------------------------------------------------- sign in and out
def safe_next(target):
    """Only paths on this site: a link like //evil.com must not be followed after the sign-in."""
    return target if target.startswith("/") and not target.startswith(("//", "/\\")) else "/staff"


@router.get("/login", name="login page")
def login_page(request: Request, next: str = "/staff"):
    if current_user(request):
        return RedirectResponse("/staff", 303)
    return render(request, "login.html", next=safe_next(next), error="", username="")


@router.post("/login", name="login")
def login(request: Request, username: str = Form("", max_length=60), password: str = Form("", max_length=200),
          next: str = Form("/staff")):
    settings, db = request.app.state.settings, request.app.state.db
    limit(request, "login", settings.logins_per_minute)
    with db.reading() as conn:
        user = Users(conn).by_name(username)
    good = security.check_password(password, user["password_hash"] if user else security.NO_USER_HASH)
    if not (good and user and user["is_active"]):
        return render(request, "login.html", 401, next=safe_next(next), username=username,
                      error="The user name or the password is not right.")
    token = security.new_token()
    expires = datetime.now(UTC) + timedelta(hours=settings.session_hours)
    with db.writing() as conn:
        Users(conn).start_session(security.token_hash(token), user["user_id"], security.new_token(),
                                  expires.strftime("%Y-%m-%dT%H:%M:%SZ"))
        System(conn).log(user["user_id"], "sign in", "user", user["user_id"])
    response = RedirectResponse(safe_next(next), 303)
    response.set_cookie(COOKIE, token, max_age=3600 * settings.session_hours, httponly=True, samesite="lax",
                        secure=settings.secure_cookies)
    return response


@router.post("/logout", name="logout")
def logout(request: Request, user=Depends(staff_form)):
    with request.app.state.db.writing() as conn:
        Users(conn).end_session(security.token_hash(request.cookies[COOKIE]))
    response = RedirectResponse("/", 303)
    response.delete_cookie(COOKIE)
    return response


# ---------------------------------------------------------------- dashboard
def every_day(rows, first, days):
    """Days without a search count 0, so the chart shows no false gaps."""
    seen = {r["day"]: r for r in rows}
    dates = [(first + timedelta(days=i)).isoformat() for i in range(days)]
    return [{"day": d, "matched": seen[d]["matched"] if d in seen else 0,
             "no_match": seen[d]["no_match"] if d in seen else 0} for d in dates]


@router.get("/staff", name="dashboard")
def dashboard(request: Request, days: int = Query(14, ge=1, le=90), user=Depends(staff_only)):
    first = (datetime.now().astimezone() - timedelta(days=days - 1)).replace(hour=0, minute=0, second=0)
    since = first.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with request.app.state.db.reading() as conn:
        s = Searches(conn)
        context = {"totals": s.totals(since), "per_day": every_day(s.per_day(since), first.date(), days),
                   "routes": s.routes(since), "top_types": s.top_types(since), "recent": s.recent(12),
                   "open_reviews": s.open_reviews()}
    return render(request, "staff/dashboard.html", days=days, **context)


@router.get("/staff/alerts.json", name="live alerts")
def live_alerts(request: Request, user=Depends(staff_only)):
    """The staff pages ask this every few seconds."""
    with request.app.state.db.reading() as conn:
        return [{"rule": a["rule"], "level": a["level"], "message": a["message"], "since": a["opened_at"]}
                for a in System(conn).alerts(only_open=True)]


# ---------------------------------------------------------------- parts
def _part_form(request, values, error="", part_id=None, status_code=200, is_active=True):
    with request.app.state.db.reading() as conn:
        parts = Parts(conn)
        return render(request, "staff/part_form.html", status_code, values=values, error=error, part_id=part_id,
                      types=parts.types(), brands=parts.brands(), is_active=is_active)


@router.get("/staff/parts/new", name="new part page")
def new_part_page(request: Request, user=Depends(staff_only)):
    return _part_form(request, dict.fromkeys(PART_FIELDS, ""))


@router.get("/staff/parts/{part_id}", name="edit part page")
def edit_part_page(request: Request, part_id: int, user=Depends(staff_only)):
    with request.app.state.db.reading() as conn:
        p = Parts(conn).get(part_id)
        if p is None:
            raise HTTPException(404)
        fits = fits_text(Parts(conn).fits(part_id), p["fit_note"])
    values = {k: "" if p[k] is None else p[k] for k in ("part_number", "name", "brand", "price_usd", "stock_quantity",
                                                       "description")}
    return _part_form(request, values | {"category": p["type_code"], "fits": fits}, part_id=part_id,
                      is_active=bool(p["is_active"]))


async def part_values(request: Request):
    form = await request.form()
    return {k: str(form.get(k) or "").strip() for k in PART_FIELDS}


def _save_part(request, user, values, part_id=None):
    """The part id, or a message for the form."""
    with request.app.state.db.writing() as conn:
        parts = Parts(conn)
        try:
            data = check_row(values, parts.type_ids())
            if part_id is None:
                part_id, action = parts.add(data), "add"
            else:
                parts.change(part_id, data)
                action = "change"
        except DuplicatePart:
            return None, f"There is already a part with the number {values['part_number']}."
        except ValueError as e:
            return None, f"{str(e)[:1].upper()}{str(e)[1:]}."
        System(conn).log(user["user_id"], action, "part", part_id, json.dumps(values, ensure_ascii=False))
    return part_id, ""


@router.post("/staff/parts/new", name="add part")
def add_part(request: Request, user=Depends(staff_form), values=Depends(part_values)):
    part_id, error = _save_part(request, user, values)
    return _part_form(request, values, error, status_code=400) if error else RedirectResponse(f"/parts/{part_id}", 303)


@router.post("/staff/parts/{part_id}", name="save part")
def save_part(request: Request, part_id: int, user=Depends(staff_form), values=Depends(part_values)):
    with request.app.state.db.reading() as conn:
        if Parts(conn).get(part_id) is None:
            raise HTTPException(404)
    _, error = _save_part(request, user, values, part_id)
    return _part_form(request, values, error, part_id, 400) if error else RedirectResponse(f"/parts/{part_id}", 303)


@router.post("/staff/parts/{part_id}/visible", name="hide or show part")
def set_visible(request: Request, part_id: int, visible: bool = Form(...), user=Depends(staff_form)):
    with request.app.state.db.writing() as conn:
        if Parts(conn).get(part_id) is None:
            raise HTTPException(404)
        Parts(conn).set_active(part_id, visible)
        System(conn).log(user["user_id"], "show" if visible else "hide", "part", part_id)
    return RedirectResponse(f"/parts/{part_id}", 303)


# ---------------------------------------------------------------- CSV in and out
@router.get("/staff/import", name="import page")
def import_page(request: Request, done: int = 0, user=Depends(staff_only)):
    return render(request, "staff/import.html", checked=None, ticket="", done=done, error="")


@router.post("/staff/import/check", name="check file")
def check_upload(request: Request, file: UploadFile, user=Depends(staff_form)):
    """Step 1: check the file and show what would happen. Nothing is changed yet."""
    data = file.file.read()
    with request.app.state.db.reading() as conn:
        checked = check_file(conn, data)
    ticket = ""
    if checked.rows:
        ticket = secrets.token_hex(12)
        folder = request.app.state.settings.folder / "imports"
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.csv"):
            old.unlink(missing_ok=True)                        # only the last checked file is kept
        (folder / f"{ticket}.csv").write_bytes(data)
    return render(request, "staff/import.html", checked=checked, ticket=ticket, done=0, error="")


@router.post("/staff/import/save", name="import file")
def import_upload(request: Request, ticket: str = Form(..., pattern=r"^[0-9a-f]{24}$"), user=Depends(staff_form)):
    """Step 2: the file that was just checked goes into the database (all good rows, or nothing)."""
    file = request.app.state.settings.folder / "imports" / f"{ticket}.csv"
    if not file.is_file():
        return render(request, "staff/import.html", 400, checked=None, ticket="", done=0,
                      error="This file is not here any more. Please check it again.")
    with request.app.state.db.writing() as conn:
        checked = check_file(conn, file.read_bytes())
        import_rows(conn, checked.rows)
        System(conn).log(user["user_id"], "import", "catalogue", "",
                         f"{checked.n_new} new, {checked.n_changed} changed, {len(checked.problems)} bad rows")
    file.unlink(missing_ok=True)
    return RedirectResponse(f"/staff/import?done={len(checked.rows)}", 303)


@router.get("/staff/catalogue.csv", name="export file")
def export_file(request: Request, user=Depends(staff_only)):
    with request.app.state.db.reading() as conn:
        text = export_csv(conn)
    return Response(text, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="catalogue.csv"'})


# ---------------------------------------------------------------- review list
@router.get("/staff/reviews", name="review list")
def review_list(request: Request, status: str = Query("open", pattern="^(open|done)$"), user=Depends(staff_only)):
    with request.app.state.db.reading() as conn:
        rows = Searches(conn).reviews(status)
    return render(request, "staff/reviews.html", rows=rows, status=status)


@router.post("/staff/reviews/{review_id}", name="finish review")
def finish_review(request: Request, review_id: int, note: str = Form("", max_length=2000), user=Depends(staff_form)):
    with request.app.state.db.writing() as conn:
        if Searches(conn).finish_review(review_id, user["user_id"], note):
            System(conn).log(user["user_id"], "finish", "review", review_id, note)
    return RedirectResponse("/staff/reviews", 303)


# ---------------------------------------------------------------- the shop's own photos
@router.get("/staff/photos", name="shop photos page")
def photos_page(request: Request, added: int = 0, user=Depends(staff_only)):
    return _photos_page(request, added=added)


def _photos_page(request, added=0, problems=(), status_code=200):
    with request.app.state.db.reading() as conn:
        return render(request, "staff/photos.html", status_code, types=Parts(conn).types(), added=added,
                      photos=Gallery(conn).recent(), problems=list(problems))


@router.post("/staff/photos", name="add shop photos")
def add_photos(request: Request, photos: list[UploadFile], category: str = Form(...), user=Depends(staff_form)):
    """Each photo becomes a CLIP vector and can be found at once. No training is needed."""
    state, added, problems = request.app.state, 0, []
    with state.db.reading() as conn:
        if category not in Parts(conn).type_ids():
            raise HTTPException(400, "Please choose the part type.")
    for upload in photos[:30]:
        try:
            image = read_photo(upload.file.read(), state.settings.max_upload_mb)
        except BadPhoto as e:
            problems.append(f"{upload.filename}: {e}")
            continue
        engine = state.engines.photo
        vector, name = engine.embed(image), save_photo(image, state.settings.photo_dir)
        with state.db.writing() as conn:
            new = Gallery(conn).add(category, name, photo_sha256(image), engine.clip_tag, vector, user["user_id"])
            if new:
                System(conn).log(user["user_id"], "add", "shop photo", name, category)
        if new:
            added += 1
        else:
            (state.settings.photo_dir / name).unlink(missing_ok=True)
            problems.append(f"{upload.filename}: this photo was already added.")
    if problems:
        return _photos_page(request, added, problems, 400 if not added else 200)
    return RedirectResponse(f"/staff/photos?added={added}", 303)


@router.post("/staff/photos/{photo_id}/remove", name="remove shop photo")
def remove_photo(request: Request, photo_id: int, user=Depends(staff_form)):
    state = request.app.state
    with state.db.writing() as conn:
        name = Gallery(conn).remove(photo_id)
        if name:
            System(conn).log(user["user_id"], "remove", "shop photo", name)
    if name:
        (state.settings.photo_dir / name).unlink(missing_ok=True)
    return RedirectResponse("/staff/photos", 303)


@router.get("/staff/photos/{photo_id}/file", name="shop photo file")
def photo_file(request: Request, photo_id: int, user=Depends(staff_only)):
    with request.app.state.db.reading() as conn:
        name = Gallery(conn).file_name(photo_id)
    file = request.app.state.settings.photo_dir / name if name else None
    if file is None or not file.is_file():
        raise HTTPException(404)
    return FileResponse(file, media_type="image/jpeg")
