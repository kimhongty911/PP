"""Rendering pages, and who is signed in."""
from datetime import UTC, datetime
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.templating import Jinja2Templates

from . import __version__, security
from .repositories import System, Users

COOKIE = "cpf_session"
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")


def _money(value):
    return "" if value is None else f"${value:,.2f}"


def _stock(value):
    if value is None:
        return ("unknown", "Ask the shop for stock")
    return ("none", "Out of stock") if value == 0 else ("some", f"{value} in stock")


def _day(value):
    """UTC in the database -> the time of the shop's computer on the page."""
    if not value:
        return ""
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).astimezone().strftime("%d %b %Y, %H:%M")


EVIDENCE = {"exact part number": "Exact number", "close part number": "Close number", "none": "No match",
            "close part number + image": "Close number and look", "part name": "Part name",
            "meaning (BGE-M3)": "Meaning of the words", "image": "Look", "image, not sure": "Look (probably)",
            "label words + image": "Words on the label and look (probably)"}


def _evidence(route):
    """The name of the rule that decided, in words for the staff."""
    return EVIDENCE.get(route, route)


templates.env.filters |= {"money": _money, "stock": _stock, "day": _day, "evidence": _evidence}
templates.env.trim_blocks = templates.env.lstrip_blocks = True


def current_user(request: Request):
    """The signed-in user (user_id, username, role, csrf_token) or None. Read once per request."""
    if not hasattr(request.state, "user"):
        token, user = request.cookies.get(COOKIE), None
        if token:
            with request.app.state.db.reading() as conn:
                user = Users(conn).session(security.token_hash(token))
        request.state.user = user
    return request.state.user


def render(request, name, status_code=200, **context):
    user = current_user(request)
    context |= {"user": user, "version": __version__, "env": request.app.state.settings.env}
    if user:
        with request.app.state.db.reading() as conn:
            context["open_alerts"] = System(conn).alerts(only_open=True)
    return templates.TemplateResponse(request, name, context, status_code=status_code)


# ---------------------------------------------------------------- guards for the routes
def staff_only(request: Request):
    user = current_user(request)
    if user is None:
        raise HTTPException(401)
    return user


def admin_only(request: Request):
    user = staff_only(request)
    if user["role"] != "admin":
        raise HTTPException(403)
    return user


async def _form_token(request):
    form = await request.form()
    return form.get("csrf")


async def staff_form(request: Request):
    """A signed-in user AND the secret token of our own form."""
    user = staff_only(request)
    if not security.same(await _form_token(request), user["csrf_token"]):
        raise HTTPException(403)
    return user


async def admin_form(request: Request):
    user = await staff_form(request)
    if user["role"] != "admin":
        raise HTTPException(403)
    return user


def limit(request, name, per_minute):
    """Stop one visitor from sending too many requests."""
    visitor = request.client.host if request.client else "unknown"
    wait = request.app.state.limiter.wait_time(f"{name}:{visitor}", per_minute)
    if wait:
        raise HTTPException(429, f"Please wait {wait} seconds.", headers={"Retry-After": str(wait)})
