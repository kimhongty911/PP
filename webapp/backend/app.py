"""Builds the web app (application factory): settings in, ready-to-run app out.

    python -m backend.manage run --env dev
"""
import logging
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__, security
from .catalogue_index import CatalogueIndex
from .database import Database
from .engines import build_engines
from .logs import start_logging
from .monitoring import Metrics, Watchdog
from .pages import render
from .routes import admin, api, customer, health, staff
from .search_service import SearchService
from .settings import Settings, load_settings

log = logging.getLogger("backend")
STATIC = Path(__file__).parent / "static"
ERROR_TEXT = {
    400: ("We could not use this", "Something in the form was missing or not right."),
    401: ("Please sign in", "This page is for the shop staff."),
    403: ("Not allowed", "Your account cannot do this, or the page was open for too long. Go back and try again."),
    404: ("Page not found", "This page or part does not exist (any more)."),
    405: ("Not possible here", "This page cannot be used in this way."),
    413: ("The file is too big", "Please send a smaller photo."),
    429: ("Too many requests", "Please wait a moment, then try again."),
    500: ("Something went wrong on our side", "The problem was written down. Please try again."),
    503: ("The system is still starting", "The AI models are loading. Please try again in a minute."),
}


def create_app(settings: Settings | None = None, engines=None) -> FastAPI:
    settings = settings or load_settings()
    app = FastAPI(title="Car Part Finder", version=__version__, lifespan=_lifespan, docs_url=None, redoc_url=None,
                  openapi_url="/api/openapi.json", debug=False)
    state = app.state
    state.settings = settings
    state.db = Database(settings.db_path)
    state.engines = engines or build_engines(settings)
    state.catalogue = CatalogueIndex(state.db, state.engines)
    state.search = SearchService(state.db, state.engines, state.catalogue)
    state.metrics, state.limiter = Metrics(), security.RateLimiter()

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    for part in (customer, staff, admin, api, health):
        app.include_router(part.router)
    app.add_exception_handler(HTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _bad_form)
    app.middleware("http")(_guard)
    hosts = [h.strip() for h in settings.allowed_hosts.split(",") if h.strip()]
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)
    return app


@asynccontextmanager
async def _lifespan(app):
    state = app.state
    start_logging(state.settings)
    state.db.migrate()
    log.info("start %s %s on port %s", state.settings.env, __version__, state.settings.port)
    threading.Thread(target=_warm_up, args=(state,), name="warm-up", daemon=True).start()
    state.watchdog = Watchdog(state)
    state.watchdog.start()
    yield
    state.watchdog.stop()
    log.info("stop")


def _warm_up(state):
    """Load the models before the first customer comes, so the first search is as fast as the others."""
    try:
        state.engines.warm_up()
        state.catalogue.prepare()
        log.info("models ready after %.0f s", state.metrics.uptime())
    except Exception:
        log.exception("a model could not be loaded")


# ---------------------------------------------------------------- around every request
def _refuse_early(request):
    """(status, reason) for requests we do not even read, else None."""
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        if not security.same_origin(request.headers, request.headers.get("host", "")):
            return 403, "cross-site form"
        limit = (request.app.state.settings.max_upload_mb + 1) * 1024 * 1024
        length = request.headers.get("content-length", "0")
        if length.isdigit() and int(length) > limit:
            return 413, "body too big"
    return None


async def _guard(request: Request, call_next):
    """Request id, early refusals, safe headers, timing, log line, and a friendly page for a crash."""
    start = time.perf_counter()
    request.state.request_id = secrets.token_hex(6)
    refused = _refuse_early(request)
    try:
        response = error_response(request, *refused) if refused else await call_next(request)
    except Exception:
        log.exception("error in %s %s", request.method, request.url.path,
                      extra={"request_id": request.state.request_id})
        response = error_response(request, 500)
    seconds = time.perf_counter() - start
    for name, value in security.HEADERS.items():
        response.headers.setdefault(name, value)
    response.headers["X-Request-ID"] = request.state.request_id
    route = getattr(request.scope.get("route"), "name", None) or "other"
    request.app.state.metrics.observe(route, response.status_code, seconds)
    if route != "static":
        log.info("request", extra={"request_id": request.state.request_id, "method": request.method,
                                   "path": request.url.path, "status": response.status_code,
                                   "ms": round(1000 * seconds)})
    return response


def error_response(request, status, reason="", headers=None):
    """JSON for the API, plain text for the health checks, a page with a way back for people."""
    title, text = ERROR_TEXT.get(status, ERROR_TEXT[500 if status >= 500 else 400])
    path = request.url.path
    if path.startswith("/api/"):
        return JSONResponse({"error": title, "detail": reason or text}, status, headers=headers)
    if path in ("/healthz", "/readyz", "/metrics"):
        return PlainTextResponse(reason or title, status, headers=headers)
    try:
        page = render(request, "error.html", status_code=status, title=title, text=text, reason=reason, status=status)
    except Exception:                                          # for example: the database itself is gone
        log.exception("the error page could not be made")
        page = PlainTextResponse(f"{title}. {text}", status)
    for name, value in (headers or {}).items():
        page.headers[name] = value
    return page


async def _http_error(request, exc):
    reason = exc.detail if isinstance(exc.detail, str) and exc.detail not in ("Not Found", "Method Not Allowed") else ""
    return error_response(request, exc.status_code, reason, getattr(exc, "headers", None))


async def _bad_form(request, exc):
    first = exc.errors()[0]
    where = ".".join(str(x) for x in first.get("loc", ())[1:])
    return error_response(request, 400, f"{where}: {first.get('msg', 'not valid')}" if where else "")
