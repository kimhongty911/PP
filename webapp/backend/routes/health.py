"""For machines: is it alive, is it ready, how is it doing."""
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from .. import __version__

router = APIRouter(include_in_schema=False)


@router.get("/healthz", name="health")
def alive(request: Request):
    """The program runs and the database answers."""
    return {"status": "ok", "version": __version__, "env": request.app.state.settings.env,
            "database_version": request.app.state.db.version()}


@router.get("/readyz", name="ready")
def ready(request: Request):
    """200 when all models are loaded, else 503 (a load balancer or the deploy step waits for it)."""
    models = request.app.state.engines.ready()
    return JSONResponse({"ready": all(models.values()), "models": models}, 200 if all(models.values()) else 503)


@router.get("/metrics", name="metrics")
def metrics(request: Request):
    """Prometheus format. Only from this computer: the numbers are not for customers."""
    if request.client and request.client.host not in ("127.0.0.1", "::1", "testclient"):
        raise HTTPException(403)
    return PlainTextResponse(request.app.state.metrics.prometheus())
