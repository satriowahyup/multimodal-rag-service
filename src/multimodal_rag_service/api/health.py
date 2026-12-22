"""Public dependency health endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from multimodal_rag_service import __version__
from multimodal_rag_service.logging import get_logger

router = APIRouter()
logger = get_logger(__name__)


@router.get("/health", tags=["health"])
async def health(request: Request) -> JSONResponse:
    """Report API health only when PostgreSQL, pgvector, and storage are available."""
    checks = {"database": "unavailable", "pgvector": "unavailable", "storage": "unavailable"}
    engine = request.app.state.engine
    storage = request.app.state.storage

    try:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
            checks["database"] = "ok"
            extension_installed = await connection.scalar(
                text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
            )
            checks["pgvector"] = "ok" if extension_installed else "missing"
    except SQLAlchemyError:
        logger.warning("health_database_check_failed", exc_info=True)
        checks["database"] = "unhealthy"

    try:
        await storage.health_check()
        checks["storage"] = "ok"
    except OSError:
        logger.warning("health_storage_check_failed", exc_info=True)
        checks["storage"] = "unhealthy"

    healthy = all(value == "ok" for value in checks.values())
    settings = getattr(request.app.state, "settings", None)
    payload: dict[str, object] = {
        "status": "ok" if healthy else "unhealthy",
        "version": __version__,
        "checks": checks,
    }
    if settings is not None:
        payload["active_config"] = settings.active_config_summary()
    return JSONResponse(status_code=200 if healthy else 503, content=payload)
