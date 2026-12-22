"""FastAPI application factory and runtime lifecycle."""

from __future__ import annotations

import re
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncEngine
from starlette.exceptions import HTTPException as StarletteHTTPException

from multimodal_rag_service.api.assets import router as assets_router
from multimodal_rag_service.api.documents import router as documents_router
from multimodal_rag_service.api.health import router as health_router
from multimodal_rag_service.api.query import router as query_router
from multimodal_rag_service.config import Settings, get_settings
from multimodal_rag_service.db.session import create_database_engine, create_session_factory
from multimodal_rag_service.exceptions import ServiceError
from multimodal_rag_service.ingestion.pipeline import IngestionDispatcher, IngestionPipeline
from multimodal_rag_service.logging import (
    bind_request_context,
    configure_logging,
    get_logger,
    reset_request_context,
)
from multimodal_rag_service.providers.base import BaseEmbeddingProvider, BaseLLMProvider
from multimodal_rag_service.storage.base import StorageBackend
from multimodal_rag_service.storage.local import LocalStorageBackend

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
logger = get_logger(__name__)


def _request_id(request: Request) -> str:
    supplied = request.headers.get("X-Request-ID", "")
    return supplied if _REQUEST_ID_PATTERN.fullmatch(supplied) else str(uuid.uuid4())


def _error_payload(
    request: Request,
    *,
    code: str,
    message: str,
    details: Any = None,
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if details is not None:
        error["details"] = details
    return {"error": error, "request_id": getattr(request.state, "request_id", None)}


def create_app(
    settings: Settings | None = None,
    *,
    engine: AsyncEngine | None = None,
    storage: StorageBackend | None = None,
    caption_llm_factory: Callable[[], BaseLLMProvider] | None = None,
    embedder_factory: Callable[[], BaseEmbeddingProvider] | None = None,
    llm_factory: Callable[[str | None, str | None], BaseLLMProvider] | None = None,
) -> FastAPI:
    """Create an app with independently injectable settings, storage, DB, and AI providers."""
    app_settings = settings or get_settings()
    provided_engine = engine
    provided_storage = storage

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(log_level=app_settings.log_level, log_format=app_settings.log_format)
        active_engine = provided_engine or create_database_engine(app_settings)
        session_factory = create_session_factory(active_engine)
        active_storage = provided_storage or LocalStorageBackend(app_settings.storage_local_root)

        pipeline = IngestionPipeline(
            settings=app_settings,
            session_factory=session_factory,
            storage=active_storage,
            caption_llm_factory=caption_llm_factory,
            embedder_factory=embedder_factory,
        )
        dispatcher = IngestionDispatcher(
            pipeline,
            max_concurrency=app_settings.ingestion_max_concurrency,
        )

        app.state.engine = active_engine
        app.state.session_factory = session_factory
        app.state.storage = active_storage
        app.state.ingestion_pipeline = pipeline
        app.state.ingestion_dispatcher = dispatcher
        app.state.embedder_factory = embedder_factory
        app.state.llm_factory = llm_factory
        try:
            yield
        finally:
            await dispatcher.shutdown()
            if provided_engine is None:
                await active_engine.dispose()

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        debug=app_settings.debug,
        lifespan=lifespan,
    )
    app.state.settings = app_settings

    if app_settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(app_settings.cors_origins),
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=["X-Request-ID", "ETag"],
        )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next: Any) -> Any:
        request_id = _request_id(request)
        request.state.request_id = request_id
        tokens = bind_request_context(request_id=request_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            reset_request_context(tokens)

    @app.exception_handler(ServiceError)
    async def service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
        logger.info("request_failed", error_code=exc.code, status_code=exc.status_code)
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(
                request,
                code=exc.code,
                message=exc.message,
                details=exc.details,
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        details = exc.detail if isinstance(exc.detail, (dict, list)) else None
        message = exc.detail if isinstance(exc.detail, str) else "Request failed."
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(
                request,
                code="http_error",
                message=message,
                details=details,
            ),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details = [
            {"location": list(error["loc"]), "message": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content=_error_payload(
                request,
                code="validation_error",
                message="Request validation failed.",
                details=details,
            ),
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_request_error", error_type=type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content=_error_payload(
                request,
                code="internal_server_error",
                message="An unexpected server error occurred.",
            ),
        )

    app.include_router(health_router)
    app.include_router(documents_router)
    app.include_router(assets_router)
    app.include_router(query_router)
    return app


app = create_app()
