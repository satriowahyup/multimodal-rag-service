"""Shared FastAPI dependency injectors for storage, ingestion, and RAG services."""

from __future__ import annotations

from fastapi import Request

from multimodal_rag_service.ingestion.pipeline import IngestionDispatcher
from multimodal_rag_service.storage.base import StorageBackend


def get_storage(request: Request) -> StorageBackend:
    """Return the active StorageBackend from FastAPI application state."""
    return request.app.state.storage


def get_ingestion_dispatcher(request: Request) -> IngestionDispatcher:
    """Return the active bounded IngestionDispatcher from FastAPI application state."""
    return request.app.state.ingestion_dispatcher
