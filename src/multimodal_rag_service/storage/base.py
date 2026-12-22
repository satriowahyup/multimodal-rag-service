"""Storage backend contract and tenant-scoped key construction."""

from __future__ import annotations

from abc import ABC, abstractmethod


class StorageBackend(ABC):
    """Async interface for storing uploaded files and extracted assets."""

    @abstractmethod
    async def put(self, key: str, data: bytes) -> None:
        """Persist bytes at a backend-specific key."""

    @abstractmethod
    async def get(self, key: str) -> bytes:
        """Read bytes stored at a key."""

    @abstractmethod
    async def delete(self, key: str) -> None:
        """Delete a key; deleting a missing key is an idempotent no-op."""

    @abstractmethod
    async def health_check(self) -> None:
        """Raise an exception when the backend cannot serve requests."""
