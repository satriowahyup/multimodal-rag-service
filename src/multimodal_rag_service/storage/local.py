"""Filesystem storage with validated relative keys and atomic writes."""

from __future__ import annotations

import asyncio
import os
import re
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath

from multimodal_rag_service.storage.base import StorageBackend

_TENANT_COMPONENT = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_KEY_COMPONENT = re.compile(r"^[A-Za-z0-9._-]{1,255}$")


def build_tenant_storage_key(
    tenant_id: str,
    category: str,
    object_id: str,
    filename: str | None = None,
) -> str:
    """Build a portable key that keeps objects grouped under their tenant."""
    if not _TENANT_COMPONENT.fullmatch(tenant_id):
        raise ValueError("tenant_id must contain only letters, digits, underscores, or hyphens.")
    if not _KEY_COMPONENT.fullmatch(category) or category in {".", ".."}:
        raise ValueError("category must be a single safe path component.")
    if not _KEY_COMPONENT.fullmatch(object_id) or object_id in {".", ".."}:
        raise ValueError("object_id must be a single safe path component.")
    parts = ["tenants", tenant_id, category, object_id]
    if filename is not None:
        safe_filename = Path(filename).name
        if not _KEY_COMPONENT.fullmatch(safe_filename) or safe_filename in {".", ".."}:
            raise ValueError("filename must be a single safe path component.")
        parts.append(safe_filename)
    return str(PurePosixPath(*parts))


class LocalStorageBackend(StorageBackend):
    """Store objects beneath a fixed root directory without accepting traversal keys."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()

    def _resolve_key(self, key: str) -> Path:
        if not key or "\x00" in key or "\\" in key:
            raise ValueError("Storage keys must be non-empty POSIX relative paths.")
        if key.startswith("/") or PureWindowsPath(key).drive:
            raise ValueError("Absolute storage keys are not allowed.")
        components = key.split("/")
        if any(part in {"", ".", ".."} for part in components):
            raise ValueError("Storage keys cannot contain empty or traversal components.")

        candidate = (self.root / Path(*components)).resolve()
        if not candidate.is_relative_to(self.root):
            raise ValueError("Storage key resolves outside the configured storage root.")
        return candidate

    async def put(self, key: str, data: bytes) -> None:
        """Atomically write bytes using a temporary file in the destination directory."""
        target = self._resolve_key(key)
        await asyncio.to_thread(self._put_sync, target, data)

    @staticmethod
    def _put_sync(target: Path, data: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(data)
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_path, target)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    async def get(self, key: str) -> bytes:
        """Read an object, propagating missing-file and filesystem errors."""
        target = self._resolve_key(key)
        return await asyncio.to_thread(target.read_bytes)

    async def delete(self, key: str) -> None:
        """Delete an object if it exists."""
        target = self._resolve_key(key)
        await asyncio.to_thread(target.unlink, missing_ok=True)

    async def health_check(self) -> None:
        """Confirm the storage root is writable without leaving a probe file."""
        await asyncio.to_thread(self._health_check_sync)

    def _health_check_sync(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.root, delete=True):
            pass
