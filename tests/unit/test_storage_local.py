"""Tests for the filesystem storage backend."""

from __future__ import annotations

import pytest

from multimodal_rag_service.storage.local import (
    LocalStorageBackend,
    build_tenant_storage_key,
)


async def test_local_storage_round_trip_and_idempotent_delete(tmp_path) -> None:
    storage = LocalStorageBackend(tmp_path / "objects")
    key = build_tenant_storage_key("tenant-a", "documents", "doc-1", "source.pdf")
    payload = b"sample document bytes"

    await storage.put(key, payload)

    assert await storage.get(key) == payload
    await storage.delete(key)
    await storage.delete(key)
    assert not (tmp_path / "objects" / key).exists()


@pytest.mark.parametrize(
    "key",
    [
        "../outside.txt",
        "tenant-a/../../outside.txt",
        "/absolute/path.txt",
        "C:/absolute/path.txt",
        r"tenant-a\..\outside.txt",
        "tenant-a//empty.txt",
        "tenant-a/./file.txt",
    ],
)
async def test_local_storage_rejects_unsafe_keys(tmp_path, key: str) -> None:
    storage = LocalStorageBackend(tmp_path / "objects")

    with pytest.raises(ValueError, match=r"(?i)storage key"):
        await storage.put(key, b"not written")


async def test_local_storage_rejects_symlink_escape(tmp_path) -> None:
    storage_root = tmp_path / "objects"
    storage_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (storage_root / "linked").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Symlink creation is not permitted on this host: {exc}")
    storage = LocalStorageBackend(storage_root)

    with pytest.raises(ValueError, match="outside"):
        await storage.put("linked/secret.txt", b"nope")


async def test_local_storage_health_check_creates_writable_root(tmp_path) -> None:
    storage_root = tmp_path / "not-created-yet"
    storage = LocalStorageBackend(storage_root)

    await storage.health_check()

    assert storage_root.is_dir()
    assert list(storage_root.iterdir()) == []


def test_tenant_storage_keys_are_tenant_scoped_and_validate_components() -> None:
    assert build_tenant_storage_key("tenant-a", "documents", "doc-1", "input.pdf") == (
        "tenants/tenant-a/documents/doc-1/input.pdf"
    )
    with pytest.raises(ValueError, match="tenant_id"):
        build_tenant_storage_key("../tenant", "documents", "doc-1")
