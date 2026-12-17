"""Phase 2 task 4 - object storage adapter.

StorageBackend is the protocol the WAL uploader calls. MemoryStorage is used
for tests; a real OCI Object Storage implementation would implement the same
three methods (put, exists, download).
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from .wal import _bucket_from_path, list_pending_wal_files


@runtime_checkable
class StorageBackend(Protocol):
    def put(self, key: str, data: bytes) -> None: ...
    def exists(self, key: str) -> bool: ...
    def download(self, key: str) -> bytes: ...


class MemoryStorage:
    """In-memory StorageBackend for tests."""

    def __init__(self) -> None:
        self._data: dict[str, bytes] = {}

    def put(self, key: str, data: bytes) -> None:
        self._data[key] = data

    def exists(self, key: str) -> bool:
        return key in self._data

    def download(self, key: str) -> bytes:
        return self._data[key]


def upload_closed_files(root, backend, *, now_bucket: str) -> list[str]:
    """Upload WAL files whose hour bucket is strictly older than now_bucket,
    then rename each to *.uploaded. Returns the list of uploaded keys.

    The file for the current hour (bucket == now_bucket) is left in place -
    it may still be receiving writes.
    """
    root = Path(root)
    uploaded: list[str] = []
    for path in list_pending_wal_files(root):
        bucket = _bucket_from_path(path)
        if bucket >= now_bucket:
            continue
        key = path.name
        data = path.read_bytes()
        backend.put(key, data)
        path.rename(path.with_name(path.name + ".uploaded"))
        uploaded.append(key)
    return uploaded
