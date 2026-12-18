"""Phase 2 task 4/18 - object storage adapter.

StorageBackend is the protocol the WAL uploader calls. Strict 4 methods:

    put(key, data)
    get(key) -> bytes            raises KeyError if missing
    list(prefix="") -> [key]     sorted, ignores *.tmp
    exists(key) -> bool

MemoryStorage  in-memory (tests only; bytes vanish on exit)
FileStorage    local directory; put() is atomic (write tmp then os.replace)
               so a crash mid-write never leaves a half-written object
               that looks complete.

A real OCI Object Storage adapter will implement the same four methods ?
drop-in swap via the same upload_loop.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol, runtime_checkable

from .wal import _bucket_from_path, list_pending_wal_files


@runtime_checkable
class StorageBackend(Protocol):
    def put(self, key: str, data: bytes) -> None: ...
    def get(self, key: str) -> bytes: ...
    def list(self, prefix: str = "") -> list[str]: ...
    def exists(self, key: str) -> bool: ...


class MemoryStorage:
    """In-memory StorageBackend for tests."""

    def __init__(self) -> None:
        self._data: dict[str, bytes] = {}

    def put(self, key: str, data: bytes) -> None:
        self._data[key] = data

    def get(self, key: str) -> bytes:
        return self._data[key]  # KeyError if missing

    def exists(self, key: str) -> bool:
        return key in self._data

    def list(self, prefix: str = "") -> list[str]:
        keys = sorted(self._data)
        if prefix:
            keys = [k for k in keys if k.startswith(prefix)]
        return keys


class FileStorage:
    """Durable local-directory StorageBackend.

    put() writes to <path>.tmp then os.replace() to the final path so a crash
    mid-write cannot leave a half-written object visible under the real key.
    list() ignores *.tmp files.
    """

    def __init__(self, root) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key

    def put(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def get(self, key: str) -> bytes:
        path = self._path(key)
        try:
            return path.read_bytes()
        except FileNotFoundError as exc:
            raise KeyError(key) from exc

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def list(self, prefix: str = "") -> list[str]:
        if not self.root.exists():
            return []
        out: list[str] = []
        for p in self.root.rglob("*"):
            if not p.is_file():
                continue
            if p.name.endswith(".tmp"):
                continue
            rel = p.relative_to(self.root).as_posix()
            if prefix and not rel.startswith(prefix):
                continue
            out.append(rel)
        return sorted(out)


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
