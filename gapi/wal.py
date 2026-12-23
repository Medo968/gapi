"""Phase 2 task 4 - local WAL.

Per-UTC-hour append-only JSONL of raw submitted answers, fsynced per write.
A sidecar uploads closed (previous-hour) files to a StorageBackend and renames
them *.uploaded. replay_into_store() pushes any unuploaded WAL file back into a
SubmissionStore after a crash.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from .schema import Submission

logger = logging.getLogger("gapi.wal")


def _bucket_from_path(p: Path) -> str:
    stem = p.name[len("wal-"):]
    if stem.endswith(".jsonl"):
        stem = stem[:-len(".jsonl")]
    return stem


def _current_bucket() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d%H")


def current_bucket() -> str:
    """Public alias for the current UTC hour bucket YYYYMMDDHH."""
    return _current_bucket()


def _fsync_dir(dir_path: Path) -> None:
    if not hasattr(os, "O_DIRECTORY"):
        return
    try:
        fd = os.open(str(dir_path), os.O_RDONLY | os.O_DIRECTORY)
    except OSError as exc:
        logger.warning("Failed to open WAL directory for fsync (%s): %s", dir_path, exc)
        return
    try:
        os.fsync(fd)
    except OSError as exc:
        logger.warning("Failed to fsync WAL directory (%s): %s", dir_path, exc)
    finally:
        os.close(fd)


def _format_wal_line(item: dict) -> str:
    row = {
        "submission_id": item["submission_id"],
        "student_id": item["student_id"],
        "question_id": item["question_id"],
        "answer": item["answer"],
        "tenant_id": item.get("tenant_id", "default"),
        "content_hash": item.get("content_hash"),
    }
    if item.get("day") is not None:
        row["day"] = item["day"]
    return json.dumps(row, ensure_ascii=False) + "\n"


def append_submissions(root, items, *, hour_bucket: str | None = None) -> Path:
    """Append multiple submission dicts to the WAL file for the given hour bucket."""
    wal_root = Path(root)
    bucket = hour_bucket or _current_bucket()
    wal_path = wal_root / f"wal-{bucket}.jsonl"
    items_list = list(items)
    if not items_list:
        return wal_path

    wal_root.mkdir(parents=True, exist_ok=True)
    existed_before = wal_path.exists()
    payload = "".join(_format_wal_line(item) for item in items_list)

    with wal_path.open("a", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())

    if not existed_before:
        _fsync_dir(wal_root)

    return wal_path


def append_submission(root, submission, *, hour_bucket: str | None = None,
                      tenant_id: str = "default", content_hash: str | None = None,
                      day: str | None = None) -> Path:
    """Append one submission to the WAL file for the given hour bucket.

    Creates the directory if needed. fsync after every write so a crash does
    not lose accepted bytes. Returns the path written to.
    """
    item = {
        "submission_id": submission.submission_id,
        "student_id": submission.student_id,
        "question_id": submission.question_id,
        "answer": submission.answer,
        "tenant_id": tenant_id,
        "content_hash": content_hash,
    }
    if day is not None:
        item["day"] = day
    return append_submissions(root, [item], hour_bucket=hour_bucket)


def read_wal_file(path) -> list[Submission]:
    out: list[Submission] = []
    for line in Path(path).read_text("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out.append(Submission(
            submission_id=row["submission_id"],
            student_id=row["student_id"],
            question_id=row["question_id"],
            answer=row["answer"],
        ))
    return out


def list_pending_wal_files(root) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    return sorted(p for p in root.glob("wal-*.jsonl") if p.is_file())


def replay_into_store(root, store) -> int:
    """Push every unuploaded WAL file back into the store. Returns the count
    of newly accepted submissions. New WAL lines carry tenant_id/content_hash
    (and day for tenant auth) and use enqueue_many_checked with tenant limits
    in file order; old lines without tenant_id fall back to enqueue."""
    n = 0
    has_many = hasattr(store, "enqueue_many_checked")
    has_get_tenant = hasattr(store, "get_tenant")
    tenant_limits: dict[str, tuple[int | None, int | None]] = {}

    def _limits_for(tid: str) -> tuple[int | None, int | None]:
        if tid not in tenant_limits:
            tenant = store.get_tenant(tid) if has_get_tenant else None
            if tenant is not None:
                tenant_limits[tid] = (tenant.daily_answer_limit, tenant.daily_char_limit)
            else:
                tenant_limits[tid] = (None, None)
        return tenant_limits[tid]

    batch: list[tuple] = []

    def _flush_batch() -> None:
        nonlocal n, batch
        if not batch:
            return
        statuses = store.enqueue_many_checked(batch)
        n += sum(1 for s in statuses if s == "accepted")
        batch = []

    for path in list_pending_wal_files(root):
        for line in Path(path).read_text("utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            sub = Submission(
                submission_id=row["submission_id"],
                student_id=row["student_id"],
                question_id=row["question_id"],
                answer=row["answer"],
            )
            if "tenant_id" in row and has_many:
                tid = row["tenant_id"]
                max_answers, max_chars = _limits_for(tid)
                batch.append((
                    sub,
                    tid,
                    row.get("content_hash"),
                    row.get("day"),
                    len(sub.answer),
                    max_answers,
                    max_chars,
                ))
            elif "tenant_id" in row and hasattr(store, "enqueue_checked"):
                _flush_batch()
                status = store.enqueue_checked(
                    sub, tenant_id=row["tenant_id"], content_hash=row.get("content_hash")
                )
                if status == "accepted":
                    n += 1
            else:
                _flush_batch()
                if store.enqueue(sub):
                    n += 1
    _flush_batch()
    return n


def upload_loop(root, backend, *, interval_s, now_bucket_fn, sleep=time.sleep, iterations=None):
    """Repeating uploader: every interval_s, calls upload_closed_files.

    Per-iteration exceptions are logged and swallowed so a transient backend
    error does not kill the loop; the next iteration retries. iterations=None
    runs forever (production); iterations=N runs N rounds and returns (tests).
    """
    from .storage import upload_closed_files

    done = 0
    while True:
        try:
            upload_closed_files(root, backend, now_bucket=now_bucket_fn())
        except Exception:
            logger.exception("upload_closed_files failed; continuing")
        done += 1
        if iterations is not None and done >= iterations:
            return
        sleep(interval_s)


def replay_on_startup(wal_root, store) -> int:
    """Replay any unuploaded WAL files into the store.

    Called by api.__main__.build_app after open_store, before accepting traffic.
    Returns the number of newly enqueued submissions. None wal_root -> 0.
    """
    if wal_root is None:
        return 0
    return replay_into_store(wal_root, store)
