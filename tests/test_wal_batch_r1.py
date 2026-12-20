import os
import json
import pytest
from gapi.store import InMemorySubmissionStore
from gapi.wal import (
    append_submission,
    append_submissions,
    list_pending_wal_files,
    read_wal_file,
    replay_into_store,
)


def _item(sub_id: str, answer: str = "sample answer") -> dict:
    return {
        "submission_id": sub_id,
        "student_id": f"STU_{sub_id}",
        "question_id": "Q1",
        "answer": answer,
        "tenant_id": "tenant_alpha",
        "content_hash": f"hash_{sub_id}",
    }


@pytest.mark.synthetic
def test_r1_roundtrip_arabic_and_schema_parity(tmp_path):
    wal_root = tmp_path / "wal"
    bucket = "2026-12-20T16"

    p_batch = append_submissions(
        wal_root,
        [
            _item("B1", "إجابة تجريبية باللغة العربية"),
            _item("B2", "Second answer"),
        ],
        hour_bucket=bucket,
    )
    assert p_batch.name == f"wal-{bucket}.jsonl"
    assert p_batch in list_pending_wal_files(wal_root)

    raw_rows = [json.loads(line) for line in p_batch.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(raw_rows) == 2
    assert raw_rows[0]["tenant_id"] == "tenant_alpha"
    assert raw_rows[0]["content_hash"] == "hash_B1"
    assert raw_rows[0]["answer"] == "إجابة تجريبية باللغة العربية"

    subs = read_wal_file(p_batch)
    assert [s.submission_id for s in subs] == ["B1", "B2"]
    assert subs[0].answer == "إجابة تجريبية باللغة العربية"

    store = InMemorySubmissionStore()
    replayed = replay_into_store(wal_root, store)
    assert replayed == 2

    single_root = tmp_path / "single_wal"
    p_single = append_submission(single_root, subs[0], hour_bucket=bucket, tenant_id="tenant_alpha", content_hash="hash_B1")
    batch_keys = set(raw_rows[0].keys())
    single_keys = set(json.loads(p_single.read_text(encoding="utf-8").splitlines()[0]).keys())
    assert batch_keys == single_keys


@pytest.mark.synthetic
def test_r1_fsync_counts_and_empty_items(tmp_path, monkeypatch):
    wal_root = tmp_path / "wal"
    bucket = "2026-12-20T16"

    empty_path = append_submissions(wal_root, [], hour_bucket=bucket)
    assert not empty_path.exists()

    file_fsyncs = []
    dir_fsyncs = []
    orig_fsync = os.fsync
    orig_open = os.open

    def fake_open(path, flags, mode=0o777):
        fd = orig_open(path, flags, mode)
        if hasattr(os, "O_DIRECTORY") and (flags & os.O_DIRECTORY):
            dir_fsyncs.append(fd)
        return fd

    def fake_fsync(fd):
        if fd in dir_fsyncs:
            dir_fsyncs.remove(fd)
            dir_fsyncs.append("DIR")
        else:
            file_fsyncs.append(fd)
        return orig_fsync(fd)

    monkeypatch.setattr(os, "open", fake_open)
    monkeypatch.setattr(os, "fsync", fake_fsync)

    items = [_item(f"K{i}") for i in range(10)]
    append_submissions(wal_root, items, hour_bucket=bucket)
    assert len(file_fsyncs) == 1
    first_dir_count = sum(1 for x in dir_fsyncs if x == "DIR")
    if hasattr(os, "O_DIRECTORY"):
        assert first_dir_count == 1

    append_submissions(wal_root, [_item("K10")], hour_bucket=bucket)
    assert len(file_fsyncs) == 2
    second_dir_count = sum(1 for x in dir_fsyncs if x == "DIR")
    assert second_dir_count == first_dir_count
