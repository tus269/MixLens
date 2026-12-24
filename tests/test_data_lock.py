import json

import pytest

from mixlens.data.lock import TestLockError, canonical_hash, hash_file, latest_lock, record_lock, verify_test

ROWS = [{"id": "b", "text": "ship nhanh", "label": "positive", "mix": {"cmi": 50}},
        {"id": "a", "text": "đẹp quá", "label": "positive"}]


def _write(p, rows, nl="\n"):
    p.write_bytes("".join(json.dumps(r, ensure_ascii=False) + nl for r in rows).encode("utf-8"))


def test_hash_ignores_order_newlines_and_extra_fields(tmp_path):
    h = canonical_hash(ROWS)
    assert h == canonical_hash(list(reversed(ROWS)))
    assert h == canonical_hash([{k: v for k, v in r.items() if k != "mix"} for r in ROWS])
    p1, p2 = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write(p1, ROWS, "\n")
    _write(p2, list(reversed(ROWS)), "\r\n")
    assert hash_file(p1) == hash_file(p2) == h


def test_hash_changes_on_text_or_label():
    h = canonical_hash(ROWS)
    assert canonical_hash([ROWS[0], {**ROWS[1], "text": "đẹp quá!"}]) != h
    assert canonical_hash([ROWS[0], {**ROWS[1], "label": "neutral"}]) != h


def _log(tmp_path):
    p = tmp_path / "log.md"
    p.write_text("# log\n\n## Deviations\n- x\n\n## Results\n- y\n", encoding="utf-8")
    return p


def test_record_and_latest(tmp_path):
    log = _log(tmp_path)
    assert latest_lock(log) is None
    record_lock(log, "a" * 64, 2)
    record_lock(log, "b" * 64, 3)
    assert latest_lock(log) == "b" * 64
    assert "test_sha256=" + "a" * 64 in log.read_text(encoding="utf-8").split("## Results")[1]


def test_verify_raises_on_mismatch_and_logs_access(tmp_path):
    log, test, acc = _log(tmp_path), tmp_path / "test.jsonl", tmp_path / "results" / "test_access.log"
    _write(test, ROWS)
    with pytest.raises(TestLockError):
        verify_test(test, log, acc, purpose="eval")          # not locked
    record_lock(log, hash_file(test), 2)
    verify_test(test, log, acc, purpose="final eval")
    assert "final eval" in acc.read_text(encoding="utf-8")
    _write(test, [ROWS[0], {**ROWS[1], "label": "negative"}])
    with pytest.raises(TestLockError):
        verify_test(test, log, acc, purpose="eval")
    assert acc.read_text(encoding="utf-8").count("\n") == 1   # a failed attempt is not logged as an access
