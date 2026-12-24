"""Lock the test set with a canonical hash (SRS FR-DATA-5, NFR-6).

Hash = SHA-256 of the lines `json.dumps([id, text, label])` sorted by id, joined with LF, encoded in UTF-8.
It does not depend on row order, CRLF/LF or other fields (for example `mix`).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import re
import subprocess
from typing import Iterable

_LOCK_RE = re.compile(r"· lock · .*?test_sha256=([0-9a-f]{64})")


class TestLockError(RuntimeError):
    __test__ = False   # so that pytest does not collect it as a test class


def canonical_hash(rows: Iterable[dict]) -> str:
    lines = sorted((r["id"], json.dumps([r["id"], r["text"], r["label"]], ensure_ascii=False)) for r in rows)
    h = hashlib.sha256()
    for _, line in lines:
        h.update((line + "\n").encode("utf-8"))
    return h.hexdigest()


def _rows(path: pathlib.Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:   # newline=None: CRLF and LF are equivalent
        return [json.loads(x) for x in f if x.strip()]


def hash_file(path: pathlib.Path) -> str:
    return canonical_hash(_rows(path))


def latest_lock(log_path: pathlib.Path) -> str | None:
    found = _LOCK_RE.findall(pathlib.Path(log_path).read_text(encoding="utf-8"))
    return found[-1] if found else None


def record_lock(log_path: pathlib.Path, sha: str, n: int) -> None:
    p = pathlib.Path(log_path)
    s = p.read_text(encoding="utf-8").rstrip("\n")
    s += f"\n- {dt.date.today().isoformat()} · lock · plan=vi-en-codemix-cmi · test_sha256={sha} n={n}\n"
    p.write_text(s, encoding="utf-8", newline="\n")


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def verify_test(test_path: pathlib.Path, log_path: pathlib.Path,
                access_log: pathlib.Path = pathlib.Path("results/test_access.log"), purpose: str = "") -> str:
    """Stop (TestLockError) if the test set is not locked or its hash differs; if it matches, log one access line."""
    want = latest_lock(log_path)
    if want is None:
        raise TestLockError("The test set is not locked: no lock line in the log")
    got = hash_file(test_path)
    if got != want:
        raise TestLockError(f"Test-set hash does not match the log: {got[:12]}… ≠ {want[:12]}…")
    access_log = pathlib.Path(access_log)
    access_log.parent.mkdir(parents=True, exist_ok=True)
    with access_log.open("a", encoding="utf-8", newline="\n") as f:
        f.write(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}\t{purpose}\t{_git_commit()}\t{got}\n")
    return got
