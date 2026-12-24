"""Near-duplicate removal with MinHash + LSH (SRS FR-DATA-3).

Keep order: protected samples first, then `(source, id)`. A sample is compared only with samples already kept; LSH
candidate pairs are re-checked with exact Jaccard on 5-character shingles.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from mixlens.data.schema import Record

_P = np.uint64(4294967311)          # prime > 2^32
_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", text.lower()).strip()


def shingles(text: str, k: int = 5) -> set[str]:
    t = _norm(text)
    if len(t) <= k:
        return {t}
    return {t[i:i + k] for i in range(len(t) - k + 1)}


def jaccard(a: str, b: str, k: int = 5) -> float:
    sa, sb = shingles(a, k), shingles(b, k)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def _hash32(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "little")


def _perms(num_perm: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2**31, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, 2**31, size=num_perm, dtype=np.uint64)
    return a, b


def _signature(sh: set[str], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x = np.fromiter((_hash32(s) for s in sh), dtype=np.uint64, count=len(sh))
    return ((np.outer(a, x) + b[:, None]) % _P).min(axis=1)


def minhash_signatures(texts: Sequence[str], k: int = 5, num_perm: int = 128, seed: int = 2027) -> np.ndarray:
    a, b = _perms(num_perm, seed)
    return np.stack([_signature(shingles(t, k), a, b) for t in texts]) if texts else np.zeros((0, num_perm), np.uint64)


@dataclass
class DedupResult:
    keep: list[Record]
    dropped: list[tuple[str, str, float]] = field(default_factory=list)   # (dropped, kept, Jaccard)
    conflicts: list[dict] = field(default_factory=list)


def near_duplicates(records: Sequence[Record], threshold: float = 0.8, protected: set[str] | None = None,
                    k: int = 5, num_perm: int = 128, bands: int = 32, seed: int = 2027) -> DedupResult:
    protected = protected or set()
    rows = num_perm // bands
    order = sorted(records, key=lambda r: (r.id not in protected, r.source, r.id))
    a, b = _perms(num_perm, seed)
    buckets: dict[tuple[int, bytes], list[int]] = {}
    kept: list[Record] = []
    kept_sh: list[set[str]] = []
    res = DedupResult(keep=kept)
    for r in order:
        sh = shingles(r.text, k)
        sig = _signature(sh, a, b)
        keys = [(i, sig[i * rows:(i + 1) * rows].tobytes()) for i in range(bands)]
        cands = sorted({j for key in keys for j in buckets.get(key, ())})
        match = None
        for j in cands:
            o = kept_sh[j]
            jac = len(sh & o) / len(sh | o) if sh | o else 1.0
            if jac >= threshold:
                match = (j, jac)
                break
        if match is None:
            idx = len(kept)
            kept.append(r)
            kept_sh.append(sh)
            for key in keys:
                buckets.setdefault(key, []).append(idx)
            continue
        k_rec, jac = kept[match[0]], round(match[1], 4)
        res.dropped.append((r.id, k_rec.id, jac))
        if r.label is not None and k_rec.label is not None and r.label != k_rec.label:
            res.conflicts.append({"kept": k_rec.id, "dropped": r.id, "kept_label": k_rec.label,
                                  "dropped_label": r.label, "jaccard": jac})
    return res
