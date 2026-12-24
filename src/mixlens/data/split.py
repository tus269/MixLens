"""Split by strata of domain × CMI bin, with constraints (SRS FR-DATA-4, FR-DATA-5).

Constraints (log 2026-12-03):
- `force_dev`: LLM pilot IDs, always in dev.
- `not_test`: LID gold IDs, never in test.
- `eval_only` sources (VietMix) go to dev/test only; the rest is `unused`.
- `prefer_eval`: samples that already have human labels are drawn into dev/test first within their cell (D6).
Dev and test have the same CMI bin shares (D1); within a bin, domains get equal shares (D2).
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field

from mixlens.data.schema import CMI_BINS, cmi_bin

MERGED_BINS = ("0", "0-10", "10-20", ">20")
HIGH = 20.0


@dataclass(frozen=True)
class SplitItem:
    id: str
    source: str
    domain: str
    role: str          # labelled | self_collected | eval_only
    cmi: float


@dataclass
class SplitConfig:
    seed: int = 2027
    test_size: int = 1200
    dev_size: int = 1500
    bin_shares: dict[str, float] = field(default_factory=lambda: {"0": .25, "0-10": .25, "10-20": .20,
                                                                  "20-30": .15, ">30": .15})
    force_dev: set[str] = field(default_factory=set)
    not_test: set[str] = field(default_factory=set)
    prefer_eval: set[str] = field(default_factory=set)
    self_collected_train_cmi0_ratio: float = 1.0
    min_high_test: int = 300


@dataclass
class Assignment:
    split: dict[str, str]
    bins: dict[str, str]
    quota_table: list[dict]
    shortfalls: list[dict]
    merged_bins: bool
    n_high_test: int


def largest_remainder(total: int, shares: dict[str, float]) -> dict[str, int]:
    s = sum(shares.values())
    raw = {k: total * v / s for k, v in shares.items()}
    out = {k: int(v) for k, v in raw.items()}
    order = sorted(shares, key=lambda k: (-(raw[k] - out[k]), list(shares).index(k)))
    for k in order[: total - sum(out.values())]:
        out[k] += 1
    return out


def allocate_equal(available: dict[str, int], q: int) -> dict[str, int]:
    """Split q evenly over domains; when a domain runs short, the remainder moves to the others (water-filling)."""
    out, remaining = {}, q
    ds = sorted(available, key=lambda d: (available[d], d))
    for i, d in enumerate(ds):
        n_left = len(ds) - i
        share = -(-remaining // n_left)
        out[d] = min(available[d], share)
        remaining -= out[d]
    return {d: out[d] for d in sorted(out)}


def _bin(cmi: float, merged: bool) -> str:
    b = cmi_bin(cmi)
    return ">20" if merged and b in ("20-30", ">30") else b


def _shares(cfg: SplitConfig, merged: bool) -> dict[str, float]:
    if not merged:
        return dict(cfg.bin_shares)
    s = {b: cfg.bin_shares[b] for b in ("0", "0-10", "10-20")}
    s[">20"] = cfg.bin_shares["20-30"] + cfg.bin_shares[">30"]
    return s


def _run(pool: list[SplitItem], cfg: SplitConfig, merged: bool) -> Assignment:
    rng = random.Random(cfg.seed)
    bins = {p.id: _bin(p.cmi, merged) for p in pool}
    split: dict[str, str] = {}
    for p in pool:
        if p.id in cfg.force_dev:
            split[p.id] = "dev"
    quota_table, shortfalls = [], []
    shares = _shares(cfg, merged)
    for name, size in (("test", cfg.test_size), ("dev", cfg.dev_size)):
        bin_q = largest_remainder(size, shares)
        for b in shares:
            q = bin_q[b]
            if name == "dev":
                q = max(0, q - sum(1 for i, s in split.items() if s == "dev" and bins[i] == b))
            cells: dict[str, list[SplitItem]] = defaultdict(list)
            for p in pool:
                if bins[p.id] != b or p.id in split:
                    continue
                if name == "test" and (p.id in cfg.not_test or p.id in cfg.force_dev):
                    continue
                cells[p.domain].append(p)
            alloc = allocate_equal({d: len(v) for d, v in cells.items()}, q)
            for d in sorted(alloc):
                cands = sorted(cells[d], key=lambda p: p.id)
                pref = [p for p in cands if p.id in cfg.prefer_eval]
                rest = [p for p in cands if p.id not in cfg.prefer_eval]
                k = alloc[d]
                take = rng.sample(pref, min(k, len(pref)))
                take += rng.sample(rest, k - len(take))
                for p in take:
                    split[p.id] = name
                quota_table.append({"split": name, "bin": b, "domain": d, "taken": k, "available": len(cands)})
            got = sum(alloc.values())
            if got < q:
                shortfalls.append({"split": name, "bin": b, "quota": q, "taken": got})
    # the rest
    sc_by_src: dict[str, list[SplitItem]] = defaultdict(list)
    for p in pool:
        if p.id in split:
            continue
        if p.role == "labelled":
            split[p.id] = "train"
        elif p.role == "eval_only":
            split[p.id] = "unused"
        else:
            sc_by_src[p.source].append(p)
    for src in sorted(sc_by_src):
        items = sorted(sc_by_src[src], key=lambda p: p.id)
        pos = [p for p in items if p.cmi > 0]
        zero = [p for p in items if p.cmi <= 0]
        k0 = min(len(zero), round(cfg.self_collected_train_cmi0_ratio * len(pos)))
        chosen = {p.id for p in rng.sample(zero, k0)}
        for p in pos:
            split[p.id] = "train"
        for p in zero:
            split[p.id] = "train" if p.id in chosen else "unused"
    cmi = {p.id: p.cmi for p in pool}
    n_high = sum(1 for i, s in split.items() if s == "test" and cmi[i] > HIGH)
    return Assignment(split, bins, quota_table, shortfalls, merged, n_high)


def assign(pool: list[SplitItem], cfg: SplitConfig) -> Assignment:
    a = _run(pool, cfg, merged=False)
    if a.n_high_test < cfg.min_high_test:
        a = _run(pool, cfg, merged=True)
    return a
