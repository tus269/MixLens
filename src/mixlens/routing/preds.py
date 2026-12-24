"""Predictions in the SRS §4.3 schema (`results/preds/*.jsonl`). Prediction files hold no text."""
from __future__ import annotations

import json
import pathlib
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from mixlens.data.schema import LABELS

LABEL_INDEX = {l: i for i, l in enumerate(LABELS)}


@dataclass
class Pred:
    id: str
    model: str
    seed: int | None
    pred: str | None
    probs: list[float] | None = None
    mc_probs: list[list[float]] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None


_FIELDS = set(Pred.__dataclass_fields__)


def _check(p: Pred) -> None:
    if p.pred is not None and p.pred not in LABELS:
        raise ValueError(f"{p.id}: unknown label {p.pred!r}")
    if p.probs is not None and len(p.probs) != len(LABELS):
        raise ValueError(f"{p.id}: probs must have {len(LABELS)} elements in the order {LABELS}")
    if p.mc_probs is not None and any(len(row) != len(LABELS) for row in p.mc_probs):
        raise ValueError(f"{p.id}: mc_probs has the wrong shape")


def read_preds(path: pathlib.Path) -> dict[str, Pred]:
    out: dict[str, Pred] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            p = Pred(**{k: v for k, v in raw.items() if k in _FIELDS})
            _check(p)
            if p.id in out:
                raise ValueError(f"{path}: duplicate id {p.id}")
            out[p.id] = p
    return out


def write_preds(path: pathlib.Path, preds: Iterable[Pred]) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(preds, key=lambda p: p.id)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for p in rows:
            _check(p)
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


def read_gold(path: pathlib.Path) -> dict[str, str]:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r["label"] for r in (json.loads(x) for x in f if x.strip())}


def align(ids: Sequence[str], preds: Mapping[str, Pred]) -> list[Pred]:
    missing = [i for i in ids if i not in preds]
    if missing:
        raise KeyError(f"Missing predictions for {len(missing)} ids, for example {missing[:3]}")
    return [preds[i] for i in ids]


def probs_matrix(rows: Sequence[Pred]) -> np.ndarray:
    return np.asarray([r.probs for r in rows], dtype=float)


def correct(rows: Sequence[Pred], gold: Sequence[str]) -> np.ndarray:
    """Right/wrong per sample; `pred=None` (unparseable output) counts as wrong."""
    return np.asarray([r.pred is not None and r.pred == g for r, g in zip(rows, gold)], dtype=bool)
