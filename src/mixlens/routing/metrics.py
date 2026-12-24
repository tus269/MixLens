"""Budget thresholds and routing metrics (SRS FR-RT-4, FR-EV-1).

- On dev (out-of-fold scores): send exactly the k = round(B·n) samples with the highest scores; ties go to the smaller id.
- The threshold for budget B is the score of the k-th sample in that order. On test, samples with score ≥ threshold are
  sent, so the actual share can differ from B; it is always reported.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from sklearn.metrics import f1_score

from mixlens.data.schema import LABELS

REPORT_BUDGETS = (0.1, 0.2, 0.3, 0.5)
APGR_BUDGETS = tuple(round(0.1 * k, 1) for k in range(1, 11))
GRID = tuple(round(0.01 * k, 2) for k in range(101))
CPT_TARGETS = (0.5, 0.8)


_IDX = {l: i for i, l in enumerate(LABELS)}


def macro_f1(gold: Sequence[str], pred: Sequence[str | None]) -> float:
    """Macro-F1 over 3 classes, as sklearn `f1_score(labels=LABELS, average="macro", zero_division=0)`.

    Unparseable output (None) counts as wrong (decision R2). Written in numpy because it is called thousands of times.
    """
    g = np.fromiter((_IDX[x] for x in gold), dtype=int, count=len(gold))
    p = np.fromiter((_IDX.get(x, -1) for x in pred), dtype=int, count=len(pred))
    f1s = []
    for c in range(len(LABELS)):
        tp = int(np.sum((g == c) & (p == c)))
        denom = int(np.sum(g == c)) + int(np.sum(p == c))
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def macro_f1_sklearn(gold: Sequence[str], pred: Sequence[str | None]) -> float:
    pred = [p if p in LABELS else "_invalid" for p in pred]
    return float(f1_score(list(gold), pred, labels=list(LABELS), average="macro", zero_division=0))


def _order(scores: np.ndarray, ids: Sequence[str]) -> np.ndarray:
    """Indices by decreasing score, ties by increasing id."""
    id_rank = np.argsort(np.argsort(np.asarray(ids)))
    return np.lexsort((id_rank, -np.asarray(scores, dtype=float)))


def rank_send(scores: np.ndarray, ids: Sequence[str], B: float) -> np.ndarray:
    k = int(round(B * len(ids)))
    mask = np.zeros(len(ids), dtype=bool)
    mask[_order(scores, ids)[:k]] = True
    return mask


def threshold_for_budget(scores: np.ndarray, ids: Sequence[str], B: float) -> float | None:
    """Threshold from out-of-fold dev scores; None means that no sample is sent."""
    k = int(round(B * len(ids)))
    if k == 0:
        return None
    return float(np.asarray(scores, dtype=float)[_order(scores, ids)[k - 1]])


def apply_threshold(scores: np.ndarray, thr: float | None) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    return np.zeros(len(s), dtype=bool) if thr is None else s >= thr


def route(small: Sequence[str | None], llm: Sequence[str | None], send: np.ndarray) -> list[str | None]:
    return [l if s else m for m, l, s in zip(small, llm, send)]


def pgr(f_router: float, f_small: float, f_llm: float) -> float:
    gap = f_llm - f_small
    return float("nan") if gap == 0 else (f_router - f_small) / gap


def _point(gold, small, llm, send, f_s, f_l, **extra) -> dict:
    f = macro_f1(gold, route(small, llm, send))
    return {**extra, "rate": float(np.mean(send)), "f1": f, "pgr": pgr(f, f_s, f_l)}


def rank_curve(gold, small, llm, scores, ids, budgets: Sequence[float]) -> list[dict]:
    f_s, f_l = macro_f1(gold, small), macro_f1(gold, llm)
    return [_point(gold, small, llm, rank_send(scores, ids, B), f_s, f_l, budget=B) for B in budgets]


def threshold_curve(gold, small, llm, scores, budgets: Sequence[float],
                    thresholds: Sequence[float | None]) -> list[dict]:
    f_s, f_l = macro_f1(gold, small), macro_f1(gold, llm)
    return [_point(gold, small, llm, apply_threshold(scores, t), f_s, f_l, budget=B, threshold=t)
            for B, t in zip(budgets, thresholds)]


def apgr(curve: Sequence[dict]) -> float:
    """Mean PGR over the points of the curve (use with APGR_BUDGETS)."""
    vals = [p["pgr"] for p in curve]
    return float("nan") if any(math.isnan(v) for v in vals) else float(np.mean(vals))


def mean_f1(curve: Sequence[dict]) -> float:
    """Mean F1 over the points of the curve; the criterion for choosing R-conf (deviation 2026-12-20)."""
    return float(np.mean([p["f1"] for p in curve])) if curve else float("nan")


def cpt(curve: Sequence[dict], target: float) -> float | None:
    """Smallest actual share of LLM calls that reaches PGR ≥ target; None if no point does."""
    ok = [p["rate"] for p in curve if not math.isnan(p["pgr"]) and p["pgr"] >= target]
    return min(ok) if ok else None
