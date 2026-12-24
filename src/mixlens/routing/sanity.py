"""Checks on predictions before use (SRS FR-SM-3)."""
from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

from mixlens.routing.metrics import macro_f1
from mixlens.routing.preds import Pred

SUM_TOL = 1e-4
MAX_CLASS_SHARE = 0.9
MIN_DEV_F1 = 0.5


def problems(preds: Sequence[Pred], gold: Sequence[str] | None) -> list[str]:
    """List of errors; empty means pass. With `gold=None` (test files) no F1 is computed."""
    out: list[str] = []
    with_probs = [p for p in preds if p.probs is not None]
    if with_probs:
        m = np.asarray([p.probs for p in with_probs], dtype=float)
        n_nan = int(np.isnan(m).any(axis=1).sum())
        if n_nan:
            out.append(f"{n_nan} rows have NaN in probs")
        ok = ~np.isnan(m).any(axis=1)
        n_sum = int((np.abs(m[ok].sum(axis=1) - 1) > SUM_TOL).sum())
        if n_sum:
            out.append(f"{n_sum} rows have probs whose sum differs from 1 by more than {SUM_TOL}")
    counts = Counter(p.pred for p in preds)
    if preds:
        lab, c = counts.most_common(1)[0]
        if c / len(preds) > MAX_CLASS_SHARE:
            out.append(f"Class {lab!r} makes up {c / len(preds):.0%} of predictions (> 90%)")
    if gold is not None:
        f1 = macro_f1(gold, [p.pred for p in preds])
        if f1 < MIN_DEV_F1:
            out.append(f"Macro-F1 on dev {f1:.3f} < {MIN_DEV_F1}")
    return out
