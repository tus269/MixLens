"""Routers (SRS FR-RT-2, FR-RT-3). A higher score means the sample should go to the LLM.

Every router has `fit(X, y) -> self` and `score(X) -> np.ndarray`, where X is a `Batch` of one (model, seed).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Callable, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mixlens.routing.router_data import SEED, conf_features

RCONF_CANDIDATES = ("B3a", "B3b", "B3c", "B4")
T_GRID = np.geomspace(0.05, 10.0, 200)


@dataclass
class Batch:
    ids: list[str]
    probs: np.ndarray                      # (n, 3) from the small model
    mix: np.ndarray                        # (n, 7) theo router_data.MIX_FEATURES
    n_tokens: np.ndarray
    gold_idx: np.ndarray | None = None     # needed only to fit B4 (dev)
    seed_preds: np.ndarray | None = None   # (n, seeds) label indices, −1 if missing
    mc_probs: np.ndarray | None = None     # (n, passes, 3)
    ext_score: np.ndarray | None = None    # B6 scores read from a file
    oracle: np.ndarray | None = None       # true router label

    def take(self, idx: np.ndarray) -> "Batch":
        idx = np.asarray(idx)
        sub = lambda a: None if a is None else np.asarray(a)[idx]
        return replace(self, ids=[self.ids[i] for i in idx], probs=self.probs[idx], mix=self.mix[idx],
                       n_tokens=self.n_tokens[idx], gold_idx=sub(self.gold_idx), seed_preds=sub(self.seed_preds),
                       mc_probs=sub(self.mc_probs), ext_score=sub(self.ext_score), oracle=sub(self.oracle))


class Router:
    name = "?"

    def fit(self, X: Batch, y) -> "Router":
        return self

    def score(self, X: Batch) -> np.ndarray:
        raise NotImplementedError


class Constant(Router):
    def __init__(self, name: str, value: float):
        self.name, self.value = name, value

    def score(self, X):
        return np.full(len(X.ids), self.value)


class RandomRouter(Router):
    """Random score fixed by (seed, id), so a subset gets the same scores."""
    name = "B2"

    def score(self, X):
        return np.asarray([int(hashlib.sha256(f"{SEED}:{i}".encode()).hexdigest()[:13], 16) / 16 ** 13
                           for i in X.ids])


class MaxSoftmax(Router):
    name = "B3a"

    def score(self, X):
        return 1 - conf_features(X.probs)[:, 0]


class Margin(Router):
    name = "B3b"

    def score(self, X):
        return -conf_features(X.probs)[:, 1]


class Entropy(Router):
    name = "B3c"

    def score(self, X):
        return conf_features(X.probs)[:, 2]


def _softmax_t(probs: np.ndarray, T: float) -> np.ndarray:
    z = np.log(np.clip(probs, 1e-12, 1.0)) / T
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class TempScaled(Router):
    """B4: T that minimises NLL on the fitted part of dev; logit = log(probs)."""
    name = "B4"

    def __init__(self):
        self.T = 1.0

    def fit(self, X, y):
        if X.gold_idx is None:
            raise ValueError("B4 needs the dev gold_idx to choose T")
        rows = np.arange(len(X.ids))
        nll = [-np.log(np.clip(_softmax_t(X.probs, T)[rows, X.gold_idx], 1e-12, 1)).mean() for T in T_GRID]
        self.T = float(T_GRID[int(np.argmin(nll))])
        return self

    def score(self, X):
        return 1 - _softmax_t(X.probs, self.T).max(axis=1)


class SeedDisagreement(Router):
    name = "B5a"

    def score(self, X):
        if X.seed_preds is None:
            raise ValueError("B5a needs seed_preds")
        sp = np.asarray(X.seed_preds)
        out = np.empty(len(sp))
        for j, row in enumerate(sp):
            vals, cnt = np.unique(row, return_counts=True)
            out[j] = 1 - cnt.max() / len(row)
        return out


class MCDropout(Router):
    name = "B5b"

    def score(self, X):
        if X.mc_probs is None:
            raise ValueError("B5b needs mc_probs (run train_small.py with --mc-dropout 20)")
        return np.asarray(X.mc_probs, dtype=float).var(axis=1).mean(axis=1)


class External(Router):
    name = "B6"

    def score(self, X):
        if X.ext_score is None:
            raise ValueError("B6 needs scores from train_text_router.py")
        return np.asarray(X.ext_score, dtype=float)


class Length(Router):
    name = "B8"

    def score(self, X):
        return np.asarray(X.n_tokens, dtype=float)


class OracleRouter(Router):
    name = "Oracle"

    def score(self, X):
        return np.asarray(X.oracle, dtype=float)


class _Logistic(Router):
    def __init__(self):
        self.model = None
        self.const = 0.0

    def features(self, X) -> np.ndarray:
        raise NotImplementedError

    def fit(self, X, y):
        y = np.asarray(y)
        if len(np.unique(y)) < 2:                      # one class: constant score
            self.model, self.const = None, float(y.mean()) if len(y) else 0.0
            return self
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        self.model.fit(self.features(X), y)
        return self

    def score(self, X):
        if self.model is None:
            return np.full(len(X.ids), self.const)
        return self.model.predict_proba(self.features(X))[:, 1]


class RMix(_Logistic):
    """B7 (R-mix): logistic regression on the 7 mixlid features."""
    name = "B7"

    def features(self, X):
        return np.asarray(X.mix, dtype=float)


class RFull(_Logistic):
    """R-full: the R-conf score, p_max, margin, entropy and the 7 mixlid features."""
    name = "R-full"

    def __init__(self, rconf: str):
        super().__init__()
        self.rconf = make(rconf)

    def fit(self, X, y):
        self.rconf.fit(X, y)
        return super().fit(X, y)

    def features(self, X):
        return np.column_stack([self.rconf.score(X), conf_features(X.probs), X.mix])


_FACTORIES: dict[str, Callable[[], Router]] = {
    "B0": lambda: Constant("B0", -np.inf), "B1": lambda: Constant("B1", np.inf), "B2": RandomRouter,
    "B3a": MaxSoftmax, "B3b": Margin, "B3c": Entropy, "B4": TempScaled, "B5a": SeedDisagreement,
    "B5b": MCDropout, "B6": External, "B7": RMix, "B8": Length, "Oracle": OracleRouter,
}
ALL_NAMES = tuple(_FACTORIES) + ("R-full",)


def make(name: str, rconf: str | None = None) -> Router:
    if name == "R-full":
        if rconf is None:
            raise ValueError("R-full needs the name of R-conf")
        return RFull(rconf)
    return _FACTORIES[name]()


def crossfit(factory: Callable[[], Router], X: Batch, y, folds: np.ndarray) -> tuple[np.ndarray, list[Router]]:
    """Out-of-fold scores on dev and the 5 fitted routers (each sees only the other 4 folds)."""
    y = np.asarray(y)
    oof = np.empty(len(X.ids))
    fitted = []
    for k in np.unique(folds):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        r = factory().fit(X.take(tr), y[tr])
        oof[te] = r.score(X.take(te))
        fitted.append(r)
    return oof, fitted


def score_test(fitted: Sequence[Router], X: Batch) -> np.ndarray:
    """Test score = mean score of the fold routers (no refit on all of dev)."""
    return np.mean([r.score(X) for r in fitted], axis=0)


def select_rconf(apgr: Mapping[str, float]) -> str:
    best = max(apgr[n] for n in RCONF_CANDIDATES)
    return next(n for n in RCONF_CANDIDATES if apgr[n] == best)
