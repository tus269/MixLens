"""Fuse the LLM label with the small model's probabilities, and choose what to ask by value of information (exploratory J).

q(y) ∝ m(y) · φ_d(h | y): m is the temperature-scaled small-model probability, h the LLM label, φ_d the LLM
confusion matrix of group d. Fusion follows Kerrigan, Smyth, Steyvers (NeurIPS 2021, arXiv 2109.14591).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression

SHRINK = 10.0


def _soft(p: np.ndarray, T: float) -> np.ndarray:
    z = np.log(np.clip(p, 1e-12, 1.0)) / T
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(p: np.ndarray, y: np.ndarray) -> float:
    nll = lambda t: -np.mean(np.log(_soft(p, np.exp(t))[np.arange(len(y)), y] + 1e-12))
    return float(np.exp(minimize_scalar(nll, bounds=(-2.0, 2.5), method="bounded").x))


def fit_confusion(gold: np.ndarray, llm: np.ndarray, group: np.ndarray, n_groups: int, k: int = 3,
                  shrink: float = SHRINK) -> np.ndarray:
    """(group, gold label, LLM label). Add-one pooled matrix; each group is shrunk to it with weight `shrink`."""
    ok = llm >= 0
    c = np.zeros((n_groups, k, k))
    np.add.at(c, (group[ok], gold[ok], llm[ok]), 1)
    pooled = c.sum(axis=0) + 1
    pooled /= pooled.sum(axis=1, keepdims=True)
    c += shrink * pooled
    return c / c.sum(axis=2, keepdims=True)


def posterior(m: np.ndarray, llm: np.ndarray, phi: np.ndarray, group: np.ndarray) -> np.ndarray:
    """An unparseable LLM label (−1) leaves m unchanged."""
    q = m.copy()
    ok = llm >= 0
    q[ok] = m[ok] * phi[group[ok], :, llm[ok]]
    return q / q.sum(axis=1, keepdims=True)


def voi(m: np.ndarray, phi: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Expected accuracy gain from asking the LLM and fusing."""
    return (m[:, :, None] * phi[group]).max(axis=1).sum(axis=1) - m.max(axis=1)


def replace_gain(m: np.ndarray, phi: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Expected accuracy gain from asking the LLM and replacing the label."""
    return (m * np.diagonal(phi, axis1=1, axis2=2)[group]).sum(axis=1) - m.max(axis=1)


class LearnedFusion:
    """S0: small model + domain, no LLM. S1: adds LLM label × domain. H: P(h | x). No conditional-independence assumption."""

    def __init__(self, n_groups: int, k: int = 3):
        self.ng, self.k = n_groups, k

    def _base(self, p, group, extra):
        lp = np.log(np.clip(_soft(p, self.T), 1e-6, 1.0))
        d = np.eye(self.ng)[group]
        cols = [lp, d, (lp[:, :, None] * d[:, None, :]).reshape(len(p), -1)]
        return np.hstack(cols + ([extra] if extra is not None else []))

    def _with_llm(self, Z, group, llm):
        one = np.zeros((len(Z), self.ng, self.k))
        one[np.arange(len(Z)), group, llm] = 1
        return np.hstack([Z, one.sum(axis=1), one.reshape(len(Z), -1)])

    @staticmethod
    def _lr(Z, y):
        return LogisticRegression(C=1.0, max_iter=3000).fit(Z, y)

    def _proba(self, clf, Z):
        out = np.zeros((len(Z), self.k))
        out[:, clf.classes_] = clf.predict_proba(Z)
        return out

    def fit(self, p, group, llm, y, extra=None) -> "LearnedFusion":
        self.T = fit_temperature(p, y)
        Z, ok = self._base(p, group, extra), llm >= 0
        self.s0 = self._lr(Z, y)
        self.h = self._lr(Z[ok], llm[ok])
        self.s1 = self._lr(self._with_llm(Z[ok], group[ok], llm[ok]), y[ok])
        return self

    def predict(self, p, group, llm, extra=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(S0, S1, value of information). The value of information does not use `llm`."""
        Z = self._base(p, group, extra)
        s0, ph = self._proba(self.s0, Z), self._proba(self.h, Z)
        by_h = np.stack([self._proba(self.s1, self._with_llm(Z, group, np.full(len(Z), j))) for j in range(self.k)], axis=1)
        v = (ph * by_h.max(axis=2)).sum(axis=1) - s0.max(axis=1)
        s1 = np.where((llm >= 0)[:, None], by_h[np.arange(len(Z)), np.maximum(llm, 0)], s0)
        return s0, s1, v


def fit_bias(p: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """(T, additive bias per class), fitted by log-loss, slightly shrunk to 0."""
    T = fit_temperature(p, y)
    lp = np.log(_soft(p, T) + 1e-12)

    def loss(b):
        z = lp + b
        z = z - z.max(axis=1, keepdims=True)
        return -np.sum(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(axis=1))) + 0.5 * float(b @ b)
    return T, minimize(loss, np.zeros(p.shape[1])).x


def apply_bias(p: np.ndarray, T: float, b: np.ndarray) -> np.ndarray:
    e = np.log(_soft(p, T) + 1e-12) + b
    e = np.exp(e - e.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
