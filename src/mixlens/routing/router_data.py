"""Router data with cross-fitting (SRS FR-RT-1).

Router label, computed per (model, seed):
- (a) the small model is wrong;
- (b) the small model is wrong and the LLM is right.
Registered rule: use (b), unless (b) has fewer than 150 positives on dev, then use (a). One choice applies to the
whole study: (b) only if every (model, seed) has ≥ 150 positives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold

from mixlens.data.schema import LABELS
from mixlens.routing.preds import Pred, align, correct, probs_matrix

MIX_FEATURES = ("cmi", "i_index", "switch_points", "en_ratio", "unk_ratio", "no_diacritic_ratio", "log_len")
MIN_POSITIVES = 150
K_FOLDS = 5
SEED = 2027

Key = tuple[str, int]


def key_name(k: Key) -> str:
    return f"{k[0]}_{k[1]}"


def conf_features(probs: np.ndarray) -> np.ndarray:
    """Columns: p_max, margin (p1 − p2), entropy."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    s = np.sort(p, axis=1)[:, ::-1]
    ent = -(p * np.log(p)).sum(axis=1)
    return np.column_stack([s[:, 0], s[:, 0] - s[:, 1], ent])


def router_labels(small_ok: np.ndarray, llm_ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = (~small_ok).astype(int)
    b = ((~small_ok) & llm_ok).astype(int)
    return a, b


def make_folds(strat: np.ndarray, k: int = K_FOLDS, seed: int = SEED) -> np.ndarray:
    folds = np.empty(len(strat), dtype=int)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for f, (_, idx) in enumerate(skf.split(np.zeros(len(strat)), strat)):
        folds[idx] = f
    return folds


def choose_label(counts_b: Mapping[str, int], min_pos: int = MIN_POSITIVES) -> str:
    return "b" if min(counts_b.values()) >= min_pos else "a"


@dataclass
class RouterData:
    ids: list[str]
    gold: list[str]
    folds: np.ndarray
    mix: np.ndarray                 # (n, 7) theo MIX_FEATURES
    n_tokens: np.ndarray
    llm_ok: np.ndarray
    keys: list[Key] = field(default_factory=list)
    probs: dict[Key, np.ndarray] = field(default_factory=dict)
    small_ok: dict[Key, np.ndarray] = field(default_factory=dict)
    preds: dict[Key, list[Pred]] = field(default_factory=dict)
    label_a: dict[Key, np.ndarray] = field(default_factory=dict)
    label_b: dict[Key, np.ndarray] = field(default_factory=dict)

    def label(self, which: str, k: Key) -> np.ndarray:
        return (self.label_b if which == "b" else self.label_a)[k]


def mix_arrays(ids: Sequence[str], mix: Mapping[str, dict]) -> tuple[np.ndarray, np.ndarray]:
    missing = [i for i in ids if i not in mix]
    if missing:
        raise KeyError(f"Missing mixlid features for {len(missing)} ids, for example {missing[:3]}")
    m = np.asarray([[float(mix[i][f]) for f in MIX_FEATURES] for i in ids])
    n = np.asarray([int(mix[i]["n_tokens"]) for i in ids])
    return m, n


def build(ids: Sequence[str], gold: Sequence[str], small: Mapping[Key, Sequence[Pred]], llm: Sequence[Pred],
          mix: Mapping[str, dict], k: int = K_FOLDS, seed: int = SEED, stratify_on: Key | None = None) -> RouterData:
    ids = list(ids)
    by_id = lambda rows: {p.id: p for p in rows}
    llm_rows = align(ids, by_id(llm))
    llm_ok = correct(llm_rows, gold)
    m, n = mix_arrays(ids, mix)
    keys = sorted(small)
    rd = RouterData(ids, list(gold), np.zeros(len(ids), dtype=int), m, n, llm_ok, keys)
    for key in keys:
        rows = align(ids, by_id(small[key]))
        ok = correct(rows, gold)
        rd.preds[key], rd.small_ok[key], rd.probs[key] = rows, ok, probs_matrix(rows)
        rd.label_a[key], rd.label_b[key] = router_labels(ok, llm_ok)
    strat_key = stratify_on if stratify_on in rd.label_b else (
        next((kk for kk in keys if kk[1] == seed), keys[0]))
    rd.folds = make_folds(rd.label_b[strat_key], k, seed)
    return rd


def to_rows(rd: RouterData) -> list[dict]:
    rows = []
    for j, i in enumerate(rd.ids):
        r = {"id": i, "fold": int(rd.folds[j]), "llm_correct": bool(rd.llm_ok[j]), "n_tokens": int(rd.n_tokens[j])}
        r.update({f: float(rd.mix[j, c]) for c, f in enumerate(MIX_FEATURES)})
        for key in rd.keys:
            name = key_name(key)
            pm, mg, en = conf_features(rd.probs[key][j:j + 1])[0]
            r.update({f"{name}.label_a": int(rd.label_a[key][j]), f"{name}.label_b": int(rd.label_b[key][j]),
                      f"{name}.p_max": float(pm), f"{name}.margin": float(mg), f"{name}.entropy": float(en)})
        rows.append(r)
    return rows


def gold_index(gold: Sequence[str]) -> np.ndarray:
    return np.asarray([LABELS.index(g) for g in gold])
