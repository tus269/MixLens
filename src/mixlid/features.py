"""Code-mixing features from token labels (SRS FR-FEAT-1..4).

The formulas for CMI, switch points and I-index live in `mixlid.metrics` (HUMAN-OWNED) and are passed in
through the `metrics` argument, so that they can be tested with a stub.
"""
from __future__ import annotations

import math
from types import ModuleType
from typing import Protocol, Sequence

import mixlid.metrics
from mixlid.orthography import has_vietnamese_marks
from mixlid.types import Lang, MixFeatures, TokenTag


class MetricsLike(Protocol):
    def cmi(self, langs: Sequence[Lang]) -> float: ...
    def switch_points(self, langs: Sequence[Lang]) -> int: ...
    def i_index(self, langs: Sequence[Lang]) -> float: ...


def compute(tags: Sequence[TokenTag], metrics: MetricsLike | ModuleType = mixlid.metrics) -> MixFeatures:
    langs = [t.lang for t in tags]
    n = len(langs)
    n_vi, n_en = langs.count("vi"), langs.count("en")
    n_univ, n_unk = langs.count("univ"), langs.count("unk")
    vi_plain = sum(1 for t in tags if t.lang == "vi" and not has_vietnamese_marks(t.text))
    return MixFeatures(
        n_tokens=n, n_vi=n_vi, n_en=n_en, n_univ=n_univ, n_unk=n_unk,
        cmi=float(metrics.cmi(langs)),
        i_index=float(metrics.i_index(langs)),
        switch_points=int(metrics.switch_points(langs)),
        en_ratio=n_en / max(1, n_vi + n_en),
        unk_ratio=n_unk / max(1, n),
        no_diacritic_ratio=vi_plain / max(1, n_vi),
        log_len=math.log(1 + n),
    )
