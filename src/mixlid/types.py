"""Public data types of mixlid (SRS §4.2)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Literal

Lang = Literal["vi", "en", "univ", "unk"]
Rule = Literal["univ", "entity", "diacritic", "ambiguous", "context",
               "vi_syllable", "en_lexicon", "charngram", "fallback"]


@dataclass(frozen=True)
class TokenTag:
    """A labelled token. `text`, `start` and `end` refer to the NFC string."""
    text: str
    start: int
    end: int
    lang: Lang
    rule: Rule


@dataclass(frozen=True)
class MixFeatures:
    """Code-mixing features of one text (SRS FR-FEAT-1)."""
    n_tokens: int
    n_vi: int
    n_en: int
    n_univ: int
    n_unk: int
    cmi: float
    i_index: float
    switch_points: int
    en_ratio: float
    unk_ratio: float
    no_diacritic_ratio: float
    log_len: float

    def to_dict(self) -> dict[str, float | int]:
        return dataclasses.asdict(self)
