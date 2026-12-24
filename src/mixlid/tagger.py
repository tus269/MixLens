"""Tiered tagger (SRS FR-LID-3, FR-LID-4).

Each token goes through the tiers in order and stops at the first one that decides:
    kind != "word"                        -> univ (univ)
    lower(t) in entities                  -> univ (entity)
    has Vietnamese diacritics and is a syllable -> vi (diacritic)
    syllable and in the ambiguous list    -> by context (ambiguous)
    syllable and in the English lexicon   -> by context (context)
    syllable                              -> vi   (vi_syllable)
    in the English lexicon                -> en   (en_lexicon)
    otherwise: character n-gram P(en) ≥ 0.8 en, ≤ 0.2 vi, in between unk (charngram); no model -> unk (fallback)
"Syllable" means that the automaton accepts at least one form of the token with repeated characters shortened (FR-LID-5).
The context step runs after the first pass and counts only tokens already labelled vi/en within ±window; tie or none → vi.
"""
from __future__ import annotations

from typing import Callable, Iterable, Protocol, Sequence

from mixlid.lexicon import EnglishLexicon
from mixlid.normalize import collapse_repeats, nfc
from mixlid.orthography import has_vietnamese_marks
from mixlid.tokenize import tokenize
from mixlid.types import TokenTag

EN_THRESHOLD = 0.8
VI_THRESHOLD = 0.2
_PENDING = "?"


class PEnModel(Protocol):
    def p_en_batch(self, tokens: Sequence[str]) -> list[float]: ...


class Tagger:
    def __init__(self, syllable_checker: Callable[[str], bool], lexicon: EnglishLexicon,
                 ambiguous: frozenset[str], charngram: PEnModel | None = None, window: int = 3,
                 entities: frozenset[str] = frozenset()):
        self.syllable_checker = syllable_checker
        self.lexicon = lexicon
        self.ambiguous = frozenset(w.lower() for w in ambiguous)
        self.charngram = charngram
        self.window = window
        self.entities = frozenset(w.lower() for w in entities)

    # ---- pass 1: tiers 1–5; tier 6 and context are left for later ----
    def _first_pass(self, text: str) -> list[list]:
        rows = []
        for tok in tokenize(nfc(text)):
            t, low = tok.text, tok.text.lower()
            if tok.kind != "word":
                lang, rule = "univ", "univ"
            elif low in self.entities:
                lang, rule = "univ", "entity"
            else:
                syl = any(self.syllable_checker(c) for c in collapse_repeats(t))
                if syl and has_vietnamese_marks(t):
                    lang, rule = "vi", "diacritic"
                elif syl and low in self.ambiguous:
                    lang, rule = _PENDING, "ambiguous"
                elif syl and self.lexicon.contains(t):
                    lang, rule = _PENDING, "context"
                elif syl:
                    lang, rule = "vi", "vi_syllable"
                elif self.lexicon.contains(t):
                    lang, rule = "en", "en_lexicon"
                elif self.charngram is None:
                    lang, rule = "unk", "fallback"
                else:
                    lang, rule = _PENDING, "charngram"
            rows.append([tok, lang, rule])
        return rows

    def _resolve_context(self, rows: list[list]) -> None:
        first = [r[1] for r in rows]
        for i, r in enumerate(rows):
            if r[1] == _PENDING and r[2] in ("ambiguous", "context"):
                lo, hi = max(0, i - self.window), min(len(rows), i + self.window + 1)
                near = [first[j] for j in range(lo, hi) if j != i]
                n_vi, n_en = near.count("vi"), near.count("en")
                r[1] = "en" if n_en > n_vi else "vi"

    @staticmethod
    def _to_tags(rows: list[list]) -> list[TokenTag]:
        return [TokenTag(tok.text, tok.start, tok.end, lang, rule) for tok, lang, rule in rows]

    def tag(self, text: str) -> list[TokenTag]:
        return self.tag_batch([text])[0]

    def tag_batch(self, texts: Iterable[str]) -> list[list[TokenTag]]:
        all_rows = [self._first_pass(t) for t in texts]
        pending = [r for rows in all_rows for r in rows if r[2] == "charngram"]
        if pending:
            probs = self.charngram.p_en_batch([r[0].text for r in pending])
            for r, p in zip(pending, probs):
                r[1] = "en" if p >= EN_THRESHOLD else "vi" if p <= VI_THRESHOLD else "unk"
        for rows in all_rows:
            self._resolve_context(rows)
        return [self._to_tags(rows) for rows in all_rows]
