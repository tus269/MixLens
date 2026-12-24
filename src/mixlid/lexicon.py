"""English lexicon, list of ambiguous words and list of named entities (SRS FR-LID-3, FR-LID-6b)."""
from __future__ import annotations

from importlib import resources
from typing import Iterable

from mixlid.normalize import collapse_repeats


def _read_list(path: str | None, default_name: str) -> list[str]:
    if path is None:
        text = resources.files("mixlid.resources").joinpath(default_name).read_text(encoding="utf-8")
    else:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    return [w.strip().lower() for w in text.splitlines() if w.strip() and not w.lstrip().startswith("#")]


class EnglishLexicon:
    """Case-insensitive English lookup that tries every form with repeated characters shortened (FR-LID-5)."""

    def __init__(self, words: Iterable[str]):
        self._words = frozenset(w.lower() for w in words)

    @classmethod
    def load(cls, path: str | None = None) -> "EnglishLexicon":
        return cls(_read_list(path, "english_words.txt"))

    @classmethod
    def from_words(cls, words: Iterable[str]) -> "EnglishLexicon":
        return cls(words)

    def words(self) -> frozenset[str]:
        return self._words

    def __len__(self) -> int:
        return len(self._words)

    def contains(self, token: str) -> bool:
        if not token:
            return False
        return any(c.lower() in self._words for c in collapse_repeats(token))


def load_ambiguous(path: str | None = None) -> frozenset[str]:
    return frozenset(_read_list(path, "ambiguous.txt"))


def load_entities(path: str | None = None) -> frozenset[str]:
    return frozenset(_read_list(path, "named_entities.txt"))
