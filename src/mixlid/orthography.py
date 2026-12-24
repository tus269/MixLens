"""Vietnamese orthography: detecting and removing diacritics."""
from __future__ import annotations

import unicodedata

# Vietnamese-specific letters after NFD: ă â ê ô carry a combining mark (Mn), ơ ư carry a horn (Mn); only đ is a separate letter.
_D_LETTERS = {"đ": "d", "Đ": "D"}


def has_vietnamese_marks(token: str) -> bool:
    """True if the token has a tone mark or one of the letters ă â đ ê ô ơ ư (upper case included)."""
    if any(c in _D_LETTERS for c in token):
        return True
    return any(unicodedata.category(c) == "Mn" for c in unicodedata.normalize("NFD", token))


def strip_diacritics(text: str) -> str:
    """Remove all diacritics, "đ" → "d". The result is in NFC."""
    text = "".join(_D_LETTERS.get(c, c) for c in text)
    stripped = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", stripped)
