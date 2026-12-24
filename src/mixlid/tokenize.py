"""Tokenisation (SRS FR-LID-2). The input must be NFC; offsets refer to the input string itself."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import regex

Kind = Literal["word", "url", "email", "mention", "hashtag", "emoji", "number", "punct", "placeholder"]

_EP = r"(?:\p{Extended_Pictographic}|\p{Regional_Indicator})(?:️|\p{Emoji_Modifier})*"

_TOKEN_RE = regex.compile(
    r"(?P<placeholder><(?:USER|PHONE|EMAIL|URL)>)"
    r"|(?P<url>(?:https?://|www\.)\S+?(?=[.,!?;:)\]}\"']*(?:\s|$)))"
    r"|(?P<email>[\w.+-]+@[\w-]+(?:\.[\w-]+)+)"
    r"|(?P<mention>@\w+)"
    r"|(?P<hashtag>\#\w+)"
    r"|(?P<number>\d[\d.,]*(?<=\d)[\p{L}%]*)"
    rf"|(?P<emoji>(?:{_EP}(?:‍{_EP})*)+)"
    r"|(?P<word>[\p{L}\p{M}]+)"
    r"|(?P<punct>[^\s\p{L}\p{M}\d\p{Extended_Pictographic}]+)",
    regex.VERSION1,
)


@dataclass(frozen=True)
class RawToken:
    text: str
    start: int
    end: int
    kind: Kind


def tokenize(text: str) -> list[RawToken]:
    return [RawToken(m.group(), m.start(), m.end(), m.lastgroup) for m in _TOKEN_RE.finditer(text)]
