"""PII anonymisation for self-collected data (SRS FR-DATA-2)."""
from __future__ import annotations

import pathlib
import re

_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<![\w+])(?:\+84|0)(?:[\s.\-]?\d){9,10}(?![\w])")
_MENTION = re.compile(r"(?<![\w@])@\w+")


def load_blocklist(path: pathlib.Path) -> frozenset[str]:
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                out.add(s.lower())
    return frozenset(out)


def anonymize(text: str, blocklist: frozenset[str]) -> str:
    text = _EMAIL.sub("<EMAIL>", text)
    text = _PHONE.sub("<PHONE>", text)
    text = _MENTION.sub("<USER>", text)
    if blocklist:
        names = "|".join(re.escape(n) for n in sorted(blocklist, key=len, reverse=True))
        text = re.sub(rf"(?<!\w)(?:{names})(?!\w)", "<USER>", text, flags=re.IGNORECASE)
    return text
