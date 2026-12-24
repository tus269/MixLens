"""Unicode normalisation and shortening of repeated characters (SRS FR-LID-1, FR-LID-5)."""
from __future__ import annotations

import itertools
import unicodedata

from mixlid.orthography import strip_diacritics


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _base(c: str) -> str:
    return strip_diacritics(c).lower()


def collapse_repeats(token: str) -> list[str]:
    """[original, runs shortened to 2 characters, runs shortened to 1 character], without duplicates, in order.

    A run is 3 or more consecutive characters with the same base letter once diacritics are removed, ignoring
    case. Shortening keeps the first characters of the run: "quáaaa" → "quáa", "quá".
    """
    token = nfc(token)
    runs = [list(g) for _, g in itertools.groupby(token, key=_base)]
    out = [token]
    for keep in (2, 1):
        cand = "".join("".join(r[:keep]) if len(r) >= 3 else "".join(r) for r in runs)
        if cand not in out:
            out.append(cand)
    return out
