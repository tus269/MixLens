"""Vietnamese syllable finite-state automaton (phonotactic grammar compiler).

Implements `is_vietnamese_syllable(token, allow_no_diacritics=True)` using only
the Python standard library (`unicodedata`). At module import time, the
Vietnamese syllable grammar ``C1 + W + V + C2 + T`` (onset, medial glide,
nucleus, coda, tone placement & stopped-coda constraints) is compiled into:

- ``_TABLE``: maps every valid toneless NFC syllable base (retaining Vietnamese
  letters ``ă, â, đ, ê, ô, ơ, ư``) to ``(tone_index_bitmask, is_stopped)``.
- ``_NFC_VALID``: ``frozenset`` of all valid NFC lowercase Vietnamese syllables.
- ``_NFC_MARKED``: ``frozenset`` of valid NFC lowercase syllables that contain
  at least one Vietnamese tone mark or letter (``ă, â, đ, ê, ô, ơ, ư``).
- ``_ASCII_SET``: ``frozenset`` of pure-ASCII diacritic-stripped forms.

No hardcoded wordlists, no teencode blocklists, and no repeat-collapsing are
performed here (repeat-collapsing is handled upstream by ``mixlid.tagger``).
"""
from __future__ import annotations

import unicodedata

_BASE_VOWELS: tuple[str, ...] = (
    "a", "ă", "â", "e", "ê", "i", "o", "ô", "ơ", "u", "ư", "y",
)
_TONE_MARKS: tuple[tuple[int, str], ...] = (
    (0, ""),       # ngang (level)
    (1, "\u0300"), # huyền
    (2, "\u0301"), # sắc
    (3, "\u0309"), # hỏi
    (4, "\u0303"), # ngã
    (5, "\u0323"), # nặng
)
_COMPOSE: dict[tuple[str, int], str] = {
    (base, tone_id): unicodedata.normalize("NFC", base + mark)
    for base in _BASE_VOWELS
    for tone_id, mark in _TONE_MARKS
    if tone_id != 0
}

_STOPPED_CODAS: frozenset[str] = frozenset(("c", "ch", "p", "t"))

_ONSETS: tuple[str, ...] = (
    "",
    "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x",
    "ch", "gh", "gi", "kh", "ng", "nh", "ph", "qu", "th", "tr",
    "ngh",
)

# Onsets that never take medial glide W (o/u):
# - Orthographic: c, k, gh, ngh, qu (/kw/ is already encoded in qu)
# - Native labial & palatal dissimilation: b, m, p, ph, v, gi
_NO_W_ONSETS: frozenset[str] = frozenset(
    ("c", "k", "gh", "ngh", "qu", "b", "m", "p", "ph", "v", "gi")
)

# Onsets permitted before bare nucleus "y" (when W == "")
_BARE_Y_ONSETS: frozenset[str] = frozenset(("", "h", "k", "l", "m", "s", "t", "v"))

# Nucleus -> valid codas without medial glide W
_RIME_NO_W: dict[str, tuple[str, ...]] = {
    "a":  ("", "i", "y", "o", "u", "m", "n", "ng", "nh", "p", "t", "c", "ch"),
    "ă":  ("m", "n", "ng", "p", "t", "c"),
    "â":  ("y", "u", "m", "n", "ng", "p", "t", "c"),
    "e":  ("", "o", "m", "n", "ng", "p", "t", "c"),
    "ê":  ("", "u", "m", "n", "nh", "p", "t", "ch"),
    "i":  ("", "u", "m", "n", "nh", "p", "t", "ch"),
    "y":  ("",),
    "o":  ("", "i", "m", "n", "ng", "p", "t", "c"),
    "oo": ("ng", "c"),
    "ô":  ("", "i", "m", "n", "ng", "p", "t", "c"),
    "ơ":  ("", "i", "m", "n", "p", "t"),
    "u":  ("", "i", "m", "n", "ng", "p", "t", "c"),
    "ư":  ("", "i", "u", "m", "n", "ng", "p", "t", "c"),
    "ia": ("",),
    "iê": ("u", "m", "n", "ng", "p", "t", "c"),
    "yê": ("u", "m", "n", "ng", "p", "t", "c"),
    "ua": ("",),
    "uô": ("i", "m", "n", "ng", "p", "t", "c"),
    "ưa": ("",),
    "ươ": ("i", "u", "m", "n", "ng", "p", "t", "c"),
}

# Nucleus -> valid codas with medial glide W = "o"
_RIME_W_O: dict[str, tuple[str, ...]] = {
    "a": ("", "i", "y", "o", "m", "n", "ng", "nh", "p", "t", "c", "ch"),
    "ă": ("m", "n", "ng", "p", "t", "c"),
    "e": ("", "o", "m", "n", "p", "t"),
}

# Nucleus -> valid codas with medial glide W = "u"
_RIME_W_U: dict[str, tuple[str, ...]] = {
    "â":  ("y", "n", "ng", "t"),
    "ê":  ("", "u", "n", "nh", "p", "t", "ch"),
    "y":  ("", "u", "nh", "p", "t", "ch"),
    "ya": ("",),
    "yê": ("n", "t"),
    "ơ":  ("",),
}

# Compatible rimes after indivisible /kw/ onset "qu"
_RIME_QU: dict[str, tuple[str, ...]] = {
    "a":  ("", "i", "y", "o", "u", "m", "n", "ng", "nh", "p", "t", "c", "ch"),
    "ă":  ("m", "n", "ng", "p", "t", "c"),
    "â":  ("y", "u", "m", "n", "ng", "p", "t", "c"),
    "e":  ("", "o", "m", "n", "p", "t", "c"),
    "ê":  ("", "u", "n", "nh", "p", "t", "ch"),
    "i":  ("", "nh", "p", "t", "ch"),
    "y":  ("", "u", "nh", "p", "t", "ch"),
    "yê": ("n", "t"),
    "ơ":  ("",),
    "ô":  ("c",),
}

_GI_ABSORBED_I_CODAS: tuple[str, ...] = ("", "m", "n", "nh", "p", "t", "ch")
_GI_ABSORBED_IE_CODAS: tuple[str, ...] = ("u", "m", "n", "ng", "p", "t", "c")
_GI_NUCLEI: tuple[str, ...] = (
    "a", "ă", "â", "e", "ê", "o", "ô", "ơ", "u", "ư", "ua", "ưa", "ươ",
)

_ASCII_TRANS = str.maketrans("ăâđêôơư", "aadeoou")


def _build_tables() -> tuple[
    dict[str, tuple[int, bool]],
    frozenset[str],
    frozenset[str],
    frozenset[str],
]:
    table: dict[str, tuple[int, bool]] = {}

    def add(plain: str, mask: int, stopped: bool) -> None:
        prev = table.get(plain)
        if prev is None:
            table[plain] = (mask, stopped)
        else:
            table[plain] = (prev[0] | mask, stopped)

    for c1 in _ONSETS:
        c1_len = len(c1)

        if c1 == "qu":
            for v, codas in _RIME_QU.items():
                for c2 in codas:
                    stopped = c2 in _STOPPED_CODAS
                    if v in ("i", "y") and c2 == "":
                        # Allow both new (quý/quí) and old (qúy/qúi) tone placement
                        mask = (1 << 1) | (1 << 2)
                    elif v == "yê":
                        mask = 1 << (c1_len + 1)
                    else:
                        mask = 1 << c1_len
                    add(c1 + v + c2, mask, stopped)
            continue

        if c1 == "gi":
            # 1. gi + absorbed i + coda (gi, gì, gìn, gít, ...)
            for c2 in _GI_ABSORBED_I_CODAS:
                add("gi" + c2, 1 << 1, c2 in _STOPPED_CODAS)
            # 2. gi + absorbed i of iê + coda (giêng, giếc, giết, ...)
            for c2 in _GI_ABSORBED_IE_CODAS:
                add("giê" + c2, 1 << 2, c2 in _STOPPED_CODAS)
            # 3. gi + following vowel nucleus (gia, giặc, giũa, giữa, giường, ...)
            for v in _GI_NUCLEI:
                mask = 1 << 3 if v == "ươ" else 1 << 2
                for c2 in _RIME_NO_W[v]:
                    add("gi" + v + c2, mask, c2 in _STOPPED_CODAS)
            continue

        # Standard onsets without medial glide W
        for v, codas in _RIME_NO_W.items():
            v0 = v[0]
            if c1 in ("gh", "ngh") and v0 not in ("i", "e", "ê"):
                continue
            if c1 == "k" and v0 not in ("i", "y", "e", "ê"):
                continue
            if c1 in ("c", "g", "ng") and v0 in ("i", "y", "e", "ê"):
                continue
            if v == "y" and c1 not in _BARE_Y_ONSETS:
                continue
            if v == "iê" and c1 == "":
                continue
            if v == "yê" and c1 != "":
                continue

            mask = 1 << (c1_len + 1) if v in ("oo", "iê", "yê", "uô", "ươ") else 1 << c1_len
            for c2 in codas:
                add(c1 + v + c2, mask, c2 in _STOPPED_CODAS)

        # Standard onsets with medial glide W (o / u)
        if c1 not in _NO_W_ONSETS:
            for w, rime_w in (("o", _RIME_W_O), ("u", _RIME_W_U)):
                for v, codas in rime_w.items():
                    for c2 in codas:
                        stopped = c2 in _STOPPED_CODAS
                        if c2 == "" and ((w == "o" and v in ("a", "e")) or (w == "u" and v == "y")):
                            # Open oa, oe, uy allow both old (hòa, khỏe, thúy) and new (hoà, khoẻ, thuý)
                            mask = (1 << c1_len) | (1 << (c1_len + 1))
                        elif v == "yê":
                            mask = 1 << (c1_len + 2)
                        else:
                            mask = 1 << (c1_len + 1)
                        add(c1 + w + v + c2, mask, stopped)

    ascii_set = frozenset(plain.translate(_ASCII_TRANS) for plain in table)
    nfc_valid: set[str] = set(ascii_set)
    nfc_marked: set[str] = set()

    for plain, (mask, stopped) in table.items():
        if not stopped:
            nfc_valid.add(plain)
            if not plain.isascii():
                nfc_marked.add(plain)
        tone_ids = (2, 5) if stopped else (1, 2, 3, 4, 5)
        for idx in range(len(plain)):
            if mask & (1 << idx):
                pre, ch, post = plain[:idx], plain[idx], plain[idx + 1 :]
                for tid in tone_ids:
                    toned = pre + _COMPOSE[(ch, tid)] + post
                    nfc_valid.add(toned)
                    nfc_marked.add(toned)

    return table, frozenset(nfc_valid), frozenset(nfc_marked), ascii_set


_TABLE, _NFC_VALID, _NFC_MARKED, _ASCII_SET = _build_tables()


def is_vietnamese_syllable(token: str, allow_no_diacritics: bool = True) -> bool:
    """Return True if ``token`` is a single valid Vietnamese syllable.

    Normalizes ``token`` to Unicode NFC and folds to lowercase. When
    ``allow_no_diacritics=False``, requires at least one Vietnamese tone mark
    or Vietnamese-specific letter (``ă, â, đ, ê, ô, ơ, ư``).
    """
    if not token:
        return False
    if token.isascii():
        return allow_no_diacritics and (token.lower() in _ASCII_SET)
    s = unicodedata.normalize("NFC", token).lower()
    return s in (_NFC_VALID if allow_no_diacritics else _NFC_MARKED)
