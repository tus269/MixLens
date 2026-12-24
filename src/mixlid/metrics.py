"""Code-mixing metrics for MixLens (SRS FR-FEAT-2, FR-FEAT-3, §6)."""
from __future__ import annotations

from collections.abc import Sequence

from mixlid.types import Lang


def cmi(langs: Sequence[Lang]) -> float:
    """Compute Code-Mixing Index (Gambäck & Das 2016, Eq. 1 × 100).

    Counts only ``"vi"`` and ``"en"`` tokens (``u = n_univ + n_unk`` is excluded
    from the language token denominator ``n - u``). Returns ``0.0`` when
    ``n == u``.
    """
    w_vi = 0
    w_en = 0
    for lang in langs:
        if lang == "vi":
            w_vi += 1
        elif lang == "en":
            w_en += 1
    n_lang = w_vi + w_en
    if n_lang == 0:
        return 0.0
    dominant = w_vi if w_vi >= w_en else w_en
    return 100.0 * (1.0 - dominant / n_lang)


def _vi_en_switch_stats(langs: Sequence[Lang]) -> tuple[int, int]:
    """Return ``(m, switches)`` over the filtered ``vi``/``en`` subsequence."""
    m = 0
    switches = 0
    prev: str | None = None
    for lang in langs:
        if lang == "vi" or lang == "en":
            if prev is not None and lang != prev:
                switches += 1
            prev = lang
            m += 1
    return m, switches


def switch_points(langs: Sequence[Lang]) -> int:
    """Count adjacent language transitions in the ``vi``/``en`` subsequence.

    ``"univ"`` and ``"unk"`` tokens are ignored before checking adjacency.
    """
    _, switches = _vi_en_switch_stats(langs)
    return switches


def i_index(langs: Sequence[Lang]) -> float:
    """Compute I-index (Guzmán et al. 2017, Eq. 5) over ``vi``/``en`` tokens.

    Returns ``switch_points / (m - 1)`` where ``m`` is the count of
    ``"vi"``/``"en"`` tokens, or ``0.0`` when ``m <= 1``.
    """
    m, switches = _vi_en_switch_stats(langs)
    if m <= 1:
        return 0.0
    return switches / (m - 1)
