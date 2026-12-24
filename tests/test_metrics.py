"""Tests for MixLens Part 1 code-mixing metrics (`metrics.py`)."""
from __future__ import annotations

import math
import random
import time
import tracemalloc
from collections.abc import Sequence

import pytest

from mixlid import metrics
from mixlid.features import compute as compute_features
from mixlid.lexicon import EnglishLexicon, load_ambiguous, load_entities
from mixlid.metrics import cmi, i_index, switch_points
from mixlid.tagger import Tagger
from mixlid.types import Lang, MixFeatures, TokenTag


# ---------------------------------------------------------------------------
# 1. SRS §6 Table B acceptance cases (exact values & return types)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("langs", "expected_cmi", "expected_sw", "expected_i"),
    [
        (["vi", "vi", "vi", "vi"], 0.0, 0, 0.0),
        (["vi", "vi", "en", "en"], 50.0, 1, 1.0 / 3.0),
        (["vi", "en", "vi", "en"], 50.0, 3, 1.0),
        (["vi", "vi", "vi", "en", "univ"], 25.0, 1, 1.0 / 3.0),
        (["univ", "univ"], 0.0, 0, 0.0),
        (["vi", "unk", "en"], 50.0, 1, 1.0),
    ],
    ids=[
        "vi_vi_vi_vi",
        "vi_vi_en_en",
        "vi_en_vi_en",
        "vi_vi_vi_en_univ",
        "univ_univ",
        "vi_unk_en",
    ],
)
def test_srs_section6_table_b(
    langs: list[Lang],
    expected_cmi: float,
    expected_sw: int,
    expected_i: float,
) -> None:
    got_cmi = cmi(langs)
    got_sw = switch_points(langs)
    got_i = i_index(langs)

    assert type(got_cmi) is float
    assert type(got_sw) is int
    assert type(got_i) is float

    assert got_cmi == pytest.approx(expected_cmi)
    assert got_sw == expected_sw
    assert got_i == pytest.approx(expected_i)


# ---------------------------------------------------------------------------
# 2. Boundary & degenerate cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("empty", [[], ()], ids=["empty_list", "empty_tuple"])
def test_empty_input(empty: Sequence[Lang]) -> None:
    got_cmi = cmi(empty)
    got_sw = switch_points(empty)
    got_i = i_index(empty)

    assert type(got_cmi) is float and got_cmi == 0.0
    assert type(got_sw) is int and got_sw == 0
    assert type(got_i) is float and got_i == 0.0


@pytest.mark.parametrize(
    "langs",
    [
        ["univ"],
        ["univ", "univ", "univ"],
        ["unk"],
        ["unk", "unk"],
        ["univ", "unk", "univ", "unk"],
    ],
    ids=["single_univ", "all_univ", "single_unk", "all_unk", "mixed_univ_unk"],
)
def test_n_equals_u_no_language_tokens(langs: list[Lang]) -> None:
    got_cmi = cmi(langs)
    got_sw = switch_points(langs)
    got_i = i_index(langs)

    assert type(got_cmi) is float and got_cmi == 0.0
    assert type(got_sw) is int and got_sw == 0
    assert type(got_i) is float and got_i == 0.0


@pytest.mark.parametrize(
    "langs",
    [
        ["vi"],
        ["en"],
        ["univ", "vi", "unk"],
        ["unk", "en", "univ"],
    ],
    ids=["single_vi", "single_en", "surrounded_vi", "surrounded_en"],
)
def test_m_le_1_single_language_token(langs: list[Lang]) -> None:
    got_cmi = cmi(langs)
    got_sw = switch_points(langs)
    got_i = i_index(langs)

    assert type(got_cmi) is float and got_cmi == 0.0
    assert type(got_sw) is int and got_sw == 0
    assert type(got_i) is float and got_i == 0.0


@pytest.mark.parametrize(
    "langs",
    [
        ["en", "en", "en"],
        ["vi", "vi", "vi", "vi", "vi"],
        ["vi", "univ", "vi", "unk", "vi"],
        ["en", "unk", "univ", "en", "en"],
    ],
    ids=["en_multi", "vi_multi", "vi_with_neutral", "en_with_neutral"],
)
def test_monolingual_multi_token(langs: list[Lang]) -> None:
    assert cmi(langs) == 0.0
    assert switch_points(langs) == 0
    assert i_index(langs) == 0.0


# ---------------------------------------------------------------------------
# 3. Neutral token transparency, asymmetry, and Eq. 1 vs Eq. 11 distinction
# ---------------------------------------------------------------------------

def test_neutral_tokens_between_identical_languages_do_not_switch() -> None:
    assert cmi(["vi", "univ", "vi"]) == 0.0
    assert switch_points(["vi", "univ", "vi"]) == 0
    assert i_index(["vi", "univ", "vi"]) == 0.0

    assert cmi(["en", "unk", "univ", "en"]) == 0.0
    assert switch_points(["en", "unk", "univ", "en"]) == 0
    assert i_index(["en", "unk", "univ", "en"]) == 0.0


def test_neutral_tokens_between_distinct_languages_allow_switch() -> None:
    seq: list[Lang] = ["vi", "unk", "univ", "en"]
    assert cmi(seq) == pytest.approx(50.0)
    assert switch_points(seq) == 1
    assert i_index(seq) == pytest.approx(1.0)


def test_leading_and_trailing_neutral_tokens_ignored() -> None:
    bare: list[Lang] = ["vi", "en"]
    padded: list[Lang] = ["univ", "unk", "vi", "en", "univ", "unk"]
    assert cmi(padded) == pytest.approx(cmi(bare))
    assert switch_points(padded) == switch_points(bare) == 1
    assert i_index(padded) == pytest.approx(i_index(bare)) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("langs", "expected_cmi", "expected_sw", "expected_i"),
    [
        (["vi", "vi", "en"], 100.0 / 3.0, 1, 0.5),
        (["en", "en", "vi"], 100.0 / 3.0, 1, 0.5),
        (["vi", "en", "en", "en", "univ"], 25.0, 1, 1.0 / 3.0),
        (["vi", "vi", "en", "vi", "en"], 40.0, 3, 0.75),
    ],
    ids=["vi_dom_2_1", "en_dom_2_1", "en_dom_3_1_univ", "vi_dom_3_2"],
)
def test_asymmetric_vi_and_en_dominance(
    langs: list[Lang],
    expected_cmi: float,
    expected_sw: int,
    expected_i: float,
) -> None:
    assert cmi(langs) == pytest.approx(expected_cmi)
    assert switch_points(langs) == expected_sw
    assert i_index(langs) == pytest.approx(expected_i)


def test_cmi_uses_gamback_das_eq1_not_eq11() -> None:
    # For ["vi", "en", "vi", "en"]: N=4, max(t_L)=2, P=3.
    # Eq. 1 * 100 = 100 * (1 - 2/4) = 50.0
    # Eq. 11 * 100 = 100 * (4 - 2 + 3) / (2 * 4) = 62.5 (explicitly excluded by SRS FR-FEAT-2)
    seq4: list[Lang] = ["vi", "en", "vi", "en"]
    assert cmi(seq4) == pytest.approx(50.0)
    assert cmi(seq4) != pytest.approx(62.5)

    # For 6 alternating tokens: N=6, max(t_L)=3, P=5 -> Eq.1 = 50.0, Eq.11 = 66.67
    seq6: list[Lang] = ["vi", "en", "vi", "en", "vi", "en"]
    assert cmi(seq6) == pytest.approx(50.0)
    assert cmi(seq6) != pytest.approx(100.0 * (6 - 3 + 5) / 12.0)


# ---------------------------------------------------------------------------
# 4. Input container types & non-mutation
# ---------------------------------------------------------------------------

class _CustomSeq(Sequence[Lang]):
    def __init__(self, items: list[Lang]) -> None:
        self._items = items

    def __getitem__(self, index: int | slice) -> Lang | Sequence[Lang]:
        return self._items[index]

    def __len__(self) -> int:
        return len(self._items)


def test_sequence_types_generators_and_non_mutation() -> None:
    base: list[Lang] = ["vi", "unk", "en", "univ", "vi"]
    snapshot = list(base)
    tup: tuple[Lang, ...] = tuple(base)
    custom = _CustomSeq(base)

    for container in (base, tup, custom):
        assert cmi(container) == pytest.approx(100.0 / 3.0)
        assert switch_points(container) == 2
        assert i_index(container) == pytest.approx(1.0)

    # Single-pass generators must work without silent exhaustion
    assert cmi(x for x in base) == pytest.approx(100.0 / 3.0)  # type: ignore[arg-type]
    assert switch_points(x for x in base) == 2  # type: ignore[arg-type]
    assert i_index(x for x in base) == pytest.approx(1.0)  # type: ignore[arg-type]

    assert base == snapshot


# ---------------------------------------------------------------------------
# 5. Integration with mixlid.features.compute & MixFeatures
# ---------------------------------------------------------------------------

def test_mixlid_features_compute_integration() -> None:
    tags = [
        TokenTag("đẹp", 0, 3, "vi", "diacritic"),
        TokenTag("qua", 4, 7, "vi", "vi_syllable"),
        TokenTag("ship", 8, 12, "en", "en_lexicon"),
        TokenTag("ko", 13, 15, "unk", "fallback"),
        TokenTag("!", 15, 16, "univ", "univ"),
    ]
    feat = compute_features(tags, metrics=metrics)

    assert isinstance(feat, MixFeatures)
    assert feat.n_tokens == 5
    assert feat.n_vi == 2
    assert feat.n_en == 1
    assert feat.n_univ == 1
    assert feat.n_unk == 1
    assert feat.cmi == pytest.approx(100.0 / 3.0)
    assert feat.switch_points == 1
    assert feat.i_index == pytest.approx(0.5)
    assert feat.en_ratio == pytest.approx(1.0 / 3.0)
    assert feat.unk_ratio == pytest.approx(0.2)
    assert feat.no_diacritic_ratio == pytest.approx(0.5)
    assert feat.log_len == pytest.approx(math.log(6))

    as_dict = feat.to_dict()
    assert as_dict == {
        "n_tokens": 5,
        "n_vi": 2,
        "n_en": 1,
        "n_univ": 1,
        "n_unk": 1,
        "cmi": pytest.approx(100.0 / 3.0),
        "i_index": pytest.approx(0.5),
        "switch_points": 1,
        "en_ratio": pytest.approx(1.0 / 3.0),
        "unk_ratio": pytest.approx(0.2),
        "no_diacritic_ratio": pytest.approx(0.5),
        "log_len": pytest.approx(math.log(6)),
    }


def test_mixlid_features_compute_empty_tags() -> None:
    feat = compute_features([], metrics=metrics)

    assert isinstance(feat, MixFeatures)
    assert feat.n_tokens == 0
    assert feat.n_vi == 0
    assert feat.n_en == 0
    assert feat.n_univ == 0
    assert feat.n_unk == 0
    assert type(feat.cmi) is float and feat.cmi == 0.0
    assert type(feat.i_index) is float and feat.i_index == 0.0
    assert type(feat.switch_points) is int and feat.switch_points == 0
    assert feat.en_ratio == 0.0
    assert feat.unk_ratio == 0.0
    assert feat.no_diacritic_ratio == 0.0
    assert feat.log_len == 0.0
    assert feat.to_dict()["cmi"] == 0.0


def test_mixlid_tagger_to_features_compute_integration() -> None:
    vi_words = {"hàng", "đẹp", "giao", "nhanh"}
    tagger = Tagger(
        syllable_checker=lambda tok: tok.lower() in vi_words,
        lexicon=EnglishLexicon.load(),
        ambiguous=load_ambiguous(),
        entities=load_entities(),
    )
    tags = tagger.tag("hàng đẹp ship nhanh!")
    feat = compute_features(tags, metrics=metrics)

    assert feat.n_tokens == 5
    assert feat.n_vi == 3
    assert feat.n_en == 1
    assert feat.n_univ == 1
    assert feat.n_unk == 0
    assert feat.cmi == pytest.approx(25.0)
    assert feat.switch_points == 2
    assert feat.i_index == pytest.approx(2.0 / 3.0)


# ---------------------------------------------------------------------------
# 6. NFR-1 performance & memory benchmark (@pytest.mark.slow)
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_nfr1_performance_and_memory_budget() -> None:
    n_samples = 1200
    n_tokens = 20
    rng = random.Random(2027)
    pool: list[tuple[str, Lang]] = [
        ("đẹp", "vi"),
        ("nhanh", "vi"),
        ("ship", "en"),
        ("deadline", "en"),
        ("!", "univ"),
        ("zzz", "unk"),
    ]
    tag_corpus: list[list[TokenTag]] = []
    lang_corpus: list[list[Lang]] = []
    for _ in range(n_samples):
        tags_row: list[TokenTag] = []
        langs_row: list[Lang] = []
        pos = 0
        for _ in range(n_tokens):
            txt, lang = rng.choice(pool)
            tags_row.append(TokenTag(txt, pos, pos + len(txt), lang, "univ"))
            langs_row.append(lang)
            pos += len(txt) + 1
        tag_corpus.append(tags_row)
        lang_corpus.append(langs_row)

    # Warm-up
    for row in lang_corpus[:10]:
        cmi(row)
        switch_points(row)
        i_index(row)
    for t_row in tag_corpus[:10]:
        compute_features(t_row, metrics=metrics)

    t0 = time.perf_counter()
    for row in lang_corpus:
        cmi(row)
        switch_points(row)
        i_index(row)
    for t_row in tag_corpus:
        compute_features(t_row, metrics=metrics)
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.0, f"NFR-1 exceeded 1.0s budget: {elapsed:.4f}s for {n_samples} samples"

    tracemalloc.start()
    try:
        for row in lang_corpus:
            cmi(row)
            switch_points(row)
            i_index(row)
        for t_row in tag_corpus:
            compute_features(t_row, metrics=metrics)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    peak_mb = peak_bytes / (1024 * 1024)
    assert peak_mb < 300.0, f"NFR-1 peak memory {peak_mb:.2f} MB >= 300 MB"
