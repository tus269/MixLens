import math

import pytest

from mixlid.features import compute
from mixlid.types import TokenTag


class FakeM:
    cmi = staticmethod(lambda l: 42.0)
    switch_points = staticmethod(lambda l: 1)
    i_index = staticmethod(lambda l: 0.5)


def T(lang, text="x"):
    return TokenTag(text, 0, len(text), lang, "univ")


def test_counts_and_ratios():
    f = compute([T("vi", "dep"), T("vi", "quá"), T("en", "ship"), T("unk", "ko"), T("univ", "😍")], metrics=FakeM)
    assert (f.n_tokens, f.n_vi, f.n_en, f.n_unk, f.n_univ) == (5, 2, 1, 1, 1)
    assert f.en_ratio == pytest.approx(1 / 3) and f.unk_ratio == pytest.approx(0.2)
    assert f.no_diacritic_ratio == pytest.approx(0.5) and f.cmi == 42.0
    assert f.switch_points == 1 and f.i_index == 0.5
    assert f.log_len == pytest.approx(math.log(6))


def test_empty_no_division_error():
    f = compute([], metrics=FakeM)
    assert f.n_tokens == 0 and f.en_ratio == 0 and f.unk_ratio == 0 and f.no_diacritic_ratio == 0 and f.log_len == 0


def test_metrics_receive_lang_sequence():
    seen = []

    class Spy(FakeM):
        cmi = staticmethod(lambda l: seen.append(list(l)) or 0.0)
    compute([T("vi"), T("en"), T("univ")], metrics=Spy)
    assert seen == [["vi", "en", "univ"]]


def test_default_metrics_is_human_owned_module():
    import importlib
    import mixlid.metrics
    feat = importlib.import_module("mixlid.features")
    assert feat.compute.__defaults__[0] is mixlid.metrics
