"""Wrappers N1/N2 for H4 (decision B5, 2026-12-18). The real packages are not installed in this repo; tests use fake modules."""
import sys
import types

import pytest

from mixlens.routing import exploratory as X


@pytest.fixture
def fake_pkgs(monkeypatch):
    calls = {}

    class VietnameseNormalizer:
        def __init__(self, **kw):
            calls["init"] = kw

        def normalize(self, text, **kw):
            calls["normalize"] = kw
            return text.replace("deadline", "đét-lain")

    vn = types.ModuleType("vietnormalizer")
    vn.VietnameseNormalizer = VietnameseNormalizer
    nom, text_mod, norm_mod, dm = (types.ModuleType(n) for n in
                                   ("nom", "nom.text", "nom.text.normalize", "nom.text.diacritic_models"))

    class HFDiacriticModel:
        def __init__(self, model_id=None, **kw):
            calls["model_id"] = model_id

        def __call__(self, t):
            return t

    def fix_diacritics(t, model=None):
        calls["model"] = model
        return t.replace("dep qua", "đẹp quá")

    norm_mod.fix_diacritics = fix_diacritics
    dm.HFDiacriticModel = HFDiacriticModel
    for name, mod in (("vietnormalizer", vn), ("nom", nom), ("nom.text", text_mod),
                      ("nom.text.normalize", norm_mod), ("nom.text.diacritic_models", dm)):
        monkeypatch.setitem(sys.modules, name, mod)
    from mixlens.routing import normalizers
    monkeypatch.setattr(normalizers, "_N1", None)
    monkeypatch.setattr(normalizers, "_N2", None)
    return calls


def test_n1_uses_dictionary_only_settings(fake_pkgs):
    f = X.load_callable("mixlens.routing.normalizers:n1")
    assert f("hôm nay deadline 😍") == "hôm nay đét-lain 😍"
    assert fake_pkgs["init"] == {"enable_transliteration": False}
    assert fake_pkgs["normalize"] == {"enable_preprocessing": False}


def test_n2_uses_vit5_diacritic_model_once(fake_pkgs):
    f = X.load_callable("mixlens.routing.normalizers:n2")
    assert f("sp dep qua") == "sp đẹp quá"
    assert f("") == ""
    assert fake_pkgs["model_id"] == "nrl-ai/vn-diacritic-vit5-base"
    assert fake_pkgs["model"] is not None
