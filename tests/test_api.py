import json

import pytest

import mixlid
from mixlid.lexicon import EnglishLexicon
from mixlid.orthography import strip_diacritics
from mixlid.tagger import Tagger
from mixlid.types import MixFeatures, TokenTag

FAKE_VI = {"nhanh", "qua", "dep"}


def fake_tagger():
    return Tagger(lambda s: strip_diacritics(s.lower()) in FAKE_VI,
                  EnglishLexicon.from_words({"ship", "good"}), frozenset())


class FakeM:
    cmi = staticmethod(lambda l: 50.0)
    switch_points = staticmethod(lambda l: 1)
    i_index = staticmethod(lambda l: 1.0)


@pytest.fixture
def patched(monkeypatch):
    import mixlid.api as api
    monkeypatch.setattr(api, "_DEFAULT", fake_tagger())
    monkeypatch.setattr(api, "_METRICS", FakeM)
    return api


def test_tag_and_batch(patched):
    tags = mixlid.tag("ship nhanh")
    assert [t.lang for t in tags] == ["en", "vi"] and isinstance(tags[0], TokenTag)
    assert mixlid.tag_batch(["ship", "nhanh"]) == [mixlid.tag("ship"), mixlid.tag("nhanh")]


def test_features_returns_mixfeatures(patched):
    f = mixlid.features("ship nhanh quá")
    assert isinstance(f, MixFeatures) and f.n_en == 1 and f.n_vi == 2 and f.cmi == 50.0


def test_default_tagger_requires_charngram(monkeypatch):
    monkeypatch.delenv("MIXLID_CHARNGRAM", raising=False)
    with pytest.raises(RuntimeError):
        mixlid.default_tagger(require_charngram=True)


def test_default_tagger_missing_model_path(monkeypatch, tmp_path):
    monkeypatch.setenv("MIXLID_CHARNGRAM", str(tmp_path / "missing.joblib"))
    with pytest.raises(RuntimeError):
        mixlid.default_tagger(require_charngram=True)


def test_default_tagger_loads_charngram_and_reports_sha(monkeypatch, tmp_path):
    from mixlid.charngram import CharNgramClassifier
    p = tmp_path / "m.joblib"
    CharNgramClassifier().fit(["review"] * 5, ["nhanh"] * 5).save(str(p))
    monkeypatch.setenv("MIXLID_CHARNGRAM", str(p))
    tg = mixlid.default_tagger(require_charngram=True)
    assert tg.charngram is not None
    info = mixlid.model_info()
    assert info["mixlid_version"] == mixlid.__version__ and len(info["charngram_sha256"]) == 64


def test_model_info_without_model(monkeypatch):
    monkeypatch.delenv("MIXLID_CHARNGRAM", raising=False)
    assert mixlid.model_info()["charngram_sha256"] is None


def test_cli_tag_and_features(patched, tmp_path):
    from mixlid.__main__ import main
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps({"id": "a", "text": "ship nhanh"}, ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "tag.jsonl"
    assert main(["tag", "--in", str(src), "--out", str(out)]) == 0
    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["id"] == "a" and [t["lang"] for t in row["tags"]] == ["en", "vi"]
    out2 = tmp_path / "feat.jsonl"
    assert main(["features", "--in", str(src), "--out", str(out2), "--seed", "2027"]) == 0
    assert json.loads(out2.read_text(encoding="utf-8"))["features"]["cmi"] == 50.0
