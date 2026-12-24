import json

from mixlid.lexicon import EnglishLexicon
from mixlid.orthography import strip_diacritics
from mixlid.tagger import Tagger
from mixlens.data.features import mix_features, read_mix, write_mix
from mixlens.data.schema import Record


class FakeM:
    cmi = staticmethod(lambda l: 100.0 * l.count("en") / max(1, l.count("en") + l.count("vi")))
    switch_points = staticmethod(lambda l: 0)
    i_index = staticmethod(lambda l: 0.0)


def tagger():
    return Tagger(lambda s: strip_diacritics(s.lower()) in {"nhanh", "qua"},
                  EnglishLexicon.from_words({"ship"}), frozenset())


def rec(i, t):
    return Record(i, t, None, "d", "s", "x", False, False)


def test_mix_features_keys_and_values():
    out = mix_features([rec("a", "ship nhanh"), rec("b", ""), rec("c", "nhanh quá")], tagger(), FakeM, batch=2)
    assert list(out) == ["a", "b", "c"]
    assert out["a"]["cmi"] == 50.0 and out["a"]["n_tokens"] == 2 and out["c"]["cmi"] == 0.0
    assert out["b"]["n_tokens"] == 0
    assert set(out["a"]) >= {"cmi", "i_index", "switch_points", "en_ratio", "unk_ratio",
                             "no_diacritic_ratio", "log_len", "n_tokens"}


def test_write_and_read_mix_has_no_text(tmp_path):
    feats = mix_features([rec("a", "ship nhanh"), rec("b", "nhanh")], tagger(), FakeM)
    p = tmp_path / "m.jsonl"
    write_mix(p, feats, ["b", "a"])
    lines = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    assert [x["id"] for x in lines] == ["b", "a"] and set(lines[0]) == {"id", "mix"}
    assert read_mix(p) == {"a": feats["a"], "b": feats["b"]}
