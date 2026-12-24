import json

from mixlid.evaluate import evaluate
from mixlid.lexicon import EnglishLexicon
from mixlid.orthography import strip_diacritics
from mixlid.tagger import Tagger


def fake_tagger():
    # "pin" is a syllable, not ambiguous, not in the lexicon → vi; gold says en
    return Tagger(lambda s: strip_diacritics(s.lower()) in {"nhanh", "pin"},
                  EnglishLexicon.from_words({"ship"}), frozenset())


def _gold(tmp_path):
    rows = [
        {"id": "1", "text": "ship nhanh", "tokens": [
            {"text": "ship", "start": 0, "end": 4, "lang": "en"},
            {"text": "nhanh", "start": 5, "end": 10, "lang": "vi"}], "annotator": "A1"},
        {"id": "2", "text": "pin nhanh", "tokens": [
            {"text": "pin", "start": 0, "end": 3, "lang": "en"},
            {"text": "nhanh", "start": 4, "end": 9, "lang": "vi"}], "annotator": "A1"},
    ]
    g = tmp_path / "gold.jsonl"
    g.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return g


def test_evaluate_confusion(tmp_path):
    res = evaluate(str(_gold(tmp_path)), fake_tagger())
    assert res["macro_f1"] < 1
    assert res["confusion"]["en"]["vi"] == 1
    assert res["per_label"]["vi"]["support"] == 2
    assert "vi_syllable" in res["per_rule_f1"]


def test_unmatched_gold_token_counts_as_error(tmp_path):
    rows = [{"id": "1", "text": "ship nhanh", "tokens": [
        {"text": "shi", "start": 0, "end": 3, "lang": "en"}], "annotator": "A1"}]
    g = tmp_path / "g.jsonl"
    g.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    res = evaluate(str(g), fake_tagger())
    assert res["per_label"]["en"]["recall"] == 0.0 and res["n_unmatched"] == 1


def test_cli_writes_eval_json(tmp_path, monkeypatch):
    import mixlid.api as api
    from mixlid.__main__ import main
    monkeypatch.setattr(api, "_DEFAULT", fake_tagger())
    o = tmp_path / "eval.json"
    assert main(["eval", "--gold", str(_gold(tmp_path)), "--out", str(o)]) == 0
    res = json.loads(o.read_text(encoding="utf-8"))
    assert "macro_f1" in res
    assert {"mixlid_version", "git_commit", "input_sha256", "seed", "created_at"} <= set(res["meta"])
