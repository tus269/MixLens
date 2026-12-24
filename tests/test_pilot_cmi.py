"""Tests for the CMI distribution pilot script (Task 3, mixlid v0).

The script is for the pilot only. The main experiments use `mixlid` v1.
"""
import csv
import importlib.util
import json
import pathlib
import unicodedata

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "pilot_cmi", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "pilot_cmi.py"
)
pilot = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pilot)

EN = frozenset({"ship", "deadline", "review", "ok", "good", "pin", "an", "sale"})
AMB = frozenset({"pin", "an"})


def tags(text):
    return pilot.tag_v0(text, EN, AMB)


def test_tokenize_splits_words_numbers_emoji_punct():
    assert pilot.tokenize_v0("ship nhanh, 100k 😍") == [
        ("ship", "word"), ("nhanh", "word"), (",", "other"), ("100k", "other"), ("😍", "other")]


def test_tokenize_empty():
    assert pilot.tokenize_v0("") == [] and pilot.tokenize_v0("   ") == []


def test_tokenize_keeps_placeholder_whole():
    assert pilot.tokenize_v0("gọi <PHONE> nha") == [("gọi", "word"), ("<PHONE>", "other"), ("nha", "word")]


def test_tag_basic():
    assert tags("ship nhanh quá 😍") == ["en", "vi", "vi", "univ"]


def test_tag_case_insensitive_and_nfd():
    assert tags("SHIP " + unicodedata.normalize("NFD", "đẹp")) == ["en", "vi"]


def test_tag_ambiguous_words_count_as_vi():
    assert tags("pin trâu") == ["vi", "vi"]


def test_tag_unknown_ascii_word_is_vi():
    assert tags("hang dep") == ["vi", "vi"]


def test_cmi_values():
    assert pilot.cmi(["vi", "vi", "en", "en"]) == pytest.approx(50.0)
    assert pilot.cmi(["en", "vi", "vi", "univ"]) == pytest.approx(100 / 3)
    assert pilot.cmi(["univ", "univ"]) == 0.0
    assert pilot.cmi([]) == 0.0
    assert pilot.cmi(["vi", "unk", "en"]) == pytest.approx(50.0)


def test_vi_stripped_forms_collects_diacritic_words_only():
    assert pilot.vi_stripped_forms(["Đẹp quá", "ship nhanh", "giá rẻ"]) == frozenset({"dep", "qua", "gia", "re"})


def test_upper_bound_lets_lexicon_win_over_ambiguous():
    assert pilot.tag_v0("pin trâu", EN, frozenset()) == ["en", "vi"]


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")


def test_main_writes_distribution_and_summary(tmp_path):
    data = tmp_path / "a.jsonl"
    _write_jsonl(data, [
        {"id": "1", "sentence": "ship nhanh quá"},
        {"id": "2", "sentence": "hàng đẹp"},
        {"id": "3", "sentence": "deadline gấp quá"},
    ])
    words = tmp_path / "en.txt"
    words.write_text("ship\ndeadline\nreview\ngood\nok\n", encoding="utf-8")
    out_csv = tmp_path / "dist.csv"
    out_md = tmp_path / "summary.md"

    rc = pilot.main([
        "--input", f"vsfc={data}", "--text-field", "sentence", "--id-field", "id",
        "--en-words", str(words), "--out", str(out_csv), "--summary", str(out_md),
    ])

    assert rc == 0
    rows = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert [r["id"] for r in rows] == ["1", "2", "3"]
    assert rows[0]["source"] == "vsfc"
    assert float(rows[0]["cmi_low"]) == pytest.approx(100 / 3, abs=0.01)
    assert float(rows[0]["cmi_high"]) == pytest.approx(100 / 3, abs=0.01)
    assert float(rows[1]["cmi_low"]) == 0.0
    summary = out_md.read_text(encoding="utf-8")
    assert "vsfc" in summary and "66.7" in summary  # 2/3 of samples have CMI > 0


def test_main_reads_csv(tmp_path):
    data = tmp_path / "b.csv"
    data.write_text("comment,label\nship nhanh,pos\n", encoding="utf-8")
    words = tmp_path / "en.txt"
    words.write_text("ship\n", encoding="utf-8")
    out_csv = tmp_path / "dist.csv"
    rc = pilot.main(["--input", f"visfd={data}", "--text-field", "comment",
                     "--en-words", str(words), "--out", str(out_csv),
                     "--summary", str(tmp_path / "s.md")])
    assert rc == 0
    rows = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert rows[0]["id"] == "visfd-b-0" and float(rows[0]["cmi_high"]) == pytest.approx(50.0)


def test_lower_bound_treats_corpus_vietnamese_forms_as_vi(tmp_path):
    data = tmp_path / "c.jsonl"
    _write_jsonl(data, [{"text": "là bạn"}, {"text": "la so"}])
    words = tmp_path / "en.txt"
    words.write_text("la" + chr(10) + "so" + chr(10), encoding="utf-8")
    out_csv = tmp_path / "dist.csv"
    pilot.main(["--input", f"x={data}", "--text-field", "text", "--en-words", str(words),
                "--out", str(out_csv), "--summary", str(tmp_path / "s.md")])
    rows = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    # "la" has the diacritised form "là" in the corpus: the lower bound counts it as vi (vi + en -> 50),
    # the upper bound lets the lexicon win (en + en -> 0).
    assert float(rows[1]["cmi_low"]) == pytest.approx(50.0)
    assert float(rows[1]["cmi_high"]) == pytest.approx(0.0)
