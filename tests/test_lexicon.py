import pathlib
import re

from mixlid.lexicon import EnglishLexicon, load_ambiguous, load_entities

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _guideline_list(section: str) -> set[str]:
    """Read the word list (the line with many comma-separated words) in section A.4 or A.5 of the guidelines."""
    text = (ROOT / "annotation" / "guidelines.md").read_text(encoding="utf-8")
    body = text.split(f"### {section}", 1)[1].split("\n### ", 1)[0]
    for line in body.splitlines():
        line = line.split(":", 1)[1] if line.startswith("Brands") else line
        items = [w.strip().rstrip(".") for w in line.split(",")]
        if len(items) > 10 and all(re.fullmatch(r"[a-z]+", w) for w in items):
            return set(items)
    raise AssertionError(f"no list found in {section}")


def test_lexicon():
    lx = EnglishLexicon.load()
    assert lx.contains("deadline") and lx.contains("DEADLINEEE") and lx.contains("Review")
    assert not lx.contains("nhanh") and not lx.contains("")


def test_lexicon_excludes_teencode_and_vowelless_tokens():
    lx = EnglishLexicon.load()
    for t in ["k", "t", "j", "vs", "mn", "ko", "dc", "mk", "ny", "vl", "hok", "khum"]:
        assert not lx.contains(t), t
    assert lx.contains("ok") and lx.contains("app")


def test_from_words():
    lx = EnglishLexicon.from_words(["Ship", "good"])
    assert lx.contains("SHIP") and lx.contains("goood") and not lx.contains("sale")


def test_ambiguous():
    amb = load_ambiguous()
    assert {"pin", "ban", "to", "an", "con"} <= amb


def test_entities():
    assert {"shopee", "grab", "zalo", "iphone"} <= load_entities()


def test_resources_match_guidelines_v02():
    assert load_ambiguous() == _guideline_list("A.4")
    assert load_entities() == _guideline_list("A.5")
