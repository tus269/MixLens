import unicodedata

import pytest

from mixlid.charngram import CharNgramClassifier
from mixlid.lexicon import EnglishLexicon
from mixlid.orthography import strip_diacritics
from mixlid.tagger import Tagger

FAKE_VI = {"nhanh", "qua", "pin", "trau", "dep", "an", "nay"}  # fake syllables


def fake(s):
    return strip_diacritics(s.lower()) in FAKE_VI


LEX = EnglishLexicon.from_words({"ship", "deadline", "pin", "review", "good", "an", "sale", "user"})
AMB = frozenset({"pin", "sale"})
ENT = frozenset({"shopee"})


@pytest.fixture
def tagger():
    return Tagger(fake, LEX, AMB, charngram=None, entities=ENT)


def langs(tg, s):
    return [t.lang for t in tg.tag(s)]


# ---- contract from the mixlid plan, Task 7. Do not edit to make tests pass. ----

def test_basic(tagger):
    assert langs(tagger, "ship nhanh quá") == ["en", "vi", "vi"]


def test_caps(tagger):
    assert langs(tagger, "SHIP NHANH QUÁ") == ["en", "vi", "vi"]
    assert tagger.tag("SHIP")[0].text == "SHIP"


def test_nfd(tagger):
    assert langs(tagger, unicodedata.normalize("NFD", "đẹp quá")) == ["vi", "vi"]


def test_elongated_vi(tagger):
    assert langs(tagger, "đẹpppp quáaaa") == ["vi", "vi"]


def test_ambiguous_context(tagger):
    assert langs(tagger, "pin trâu quá")[0] == "vi"
    assert langs(tagger, "good review pin deadline")[2] == "en"


def test_teencode_unk_without_charngram(tagger):
    assert langs(tagger, "ko")[0] == "unk"


def test_univ(tagger):
    assert langs(tagger, "ok😍 100k")[1:] == ["univ", "univ"]


def test_context_tier(tagger):
    tags = tagger.tag("good review an deadline")
    assert tags[2].lang == "en" and tags[2].rule == "context"


def test_context_no_neighbours_defaults_vi(tagger):
    assert langs(tagger, "an") == ["vi"]


def test_context_tie_defaults_vi(tagger):
    assert langs(tagger, "ship an nhanh")[1] == "vi"


def test_ambiguous_non_syllable_goes_to_lexicon(tagger):
    tags = tagger.tag("nay sale nhanh")
    assert [t.lang for t in tags] == ["vi", "en", "vi"] and tags[1].rule == "en_lexicon"


def test_placeholder_is_univ(tagger):
    assert langs(tagger, "<USER> ship nhanh") == ["univ", "en", "vi"]


def test_entity_is_univ(tagger):
    tags = tagger.tag("Shopee ship nhanh")
    assert tags[0].lang == "univ" and tags[0].rule == "entity"


def test_batch_equals_single(tagger):
    xs = ["ship nhanh quá", "good review an deadline", ""]
    assert tagger.tag_batch(xs) == [tagger.tag(x) for x in xs]


# ---- additional ----

def test_rules_and_offsets(tagger):
    s = "Shopee ship đẹp, pin nhanh ko"
    tags = tagger.tag(s)
    assert [t.rule for t in tags] == ["entity", "en_lexicon", "diacritic", "univ", "ambiguous", "vi_syllable", "fallback"]
    assert all(s[t.start:t.end] == t.text for t in tags)


def test_offsets_are_on_nfc_text(tagger):
    s = unicodedata.normalize("NFD", "đẹp ship")
    tags = tagger.tag(s)
    nfc = unicodedata.normalize("NFC", s)
    assert [nfc[t.start:t.end] for t in tags] == ["đẹp", "ship"]


def test_diacritic_non_syllable_is_not_diacritic_rule(tagger):
    # "phải" is not in the fake automaton → not tier 2; not in the lexicon → fallback unk
    assert tagger.tag("phải")[0].rule == "fallback"


def test_context_uses_only_first_pass_labels(tagger):
    # "an" and "pin" both need context; they do not vote for each other
    assert langs(tagger, "an pin") == ["vi", "vi"]


def test_window_limits_context():
    tg = Tagger(fake, LEX, AMB, entities=ENT, window=1)
    assert langs(tg, "good review nhanh pin")[3] == "vi"


@pytest.fixture(scope="module")
def clf():
    return CharNgramClassifier().fit(["deadline", "meeting", "review", "quality", "feedback"] * 20,
                                     ["nhanh", "nguoi", "thuong", "duoc", "khong"] * 20)


def test_charngram_tier(clf):
    tg = Tagger(fake, LEX, AMB, charngram=clf, entities=ENT)
    tags = tg.tag("meetingg nguoii")
    assert all(t.rule == "charngram" for t in tags)
    assert tags[0].lang == "en" or tags[0].lang == "unk"
    assert tags[1].lang in ("vi", "unk")


def test_charngram_thresholds():
    class P:
        def __init__(self, v): self.v = v
        def p_en_batch(self, toks): return [self.v[t] for t in toks]
    tg = Tagger(fake, LEX, AMB, charngram=P({"aa": 0.8, "bb": 0.2, "cc": 0.5}))
    assert langs(tg, "aa bb cc") == ["en", "vi", "unk"]


def test_batch_calls_charngram_once():
    calls = []

    class P:
        def p_en_batch(self, toks):
            calls.append(list(toks)); return [0.9] * len(toks)
    tg = Tagger(fake, LEX, AMB, charngram=P())
    tg.tag_batch(["xx nhanh", "yy", "ship"])
    assert calls == [["xx", "yy"]]
