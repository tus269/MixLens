"""Performance budget (SRS NFR-1): 1,000 sentences × ~20 tokens < 1.0 s, peak RAM < 300MB."""

import random
import time
import tracemalloc

import pytest

from mixlid import syllable_fsa
from mixlid.charngram import CharNgramClassifier
from mixlid.lexicon import EnglishLexicon, load_ambiguous, load_entities
from mixlid.orthography import strip_diacritics
from mixlid.tagger import Tagger

pytestmark = pytest.mark.slow

N_SENT, N_TOK, TEEN_RATE = 1000, 20, 0.10
TIME_BUDGET_S, MEM_BUDGET_MB = 1.0, 300

VI = ["người", "được", "không", "nhanh", "quá", "đẹp", "giao", "hàng", "shop", "tốt",
      "mình", "thấy", "rất", "ổn", "nhưng", "hơi", "chậm", "mua", "lần", "nữa"]
VI_PLAIN = ["nguoi", "duoc", "khong", "nhanh", "qua", "dep", "giao", "hang", "minh", "thay"]
EN = ["deadline", "meeting", "review", "quality", "feedback", "sale", "ship", "good",
      "nice", "team", "update", "online", "check", "size", "order"]
FAKE_VI = {strip_diacritics(w) for w in VI} | set(VI_PLAIN)


def fake(s: str) -> bool:
    return strip_diacritics(s.lower()) in FAKE_VI


def _teencode(rng: random.Random) -> str:
    # A string outside every list, with vowels, that must reach the n-gram tier.
    cons, vow = "bcdghklmnqrstvx", "aeiouy"
    return "".join(rng.choice(cons) + rng.choice(vow) for _ in range(rng.randint(2, 3))) + "z"


def _corpus(seed: int = 2027) -> list[str]:
    rng = random.Random(seed)
    out = []
    for _ in range(N_SENT):
        toks = []
        for _ in range(N_TOK):
            r = rng.random()
            if r < TEEN_RATE:
                toks.append(_teencode(rng))
            elif r < 0.55:
                toks.append(rng.choice(VI))
            elif r < 0.75:
                toks.append(rng.choice(VI_PLAIN))
            else:
                toks.append(rng.choice(EN))
        out.append(" ".join(toks) + rng.choice(["", " !!", " 😂", " ..."]))
    return out


@pytest.fixture(scope="module")
def corpus():
    return _corpus()


@pytest.fixture(scope="module")
def charngram():
    return CharNgramClassifier().fit(EN * 10, VI_PLAIN * 15)


def _make_tagger(checker, charngram):
    return Tagger(checker, EnglishLexicon.load(), load_ambiguous(),
                  charngram=charngram, entities=load_entities())


def _check_budget(tagger, corpus):
    tagger.tag_batch(corpus[:10])  # warm-up: compile regexes, fill sklearn caches
    t0 = time.perf_counter()
    out = tagger.tag_batch(corpus)
    elapsed = time.perf_counter() - t0
    assert len(out) == N_SENT
    assert sum(len(s) for s in out) >= N_SENT * N_TOK
    assert any(t.rule == "charngram" for s in out for t in s)  # the n-gram tier really runs
    assert elapsed < TIME_BUDGET_S, f"tag_batch took {elapsed:.3f}s"

    tracemalloc.start()
    try:
        tagger.tag_batch(corpus)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak / 2**20 < MEM_BUDGET_MB, f"peak RAM {peak / 2**20:.1f}MB"


def test_budget_with_fake_checker(corpus, charngram):
    _check_budget(_make_tagger(fake, charngram), corpus)


def _fsa_ready() -> bool:
    try:
        syllable_fsa.is_vietnamese_syllable("a")
    except NotImplementedError:
        return False
    return True


@pytest.mark.skipif(not _fsa_ready(), reason="syllable_fsa not implemented")
def test_budget_with_real_fsa(corpus, charngram):
    _check_budget(_make_tagger(syllable_fsa.is_vietnamese_syllable, charngram), corpus)
