"""Comprehensive pytest suite for ``syllable_fsa.is_vietnamese_syllable``."""
from __future__ import annotations

import ast
import math
import random
import time
import tracemalloc
import unicodedata
from pathlib import Path

import pytest

from mixlid import syllable_fsa
from mixlid.charngram import CharNgramClassifier
from mixlid.features import compute as compute_features
from mixlid.lexicon import EnglishLexicon, load_ambiguous, load_entities
from mixlid.orthography import strip_diacritics
from mixlid.syllable_fsa import is_vietnamese_syllable
from mixlid.tagger import Tagger


# ---------------------------------------------------------------------------
# 1. docs/srs.md §6 acceptance table & NFD/NFC + case insensitivity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("token", "allow_no_diacritics", "expected"),
    [
        ("nghiêng", True, True),
        ("nghieng", True, True),
        ("ngha", True, False),
        ("ka", True, False),
        ("ko", True, False),
        ("quá", True, True),
        ("qua", True, True),
        ("gì", True, True),
        ("gi", True, True),
        ("ship", True, False),
        ("pin", True, True),
        ("camera", True, False),
        (unicodedata.normalize("NFD", "đẹp"), True, True),
        ("tốt", False, True),
        ("tot", False, False),
    ],
)
def test_srs_section6_acceptance_cases(token: str, allow_no_diacritics: bool, expected: bool) -> None:
    assert is_vietnamese_syllable(token, allow_no_diacritics=allow_no_diacritics) is expected


@pytest.mark.parametrize(
    "word",
    [
        "đẹp",
        "nghiêng",
        "nghiếng",
        "tiếng",
        "quý",
        "qúy",
        "hòa",
        "hoà",
        "thúy",
        "thuý",
        "khỏe",
        "khoẻ",
        "được",
        "giường",
        "giũa",
        "giữa",
        "tốt",
        "ý",
        "ăn",
        "ở",
        "ừ",
    ],
)
def test_nfc_nfd_and_case_equivalence(word: str) -> None:
    variants = [
        unicodedata.normalize("NFC", word),
        unicodedata.normalize("NFD", word),
        unicodedata.normalize("NFC", word).upper(),
        unicodedata.normalize("NFD", word).upper(),
        unicodedata.normalize("NFC", word).title(),
        unicodedata.normalize("NFD", word).title(),
    ]
    for v in variants:
        assert is_vietnamese_syllable(v, allow_no_diacritics=True) is True, v
        assert is_vietnamese_syllable(v, allow_no_diacritics=False) is True, v


@pytest.mark.parametrize(
    "word",
    ["nghieng", "qua", "gi", "pin", "tot", "hoc", "dep", "thich", "ship", "ko", "ngha"],
)
def test_case_insensitivity_ascii(word: str) -> None:
    expected = is_vietnamese_syllable(word)
    assert is_vietnamese_syllable(word.upper()) is expected
    assert is_vietnamese_syllable(word.title()) is expected
    # allow_no_diacritics=False must reject all pure ASCII tokens regardless of case
    assert is_vietnamese_syllable(word, allow_no_diacritics=False) is False
    assert is_vietnamese_syllable(word.upper(), allow_no_diacritics=False) is False


@pytest.mark.parametrize("word", ["tốt", "đi", "ăn", "mà", "đan", "tô", "thư", "ơ", "bờ", "nghiêng"])
def test_allow_no_diacritics_false_accepts_vn_marks_and_letters(word: str) -> None:
    assert is_vietnamese_syllable(word, allow_no_diacritics=False) is True


# ---------------------------------------------------------------------------
# 2. Onsets, glides, nuclei, codas, and orthographic rules (C1 + W + V + C2 + T)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("token", "expected"),
    [
        # ngh / gh / k before {i, e, ê} (and y for k, ia/iê for ngh/gh/k)
        ("nghiêng", True),
        ("nghê", True),
        ("nghề", True),
        ("nghe", True),
        ("nghĩ", True),
        ("nghĩa", True),
        ("ghé", True),
        ("ghê", True),
        ("ghi", True),
        ("ghì", True),
        ("ghét", True),
        ("kì", True),
        ("kỳ", True),
        ("kẽ", True),
        ("kể", True),
        ("kia", True),
        ("kiếm", True),
        ("ngha", False),
        ("nghô", False),
        ("nghy", False),
        ("gho", False),
        ("ghu", False),
        ("ghy", False),
        ("ka", False),
        ("ko", False),
        ("ku", False),
        ("kơ", False),
        # c / g / ng elsewhere (never i, y, e, ê; no W after c)
        ("ca", True),
        ("cô", True),
        ("cua", True),
        ("cuốc", True),
        ("coong", True),
        ("ga", True),
        ("gỗ", True),
        ("goá", True),
        ("nguôi", True),
        ("ngoài", True),
        ("nguy", True),
        ("ci", False),
        ("ce", False),
        ("cê", False),
        ("cy", False),
        ("coa", False),
        ("ge", False),
        ("gê", False),
        ("gy", False),
        ("nge", False),
        ("ngê", False),
        ("ngy", False),
        # qu indivisible /kw/ onset
        ("quà", True),
        ("quốc", True),
        ("quý", True),
        ("qúy", True),
        ("quên", True),
        ("quả", True),
        ("quyền", True),
        ("quỳnh", True),
        ("qui", True),
        ("quy", True),
        ("quơ", True),
        ("quở", True),
        ("quỵu", True),
        ("quoa", False),
        ("quuy", False),
        ("qùa", False),
        ("qúa", False),
        ("qun", False),
        # gi special orthography
        ("gi", True),
        ("gì", True),
        ("gỉ", True),
        ("gìn", True),
        ("gìm", True),
        ("gít", True),
        ("gình", True),
        ("gích", True),
        ("giêng", True),
        ("giếng", True),
        ("giềng", True),
        ("giếc", True),
        ("giết", True),
        ("giễu", True),
        ("giềm", True),
        ("giền", True),
        ("gia", True),
        ("già", True),
        ("giặc", True),
        ("giận", True),
        ("giẻ", True),
        ("giò", True),
        ("giỗ", True),
        ("giờ", True),
        ("giũ", True),
        ("giũa", True),
        ("giữ", True),
        ("giữa", True),
        ("giường", True),
        ("gìa", False),
        ("giía", False),
        ("giy", False),
        ("giuộc", False),
        # Loanword onset p
        ("pin", True),
        ("pô", True),
        ("pê", True),
        ("pa", True),
        ("píp", True),
        ("pích", True),
        ("píc", False),
        ("păng", True),
        ("pông", True),
        ("py", False),
        # Labial & palatal exclusion from medial W, while diphthongs ua/uô work
        ("bùa", True),
        ("mua", True),
        ("vua", True),
        ("toang", True),
        ("doanh", True),
        ("khuya", True),
        ("thuở", True),
        ("roẹt", True),
        ("nguếch", True),
        ("nhòe", True),
        ("khuỷu", True),
        ("khuỵu", True),
        ("boa", False),
        ("boat", False),
        ("buy", False),
        ("moan", False),
        ("moat", False),
        ("poach", False),
        ("poem", False),
        ("poet", False),
        ("gioa", False),
        # Palatal codas {nh, ch} restricted to {a, ê, i} (+ y after u/qu)
        ("bệch", True),
        ("lệch", True),
        ("mách", True),
        ("sách", True),
        ("ếch", True),
        ("kịch", True),
        ("bệnh", True),
        ("tính", True),
        ("chênh", True),
        ("nhanh", True),
        ("huỵch", True),
        ("ôch", False),
        ("ưch", False),
        ("och", False),
        ("ơch", False),
        ("ơnh", False),
        ("ănh", False),
        ("âch", False),
        # oo + {ng, c}
        ("xoong", True),
        ("boong", True),
        ("oóc", True),
        ("goòng", True),
        ("coong", True),
        ("óoc", False),
        ("boon", False),
        ("xoon", False),
        ("oo", False),
        # Unaccented valid syllables not in common wordlists
        ("theo", True),
        ("xanh", True),
        ("khen", True),
        ("khinh", True),
        ("yên", True),
        ("yêu", True),
        ("ỉa", True),
        ("ỉu", True),
    ],
)
def test_phonotactic_rules(token: str, expected: bool) -> None:
    assert is_vietnamese_syllable(token) is expected


# ---------------------------------------------------------------------------
# 3. Tone placement (old & new), single-tone enforcement, i/y, stopped codas
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("old_style", "new_style"),
    [
        ("hòa", "hoà"),
        ("hóa", "hoá"),
        ("hỏa", "hoả"),
        ("hõa", "hoã"),
        ("họa", "hoạ"),
        ("thúy", "thuý"),
        ("thủy", "thuỷ"),
        ("túy", "tuý"),
        ("tủy", "tuỷ"),
        ("khỏe", "khoẻ"),
        ("xòe", "xoè"),
        ("quý", "qúy"),
        ("quí", "qúi"),
        ("ủy", "uỷ"),
        ("òa", "oà"),
    ],
)
def test_old_and_new_tone_placement_pairs(old_style: str, new_style: str) -> None:
    assert is_vietnamese_syllable(old_style) is True
    assert is_vietnamese_syllable(new_style) is True
    assert is_vietnamese_syllable(old_style, allow_no_diacritics=False) is True
    assert is_vietnamese_syllable(new_style, allow_no_diacritics=False) is True


@pytest.mark.parametrize(
    "bad_tone",
    [
        "hòá",   # two tone marks
        "tốồt",  # two tone marks
        "qúý",   # two tone marks
        "miá",   # wrong vowel in ia diphthong
        "thuá",  # wrong vowel in ua diphthong
        "cưả",   # wrong vowel in ưa diphthong
        "tíên",  # wrong vowel in iê diphthong
        "ngưòi", # wrong vowel in ươ diphthong
        "hòan",  # tone on W in closed oa + n
        "hùynh", # tone on W in closed uy + nh
        "qùyên", # two tone marks / wrong vowel
    ],
)
def test_invalid_tone_count_and_placement(bad_tone: str) -> None:
    assert is_vietnamese_syllable(bad_tone) is False


@pytest.mark.parametrize(
    ("i_variant", "y_variant"),
    [
        ("kì", "kỳ"),
        ("kĩ", "kỹ"),
        ("qui", "quy"),
        ("quí", "quý"),
        ("mĩ", "mỹ"),
        ("lí", "lý"),
        ("hi", "hy"),
        ("tị", "tỵ"),
        ("í", "ý"),
    ],
)
def test_i_y_orthographic_variants(i_variant: str, y_variant: str) -> None:
    assert is_vietnamese_syllable(i_variant) is True
    assert is_vietnamese_syllable(y_variant) is True


@pytest.mark.parametrize("bad_y", ["by", "ny", "dy", "thy", "cy", "gy", "py", "ry", "xy", "ym", "yn", "yt"])
def test_bare_y_restrictions(bad_y: str) -> None:
    assert is_vietnamese_syllable(bad_y) is False


@pytest.mark.parametrize(
    ("token", "allow_no_diacritics", "expected"),
    [
        # Marked stopped codas: sắc (2) and nặng (5) only
        ("tốt", True, True),
        ("đẹp", True, True),
        ("quốc", True, True),
        ("học", True, True),
        ("thích", True, True),
        ("tốt", False, True),
        ("đẹp", False, True),
        # Invalid tones on marked stopped codas
        ("tôt", True, False),
        ("đêp", True, False),
        ("tồt", True, False),
        ("tỏt", True, False),
        ("tõt", True, False),
        ("đep", True, False),
        ("măt", True, False),
        ("hòc", True, False),
        ("hỏc", True, False),
        ("hõc", True, False),
        ("bêch", True, False),
        ("bềch", True, False),
        # Pure ASCII stopped forms follow allow_no_diacritics
        ("tot", True, True),
        ("hoc", True, True),
        ("dep", True, True),
        ("thich", True, True),
        ("tot", False, False),
        ("hoc", False, False),
        ("dep", False, False),
        ("thich", False, False),
    ],
)
def test_stopped_coda_tone_rules(token: str, allow_no_diacritics: bool, expected: bool) -> None:
    assert is_vietnamese_syllable(token, allow_no_diacritics=allow_no_diacritics) is expected


# ---------------------------------------------------------------------------
# 4. Ambiguous list, teencode, non-VN rejections, repeats, non-alpha
# ---------------------------------------------------------------------------

def test_all_43_ambiguous_words_accepted_when_unaccented() -> None:
    ambiguous = load_ambiguous()
    assert len(ambiguous) == 43
    for w in ambiguous:
        assert is_vietnamese_syllable(w, allow_no_diacritics=True) is True, w
        assert is_vietnamese_syllable(w, allow_no_diacritics=False) is False, w


@pytest.mark.parametrize(
    "teencode",
    [
        "ko", "dc", "đc", "j", "vl", "hok", "zui", "thik", "mik",
        "ngta", "mng", "cty", "k", "vs", "mk", "ny", "hihi", "hehe",
        "t", "c", "b", "r", "m", "v", "z", "s", "n", "h",
        "mn", "ng", "kh", "cx", "cmt", "ntn", "trc", "bn",
    ],
)
def test_teencode_and_consonant_clusters_rejected(teencode: str) -> None:
    assert is_vietnamese_syllable(teencode) is False


def test_zero_blocklist_phonotactic_teencode_behavior() -> None:
    # "khum" (kh + u + m) and "iu" (unaccented "ỉu") are phonotactically valid
    # when allow_no_diacritics=True, and rejected when allow_no_diacritics=False.
    for w in ("khum", "iu"):
        assert is_vietnamese_syllable(w, allow_no_diacritics=True) is True
        assert is_vietnamese_syllable(w, allow_no_diacritics=False) is False


@pytest.mark.parametrize(
    "non_vn",
    [
        # English words
        "ship", "ngha", "ka", "ok", "sale", "by", "or", "as", "is", "if", "us", "we",
        "test", "check", "game", "phone", "bank", "fan", "deadline", "review",
        # Multi-syllable
        "camera", "vietnam", "hanoi", "online",
        # Uncollapsed repeated characters (Tagger collapses before calling FSA)
        "đẹpppp", "đẹpp", "quáaaa", "quáa", "nhanhhhh", "aaa",
        # Empty, whitespace, digits, punctuation, emojis, foreign diacritics, malformed NFD
        "", " ", "   ", "\t", "\n", "123", "100k", "!", "...", "😍",
        "a!", "đẹp1", "café", "über", "naïve", "đ\u0301", "e\u0301\u0302",
        "a" * 50,
    ],
)
def test_non_vn_multisyllable_repeats_and_invalid_tokens_rejected(non_vn: str) -> None:
    assert is_vietnamese_syllable(non_vn) is False


# ---------------------------------------------------------------------------
# 5. Compatibility with mixlid.tagger.Tagger & mixlid.features + NFR-3 + NFR-1
# ---------------------------------------------------------------------------

def test_mixlid_imports_from_main_src_and_fsa_is_stdlib_only() -> None:
    import mixlid

    mixlid_path = Path(mixlid.__file__).resolve()
    assert "src" in mixlid_path.parts and "mixlid" in mixlid_path.parts

    # NFR-3: syllable_fsa.py must use Python stdlib only
    source = Path(syllable_fsa.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    assert imports <= {"__future__", "unicodedata"}


def test_tagger_and_features_integration() -> None:
    tagger = Tagger(
        is_vietnamese_syllable,
        EnglishLexicon.load(),
        load_ambiguous(),
        charngram=None,
        entities=load_entities(),
    )

    # Repeat collapsing + Tier 2 diacritic
    elongated = tagger.tag("đẹpppp quáaaa")
    assert [(t.lang, t.rule) for t in elongated] == [("vi", "diacritic"), ("vi", "diacritic")]

    # Tier 1 entity & univ + Tier 2 diacritic + Tier 4 vi_syllable + Tier 5 en_lexicon + Tier 6 fallback
    mixed = tagger.tag("Shopee ship đẹp, ok sale ko 100k 😍")
    assert [(t.lang, t.rule) for t in mixed] == [
        ("univ", "entity"),
        ("en", "en_lexicon"),
        ("vi", "diacritic"),
        ("univ", "univ"),
        ("en", "en_lexicon"),
        ("en", "en_lexicon"),
        ("unk", "fallback"),
        ("univ", "univ"),
        ("univ", "univ"),
    ]

    # Tier 3 ambiguous ("pin") resolved by surrounding context
    assert tagger.tag("pin trâu quá")[0].lang == "vi"
    assert tagger.tag("good review pin deadline")[2].lang == "en"

    # Tier 3 context for EN words that are also valid unaccented VN syllables ("he", "go")
    ctx_en = tagger.tag("good review he will go deadline")
    assert ctx_en[2].rule == "context" and ctx_en[2].lang == "en"
    assert ctx_en[4].rule == "context" and ctx_en[4].lang == "en"

    # Unmarked English-only words reach Tier 5 en_lexicon without false Tier 3 capture
    en_only = tagger.tag("hàng này ok sale test check game phone bank fan by or as is if us we")
    assert en_only[0].lang == "vi" and en_only[0].rule == "diacritic"
    for tok in en_only[2:]:
        assert tok.lang == "en" and tok.rule == "en_lexicon", tok

    # Unmarked non-lexicon Vietnamese syllables reach Tier 4 vi_syllable
    vi_plain = tagger.tag("theo xanh doanh khen khinh khuya toang")
    assert all(t.lang == "vi" and t.rule == "vi_syllable" for t in vi_plain)

    # NFD diacritic token -> Tier 2 diacritic
    nfd_tags = tagger.tag(unicodedata.normalize("NFD", "đẹp"))
    assert len(nfd_tags) == 1 and nfd_tags[0].lang == "vi" and nfd_tags[0].rule == "diacritic"

    # mixlid.features.compute integration with a stub metrics object
    class _StubMetrics:
        @staticmethod
        def cmi(langs):
            w_vi = langs.count("vi")
            w_en = langs.count("en")
            n_lang = w_vi + w_en
            return 0.0 if n_lang == 0 else 100.0 * (1.0 - max(w_vi, w_en) / n_lang)

        @staticmethod
        def switch_points(langs):
            seq = [l for l in langs if l in ("vi", "en")]
            return sum(a != b for a, b in zip(seq, seq[1:]))

        @staticmethod
        def i_index(langs):
            seq = [l for l in langs if l in ("vi", "en")]
            return 0.0 if len(seq) <= 1 else _StubMetrics.switch_points(langs) / (len(seq) - 1)

    feats = compute_features(mixed, metrics=_StubMetrics)
    assert feats.n_tokens == 9
    assert feats.n_vi == 1
    assert feats.n_en == 3
    assert feats.n_univ == 4
    assert feats.n_unk == 1
    assert feats.cmi == pytest.approx(25.0)
    assert feats.switch_points == 2
    assert feats.i_index == pytest.approx(2 / 3)
    assert feats.no_diacritic_ratio == pytest.approx(0.0)
    assert feats.log_len == pytest.approx(math.log(10))


@pytest.mark.slow
def test_nfr1_performance_and_memory_budget() -> None:
    """Verify NFR-1 pure-FSA throughput, Tagger overhead parity, and < 300 MB peak RAM."""
    # 1. Pure FSA throughput on 20,000 mixed tokens (well under 0.25s => >80k tok/s)
    sample_tokens = [
        "nghiêng", "nghieng", "ship", "ko", "quá", "gì", "đẹp", "camera", "tốt", "hòa",
    ] * 2000
    t_fsa0 = time.perf_counter()
    for tok in sample_tokens:
        is_vietnamese_syllable(tok)
    fsa_elapsed = time.perf_counter() - t_fsa0
    assert fsa_elapsed < 0.25, f"20,000 FSA calls took {fsa_elapsed:.3f}s"

    # 2. Tagger.tag_batch on 1,000 x ~20 tokens mirroring tests/test_perf.py
    n_sent, n_tok, teen_rate = 1000, 20, 0.10
    vi = [
        "người", "được", "không", "nhanh", "quá", "đẹp", "giao", "hàng", "shop", "tốt",
        "mình", "thấy", "rất", "ổn", "nhưng", "hơi", "chậm", "mua", "lần", "nữa",
    ]
    vi_plain = ["nguoi", "duoc", "khong", "nhanh", "qua", "dep", "giao", "hang", "minh", "thay"]
    en = [
        "deadline", "meeting", "review", "quality", "feedback", "sale", "ship", "good",
        "nice", "team", "update", "online", "check", "size", "order",
    ]
    fake_vi = {strip_diacritics(w) for w in vi} | set(vi_plain)

    def fake_checker(s: str) -> bool:
        return strip_diacritics(s.lower()) in fake_vi

    rng = random.Random(2027)
    corpus: list[str] = []
    for _ in range(n_sent):
        toks: list[str] = []
        for _ in range(n_tok):
            r = rng.random()
            if r < teen_rate:
                toks.append(
                    "".join(
                        rng.choice("bcdghklmnqrstvx") + rng.choice("aeiouy")
                        for _ in range(rng.randint(2, 3))
                    ) + "z"
                )
            elif r < 0.55:
                toks.append(rng.choice(vi))
            elif r < 0.75:
                toks.append(rng.choice(vi_plain))
            else:
                toks.append(rng.choice(en))
        corpus.append(" ".join(toks) + rng.choice(["", " !!", " 😂", " ..."]))

    clf = CharNgramClassifier().fit(en * 10, vi_plain * 15)
    lex = EnglishLexicon.load()
    amb = load_ambiguous()
    ent = load_entities()

    baseline_tagger = Tagger(fake_checker, lex, amb, charngram=clf, entities=ent)
    real_tagger = Tagger(is_vietnamese_syllable, lex, amb, charngram=clf, entities=ent)

    baseline_tagger.tag_batch(corpus[:10])
    t_base0 = time.perf_counter()
    baseline_tagger.tag_batch(corpus)
    baseline_elapsed = time.perf_counter() - t_base0

    real_tagger.tag_batch(corpus[:10])  # warmup
    t0 = time.perf_counter()
    out = real_tagger.tag_batch(corpus)
    elapsed = time.perf_counter() - t0

    assert len(out) == n_sent
    assert sum(len(s) for s in out) >= n_sent * n_tok
    assert any(t.rule == "charngram" for s in out for t in s)
    # Real FSA must not add meaningful overhead over tests/test_perf.py's fake checker
    assert elapsed <= max(1.0, baseline_elapsed + 0.30), (
        f"tag_batch took {elapsed:.3f}s vs baseline {baseline_elapsed:.3f}s"
    )

    tracemalloc.start()
    try:
        real_tagger.tag_batch(corpus)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    peak_mb = peak / (2 ** 20)
    assert peak_mb < 300.0, f"Peak RAM {peak_mb:.1f}MB (>= 300MB NFR-1 budget)"
