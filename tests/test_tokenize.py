import unicodedata

from mixlid.tokenize import tokenize


def kinds(s):
    return [(t.text, t.kind) for t in tokenize(s)]


def test_basic():
    assert kinds("ship nhanh, ok!") == [("ship", "word"), ("nhanh", "word"), (",", "punct"),
                                        ("ok", "word"), ("!", "punct")]


def test_emoji_glued():
    assert kinds("ok😍") == [("ok", "word"), ("😍", "emoji")]


def test_emoji_sequence():
    assert kinds("😂😂") == [("😂😂", "emoji")]


def test_emoji_zwj_and_variation():
    assert kinds("👨‍👩‍👧 ❤️") == [("👨‍👩‍👧", "emoji"), ("❤️", "emoji")]


def test_specials():
    assert kinds("@an xem https://a.vn/x #reviewthật 100k a@b.com") == [
        ("@an", "mention"), ("xem", "word"), ("https://a.vn/x", "url"), ("#reviewthật", "hashtag"),
        ("100k", "number"), ("a@b.com", "email")]


def test_numbers():
    assert kinds("2tr 1.5k 50% 20.000đ 3") == [("2tr", "number"), ("1.5k", "number"), ("50%", "number"),
                                              ("20.000đ", "number"), ("3", "number")]


def test_offsets_roundtrip():
    s = "Ship nhanh 😍 quá, <USER> ơi!!"
    assert all(s[t.start:t.end] == t.text for t in tokenize(s))


def test_empty():
    assert tokenize("") == [] and tokenize("   ") == []


def test_placeholder():
    assert kinds("gọi <PHONE> nha <USER>") == [
        ("gọi", "word"), ("<PHONE>", "placeholder"), ("nha", "word"), ("<USER>", "placeholder")]


def test_contraction_and_hyphen_split():
    assert kinds("don't e-commerce") == [("don", "word"), ("'", "punct"), ("t", "word"),
                                         ("e", "word"), ("-", "punct"), ("commerce", "word")]


def test_vietnamese_word_kept_whole():
    s = unicodedata.normalize("NFC", "người đẹp")
    assert kinds(s) == [("người", "word"), ("đẹp", "word")]


def test_every_non_space_char_is_covered():
    s = "x² ½ giá 1tr5, ✔ ok… “hay” <b>"
    covered = set()
    for t in tokenize(s):
        covered.update(range(t.start, t.end))
    assert {i for i, c in enumerate(s) if not c.isspace()} <= covered


def test_url_drops_trailing_punct():
    assert kinds("xem https://a.vn/x, nha") == [("xem", "word"), ("https://a.vn/x", "url"),
                                               (",", "punct"), ("nha", "word")]
