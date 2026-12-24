import unicodedata

from mixlid.normalize import collapse_repeats, nfc


def test_nfc_equalizes_nfd():
    assert nfc(unicodedata.normalize("NFD", "đẹp")) == "đẹp"
    assert nfc("") == ""


def test_collapse_repeats():
    assert collapse_repeats("deadlineee") == ["deadlineee", "deadlinee", "deadline"]
    assert collapse_repeats("goood") == ["goood", "good", "god"]
    assert collapse_repeats("ship") == ["ship"]
    assert "đẹp" in collapse_repeats("đẹpppp")
    assert collapse_repeats("quáaaa") == ["quáaaa", "quáa", "quá"]


def test_collapse_repeats_is_case_insensitive_and_keeps_first_chars():
    assert collapse_repeats("OKKKK") == ["OKKKK", "OKK", "OK"]
    assert collapse_repeats("HaAAa") == ["HaAAa", "HaA", "Ha"]


def test_collapse_repeats_leaves_double_letters():
    assert collapse_repeats("good") == ["good"]
    assert collapse_repeats("") == [""]


def test_collapse_repeats_multiple_runs():
    assert collapse_repeats("nhaaa điii")[-1] == "nha đi"
