import unicodedata

from mixlid.orthography import has_vietnamese_marks, strip_diacritics


def test_marks():
    assert has_vietnamese_marks("được") and has_vietnamese_marks("ĐƯỢC") and has_vietnamese_marks("ăn")
    assert has_vietnamese_marks("đi") and has_vietnamese_marks("Đi")
    assert not has_vietnamese_marks("duoc") and not has_vietnamese_marks("ship")
    assert not has_vietnamese_marks("")


def test_marks_accept_nfd():
    assert has_vietnamese_marks(unicodedata.normalize("NFD", "tốt"))


def test_strip():
    assert strip_diacritics("Đẹp quá") == "Dep qua"
    assert strip_diacritics("người Việt") == "nguoi Viet"
    assert strip_diacritics("ship") == "ship"
