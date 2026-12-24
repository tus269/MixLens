import pytest

from mixlens.data.anonymize import anonymize, load_blocklist


def test_phone_email_mention():
    assert anonymize("gọi 0912 345 678 hoặc a.b@x.vn @minh_1", frozenset()) == "gọi <PHONE> hoặc <EMAIL> <USER>"


@pytest.mark.parametrize("s", ["0912345678", "+84 912 345 678", "0912.345.678", "028-3812-3456"])
def test_phone_formats(s):
    assert anonymize(f"sđt {s} nha", frozenset()) == "sđt <PHONE> nha"


@pytest.mark.parametrize("s", ["giá 100.000đ", "0.5 điểm", "năm 2024", "mã 12345"])
def test_not_phone(s):
    assert anonymize(s, frozenset()) == s


def test_blocklist_whole_word_case_insensitive():
    bl = frozenset({"minh anh", "tuấn"})
    assert anonymize("Minh Anh với tuấn và Tuấnh", bl) == "<USER> với <USER> và Tuấnh"


def test_mention_not_inside_email_or_word():
    assert anonymize("abc@def.com x@y", frozenset()) == "<EMAIL> x@y"


def test_load_blocklist_skips_comments(tmp_path):
    p = tmp_path / "b.txt"
    p.write_text("# chú thích\n\nMinh Anh\n tuấn \n", encoding="utf-8")
    assert load_blocklist(p) == frozenset({"minh anh", "tuấn"})
