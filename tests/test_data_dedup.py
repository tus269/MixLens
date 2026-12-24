import random
import time

from mixlens.data.dedup import jaccard, minhash_signatures, near_duplicates, shingles
from mixlens.data.schema import Record


def rec(i, text, label=None, source="s"):
    return Record(i, text, label, "d", source, "x", False, False)


def test_shingles_normalise_case_and_space():
    assert shingles("AB  cdE") == shingles("ab cde")
    assert shingles("abc") == {"abc"}


def test_signatures_deterministic():
    a = minhash_signatures(["ship nhanh quá", "deadline gắt"], seed=2027)
    b = minhash_signatures(["ship nhanh quá", "deadline gắt"], seed=2027)
    assert (a == b).all() and a.shape == (2, 128)


def test_dedup_keeps_first_and_protected_wins():
    recs = [rec("a-1", "ship nhanh quá trời luôn á"), rec("a-2", "ship nhanh quá trời luôn á!!")]
    r = near_duplicates(recs, protected=set())
    assert [x.id for x in r.keep] == ["a-1"] and r.dropped[0][:2] == ("a-2", "a-1")
    assert [x.id for x in near_duplicates(recs, protected={"a-2"}).keep] == ["a-2"]


def test_order_is_source_then_id_not_input_order():
    recs = [rec("b-1", "giống hệt nhau luôn nha", source="z"), rec("a-1", "giống hệt nhau luôn nha", source="a")]
    assert [x.id for x in near_duplicates(recs, protected=set()).keep] == ["a-1"]


def test_conflict_recorded_only_when_labels_differ():
    recs = [rec("a-1", "giao hàng nhanh đóng gói kỹ", "positive"),
            rec("a-2", "giao hàng nhanh đóng gói kỹ", "negative"),
            rec("a-3", "giao hàng nhanh đóng gói kỹ", None)]
    r = near_duplicates(recs, protected=set())
    assert [x.id for x in r.keep] == ["a-1"]
    assert r.conflicts == [{"kept": "a-1", "dropped": "a-2", "kept_label": "positive",
                            "dropped_label": "negative", "jaccard": 1.0}]


def test_below_threshold_not_merged():
    rng = random.Random(1)
    base = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz ") for _ in range(300))
    other = base
    while jaccard(base, other) >= 0.8:
        i = rng.randrange(len(other))
        other = other[:i] + rng.choice("0123456789") + other[i + 1:]
    assert 0.6 < jaccard(base, other) < 0.8
    assert len(near_duplicates([rec("a-1", base), rec("a-2", other)], protected=set()).keep) == 2


def test_above_threshold_merged():
    rng = random.Random(2)
    base = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz ") for _ in range(300))
    other = base[:-3] + "xyz"
    assert jaccard(base, other) >= 0.8
    assert len(near_duplicates([rec("a-1", base), rec("a-2", other)], protected=set()).keep) == 1


def test_speed_2000():
    rng = random.Random(3)
    words = ["ship", "nhanh", "quá", "đẹp", "giao", "hàng", "deadline", "ok", "mình", "thấy", "tốt", "lắm"]
    recs = [rec(f"a-{i}", " ".join(rng.choice(words) for _ in range(rng.randint(5, 30)))) for i in range(2000)]
    t = time.perf_counter()
    near_duplicates(recs, protected=set())
    assert time.perf_counter() - t < 5.0
