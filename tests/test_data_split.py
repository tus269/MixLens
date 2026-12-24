import random
from collections import Counter

import pytest

from mixlens.data.split import SplitConfig, SplitItem, allocate_equal, assign, largest_remainder

SHARES = {"0": 0.25, "0-10": 0.25, "10-20": 0.20, "20-30": 0.15, ">30": 0.15}
CMIS = {"0": 0.0, "0-10": 5.0, "10-20": 15.0, "20-30": 25.0, ">30": 40.0}


def make_pool(n_high=400, seed=0):
    rng = random.Random(seed)
    pool = []
    spec = [("vsfc", "education", "labelled", {"0": 3000, "0-10": 500, "10-20": 200, "20-30": 30, ">30": 20}),
            ("visfd", "ecommerce", "labelled", {"0": 2000, "0-10": 800, "10-20": 100, "20-30": 3, ">30": 2}),
            ("vihsd", "social", "self_collected", {"0": 4000, "0-10": 600, "10-20": 500,
                                                   "20-30": n_high, ">30": n_high}),
            ("vietmix", "social", "eval_only", {"0": 100, "0-10": 300, "10-20": 250, "20-30": 60, ">30": 40})]
    for src, dom, role, counts in spec:
        for b, n in counts.items():
            for i in range(n):
                pool.append(SplitItem(f"{src}-{b}-{i}", src, dom, role, 0.0 if b == "0" else CMIS[b] + rng.random()))
    return pool


@pytest.fixture(scope="module")
def pool():
    return make_pool()


@pytest.fixture
def cfg(pool):
    ids = [p.id for p in pool]
    rng = random.Random(5)
    return SplitConfig(seed=2027, test_size=1200, dev_size=1500, bin_shares=SHARES,
                       force_dev=set(rng.sample([i for i in ids if i.startswith(("vsfc", "visfd"))], 100)),
                       not_test=set(rng.sample(ids, 500)),
                       prefer_eval=set(rng.sample([i for i in ids if i.startswith("vietmix")], 50)),
                       self_collected_train_cmi0_ratio=1.0)


def test_largest_remainder():
    assert largest_remainder(1200, SHARES) == {"0": 300, "0-10": 300, "10-20": 240, "20-30": 180, ">30": 180}
    assert sum(largest_remainder(1001, SHARES).values()) == 1001


def test_allocate_equal_water_fills():
    assert allocate_equal({"a": 100, "b": 100, "c": 100}, 10) == {"a": 4, "b": 3, "c": 3}
    assert allocate_equal({"a": 1, "b": 100, "c": 100}, 30) == {"a": 1, "b": 15, "c": 14}
    assert allocate_equal({"a": 2, "b": 3}, 30) == {"a": 2, "b": 3}


def test_lid_gold_never_in_test(pool, cfg):
    a = assign(pool, cfg)
    assert not [i for i in cfg.not_test if a.split[i] == "test"]


def test_llm_pilot_always_in_dev(pool, cfg):
    a = assign(pool, cfg)
    assert all(a.split[i] == "dev" for i in cfg.force_dev)


def test_eval_only_never_in_train(pool, cfg):
    a = assign(pool, cfg)
    assert not [i for i, s in a.split.items() if i.startswith("vietmix") and s == "train"]


def test_every_item_assigned_once(pool, cfg):
    a = assign(pool, cfg)
    assert set(a.split) == {p.id for p in pool}
    assert set(a.split.values()) <= {"train", "dev", "test", "unused"}


def test_sizes_and_bin_shares(pool, cfg):
    a = assign(pool, cfg)
    c = Counter(a.split.values())
    assert c["test"] == 1200 and c["dev"] == 1500
    bins = {p.id: a.bins[p.id] for p in pool}
    for split, size in (("test", 1200), ("dev", 1500)):
        got = Counter(bins[i] for i, s in a.split.items() if s == split)
        want = largest_remainder(size, SHARES)
        assert all(abs(got[b] - want[b]) <= 1 for b in want), (split, got, want)


def test_domains_balanced_in_low_bin(pool, cfg):
    a = assign(pool, cfg)
    dom = {p.id: p.domain for p in pool}
    got = Counter(dom[i] for i, s in a.split.items() if s == "test" and a.bins[i] == "0")
    assert max(got.values()) - min(got.values()) <= 1


def test_deterministic(pool, cfg):
    assert assign(pool, cfg).split == assign(pool, cfg).split


def test_seed_changes_assignment(pool, cfg):
    other = SplitConfig(**{**cfg.__dict__, "seed": 13})
    assert assign(pool, cfg).split != assign(pool, other).split


def test_prefer_eval_taken_first(pool, cfg):
    a = assign(pool, cfg)
    assert all(a.split[i] in ("dev", "test") for i in cfg.prefer_eval)


def test_self_collected_train_ratio(pool, cfg):
    a = assign(pool, cfg)
    tr = [p for p in pool if p.source == "vihsd" and a.split[p.id] == "train"]
    n0 = sum(p.cmi == 0 for p in tr)
    assert n0 == sum(p.cmi > 0 for p in tr)
    assert all(a.split[p.id] == "train" for p in pool if p.role == "labelled" and a.split[p.id] not in ("dev", "test"))


def test_merge_high_bins_when_short(cfg):
    small = make_pool(n_high=60)
    a = assign(small, SplitConfig(**{**cfg.__dict__, "force_dev": set(), "not_test": set(), "prefer_eval": set()}))
    assert a.merged_bins is True
    assert set(a.bins.values()) <= {"0", "0-10", "10-20", ">20"}
    assert a.n_high_test < 300


def test_no_merge_when_enough(pool, cfg):
    a = assign(pool, cfg)
    assert a.merged_bins is False and a.n_high_test >= 300


def test_shortfall_reported(cfg):
    tiny = make_pool(n_high=10)[:2000]
    a = assign(tiny, SplitConfig(**{**cfg.__dict__, "force_dev": set(), "not_test": set(), "prefer_eval": set()}))
    assert a.shortfalls
