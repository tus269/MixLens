import numpy as np
import pytest

from mixlens.routing import routers as R


def _batch(n=10, seed=0, **kw):
    rng = np.random.default_rng(seed)
    probs = rng.dirichlet([1, 1, 1], size=n)
    base = dict(ids=[f"i{k:03d}" for k in range(n)], probs=probs, mix=rng.normal(size=(n, 7)),
                n_tokens=np.arange(n) + 1, gold_idx=rng.integers(0, 3, n))
    base.update(kw)
    return R.Batch(**base)


def test_constant_routers():
    b = _batch()
    assert np.isneginf(R.make("B0").score(b)).all() and np.isposinf(R.make("B1").score(b)).all()


def test_random_is_per_id_deterministic():
    b = _batch(20)
    s1 = R.make("B2").score(b)
    s2 = R.make("B2").score(b.take(np.arange(10, 20)))
    assert np.allclose(s1[10:], s2) and len(set(s1.round(8))) == 20


def test_confidence_routers_by_hand():
    b = _batch(2, probs=np.array([[0.7, 0.2, 0.1], [0.4, 0.35, 0.25]]))
    assert np.allclose(R.make("B3a").score(b), [0.3, 0.6])
    assert np.allclose(R.make("B3b").score(b), [-0.5, -0.05])
    s = R.make("B3c").score(b)
    assert s[1] > s[0]


def test_temperature_recovers_t2():
    rng = np.random.default_rng(1)
    z = rng.normal(scale=3, size=(6000, 3))
    true = np.exp(z / 2) / np.exp(z / 2).sum(1, keepdims=True)
    gold = np.array([rng.choice(3, p=p) for p in true])
    given = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    r = R.make("B4").fit(_batch(6000, probs=given, gold_idx=gold), np.zeros(6000))
    assert 1.8 < r.T < 2.2
    assert R.make("B4").fit(_batch(6000, probs=true, gold_idx=gold), None).T == pytest.approx(1.0, abs=0.12)


def test_seed_disagreement_and_mc():
    sp = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 2]])
    b = _batch(3, seed_preds=sp)
    assert np.allclose(R.make("B5a").score(b), [0, 1 / 3, 2 / 3])
    mc = np.stack([np.tile([0.5, 0.3, 0.2], (4, 1)), np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0]], float),
                   np.tile([0.2, 0.3, 0.5], (4, 1))])
    s = R.make("B5b").score(_batch(3, mc_probs=mc))
    assert s[0] == 0 and s[1] > 0 and s[2] == 0
    with pytest.raises(ValueError):
        R.make("B5b").score(_batch(3))


def test_external_length_oracle():
    b = _batch(4, ext_score=np.array([0.1, 0.9, 0.5, 0.2]), oracle=np.array([0, 1, 1, 0]))
    assert R.make("B6").score(b).tolist() == [0.1, 0.9, 0.5, 0.2]
    assert R.make("B8").score(b).tolist() == [1, 2, 3, 4]
    assert R.make("Oracle").score(b).tolist() == [0, 1, 1, 0]


def test_rmix_and_rfull_learn_signal():
    rng = np.random.default_rng(2)
    n = 400
    mix = rng.normal(size=(n, 7))
    y = (mix[:, 0] + 0.3 * rng.normal(size=n) > 0.5).astype(int)
    b = _batch(n, mix=mix)
    s = R.make("B7").fit(b, y).score(b)
    assert s[y == 1].mean() > s[y == 0].mean() + 0.3
    rf = R.make("R-full", rconf="B3a").fit(b, y)
    s2 = rf.score(b)
    assert s2.shape == (n,) and s2[y == 1].mean() > s2[y == 0].mean()
    with pytest.raises(ValueError):
        R.make("R-full")                                   # needs to know R-conf


def test_single_class_fit_does_not_crash():
    b = _batch(20)
    s = R.make("B7").fit(b, np.zeros(20, dtype=int)).score(b)
    assert np.allclose(s, s[0])


def test_crossfit_uses_only_other_folds():
    n = 50
    b = _batch(n)
    folds = np.arange(n) % 5
    seen = []

    class Spy(R.Router):
        name = "spy"

        def fit(self, X, y):
            seen.append(set(X.ids))
            return self

        def score(self, X):
            return np.zeros(len(X.ids))

    oof, fitted = R.crossfit(lambda: Spy(), b, np.zeros(n), folds)
    assert len(fitted) == 5 and oof.shape == (n,)
    for k, ids in enumerate(seen):
        assert not ids & {b.ids[j] for j in np.where(folds == k)[0]}
    t = R.score_test(fitted, b)
    assert t.shape == (n,)


def test_select_rconf_order_on_ties():
    assert R.select_rconf({"B3a": 0.4, "B3b": 0.5, "B3c": 0.5, "B4": 0.1}) == "B3b"
    assert R.select_rconf({"B3a": 0.2, "B3b": 0.1, "B3c": 0.1, "B4": 0.3}) == "B4"
