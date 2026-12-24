import numpy as np
import pytest

from mixlens.routing import fusion as U


def test_confusion_rows_sum_to_one_and_shrink_to_pooled():
    g = np.array([0, 0, 1, 2, 2, 2]); h = np.array([0, 1, 1, 2, 2, -1]); d = np.array([0, 0, 0, 0, 1, 1])
    phi = U.fit_confusion(g, h, d, 3)
    assert phi.shape == (3, 3, 3) and np.allclose(phi.sum(axis=2), 1)
    pooled = U.fit_confusion(g, h, np.zeros(6, int), 1, shrink=1e9)[0]
    assert np.allclose(phi[2], pooled)                       # group without data → pooled matrix


def test_posterior_matches_bayes_and_ignores_unreadable_label():
    m = np.array([[0.6, 0.3, 0.1], [0.6, 0.3, 0.1]])
    phi = np.array([[[0.5, 0.5, 0.0], [0.1, 0.9, 0.0], [0.0, 0.0, 1.0]]])
    q = U.posterior(m, np.array([1, -1]), phi, np.array([0, 0]))
    assert np.allclose(q[0], np.array([0.30, 0.27, 0]) / 0.57)
    assert np.allclose(q[1], m[1])


def test_voi_is_nonnegative_and_matches_enumeration():
    rng = np.random.default_rng(0)
    m, phi = rng.dirichlet(np.ones(3), 50), rng.dirichlet(np.ones(3), (2, 3))
    d = rng.integers(0, 2, 50)
    v = U.voi(m, phi, d)
    want = [sum(max(m[i, y] * phi[d[i], y, h] for y in range(3)) for h in range(3)) - m[i].max() for i in range(50)]
    assert np.allclose(v, want) and (v >= -1e-12).all()
    flat = np.full((1, 3, 3), 1 / 3)
    assert np.allclose(U.voi(m, flat, np.zeros(50, int)), 0)  # uninformative LLM → not worth asking


def test_replace_gain():
    phi = np.array([[[0.9, 0.1, 0], [0.2, 0.8, 0], [0, 0.5, 0.5]]])
    assert U.replace_gain(np.array([[0.5, 0.5, 0.0]]), phi, np.array([0]))[0] == pytest.approx(0.85 - 0.5)


def test_temperature_recovers_scale():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(6000, 3)); p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=r) for r in p])
    sharp = p ** 2 / (p ** 2).sum(1, keepdims=True)
    assert U.fit_temperature(sharp, y) == pytest.approx(2.0, abs=0.2)


def test_learned_fusion_uses_llm_label_and_keeps_s0_when_unreadable():
    rng = np.random.default_rng(3)
    n = 900
    y, d = rng.integers(0, 3, n), rng.integers(0, 2, n)
    p = np.full((n, 3), 0.2); p[np.arange(n), np.where(rng.random(n) < 0.6, y, rng.integers(0, 3, n))] = 0.6
    h = np.where(rng.random(n) < 0.9, y, rng.integers(0, 3, n))
    fz = U.LearnedFusion(2).fit(p[:600], d[:600], h[:600], y[:600])
    h_te = h[600:].copy(); h_te[0] = -1
    s0, s1, v = fz.predict(p[600:], d[600:], h_te)
    acc = lambda q: (q.argmax(1) == y[600:]).mean()
    assert acc(s1) > acc(s0) + 0.1 and np.allclose(s1[0], s0[0])
    assert np.allclose(s0.sum(1), 1) and np.allclose(s1.sum(1), 1) and v.mean() > 0.1
    s0b, _, vb = fz.predict(p[600:], d[600:], np.full(300, 0))
    assert np.allclose(v, vb) and np.allclose(s0, s0b)          # the selection score must not see the LLM label of that comment


def test_bias_correction_moves_predictions_to_the_gold_prior():
    rng = np.random.default_rng(5)
    y = np.repeat([0, 1, 2], [100, 800, 100])
    p = np.full((1000, 3), 1 / 3) + rng.normal(0, 0.02, (1000, 3)); p /= p.sum(1, keepdims=True)
    q = U.apply_bias(p, *U.fit_bias(p, y))
    assert np.allclose(q.sum(1), 1) and np.allclose(q.mean(0), [0.1, 0.8, 0.1], atol=0.02)
