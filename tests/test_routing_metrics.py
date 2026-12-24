import math

import numpy as np
import pytest

from mixlens.routing import metrics as M

LABS = ["negative", "neutral", "positive"]


def test_rank_send_exact_rate_and_tiebreak_by_id():
    ids = ["c", "a", "b", "d"]
    s = np.array([1.0, 1.0, 1.0, 0.0])
    assert M.rank_send(s, ids, 0.5).tolist() == [False, True, True, False]   # tie → smaller id first
    assert M.rank_send(s, ids, 0.0).sum() == 0 and M.rank_send(s, ids, 1.0).all()


def test_threshold_matches_rate_without_ties():
    rng = np.random.default_rng(0)
    s = rng.random(1000)
    ids = [str(i) for i in range(1000)]
    for B in (0.1, 0.2, 0.3, 0.5):
        thr = M.threshold_for_budget(s, ids, B)
        assert M.apply_threshold(s, thr).mean() == pytest.approx(B)
    assert M.threshold_for_budget(s, ids, 0.0) is None
    assert not M.apply_threshold(s, None).any()


def test_route_and_pgr_extremes():
    gold = ["negative", "neutral", "positive", "positive"]
    small = ["negative", "positive", "negative", "positive"]
    llm = ["negative", "neutral", "positive", None]
    f_s, f_l = M.macro_f1(gold, small), M.macro_f1(gold, llm)
    none = np.zeros(4, bool)
    allm = np.ones(4, bool)
    assert M.pgr(M.macro_f1(gold, M.route(small, llm, none)), f_s, f_l) == pytest.approx(0)
    assert M.pgr(M.macro_f1(gold, M.route(small, llm, allm)), f_s, f_l) == pytest.approx(1)
    assert math.isnan(M.pgr(0.5, 0.6, 0.6))


def test_curve_apgr_cpt_and_oracle_dominates():
    rng = np.random.default_rng(3)
    n = 600
    gold = [LABS[i % 3] for i in range(n)]
    small_ok = rng.random(n) < 0.7
    llm_ok = rng.random(n) < 0.9
    small = [g if ok else LABS[(LABS.index(g) + 1) % 3] for g, ok in zip(gold, small_ok)]
    llm = [g if ok else LABS[(LABS.index(g) + 2) % 3] for g, ok in zip(gold, llm_ok)]
    ids = [f"{i:04d}" for i in range(n)]
    oracle = ((~small_ok) & llm_ok).astype(float)
    curves = {}
    for name, s in {"oracle": oracle, "random": rng.random(n), "noisy": oracle + rng.normal(0, .7, n)}.items():
        curves[name] = M.rank_curve(gold, small, llm, s, ids, M.APGR_BUDGETS)
    ap = {k: M.apgr(c) for k, c in curves.items()}
    assert ap["oracle"] >= ap["noisy"] >= ap["random"]
    c = curves["oracle"]
    assert c[-1]["rate"] == 1.0 and c[-1]["pgr"] == pytest.approx(1.0)
    assert M.cpt(c, 0.5) <= M.cpt(curves["random"], 0.5)
    assert M.cpt([{"rate": 0.1, "pgr": 0.2}], 0.8) is None


def test_threshold_curve_reports_actual_rate():
    gold = ["negative"] * 4
    small = ["neutral"] * 4
    llm = ["negative"] * 4
    s = np.array([0.0, 1.0, 1.0, 1.0])
    pts = M.threshold_curve(gold, small, llm, s, [0.5], [1.0])
    assert pts[0]["budget"] == 0.5 and pts[0]["rate"] == 0.75   # ties on test → the actual share differs from B


def test_fast_macro_f1_matches_sklearn():
    rng = np.random.default_rng(9)
    choices = LABS + [None]
    for n in (1, 5, 50, 500):
        gold = [LABS[i] for i in rng.integers(0, 3, n)]
        pred = [choices[i] for i in rng.integers(0, 4, n)]
        assert M.macro_f1(gold, pred) == pytest.approx(M.macro_f1_sklearn(gold, pred))
    assert M.macro_f1(["neutral"], ["neutral"]) == pytest.approx(M.macro_f1_sklearn(["neutral"], ["neutral"]))


def test_mean_f1_ignores_sign_of_gap():
    # Deviation 2026-12-20: R-conf is chosen by mean F1 because PGR reverses when F1_llm < F1_small
    assert M.mean_f1([{"f1": 0.8}, {"f1": 0.9}]) == pytest.approx(0.85)
    assert math.isnan(M.mean_f1([]))
    gold = ["negative", "neutral", "positive", "positive"]
    small = ["negative", "neutral", "positive", "negative"]     # the small model beats the LLM
    llm = ["positive", "positive", "positive", "positive"]
    ids = ["a", "b", "c", "d"]
    good = np.array([0.0, 0.0, 0.0, 1.0])                        # sends exactly the comments the small model gets wrong
    bad = np.array([1.0, 1.0, 1.0, 0.0])
    cg = M.rank_curve(gold, small, llm, good, ids, M.APGR_BUDGETS)
    cb = M.rank_curve(gold, small, llm, bad, ids, M.APGR_BUDGETS)
    assert M.mean_f1(cg) > M.mean_f1(cb)
    assert M.apgr(cg) < M.apgr(cb)                               # APGR ranks in reverse when gap < 0
