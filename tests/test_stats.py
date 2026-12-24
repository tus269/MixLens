"""Tests for scripts/stats.py (HUMAN-OWNED). Drafted by the agent; reviewed line by line by a human together with stats.py."""
import csv
import json

import numpy as np
import pytest

from routing_fixtures import load_script

st = load_script("stats")
LABS = ["negative", "neutral", "positive"]


# ---------- tools ----------

def test_holm_by_hand():
    adj = st.holm([0.01, 0.04, 0.03, 0.20])
    # sorted: 0.01·4=0.04, 0.03·3=0.09, 0.04·2=0.08→0.09 (monotone), 0.20·1=0.20
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20])
    assert st.holm([0.5, 0.9]) == [1.0, 1.0]           # 0.5·2 = 1.0, monotonicity lifts 0.9 to 1.0
    assert st.holm([0.01]) == [0.01]


def test_mcnemar_exact():
    a = np.array([1] * 10 + [0] * 2 + [1] * 50, bool)
    b = np.array([0] * 10 + [1] * 2 + [1] * 50, bool)
    # 12 discordant pairs, 10 in favour of a: two-sided p = 2·P(X ≤ 2 | n=12, 0.5)
    assert st.mcnemar_exact(a, b) == pytest.approx(2 * (1 + 12 + 66) / 4096)
    assert st.mcnemar_exact(a, a) == 1.0


# ---------- H1 ----------

def _h1_rows(slope_x, slope_p, n=1500, seed=0):
    rng = np.random.default_rng(seed)
    cmi = rng.uniform(0, 50, n)
    ll = rng.uniform(1.5, 4, n)
    rows = []
    for model, slope in (("phobert", slope_p), ("xlmr", slope_x)):
        for s in ("13", "42", "2027"):
            p = 1 / (1 + np.exp(-(2.0 + slope * cmi + 0.1 * ll)))
            ok = rng.random(n) < p
            rows += [{"id": f"t{i}", "model": model, "seed": s, "correct": str(int(ok[i])), "cmi": str(cmi[i]),
                      "log_len": str(ll[i])} for i in range(n)]
    return rows


def test_h1_detects_negative_slopes_and_steeper_phobert():
    r = st.h1(_h1_rows(-0.02, -0.06), n_boot=60, seed=2027)
    assert r["coef"]["cmi"] < 0 and r["ci95"]["cmi"][1] < 0
    assert r["coef"]["cmi_x_model"] < 0 and r["ci95"]["cmi_x_model"][1] < 0
    assert r["h1a"] == "confirmed" and r["h1b"] == "confirmed"
    assert r["coding"]["phobert"] == 0.5 and r["n_clusters"] == 1500


def test_h1_refuted_without_effect():
    r = st.h1(_h1_rows(0.0, 0.0, seed=1), n_boot=60, seed=2027)
    assert r["h1a"] == "refuted" and r["h1b"] == "refuted"


# ---------- H2 ----------

def _h2_rows(full_better: bool, n=900, seed=0):
    rng = np.random.default_rng(seed)
    gold = [LABS[i % 3] for i in range(n)]
    rows = []
    for model in ("phobert", "xlmr"):
        for s in ("13", "42", "2027"):
            for B in ("0.1", "0.2", "0.3", "0.5"):
                for router, acc in (("R-conf", 0.80), ("R-full", 0.88 if full_better else 0.80)):
                    for i, g in enumerate(gold):
                        ok = rng.random() < acc
                        pred = g if ok else LABS[(LABS.index(g) + 1) % 3]
                        rows.append({"id": f"t{i}", "model": model, "seed": s, "budget": B, "router": router,
                                     "sent": "0", "correct": str(int(ok)), "pred": pred, "gold": g})
    return rows


def test_h2_supported_when_full_better():
    r = st.h2(_h2_rows(True), n_boot=200, seed=2027)
    assert len(r["tests"]) == 6 and {t["budget"] for t in r["tests"]} == {0.1, 0.2, 0.3}   # 0.5 is not tested
    assert all(t["delta_f1"] > 0 and t["p_holm"] < 0.05 for t in r["tests"])
    assert r["decision"] == "confirmed"


def test_h2_refuted_when_equal():
    r = st.h2(_h2_rows(False, seed=3), n_boot=200, seed=2027)
    assert r["decision"] == "refuted"
    assert all(0 <= t["p_holm"] <= 1 and t["p_mcnemar"] is not None for t in r["tests"])


def test_h2_needs_six_tests():
    rows = [r for r in _h2_rows(True, n=60) if r["model"] == "phobert"]
    with pytest.raises(ValueError):
        st.h2(rows, n_boot=10)


# ---------- H3 ----------

def _h3_rows():
    rows = []
    for s in ("13", "42", "2027"):
        rows += [{"model": "phobert", "seed": s, "router": "B0", "budget": "", "rate": "0", "f1": "0.70", "cost_per_1000": "0.01"},
                 {"model": "phobert", "seed": s, "router": "B1", "budget": "", "rate": "1", "f1": "0.80", "cost_per_1000": "1.00"}]
    rows += [
        {"model": "phobert", "seed": "mean", "router": "R-full", "budget": "0.3", "rate": "0.29", "f1": "0.77", "cost_per_1000": "0.30"},
        {"model": "phobert", "seed": "mean", "router": "R-full", "budget": "0.5", "rate": "0.48", "f1": "0.79", "cost_per_1000": "0.50"},
        {"model": "phobert", "seed": "mean", "router": "Oracle", "budget": "0.1", "rate": "0.10", "f1": "0.80", "cost_per_1000": "0.10"},
        {"model": "phobert", "seed": "mean", "router": "B3a", "budget": "0.3", "rate": "0.31", "f1": "0.78", "cost_per_1000": "0.31"},
        {"model": "phobert", "seed": "mean", "router": "B7", "budget": "0.2", "rate": "0.20", "f1": "0.75", "cost_per_1000": "0.20"},
    ]
    return rows


def test_h3_by_hand():
    r = st.h3(_h3_rows())
    # R-full 0.3: 0.77 ≥ 0.95·0.80 = 0.76 and 0.30 ≤ 0.35 → passes; Oracle excluded; B3a sends 31% > 30%; B7 has a low F1
    assert [(c["router"], c["budget"]) for c in r["passing"]] == [("R-full", "0.3")]
    assert r["decision"] == "confirmed"
    rows = [x for x in _h3_rows() if x["router"] != "R-full"]
    assert st.h3(rows)["decision"] == "refuted"


# ---------- H5 ----------

def _h5_files(tmp_path, groups):
    """groups: [(group name, number of samples, share of LLM labels equal to the human's)]"""
    rng = np.random.default_rng(0)
    lines, L, H = ["id\tgroup\ta2"], [], []
    for g, n, agree in groups:
        for i in range(n):
            sid = f"{g}{i}"
            h = LABS[rng.integers(0, 3)]
            l = h if rng.random() < agree else LABS[(LABS.index(h) + 1) % 3]
            lines.append(f"{sid}\t{g}\t0")
            L.append({"id": sid, "label": l, "run": 1})
            L.append({"id": sid, "label": "neutral", "run": 2})          # only run 1 is used
            H.append({"id": sid, "label": h, "annotator": "A1"})
    paths = tmp_path / "ids.txt", tmp_path / "llm.jsonl", tmp_path / "human.jsonl"
    paths[0].write_text("\n".join(lines) + "\n", encoding="utf-8")
    paths[1].write_text("".join(json.dumps(x) + "\n" for x in L), encoding="utf-8")
    paths[2].write_text("".join(json.dumps(x) + "\n" for x in H), encoding="utf-8")
    return paths


def test_h5_difference_ci(tmp_path):
    r = st.h5(*_h5_files(tmp_path, [("random", 200, 0.9), ("high", 100, 0.55)]), n_boot=300, seed=2027)
    assert r["kappa"]["random"] > r["kappa"]["high"] and r["n"] == {"random": 200, "high": 100}
    assert r["ci95"][0] > 0 and r["decision"] == "confirmed"


def test_h5_empty_group_is_inconclusive(tmp_path):
    r = st.h5(*_h5_files(tmp_path, [("random", 20, 0.9)]), n_boot=20)
    assert r["decision"] == "inconclusive" and "high" in r["reason"]


# ---------- CLI ----------

def _csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_main_writes_outputs_and_marks_missing_inconclusive(tmp_path):
    inp = tmp_path / "inputs"
    inp.mkdir()
    _csv(inp / "h1.csv", _h1_rows(-0.02, -0.06, n=300))
    _csv(inp / "h2.csv", _h2_rows(True, n=150))
    _csv(inp / "h3.csv", _h3_rows())
    out = tmp_path / "stats"
    assert st.main(["--inputs", str(inp), "--out-dir", str(out), "--n-boot", "50",
                    "--check-ids", str(tmp_path / "none.txt")]) == 0
    for h in ("h1", "h2", "h3", "h5"):
        assert "meta" in json.loads((out / f"{h}.json").read_text(encoding="utf-8"))
    assert json.loads((out / "h5.json").read_text(encoding="utf-8"))["decision"] == "inconclusive"
    s = (out / "summary.md").read_text(encoding="utf-8")
    assert "H1a" in s and "H2" in s and "H3" in s and "H5" in s and "inconclusive" in s
