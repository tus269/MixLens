"""Exploratory: reliability of confidence by CMI bin, on router_data_dev.jsonl (log 2026-12-20)."""
import json

import numpy as np
import pytest

from mixlens.routing import exploratory as X
from routing_fixtures import ROOT, build_and_decide, common_args, load_script, make_world
import importlib.util


def _rows(n=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for j in range(n):
        hi = j % 2 == 0
        cmi = 30.0 if hi else 5.0
        wrong = rng.random() < (0.4 if hi else 0.1)
        # low CMI: p_max separates errors clearly; high CMI: p_max is random (overconfident)
        p = rng.uniform(0.4, 1.0) if hi else (rng.uniform(0.4, 0.6) if wrong else rng.uniform(0.8, 1.0))
        r = {"id": f"{j:04d}", "fold": j % 5, "llm_correct": bool(rng.random() < 0.6), "cmi": cmi,
             "i_index": 0.1, "switch_points": 1.0, "en_ratio": cmi / 100, "unk_ratio": 0.0,
             "no_diacritic_ratio": 0.0, "log_len": 2.0}
        r.update({"m_1.label_a": int(wrong), "m_1.p_max": p, "m_1.margin": p - 0.1, "m_1.entropy": 1 - p})
        rows.append(r)
    return rows


def test_confidence_by_cmi_groups_and_auc():
    res = X.confidence_by_cmi(_rows(), ["m_1"], n_boot=20)
    g = res["per_key"]["m_1"]["groups"]
    assert set(g) >= {"all", "le20", "gt20", "0-10", "20-30"}
    assert g["le20"]["n"] == 200 and g["gt20"]["n"] == 200
    assert g["gt20"]["error_rate"] > g["le20"]["error_rate"]
    assert g["le20"]["auc_pmax"] > 0.9 > g["gt20"]["auc_pmax"]           # p_max is less reliable at high CMI
    assert 0 <= g["gt20"]["llm_rescue"] <= 1 and g["gt20"]["mean_pmax_errors"] > 0
    assert g["0"]["n"] == 0 and g["0"]["auc_pmax"] is None                 # empty bin → None
    k = res["per_key"]["m_1"]
    assert set(k["single_feature_auc"]) == set(X.RD.MIX_FEATURES)
    assert all(0.5 <= v <= 1 for v in k["single_feature_auc"].values() if v is not None)
    assert 0 < k["oof_auc"]["conf"] <= 1 and 0 < k["oof_auc"]["conf_mix"] <= 1
    assert res["status"] == "exploratory"


def test_confidence_by_cmi_seed_mean():
    rows = _rows()
    for r in rows:
        r.update({k.replace("m_1", "m_2"): v for k, v in r.items() if k.startswith("m_1.")})
    res = X.confidence_by_cmi(rows, ["m_1", "m_2"], n_boot=20)
    a = res["per_key"]["m_1"]["groups"]["gt20"]["auc_pmax"]
    assert res["model_mean"]["m"]["groups"]["gt20"]["auc_pmax"] == pytest.approx(a)


def _load():
    spec = importlib.util.spec_from_file_location("cbc", ROOT / "scripts" / "exploratory" / "confidence_by_cmi.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_dev_only(tmp_path):
    rd = tmp_path / "routing"
    rd.mkdir()
    rows = _rows()
    for r in rows:
        r.update({k.replace("m_1", "phobert_13"): v for k, v in r.items() if k.startswith("m_1.")})
    (rd / "router_data_dev.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    cli = _load()
    out = tmp_path / "out"
    assert cli.main(["--routing-dir", str(rd), "--out-dir", str(out), "--models", "phobert", "--seeds", "13", "--n-boot", "20"]) == 0
    res = json.loads((out / "confidence_by_cmi_dev.json").read_text(encoding="utf-8"))
    assert "phobert_13" in res["per_key"] and "meta" in res and "text" not in json.dumps(res)
    assert cli.main(["--routing-dir", str(rd), "--out-dir", str(out), "--split", "test",
                     "--data-dir", str(tmp_path)]) == 2                    # no test_results.json


def test_ece_known_values():
    conf = np.array([0.9, 0.9, 0.9, 0.9, 0.6, 0.6])
    ok = np.array([1, 1, 1, 0, 1, 0])
    # bin 0.9: acc 0.75, |0.9-0.75|*4/6 ; bin 0.6: acc 0.5, |0.6-0.5|*2/6
    assert X.ece(conf, ok) == pytest.approx(0.15 * 4 / 6 + 0.1 * 2 / 6)
    assert X.ece(np.array([]), np.array([])) is None
    assert X.ece(np.array([1.0]), np.array([1])) == pytest.approx(0.0)    # p = 1 goes to the last bin


def test_delta_auc_bootstrap_ci_and_ece_groups():
    rows = _rows()
    for r in rows:
        r.update({k.replace("m_1", "m_2"): v for k, v in r.items() if k.startswith("m_1.")})
    res = X.confidence_by_cmi(rows, ["m_1", "m_2"], n_boot=200)
    d = res["model_mean"]["m"]["delta_auc"]
    g = res["model_mean"]["m"]["groups"]
    assert d["estimate"] == pytest.approx(g["le20"]["auc_pmax"] - g["gt20"]["auc_pmax"])
    assert d["ci95"][0] <= d["estimate"] <= d["ci95"][1] and d["ci95"][0] > 0   # synthetic data: clearly > 0
    assert d["n_boot"] == 200 and res["n_boot"] == 200
    assert g["gt20"]["ece"] is not None and 0 <= g["gt20"]["ece"] <= 1
    again = X.confidence_by_cmi(rows, ["m_1", "m_2"], n_boot=200)
    assert again["model_mean"]["m"]["delta_auc"]["ci95"] == d["ci95"]           # fixed seed


def test_cli_test_after_final_eval(tmp_path):
    w = make_world(tmp_path, n_dev=150, n_test=90)
    build_and_decide(w)
    er = load_script("evaluate_routing")
    acc = tmp_path / "a.log"
    base = [*common_args(w), "--prices", str(w["prices"]), "--log", str(w["log"]),
            "--access-log", str(acc), "--figure", str(tmp_path / "f.pdf")]
    cli = _load()
    eb = ["--data-dir", str(w["proc"]), "--preds-dir", str(w["preds"]), "--routing-dir", str(w["routing"]),
          "--seeds", *w["seeds"], "--log", str(w["log"]), "--access-log", str(acc),
          "--out-dir", str(tmp_path / "out"), "--n-boot", "50"]
    assert cli.main([*eb, "--split", "test"]) == 2                          # no final evaluation yet
    assert er.main(["--split", "dev", *base]) == 0
    assert er.main(["--split", "test", *base, "--allow-uncommitted"]) == 0
    assert cli.main([*eb, "--split", "test"]) == 0
    res = json.loads((tmp_path / "out" / "confidence_by_cmi_test.json").read_text(encoding="utf-8"))
    assert res["split"] == "test" and res["post_hoc"] is True and "phobert_13" in res["per_key"]
    assert "delta_auc" in res["model_mean"]["xlmr"]
    assert "exploratory confidence_by_cmi" in acc.read_text(encoding="utf-8")
