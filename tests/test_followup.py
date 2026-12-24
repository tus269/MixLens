"""Exploratory analyses after the internal review (log 2026-12-22): LLM-advantage router, R-conf-LR, H1 with domain."""
import csv
import json

import numpy as np
import pytest

from mixlens.routing import evaluate as E
from mixlens.routing import followup as F
from mixlens.routing import metrics as M
from mixlens.routing import router_data as RD
from mixlens.routing import routers as R
from mixlens.routing.preds import Pred
from routing_fixtures import ROOT, build_and_decide, common_args, load_script, make_world
from test_exploratory_scripts import load_expl

RCONF = {"phobert": "B3a", "xlmr": "B4"}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("followup")
    w = make_world(tmp, n_dev=200, n_test=120)
    build_and_decide(w)
    er = load_script("evaluate_routing")
    w["acc"] = tmp / "a.log"
    base = [*common_args(w), "--prices", str(w["prices"]), "--log", str(w["log"]), "--access-log", str(w["acc"]),
            "--figure", str(tmp / "f.pdf")]
    w["final"] = lambda: er.main(["--split", "test", *base, "--allow-uncommitted"])
    assert er.main(["--split", "dev", *base]) == 0
    w["cli"] = ["--data-dir", str(w["proc"]), "--preds-dir", str(w["preds"]), "--routing-dir", str(w["routing"]),
                "--seeds", "13", "42", "--log", str(w["log"]), "--access-log", str(w["acc"]),
                "--out-dir", str(tmp / "out"), "--n-boot", "30"]
    w["tmp"] = tmp
    return w


def _dev(w):
    return E.load_split(w["proc"], w["preds"], "dev", ["phobert", "xlmr"], [13, 42])


def test_holm_matches_known_values():
    assert F.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_fast_macro_f1_equals_metric():
    rng = np.random.default_rng(0)
    g, p = rng.integers(0, 3, 90), rng.integers(-1, 3, 90)
    lab = ["negative", "neutral", "positive"]
    assert F.f1_idx(g, p) == pytest.approx(M.macro_f1([lab[i] for i in g], [lab[i] if i >= 0 else None for i in p]))


def test_a_mix_is_rfull_and_adv_score_is_difference(world):
    d = _dev(world)
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    key = ("phobert", 13)
    X = E.make_batch(d, key, None)
    s = F.oof_scores(X, rd, key, "B3a")
    ref, _ = R.crossfit(lambda: R.make("R-full", rconf="B3a"), X, rd.label("a", key), rd.folds)
    assert np.allclose(s["a:mix"], ref)
    assert set(s) == {"rconf"} | {f"{t}:{f}" for t in ("a", "b", "adv") for f in ("conf", "mix")}
    assert s["adv:conf"].min() >= -1 and s["adv:conf"].min() < 0 < s["adv:conf"].max() <= 1


def test_adv_router_finds_llm_advantage_that_error_label_cannot():
    """Small-model errors are the same at every CMI, but the LLM is right only at high CMI: only the adv target can exploit it."""
    rng = np.random.default_rng(1)
    n = 1500
    cmi = rng.uniform(0, 40, n)
    small_ok, llm_ok = rng.random(n) < 0.7, rng.random(n) < np.where(cmi > 20, 0.95, 0.3)
    mix = np.column_stack([cmi] + [rng.normal(size=n) for _ in range(6)])
    probs = rng.dirichlet([1, 1, 1], n)
    X = R.Batch([str(i) for i in range(n)], probs, mix, np.full(n, 5))
    key = ("m", 1)
    a, b = RD.router_labels(small_ok, llm_ok)
    rd = RD.RouterData(X.ids, [], RD.make_folds(b), mix, X.n_tokens, llm_ok, [key], small_ok={key: small_ok},
                       label_a={key: a}, label_b={key: b})
    s = F.oof_scores(X, rd, key, "B3a")
    gain = lambda z: (llm_ok[z] * 1.0 - small_ok[z]).sum()
    top = lambda k: M.rank_send(s[k], X.ids, 0.2)
    assert gain(top("adv:mix")) > gain(top("a:mix")) + 50
    assert gain(top("adv:mix")) > gain(top("adv:conf")) + 50


def test_advantage_report_structure(world):
    res = F.advantage_report(_dev(world), RCONF, n_boot=30)
    assert res["status"] == "exploratory" and res["split"] == "dev"
    for fam in ("adv", "b"):
        ts = res["mix_minus_conf"][fam]
        assert len(ts) == 6 and all(0 < t["p_one_sided"] <= 1 and t["p_holm"] >= t["p_one_sided"] for t in ts)
        assert all(t["ci95"][0] <= t["ci95"][1] for t in ts)
    assert {t["name"] for t in res["decomposition"]} == {"combination", "features"}
    f = res["f1"]["phobert"]["0.2"]
    dec = {t["name"]: t["delta_f1"] for t in res["decomposition"] if t["model"] == "phobert" and t["budget"] == 0.2}
    assert dec["combination"] == pytest.approx(f["a:conf"] - f["rconf"])
    assert dec["features"] == pytest.approx(f["a:mix"] - f["a:conf"])
    assert res["verdict"] in ("a gain on dev worth testing on new data", "no gain found on dev")
    assert "llm" in res["f1"]["phobert"] and "small" in res["f1"]["phobert"]
    assert 0 <= res["share_high_sent"]["phobert"]["0.2"]["adv:mix"] <= 1


def _h1_rows(n=600, seed=3, cmi_effect=0.0):
    """Social is harder and has higher CMI; cmi_effect is the true effect of CMI within each domain."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        dom = ("social", "education", "ecommerce")[i % 3]
        cmi = rng.uniform(10, 40) if dom == "social" else rng.uniform(0, 15)
        lo = (0.3 if dom == "social" else 2.2) + cmi_effect * cmi
        for m in ("phobert", "xlmr"):
            rows.append({"id": str(i), "model": m, "seed": "13", "correct": int(rng.random() < 1 / (1 + np.exp(-lo))),
                         "cmi": cmi, "log_len": rng.normal(2, 0.3), "domain": dom})
    return rows


def test_h1_domain_removes_pure_domain_effect():
    r = F.h1_domain(_h1_rows(), n_boot=60)
    assert r["base"]["coef"]["cmi"] < 0 and r["base"]["ci95"]["cmi"][1] < 0          # confounded by domain: looks like an effect
    assert abs(r["with_domain"]["coef"]["cmi"]) < abs(r["base"]["coef"]["cmi"]) / 2
    assert r["verdict"] == "cannot be separated from domain"
    assert set(r["with_domain"]["coef"]) >= {"domain_education", "domain_ecommerce"}
    assert r["n_by_domain"] == {"social": 200, "education": 200, "ecommerce": 200}


def test_h1_domain_keeps_real_effect():
    r = F.h1_domain(_h1_rows(cmi_effect=-0.06), n_boot=60)
    assert r["with_domain"]["ci95"]["cmi"][1] < 0 and r["social_only"]["coef"]["cmi"] < 0
    assert r["verdict"] == "the association remains after adjusting for domain"


def test_h1_base_reproduces_stats_py():
    st = load_script("stats")
    rows = _h1_rows(n=150)
    a, b = st.h1(rows, n_boot=20), F.h1_domain(rows, n_boot=20)["base"]
    for t in ("cmi", "model", "cmi_x_model", "log_len"):
        assert b["coef"][t] == pytest.approx(a["coef"][t], abs=1e-6)
        assert b["ci95"][t] == pytest.approx(a["ci95"][t], abs=1e-6)


def test_clis(world):
    adv, h1d = load_expl("advantage_router"), load_expl("h1_domain")
    assert adv.main([*world["cli"], "--split", "test"]) == 2                     # analyses A and B are dev only
    assert adv.main(world["cli"]) == 0
    out = world["tmp"] / "out"
    r = json.loads((out / "advantage_router_dev.json").read_text(encoding="utf-8"))
    assert "meta" in r and "câu" not in json.dumps(r, ensure_ascii=False)
    asg = world["tmp"] / "assignment.csv"
    ids = [json.loads(x)["id"] for s in ("dev", "test")
           for x in (world["proc"] / f"{s}_mix.jsonl").read_text(encoding="utf-8").splitlines()]
    with asg.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "domain", "source"])
        w.writerows([i, ("social", "education", "ecommerce")[k % 3], "x"] for k, i in enumerate(ids))
    a = [*world["cli"], "--assignment", str(asg)]
    assert h1d.main(a) == 0
    assert h1d.main([*a, "--split", "test"]) == 2                                # no final evaluation yet
    assert world["final"]() == 0
    assert h1d.main([*a, "--split", "test"]) == 0
    t = json.loads((out / "h1_domain_test.json").read_text(encoding="utf-8"))
    assert t["post_hoc"] is True and t["split"] == "test" and t["with_domain"]["n_clusters"] == 120
    assert "exploratory h1_domain" in world["acc"].read_text(encoding="utf-8")


def _conf_rows(drop_by, n=900, seed=5):
    """p_max separates errors well, except in the group `drop_by` ("domain": all of social; "cmi": only CMI > 20)."""
    rng = np.random.default_rng(seed)
    rows, dom = [], {}
    for j in range(n):
        d = "social" if j % 3 else "education"
        cmi = float(rng.choice([5.0, 30.0])) if d == "social" else 5.0
        bad = d == "social" if drop_by == "domain" else cmi > 20
        wrong = rng.random() < 0.3
        p = rng.uniform(0.4, 1.0) if bad else (rng.uniform(0.4, 0.7) if wrong else rng.uniform(0.6, 1.0))
        r = {"id": str(j), "cmi": cmi}
        for k in ("m_1", "m_2"):
            r |= {f"{k}.label_a": int(wrong), f"{k}.p_max": p}
        rows.append(r)
        dom[str(j)] = d
    return rows, dom


def test_confidence_within_domain_separates_mixing_from_domain():
    rows, dom = _conf_rows("domain")
    r = F.confidence_within_domain(rows, dom, ["m_1", "m_2"], n_boot=100)["models"]["m"]
    assert r["within"]["ci95"][0] < 0 < r["within"]["ci95"][1]                     # within social: no difference by CMI
    assert r["verdict"] == "not detectable within social media" and r["domain_low_cmi"]["ci95"][0] > 0
    rows, dom = _conf_rows("cmi")
    r = F.confidence_within_domain(rows, dom, ["m_1", "m_2"], n_boot=100)["models"]["m"]
    assert r["within"]["ci95"][0] > 0 and r["verdict"] == "present within social media"
    g = r["groups"]
    assert set(g) == {"social_le20", "social_gt20", "other_le20"} and g["other_le20"]["n"] == 300
    assert r["within"]["estimate"] == pytest.approx(g["social_le20"]["auc_pmax"] - g["social_gt20"]["auc_pmax"])


def test_confidence_within_domain_cli(world, tmp_path):
    m = load_expl("confidence_within_domain")
    ids = [json.loads(x)["id"] for x in (world["proc"] / "dev_mix.jsonl").read_text(encoding="utf-8").splitlines()]
    asg = tmp_path / "a.csv"
    asg.write_text("id,domain\n" + "".join(f"{i},{'social' if k % 2 else 'education'}\n" for k, i in enumerate(ids)),
                   encoding="utf-8")
    a = [*world["cli"], "--assignment", str(asg)]
    assert m.main([*a, "--split", "test"]) == 2                                     # dev only
    assert m.main(a) == 0
    r = json.loads((world["tmp"] / "out" / "confidence_within_domain_dev.json").read_text(encoding="utf-8"))
    assert set(r["models"]) == {"phobert", "xlmr"} and "meta" in r


def _domain_world(n=900, seed=4):
    """The LLM is better on social and worse on education; confidence says nothing about it."""
    rng = np.random.default_rng(seed)
    lab = ["negative", "neutral", "positive"]
    ids = [f"{i:04d}" for i in range(n)]
    dom = {i: ("social", "education")[k % 2] for k, i in enumerate(ids)}
    gold = [lab[k] for k in rng.integers(0, 3, n)]
    pick = lambda g, acc: g if rng.random() < acc else lab[(lab.index(g) + 1) % 3]
    small = {}
    for s in (13, 42):
        rows = []
        for i, g in zip(ids, gold):
            y = pick(g, 0.6 if dom[i] == "social" else 0.9)
            c = rng.uniform(0.4, 1.0)
            p = [(1 - c) / 2] * 3
            p[lab.index(y)] = c
            rows.append(Pred(i, "phobert", s, y, p))
        small[("phobert", s)] = rows
    llm = [Pred(i, "llm", 1, pick(g, 0.95 if dom[i] == "social" else 0.6), None) for i, g in zip(ids, gold)]
    feat = {f: 0.0 for f in RD.MIX_FEATURES} | {"n_tokens": 5}
    return E.SplitData(ids, gold, small, llm, {i: dict(feat, cmi=float(rng.uniform(0, 40))) for i in ids}), dom


def test_domain_router_gains_when_advantage_depends_on_domain():
    d, dom = _domain_world()
    r = F.domain_router_report(d, dom, {"phobert": "B3a"}, n_boot=100)
    assert [t["budget"] for t in r["primary"]] == [0.1, 0.2, 0.3]
    assert all(t["delta_f1"] > 0 for t in r["primary"]) and r["verdict"] == "gain on dev"
    assert set(r["secondary"]) == {"adv_dom", "a_domx", "adv_domx_mix"}
    f = r["f1"]["phobert"]
    assert f["0.2"]["adv_domx"] - f["0.2"]["rconf"] == pytest.approx(r["primary"][1]["delta_f1"])
    assert f["social_to_llm"]["rate"] == pytest.approx(0.5) and f["social_to_llm"]["f1"] > f["small"]
    assert r["by_domain"]["social"]["llm_acc"] > r["by_domain"]["social"]["phobert_acc"]


def test_domain_router_no_gain_when_domain_is_noise():
    d, _ = _domain_world()
    rng = np.random.default_rng(0)
    r = F.domain_router_report(d, {i: str(rng.choice(["social", "education"])) for i in d.ids}, {"phobert": "B3a"}, n_boot=100)
    assert r["verdict"] == "no gain found on dev"


def test_domain_router_cli(world, tmp_path):
    m = load_expl("domain_router")
    ids = [json.loads(x)["id"] for x in (world["proc"] / "dev_mix.jsonl").read_text(encoding="utf-8").splitlines()]
    asg = tmp_path / "a.csv"
    asg.write_text("id,domain\n" + "".join(f"{i},{('social', 'education', 'ecommerce')[k % 3]}\n" for k, i in enumerate(ids)),
                   encoding="utf-8")
    a = [*world["cli"], "--assignment", str(asg)]
    assert m.main([*a, "--split", "test"]) == 2
    assert m.main(a) == 0
    r = json.loads((world["tmp"] / "out" / "domain_router_dev.json").read_text(encoding="utf-8"))
    assert len(r["primary"]) == 6 and "meta" in r


def test_better_llm_report_same_predictions_give_zero(world):
    d = _dev(world)
    r = F.better_llm_report(d, d.llm, RCONF, n_boot=30)
    assert r["llm"]["delta_f1"] == 0 and r["verdict_llm"] == "not better on dev"
    assert len(r["features"]) == 6 and all(t["delta_f1"] == 0 for t in r["rconf_new_minus_old"])
    assert r["n_changed"] == 0
    h = r["high_cmi"]
    assert h["n_changed"] == 0 and h["acc_old"] == h["acc_new"]
    assert h["n"] == sum(d.mix[i]["cmi"] > 20 for i in d.ids)


def test_better_llm_report_detects_better_llm(world):
    d = _dev(world)
    rng = np.random.default_rng(1)
    new = [Pred(p.id, p.model, p.seed, g if rng.random() < 0.8 else p.pred, None) for p, g in zip(d.llm, d.gold)]
    r = F.better_llm_report(d, new, RCONF, n_boot=100)
    assert r["llm"]["ci95"][0] > 0 and r["verdict_llm"] == "better on dev"
    t = r["features"][0]
    assert {"model", "budget", "delta_f1", "ci95", "p_one_sided", "p_holm"} <= set(t)
    f = r["f1"][t["model"]][str(t["budget"])]
    assert f["rfull_new"] - f["rconf_new"] == pytest.approx(t["delta_f1"])
    assert r["f1"]["phobert"]["0.2"]["rconf_new"] > r["f1"]["phobert"]["0.2"]["rconf_old"]


def test_better_llm_cli_needs_complete_domain(world, tmp_path):
    m = load_expl("better_llm")
    rows = [json.loads(x) for x in (world["preds"] / "llm_dev.jsonl").read_text(encoding="utf-8").splitlines()]
    dom = {r["id"]: ("education" if k % 2 else "social") for k, r in enumerate(rows)}
    asg, new = tmp_path / "a.csv", tmp_path / "new.jsonl"
    asg.write_text("id,domain\n" + "".join(f"{i},{x}\n" for i, x in dom.items()), encoding="utf-8")
    edu = [dict(r, prompt_sha256="x") for r in rows if dom[r["id"]] == "education"]
    a = [*world["cli"], "--assignment", str(asg), "--new-preds", str(new)]
    dump = lambda rs: new.write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
    assert m.main(a) == 2                                    # no file yet
    dump(edu[:-1])
    assert m.main(a) == 2                                    # incomplete run
    dump(edu)
    assert m.main([*a, "--prompt", str(asg)]) == 2           # not the approved prompt
    import hashlib
    sha = hashlib.sha256(asg.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    dump([dict(r, prompt_sha256=sha) for r in edu])
    assert m.main([*a, "--prompt", str(asg), "--split", "test"]) == 2
    assert m.main([*a, "--prompt", str(asg)]) == 0
    r = json.loads((world["tmp"] / "out" / "better_llm_dev.json").read_text(encoding="utf-8"))
    assert r["llm"]["delta_f1"] == 0 and set(r["by_domain"]) == {"education", "social"}


def test_subgroup_report_gap_follows_domain_not_cmi():
    d, dom = _domain_world()
    w = {"social": 3, "education": 1}
    r = F.subgroup_report(d, dom, {"phobert": "B3a"}, d.llm, high_mix=w, n_boot=100)
    g = r["gap"]["phobert"]
    assert g["social"]["le20"]["estimate"] > 0.2 and g["education"]["gt20"]["estimate"] < -0.1
    assert g["social"]["le20"]["n"] + g["social"]["gt20"]["n"] == 450
    c = r["gap_change_social"]["phobert"]
    assert c["ci95"][0] < 0 < c["ci95"][1] and r["verdict_gap"]["phobert"] == "advantage follows domain"
    want = (3 * g["social"]["gt20"]["estimate"] + g["education"]["gt20"]["estimate"]) / 4
    assert r["gap_reweighted"]["phobert"] == pytest.approx(want)
    assert {(x["subset"], x["budget"]) for x in r["h2"]} == {(s, b) for s in ("cmi_gt20", "social", "education") for b in (0.1, 0.2, 0.3)}
    assert r["verdict_h2"] in ("no subgroup gain on dev", "a subgroup gain on dev")
    assert [x["budget"] for x in r["social_rule_minus_rconf"]] == [0.3, 0.5]
    assert r["new_llm_minus_small"]["phobert"]["ci95"][0] <= r["new_llm_minus_small"]["phobert"]["estimate"]


def test_subgroups_cli(world, tmp_path):
    m = load_expl("subgroups")
    ids = [json.loads(x)["id"] for x in (world["proc"] / "dev_mix.jsonl").read_text(encoding="utf-8").splitlines()]
    asg = tmp_path / "a.csv"
    asg.write_text("id,domain,split,cmi_bin\n" + "".join(f"{i},{('social', 'education', 'ecommerce')[k % 3]},dev,0\n"
                   for k, i in enumerate(ids)) + "t1,social,test,>30\nt2,education,test,20-30\n", encoding="utf-8")
    new = tmp_path / "n.jsonl"
    new.write_text((world["preds"] / "llm_dev.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    a = [*world["cli"], "--assignment", str(asg), "--new-preds", str(new)]
    assert m.main([*a, "--split", "test"]) == 2
    assert m.main(a) == 0
    r = json.loads((world["tmp"] / "out" / "subgroups_dev.json").read_text(encoding="utf-8"))
    assert r["high_mix_test"] == {"education": 1, "social": 1} and len(r["h2"]) == 24 and "meta" in r


def test_budget_oracle_sends_only_beneficial_up_to_budget():
    ids = ["a", "b", "c", "d", "e"]
    gain = np.array([1, 0, 1, -1, 1])
    assert F.budget_oracle(gain, ids, 0.4).tolist() == [True, False, True, False, False]
    assert F.budget_oracle(gain, ids, 1.0).tolist() == [True, False, True, False, True]    # harmful or useless comments are not sent


def test_matched_report(world):
    d = _dev(world)
    dom = {i: ("social", "education")[k % 2] for k, i in enumerate(d.ids)}
    for p in d.llm:
        p.input_tokens, p.output_tokens = 100, 5
    r = F.matched_report(d, dom, RCONF, (0.2, 2.0), n_boot=30)
    assert len(r["mixing_given_length"]) == 6 and all("p_holm" in t for t in r["mixing_given_length"])
    f = r["f1"]["phobert"]["0.2"]
    t = next(t for t in r["mixing_given_length"] if (t["model"], t["budget"]) == ("phobert", 0.2))
    assert t["delta_f1"] == pytest.approx(f["conf_len_mix"] - f["conf_len"])
    assert f["conf_len_mix"] == pytest.approx(F.advantage_report(d, RCONF, n_boot=2)["f1"]["phobert"]["0.2"]["a:mix"])
    assert f["oracle"] >= f["rconf"]
    s = r["switches"]["phobert"]["all"]
    assert s["n"] == len(d.ids) and 0 <= s["beneficial"] <= 1 and s["net"] == pytest.approx(s["beneficial"] - s["harmful"])
    assert {"social", "education", "cmi_le20", "cmi_gt20", "gold_neutral"} <= set(r["switches"]["phobert"])
    assert r["cost_ratio"][0]["ratio"] == pytest.approx(1.0) and len(r["rconf_minus_small"]) == 6   # equal tokens → equal cost


def test_matched_routers_cli(world, tmp_path):
    m = load_expl("matched_routers")
    ids = [json.loads(x)["id"] for x in (world["proc"] / "dev_mix.jsonl").read_text(encoding="utf-8").splitlines()]
    asg = tmp_path / "a.csv"
    asg.write_text("id,domain\n" + "".join(f"{i},social\n" for i in ids), encoding="utf-8")
    a = [*world["cli"], "--assignment", str(asg), "--prices", str(world["prices"])]
    assert m.main(a) == 0
    assert "verdict" in json.loads((world["tmp"] / "out" / "matched_routers_dev.json").read_text(encoding="utf-8"))
    res = world["routing"] / "test_results.json"
    if not res.exists():
        assert m.main([*a, "--split", "test"]) == 2                 # no final evaluation yet
        assert world["final"]() == 0
    saved = res.read_text(encoding="utf-8")
    bad = json.loads(saved)
    bad["results"]["phobert_13"]["R-full"]["at_budget"][0]["f1"] += 0.01
    res.write_text(json.dumps(bad), encoding="utf-8")
    out = world["tmp"] / "out" / "matched_routers_test.json"
    assert m.main([*a, "--split", "test"]) == 2 and not out.exists()  # stops without writing if the stored numbers are not reproduced
    res.write_text(saved, encoding="utf-8")
    assert m.main([*a, "--split", "test"]) == 0
    t = json.loads(out.read_text(encoding="utf-8"))
    assert t["post_hoc"] is True and len(t["mixing_given_length"]) == len(t["mixing_given_length_exact"]) == 6
    assert all("p_holm" in x for x in t["mixing_given_length"]) and "p_one_sided" not in t["mixing_given_length_exact"][0]
    assert t["verdict"] in ("agrees with the dev result", "disagrees with the dev result")
    got = t["f1"]["phobert"]["0.2"]["conf_len_mix"]
    want = json.loads(saved)["seed_mean"]["phobert"]["R-full"]["at_budget"][1]["f1"]
    assert got == pytest.approx(want) and 0 <= t["rate"]["phobert"]["0.2"]["conf_len"] <= 1
    assert "exploratory matched_routers (post-hoc)" in world["acc"].read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        m.main([*a, "--split", "test"])                              # runs only once


def test_rescue_harm_report(world):
    d = _dev(world)
    dom = {i: ("social", "education")[k % 2] for k, i in enumerate(d.ids)}
    r = F.rescue_harm_report(d, dom, RCONF, n_boot=30)
    c = r["counts"]["phobert"]["0.2"]["conf_len_mix"]
    assert len(c["per_seed"]) == 2 and c["n_sent"] == round(0.2 * len(d.ids))
    s = c["per_seed"][0]["all"]
    assert s["net"] == s["rescue"] - s["harm"] and 0 <= s["rescue"] + s["harm"] <= c["n_sent"]
    assert s["rescue"] == sum(c["per_seed"][0][k]["rescue"] for k in ("social", "education"))
    assert s["harm"] == sum(c["per_seed"][0][f"gold_{k}"]["harm"] for k in ("negative", "neutral", "positive"))
    # the net count must match the difference in accuracy
    t = next(t for t in r["error_target"] if (t["model"], t["budget"]) == ("phobert", 0.2))
    net = lambda n: np.mean([x["all"]["net"] for x in r["counts"]["phobert"]["0.2"][n]["per_seed"]])
    assert t["delta_acc"] == pytest.approx((net("conf_len_mix") - net("conf_len")) / len(d.ids))
    m = F.matched_report(d, dom, RCONF, (0.2, 2.0), n_boot=2)
    ref = next(t for t in m["mixing_given_length"] if (t["model"], t["budget"]) == ("phobert", 0.2))
    assert t["delta_f1"] == pytest.approx(ref["delta_f1"])
    assert set(t["delta_f1_class"]) == {"negative", "neutral", "positive"}
    assert np.mean(list(t["delta_f1_class"].values())) == pytest.approx(t["delta_f1"])
    assert len(r["signed_target"]) == 6 and all("p_holm" in x for x in r["signed_target"])
    assert "signed_conf_len_mix" in r["counts"]["xlmr"]["0.1"]


def test_sent_overlap_and_gold_swap(world):
    d = _dev(world)
    same = F.sent_overlap(d, d.mix, RCONF)
    assert all(x["share_changed"] == 0 for x in same)
    some = {i: d.mix[i] for i in d.ids[:20]}
    z = F.gold_tag_decisions(d, some, RCONF)
    assert len(z) == 6 and all(x["n"] == 20 and x["n_changed"] == 0 for x in z)       # same features → no change
    alt = {i: {**v, "cmi": 50.0, "en_ratio": 0.5, "switch_points": 9, "unk_ratio": 1.0} for i, v in some.items()}
    assert any(x["n_changed"] > 0 for x in F.gold_tag_decisions(d, alt, RCONF))


def test_split_clean_cli(world, tmp_path):
    m = load_expl("split_clean_audit")
    ids = [json.loads(x)["id"] for x in (world["proc"] / "dev_mix.jsonl").read_text(encoding="utf-8").splitlines()]
    asg = tmp_path / "a.csv"
    asg.write_text("id,domain\n" + "".join(f"{i},social\n" for i in ids), encoding="utf-8")
    a = [*world["cli"], "--assignment", str(asg), "--prices", str(world["prices"]), "--clean-mix", str(world["proc"] / "dev_mix.jsonl"),
         "--gold", str(tmp_path / "none.jsonl")]
    assert m.main(a) == 0
    r = json.loads((world["tmp"] / "out" / "split_clean_dev.json").read_text(encoding="utf-8"))
    assert r["verdict_clean"] in ("the dev result persists", "does not persist") and r["migration"]["n_changed_cmi"] == 0
    assert len(r["mixing_given_length_clean"]) == 6 and r["rescue_harm"]["counts"]


def test_matched_test_report_check_can_skip_rfull(world):
    if not (world["routing"] / "test_results.json").exists():
        assert world["final"]() == 0
    stored = json.loads((world["routing"] / "test_results.json").read_text(encoding="utf-8"))["results"]
    dev, test = (E.load_split(world["proc"], world["preds"], s, ["phobert", "xlmr"], [13, 42]) for s in ("dev", "test"))
    alt = F._with_mix(test, {i: {**m, "cmi": 50.0 - m["cmi"], "switch_points": k % 7} for k, (i, m) in enumerate(test.mix.items())})
    with pytest.raises(ValueError):
        F.matched_test_report(dev, alt, RCONF, stored, n_boot=2)
    r = F.matched_test_report(dev, alt, RCONF, stored, n_boot=2, check=("rconf",))
    assert len(r["mixing_given_length"]) == 6 and len(r["rfull_minus_rconf"]) == 6
    dom = {i: ("social", "education")[k % 2] for k, i in enumerate(test.ids)}
    c = F.rescue_harm_test_report(dev, test, dom, RCONF, stored)
    same = F.matched_test_report(dev, test, RCONF, stored, n_boot=2)
    for how in ("thr", "exact"):
        cell = c["counts"][how]["phobert"]["0.2"]["conf_len_mix"]
        s = cell["per_seed"][0]
        assert len(cell["per_seed"]) == 2 and s["all"]["rescue"] == s["social"]["rescue"] + s["education"]["rescue"]
        assert s["all"]["net"] == s["all"]["rescue"] - s["all"]["harm"]
    assert np.mean([s["n_sent"] for s in c["counts"]["thr"]["phobert"]["0.2"]["rconf"]["per_seed"]]) / len(test.ids) == pytest.approx(
        same["rate"]["phobert"]["0.2"]["rconf"])


def test_split_clean_cli_test_runs_once(world, tmp_path):
    m = load_expl("split_clean_audit")
    if not (world["routing"] / "test_results.json").exists():
        assert world["final"]() == 0
    ids = [json.loads(x)["id"] for s in ("dev", "test") for x in (world["proc"] / f"{s}_mix.jsonl").read_text(encoding="utf-8").splitlines()]
    asg = tmp_path / "a.csv"
    asg.write_text("id,domain\n" + "".join(f"{i},social\n" for i in ids), encoding="utf-8")
    a = [*world["cli"], "--split", "test", "--assignment", str(asg), "--clean-mix", str(world["proc"] / "dev_mix.jsonl"),
         "--clean-mix-test", str(world["proc"] / "test_mix.jsonl")]
    assert m.main(a) == 0
    r = json.loads((world["tmp"] / "out" / "split_clean_test.json").read_text(encoding="utf-8"))
    assert r["post_hoc"] is True and r["verdict_clean"] in ("the test result persists", "does not persist")
    assert r["migration"]["n_changed_cmi"] == 0 and set(r["rescue_harm"]["counts"]) == {"thr", "exact"}
    assert "exploratory split_clean_audit (post-hoc)" in world["acc"].read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        m.main(a)


# ---- Q: interaction of CMI and confidence ----

def test_interaction_router_uses_what_the_additive_one_cannot():
    """p_max signals errors one way at low CMI and the other way at high CMI: the additive router cannot learn this, the interaction router can."""
    rng = np.random.default_rng(3)
    n = 2000
    cmi, pm = rng.uniform(0, 50, n), rng.uniform(0.4, 1.0, n)
    wrong = (rng.random(n) < np.where((cmi > 25) == (pm > 0.7), 0.8, 0.1)).astype(int)
    probs = np.column_stack([pm, (1 - pm) * 0.6, (1 - pm) * 0.4])
    X = R.Batch([str(i) for i in range(n)], probs, np.column_stack([cmi] + [rng.normal(size=n) for _ in range(6)]), np.full(n, 5))
    folds = np.arange(n) % 5
    auc = lambda mk: F.auc(wrong, R.crossfit(mk, X, wrong, folds)[0])
    assert auc(lambda: F.RFullInteract("B3a")) > 0.75 > 0.65 > auc(lambda: R.make("R-full", rconf="B3a"))


def test_interaction_scaling_uses_training_rows_only():
    rng = np.random.default_rng(4)
    mk = lambda n, shift: R.Batch([str(i) for i in range(n)], rng.dirichlet([1, 1, 1], n), rng.normal(size=(n, 7)) + shift, np.full(n, 5))
    tr, te = mk(60, 0), mk(10, 100)
    r = F.RFullInteract("B3a").fit(tr, np.arange(60) % 2)
    before = [x.copy() for x in r.scale]
    r.score(te)
    assert all(np.array_equal(a, b) for a, b in zip(before, r.scale)) and abs(r.scale[0][0]) < 1
    assert r.features(tr).shape[1] == R.make("R-full", rconf="B3a").features(tr).shape[1] + 3


def test_interaction_report_reproduces_the_matched_contrast(world):
    d = _dev(world)
    dom = {i: "social" if j % 2 else "education" for j, i in enumerate(d.ids)}
    ref = F.matched_report(d, dom, RCONF, (0.2, 2.0), n_boot=5)["mixing_given_length"]
    r = F.interaction_report(d, dom, RCONF, n_boot=5)
    assert [t["delta_f1"] for t in r["additive_minus_conf_len"]] == pytest.approx([t["delta_f1"] for t in ref])
    assert len(r["interact_minus_conf_len"]) == 6 and all("p_holm" in t for t in r["interact_minus_conf_len"])
    assert set(r["auc"]["phobert"]) == {"all", "social"} and "gbm_mix_minus_gbm_conf_len" in r
    assert r["split"] == "dev" and r["verdict"].endswith("on dev")


def test_interaction_cli_refuses_test(world):
    m = load_expl("interaction_routers")
    assert m.main([*world["cli"], "--split", "test"]) == 2


# ---- S: a stronger LLM ----

def _strong(d, p_right, seed=5):
    """A fake LLM that is right with probability p_right."""
    rng = np.random.default_rng(seed)
    lab = ["negative", "neutral", "positive"]
    return [Pred(p.id, "llm", 2027, g if rng.random() < p_right else lab[(lab.index(g) + 1) % 3], None) for p, g in zip(d.llm, d.gold)]


def test_stronger_llm_condition_needs_both_models_above_zero(world):
    d = _dev(world)
    dom = {i: "social" if j % 2 else "education" for j, i in enumerate(d.ids)}
    good = F.stronger_llm_report(d, _strong(d, 1.0), dom, RCONF, n_boot=40)
    bad = F.stronger_llm_report(d, _strong(d, 0.0), dom, RCONF, n_boot=40)
    assert good["condition"]["met"] and not bad["condition"]["met"]
    assert set(good["condition"]["high_cmi"]) == {"phobert", "xlmr"} and good["condition"]["n_high"] > 0
    assert good["llm"]["accuracy"]["all"] == 1.0 and bad["llm"]["accuracy"]["all"] == 0.0


def test_stronger_llm_unreadable_answers_break_the_condition(world):
    d = _dev(world)
    dom = {i: "social" for i in d.ids}
    llm = _strong(d, 1.0)
    llm[:5] = [Pred(p.id, "llm", 2027, None, None) for p in llm[:5]]            # 2.5%
    r = F.stronger_llm_report(d, llm, dom, RCONF, n_boot=20)
    assert r["unparseable"] == pytest.approx(5 / len(d.ids)) and not r["condition"]["met"]


def test_stronger_llm_report_with_the_old_llm_equals_the_matched_contrast(world):
    d = _dev(world)
    dom = {i: "social" if j % 2 else "education" for j, i in enumerate(d.ids)}
    r = F.stronger_llm_report(d, d.llm, dom, RCONF, n_boot=5, label="a")
    ref = F.matched_report(d, dom, RCONF, (0.2, 2.0), n_boot=5)["mixing_given_length"]
    assert [t["delta_f1"] for t in r["main"]] == pytest.approx([t["delta_f1"] for t in ref])
    assert all("p_holm" in t for t in r["main"]) and len(r["main"]) == 6
    assert len(r["interact_minus_conf_len"]) == len(r["rfull_minus_rconf"]) == 6
    assert r["router_label"] == "a" and set(r["positives_b"]) == {"phobert_13", "phobert_42", "xlmr_13", "xlmr_42"}
    assert {"rescue", "harm"} == set(r["switches"]["phobert"]["0.1"]["conf_len"])
    assert F.stronger_llm_report(d, d.llm, dom, RCONF, n_boot=5)["router_label"] == RD.choose_label(r["positives_b"])


def test_stronger_llm_cli_checks_ids_prompts_and_split(world, tmp_path):
    import hashlib
    m = load_expl("stronger_llm")
    d = _dev(world)
    dom = {i: ("education" if j % 3 == 0 else "social") for j, i in enumerate(d.ids)}
    asg, edu_p, reg_p = tmp_path / "a.csv", tmp_path / "edu.txt", tmp_path / "reg.txt"
    asg.write_text("id,domain\n" + "".join(f"{i},{x}\n" for i, x in dom.items()), encoding="utf-8")
    edu_p.write_text("E", encoding="utf-8"); reg_p.write_text("R", encoding="utf-8")
    sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
    row = lambda i, s: {"id": i, "model": "llm", "seed": 2027, "pred": "neutral", "probs": None, "mc_probs": None, "input_tokens": 9,
                        "output_tokens": 1, "latency_ms": 1.0, "name": "qwen4-max", "served_provider": "Alibaba", "service_tier": None, "prompt_sha256": sha(s)}
    edu, rest = tmp_path / "edu.jsonl", tmp_path / "rest.jsonl"
    dump = lambda p, rows: p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    dump(edu, [row(i, "E") for i in dom if dom[i] == "education"])
    dump(rest, [row(i, "R") for i in dom if dom[i] != "education"])
    a = [*world["cli"], "--assignment", str(asg), "--edu-preds", str(edu), "--rest-preds", str(rest), "--edu-prompt", str(edu_p), "--rest-prompt", str(reg_p)]
    assert m.main([*a, "--split", "test"]) == 2
    assert m.main(a) == 0
    assert "verdict" in json.loads((world["tmp"] / "out" / "stronger_llm_dev.json").read_text(encoding="utf-8"))
    assert m.main([*a, "--llm-targets"]) == 0 and (world["tmp"] / "out" / "stronger_llm_targets_dev.json").exists()
    dump(rest, [row(i, "E") for i in dom if dom[i] != "education"])               # wrong prompt
    assert m.main(a) == 2
    dump(rest, [row(i, "R") for i in dom if dom[i] != "education"][1:])           # a comment is missing
    assert m.main(a) == 2


# ---- T: targets that depend on the LLM ----

def _cmi_world(n=900, seed=6):
    """The small model errs equally at every CMI; the LLM is right only at high CMI. Targets that depend on the LLM must be able to use mixing."""
    rng = np.random.default_rng(seed)
    lab, ids = ["negative", "neutral", "positive"], [f"i{j:04d}" for j in range(n)]
    gold = [lab[k] for k in rng.integers(0, 3, n)]
    cmi = rng.uniform(0, 45, n)
    wrong = lambda g: lab[(lab.index(g) + 1) % 3]
    probs = rng.dirichlet([2, 2, 2], n)
    small = {("phobert", s): [Pred(i, "phobert", s, g if rng.random() < 0.6 else wrong(g), [float(x) for x in p]) for i, g, p in zip(ids, gold, probs)] for s in (1, 2)}
    llm = [Pred(i, "llm", 1, g if rng.random() < (0.95 if c > 20 else 0.2) else wrong(g), None) for i, g, c in zip(ids, gold, cmi)]
    zero = {f: 0.0 for f in RD.MIX_FEATURES}
    mix = {i: zero | {"cmi": float(c), "n_tokens": 6} for i, c in zip(ids, cmi)}
    return E.SplitData(ids, gold, small, llm, mix)


def test_llm_targets_find_mixing_when_it_marks_where_the_llm_is_right():
    d = _cmi_world()
    r = F.llm_target_report(d, d.llm, {"phobert": "B3a"}, n_boot=300)
    assert r["verdict"] == "mixing helps on dev"
    assert min(t["delta_f1"] for t in r["main"]) > 0.02 and {t["target"] for t in r["main"]} == {"b", "signed"}


def test_llm_target_report_shape_and_signed_scores(world):
    d = _dev(world)
    r = F.llm_target_report(d, _strong(d, 0.8), RCONF, n_boot=5)
    assert len(r["main"]) == 12 and all("p_holm" in t for t in r["main"])
    assert len(r["interact_minus_conf_len"]) == len(r["mix_minus_rconf"]) == 12
    assert set(r["f1"]["phobert"]["0.1"]) == {"rconf"} | {f"{t}:{n}" for t in ("b", "signed") for n in ("conf_len", "conf_len_mix", "interact")}
    same = F.rescue_harm_report(d, {i: "social" for i in d.ids}, RCONF, n_boot=2)["signed_target"]
    old = [t["delta_f1"] for t in F.llm_target_report(d, d.llm, RCONF, n_boot=2)["main"] if t["target"] == "signed"]
    assert old == pytest.approx([t["delta_f1"] for t in same])
