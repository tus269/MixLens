"""scripts/export_paper.py: numbers and tables for the paper, generated from results/."""
import json
import re

import pytest

from routing_fixtures import ROOT, build_and_decide, common_args, load_script, make_world

xp = load_script("export_paper")
er = load_script("evaluate_routing")


def _w(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _macros(tex: str) -> dict:
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*%", tex))


def test_empty_results_give_tbd_for_every_macro(tmp_path):
    out = tmp_path / "gen"
    assert xp.main(["--results", str(tmp_path / "results"), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert {"LidMacroFone", "LidKappa", "RconfChoice", "NRouterPos", "HTwoDecision", "FoneLlm"} <= set(m)
    assert all(v.startswith("\\TBD{") for v in m.values())
    # LaTeX macro names must not contain digits.
    assert all(re.fullmatch(r"[A-Za-z]+", k) for k in m)
    assert "\\TBD{" in (out / "tab_routing.tex").read_text(encoding="utf-8")
    assert "\\TBD{" in (out / "tab_hypotheses.tex").read_text(encoding="utf-8")


def test_values_and_source_comments(tmp_path):
    r = tmp_path / "results"
    _w(r / "lid/eval.json", {"macro_f1": 0.91234, "n_tokens": 5000})
    _w(r / "lid/kappa_lid.json", {"n_sentences": 100, "word_tokens": {"n": 1500, "kappa": 0.8766, "agreement": 0.95}})
    _w(r / "labels/kappa.json", {"llm_vs_human": {"random": {"kappa": 0.71}, "high": {"kappa": 0.55}},
                                 "human_vs_human": {"kappa": 0.8}})
    _w(r / "routing/router_label_choice.json", {"label": "b", "counts_b": {"phobert_13": 140, "xlmr_13": 120},
                                                "counts_a": {"phobert_13": 300, "xlmr_13": 280}})
    _w(r / "routing/rconf_choice.json", {"rconf": {"phobert": "B4", "xlmr": "B3a"}})
    _w(r / "stats/h2.json", {"decision": "refuted", "tests": [
        {"model": "phobert", "budget": 0.2, "delta_f1": -0.004, "p_holm": 0.9},
        {"model": "xlmr", "budget": 0.3, "delta_f1": 0.012, "p_holm": 0.21}]})
    out = tmp_path / "gen"
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    tex = (out / "numbers.tex").read_text(encoding="utf-8")
    m = _macros(tex)
    assert m["LidMacroFone"] == "0.912"
    assert m["LidKappa"] == "0.877"
    assert m["KappaLlmRandom"] == "0.710" and m["KappaLlmHigh"] == "0.550"
    assert m["RouterLabel"] == "(b)"
    assert m["NRouterPos"] == "120"                      # minimum over (model, seed), for the chosen label
    assert m["RconfChoice"] == "temperature-scaled softmax for PhoBERT and maximum softmax for XLM-R"
    assert m["HTwoDecision"] == "not supported"
    assert m["HTwoMaxDelta"] == "0.012"
    # Every line with a value must name its source file.
    line = next(x for x in tex.splitlines() if x.startswith("\\newcommand{\\LidMacroFone}"))
    assert "lid/eval.json" in line
    # Without a number it stays \TBD, never a made-up value.
    assert m["FoneLlm"].startswith("\\TBD{")


def test_negative_numbers_use_math_minus(tmp_path):
    assert xp.fmt(-0.0123) == "$-$0.012"
    assert xp.fmt(0.5, 1) == "0.5"
    assert xp.fmt(None) is None


def test_routing_table_from_real_test_results(tmp_path):
    w = make_world(tmp_path, n_dev=150, n_test=60)
    build_and_decide(w)
    base = [*common_args(w), "--prices", str(w["prices"]), "--log", str(w["log"]),
            "--access-log", str(tmp_path / "a.log"), "--figure", str(tmp_path / "f.pdf")]
    assert er.main(["--split", "dev", *base]) == 0
    assert er.main(["--split", "test", *base, "--allow-uncommitted"]) == 0
    routing = w["routing"]
    results = routing.parent
    out = tmp_path / "gen"
    assert xp.main(["--results", str(results), "--routing-dir", str(routing), "--out-dir", str(out)]) == 0
    tab = (out / "tab_routing.tex").read_text(encoding="utf-8")
    assert "\\TBD{" not in tab
    assert "\\begin{tabular}" in tab and "\\toprule" in tab
    assert "\\Rfull" in tab and "Small model only" in tab and "LLM only" in tab
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert not m["FoneLlm"].startswith("\\TBD")
    assert re.fullmatch(r"\d+(\{,\}\d{3})?", m["NTestFinal"])


def test_tbd_text_is_latex_safe(tmp_path):
    out = tmp_path / "gen"
    assert xp.main(["--results", str(tmp_path / "results"), "--out-dir", str(out)]) == 0
    for line in (out / "numbers.tex").read_text(encoding="utf-8").splitlines():
        if not line.startswith("\\newcommand"):
            continue
        body = line.rsplit("} %", 1)[0]
        # An unescaped % in a value would turn the rest of the line into a LaTeX comment.
        assert re.search(r"(?<!\\)%", body) is None, line
        assert body.count("{") == body.count("}") + 1, line


def test_result_section_macros(tmp_path):
    r = tmp_path / "results"
    _w(r / "stats/h1.json", {"coef": {"cmi": -0.02, "cmi_x_model": -0.01}, "h1a": "confirmed", "h1b": "refuted",
                             "ci95": {"cmi": [-0.03, -0.01], "cmi_x_model": [-0.025, 0.004]},
                             "coef_per_10_cmi": {"cmi": -0.2, "cmi_x_model": -0.1}})
    _w(r / "stats/h2.json", {"decision": "refuted", "tests": [
        {"model": "phobert", "budget": 0.2, "delta_f1": -0.004, "ci95": [-0.02, 0.01], "p_holm": 0.9},
        {"model": "xlmr", "budget": 0.3, "delta_f1": 0.012, "ci95": [-0.003, 0.027], "p_holm": 0.21}]})
    _w(r / "stats/h3.json", {"decision": "confirmed", "passing": [
        {"model": "phobert", "router": "R-full", "budget": 0.3, "rate": 0.29, "f1_share_of_llm": 0.96,
         "cost_share_of_llm": 0.31}], "configs": []})
    _w(r / "stats/h5.json", {"decision": "confirmed", "kappa": {"random": 0.74, "high": 0.52}, "difference": 0.22,
                             "ci95": [0.05, 0.4]})
    out = tmp_path / "gen"
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert m["HOneOrTenCmi"] == "0.819"                   # exp(10 × −0.02)
    assert m["HOneCoefInter"] == "$-$0.010" and m["HOneCiInter"] == "[$-$0.025, 0.004]"
    assert m["HTwoBestModel"] == "XLM-R" and m["HTwoBestBudget"] == "30\\%"
    assert m["HTwoBestCi"] == "[$-$0.003, 0.027]" and m["HTwoBestPHolm"] == "0.210"
    assert m["HThreeBestConfig"] == "\\Rfull{} with PhoBERT at 30\\%" and xp.router_tex("B3b") == "margin"
    assert m["HThreeBestFoneShare"] == "96\\%" and m["HThreeBestCostShare"] == "31\\%" and m["HThreeBestRate"] == "29\\%"
    assert m["HFiveKappaRandom"] == "0.740" and m["HFiveKappaHigh"] == "0.520"


def test_h3_best_config_when_none_passes(tmp_path):
    r = tmp_path / "results"
    _w(r / "stats/h3.json", {"decision": "refuted", "passing": [], "configs": [
        {"model": "xlmr", "router": "B4", "budget": 0.3, "rate": 0.31, "f1_share_of_llm": 0.99, "cost_share_of_llm": 0.3},
        {"model": "xlmr", "router": "B4", "budget": 0.2, "rate": 0.2, "f1_share_of_llm": 0.91, "cost_share_of_llm": 0.2},
        {"model": "phobert", "router": "B7", "budget": 0.3, "rate": 0.3, "f1_share_of_llm": 0.93, "cost_share_of_llm": 0.4}]})
    out = tmp_path / "gen"
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    # If no configuration passes: report the one with the highest F1 share among those sending ≤ 30%.
    assert m["HThreeBestConfig"] == "\\Rmix{} with PhoBERT at 30\\%"
    assert m["HThreeBestFoneShare"] == "93\\%"


def test_routing_table_shows_models_side_by_side(tmp_path):
    r = tmp_path / "results"
    row = lambda f, rate=0.2: {"apgr": 0.4, "at_budget": [{"budget": b, "f1": f, "rate": rate} for b in (0.1, 0.2, 0.3, 0.5)]}
    one = lambda best: {"_reference": {"B0": {"f1": 0.6}, "B1": {"f1": 0.8}},
                        **{n: row(0.7) for n in ("B2", "B3b", "B3c", "B4", "B7", "R-full")},
                        "B3a": row(best), "B5a": row(0.65, 1.0), "Oracle": row(0.9)}
    _w(r / "routing/test_results.json", {"n": 1200, "rconf": {"phobert": "B3a", "xlmr": "B4"},
                                         "seed_mean": {"phobert": one(0.75), "xlmr": one(0.69)}, "results": {}})
    out = tmp_path / "gen"
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    rows = {x.split(" & ")[0]: x for x in (out / "tab_routing.tex").read_text(encoding="utf-8").splitlines() if " & " in x}
    assert not any(c in " ".join(rows) for c in ("(B", "Margin", "Entropy"))           # no internal codes, no extra variants
    assert rows["Maximum softmax$^{\\dagger}$"].count("\\textbf{0.750}") == 4 and "0.690" in rows["Maximum softmax$^{\\dagger}$"]   # best in each column
    # Tied scores make these two rows send almost every comment, so they are not in the routing table (still in the APGR table).
    assert "Oracle" not in rows and "Seed disagreement" not in rows
    short = (out / "tab_routing_short.tex").read_text(encoding="utf-8")
    assert "50\\%" not in short and short.count("30\\%") == 2 and "Maximum softmax$^{\\dagger}$ & \\textbf{0.750}" in short
    assert "Scaled softmax$^{\\ddagger}$ & " in short   # R-conf of each small model (test_results.json: rconf)
    assert "Sent by \\Rconf (\\%) & 20.0 & 20.0" in short and "Sent by" not in " ".join(rows)
    assert rows["Small model only"].count("0.600") == 2 and "APGR" not in " ".join(rows.values())
    assert "Oracle & 0.400" in (out / "tab_apgr.tex").read_text(encoding="utf-8")


def test_hypotheses_table_states_claim_and_evidence(tmp_path):
    r = tmp_path / "results"
    _w(r / "stats/h2.json", {"decision": "refuted", "tests": []})
    out = tmp_path / "gen"
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    t = (out / "tab_hypotheses.tex").read_text(encoding="utf-8")
    row = next(x for x in t.splitlines() if x.startswith("\\textbf{H2}"))
    assert "30\\% of calls" in t   # H3: the registered cap on calls
    assert "\\HTwoMaxUpper" in row and "not supported" in row and "refuted" not in t and "\\TBD{not run}" in t


def test_repeated_model_names_are_grouped():
    rows = ["PhoBERT & 10\\% & 1 \\\\", "PhoBERT & 20\\% & 2 \\\\", "XLM-R & 10\\% & 3 \\\\"]
    assert xp.group_rows(rows) == [rows[0], " & 20\\% & 2 \\\\", "\\addlinespace", rows[2]]


def test_label_b_count_macro_for_fallback_sentence(tmp_path):
    r = tmp_path / "results"
    _w(r / "routing/router_label_choice.json", {"label": "a", "counts_b": {"phobert_13": 134, "xlmr_42": 111},
                                                "counts_a": {"phobert_13": 286, "xlmr_42": 258}})
    out = tmp_path / "gen"
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert m["NRouterPosBMax"] == "134"    # the most positives label (b) reaches, hence the fallback (a)
    assert m["NRouterPos"] == "258"


def test_setup_section_macros(tmp_path):
    r = tmp_path / "results"
    _w(r / "lid/eval.json", {"macro_f1": 0.73, "n_tokens": 10680,
                             "per_label": {"en": {"f1": 0.8038}, "unk": {"f1": 0.2786}, "vi": {"f1": 0.966}}})
    _w(r / "labels/kappa.json", {"human_vs_human": {"n": 50, "kappa": 0.6948, "ci95": [0.4146, 0.9047]}})
    out = tmp_path / "gen"
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert m["LidNTokens"] == "10{,}680"
    assert m["LidFoneEn"] == "0.804" and m["LidFoneUnk"] == "0.279"
    assert m["KappaHumansN"] == "50"
    assert m["KappaHumansCi"] == "[0.415, 0.905]"


def _h2_world(r):
    _w(r / "stats/h2.json", {"decision": "refuted", "tests": [
        {"model": "phobert", "budget": 0.1, "delta_f1": -0.00421, "ci95": [-0.011, 0.0021], "p_holm": 1.0, "p_mcnemar": 1.0},
        {"model": "xlmr", "budget": 0.1, "delta_f1": -0.00598, "ci95": [-0.0113, -0.0009], "p_holm": 1.0,
         "p_mcnemar": 0.0241}]})
    _w(r / "routing/test_results.json", {"n": 1200, "rconf": {"phobert": "B3a", "xlmr": "B4"}, "seed_mean": {
        "phobert": {"B3a": {"at_budget": [{"budget": 0.1, "rate": 0.0867, "f1": 0.83}]},
                    "R-full": {"at_budget": [{"budget": 0.1, "rate": 0.088, "f1": 0.826}]}},
        "xlmr": {"B4": {"at_budget": [{"budget": 0.1, "rate": 0.096, "f1": 0.829}]},
                 "R-full": {"at_budget": [{"budget": 0.1, "rate": 0.091, "f1": 0.823}]}}}})


def test_h2_table_lists_each_test_with_rates(tmp_path):
    r = tmp_path / "results"
    _h2_world(r)
    out = tmp_path / "gen"
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    tab = (out / "tab_h2.tex").read_text(encoding="utf-8")
    row = next(x for x in tab.splitlines() if x.startswith("XLM-R"))
    assert "10\\%" in row and "$-$0.006" in row and "[$-$0.011, $-$0.001]" in row
    assert "0.024" in row and "1.000" in row
    assert "9\\%" in row and "10\\%" in row          # actual share sent: R-full 9%, R-conf 10%


def test_h2_table_placeholder_without_stats(tmp_path):
    out = tmp_path / "gen"
    assert xp.main(["--results", str(tmp_path / "results"), "--out-dir", str(out)]) == 0
    assert "\\TBD{" in (out / "tab_h2.tex").read_text(encoding="utf-8")


def test_h3_cost_macros(tmp_path):
    r = tmp_path / "results"
    _w(r / "stats/h3.json", {"decision": "confirmed", "passing": [
        {"model": "phobert", "router": "B2", "budget": "0.1", "rate": 0.1, "f1_share_of_llm": 1.03, "cost_share_of_llm": 0.11},
        {"model": "xlmr", "router": "B2", "budget": "0.2", "rate": 0.2, "f1_share_of_llm": 1.02, "cost_share_of_llm": 0.22},
        {"model": "xlmr", "router": "B4", "budget": "0.1", "rate": 0.1, "f1_share_of_llm": 1.05, "cost_share_of_llm": 0.11}],
        "llm_only": {"phobert": {"f1": 0.7856, "cost_per_1000": 0.14458}, "xlmr": {"f1": 0.7856, "cost_per_1000": 0.14458}}})
    _w(r / "routing/test_results.json", {"n": 1200, "seed_mean": {
        "phobert": {"_reference": {"B0": {"f1": 0.8161, "cost_per_1000": 0.00105}, "B1": {"f1": 0.7856}}}}})
    out = tmp_path / "gen"
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert m["HThreeNRandomPassing"] == "2"
    assert m["CostLlmPerK"] == "0.145"
    assert m["SmallShareOfLlmPhobert"] == "104\\%"


# ---- Section 6 (exploratory): macros and tables generated from results/exploratory/ ----

def _curve(*f1s):
    return {"at_budget": [{"budget": B, "rate": B, "f1": f} for B, f in zip((0.1, 0.2, 0.3), f1s)]}


def _expl_world(r):
    E = r / "exploratory"
    grp = lambda er, auc, ece, acc, res: {"error_rate": er, "auc_pmax": auc, "ece": ece, "llm_acc": acc,
                                          "llm_rescue": res}
    for split, d in (("dev", 0.2), ("test", 0.13)):
        _w(E / f"confidence_by_cmi_{split}.json", {
            "per_key": {"phobert_13": {"single_feature_auc": {"cmi": 0.60, "log_len": 0.62}},
                        "phobert_42": {"single_feature_auc": {"cmi": 0.62, "log_len": 0.64}}},
            "model_mean": {"phobert": {"groups": {"le20": grp(0.13, 0.87, 0.08, 0.83, 0.41),
                                                  "gt20": grp(0.27, 0.74, 0.15, 0.72, 0.47)},
                                       "oof_auc": {"conf": 0.813, "conf_mix": 0.812},
                                       "delta_auc": {"estimate": d, "ci95": [d - 0.05, d + 0.05]}}}})
    _w(r / "routing/dev_results.json", {"results": {"phobert_13": {"B3a": _curve(0.83, 0.84, 0.83),
                                                                   "R-full": _curve(0.82, 0.83, 0.83)}}})
    _w(E / "router_variants_dev.json", {"results": {"phobert_13": {
        "R-full": {"dev": _curve(0.82, 0.83, 0.83)}, "minus_cmi": {"dev": _curve(0.821, 0.828, 0.83)},
        "gbm": {"dev": _curve(0.80, 0.81, 0.82)}}}})
    att = lambda a, b: {"full": {f"k{k}": {"0.2": a + k * (b - a) / 3} for k in range(4)}}
    _w(E / "attack_dev.json", {"n": 375, "results": {"phobert_13": {"B3a": att(0.15, 0.16), "B7": att(0.06, 0.18),
                                                                    "R-full": att(0.14, 0.17)}}})
    _w(E / "h4_dev.json", {"n_high": 450, "f1_llm_high": 0.705, "results": {"phobert_13": {
        "f1_low": 0.825, "conditions": {"N0": {"f1_high": 0.66}, "N1": {"f1_high": 0.52},
                                        "N2": {"f1_high": 0.65}, "N3": {"f1_high": 0.63}}}}})
    cd = lambda c, i: {"cross": _curve(c, c, c), "in_domain": _curve(i, i, i)}
    _w(E / "cross_domain_dev.json", {"results": {"phobert_13": {"education->ecommerce": cd(0.80, 0.78),
                                                                "ecommerce->education": cd(0.70, 0.75)}}})
    _w(E / "segmenter_dev.json", {"delta_mean": {"all": 0.0003, "20-30": -0.015, ">30": -0.007}})
    for pol in ("tier3_en", "unk_vi"):
        _w(E / f"lid_{pol}/features_dev.json", {"n_changed_cmi": 578, "n_changed_bin": 403})
        _w(E / f"lid_{pol}/dev_summary.json", {"rconf_same_as_main": True})
        _w(E / f"lid_{pol}/dev_results.json", {"results": {"phobert_13": {"B3a": _curve(0.83, 0.84, 0.84),
                                                                          "R-full": _curve(0.8214, 0.83, 0.83)}}})


def test_exploratory_macros(tmp_path):
    r = tmp_path / "results"
    _expl_world(r)
    out = tmp_path / "gen"
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert m["RescueMin"] == "41\\%" and m["RescueMax"] == "47\\%"
    assert m["OofConfPhobert"] == "0.813" and m["OofMixPhobert"] == "0.812"
    assert m["SingleAucCmi"] == "0.610" and m["SingleAucLen"] == "0.630"
    assert m["AblMaxAbs"] == "0.002"
    assert m["GbmDelta"] == "$-$0.017"
    assert m["CrossEduEcomPhobert"] == "0.020" and m["CrossEcomEduPhobert"] == "$-$0.050"
    assert m["SegDeltaAll"] == "0.000" and m["SegDeltaHigh"] == "$-$0.011"
    assert m["LidTierEnChangedCmi"] == "578" and m["LidTierEnChangedBin"] == "403"
    assert m["LidMaxAbsDelta"] == "0.001"
    assert m["LidRfullMinusRconfMax"] == "$-$0.009"
    assert m["AttackN"] == "375" and m["HFourNHigh"] == "450"


def test_exploratory_tables(tmp_path):
    r = tmp_path / "results"
    _expl_world(r)
    out = tmp_path / "gen"
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    conf = (out / "tab_confidence.tex").read_text(encoding="utf-8")
    test_row = next(x for x in conf.splitlines() if "& test &" in x)
    assert "0.870 & 0.740" in test_row and "0.130 [0.080, 0.180]" in test_row and "0.080 & 0.150" in test_row
    att = (out / "tab_attack.tex").read_text(encoding="utf-8")
    mix = next(x for x in att.splitlines() if "\\Rmix" in x)
    assert "6\\%" in mix and "18\\%" in mix
    h4 = (out / "tab_h4.tex").read_text(encoding="utf-8")
    assert "0.660" in h4 and "0.520" in h4 and "0.825" in h4


def test_exploratory_tables_placeholder_when_missing(tmp_path):
    out = tmp_path / "gen"
    assert xp.main(["--results", str(tmp_path / "results"), "--out-dir", str(out)]) == 0
    for t in ("tab_confidence.tex", "tab_attack.tex", "tab_h4.tex"):
        assert "\\TBD{" in (out / t).read_text(encoding="utf-8")


def test_review_macros_h2_upper_oracle_rate_and_llm_gap(tmp_path):
    """Numbers for the revisions after the 2026-12-20 review: upper CI bound, actual oracle share, LLM minus small model."""
    r = tmp_path / "results"
    _expl_world(r)
    _h2_world(r)
    p = r / "routing/test_results.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["seed_mean"]["phobert"]["Oracle"] = {"at_budget": [{"budget": 0.1, "rate": 0.174, "f1": 0.895}]}
    d["seed_mean"]["xlmr"]["Oracle"] = {"at_budget": [{"budget": 0.1, "rate": 0.181, "f1": 0.889}]}
    _w(p, d)
    out = tmp_path / "gen"
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert m["HTwoMaxUpper"] == "0.002"                      # largest upper bound: 0.0021
    assert m["OracleRateTen"] == "17--18\\%"
    assert m["LlmGapHighDevPhobert"] == "$-$0.010"           # 0.72 − (1 − 0.27)
    assert m["LlmGapHighTestPhobert"] == "$-$0.010"
    assert m["LlmGapHighDevXlmr"].startswith("\\TBD{")


def _followup_world(r):
    f = {"rconf": 0.834, "a:conf": 0.831, "a:mix": 0.828, "adv:conf": 0.832, "adv:mix": 0.826}
    t = lambda b, d, lo, hi: {"model": "phobert", "budget": b, "delta_f1": d, "ci95": [lo, hi], "p_holm": 1.0}
    _w(r / "exploratory/advantage_router_dev.json", {
        "f1": {"phobert": {"0.1": f, "0.2": f, "0.3": f}},
        "mix_minus_conf": {"adv": [t(0.1, -0.006, -0.01, -0.002), t(0.2, -0.0056, -0.0097, -0.0017),
                                   t(0.3, -0.00001, -0.004, 0.0042)]},
        "decomposition": [{"name": "combination", "delta_f1": -0.005}, {"name": "combination", "delta_f1": 0.001},
                          {"name": "features", "delta_f1": -0.004}, {"name": "features", "delta_f1": -0.001}]})
    for s, c in (("dev", 0.001), ("test", -0.0041)):
        blk = lambda x: {"coef": {"cmi": x}, "ci95": {"cmi": [x - 0.01, x + 0.01]}, "n_clusters": 542}
        _w(r / f"exploratory/h1_domain_{s}.json", {"with_domain": blk(c), "social_only": blk(0.0016)})


def test_followup_macros_and_table(tmp_path):
    r = tmp_path / "results"
    _followup_world(r)
    out = tmp_path / "gen"
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert m["AdvMaxDelta"] == "0.000" and m["AdvMaxUpper"] == "0.004"
    assert m["CombMin"] == "$-$0.005" and m["CombMax"] == "0.001"
    assert m["FeatMin"] == "$-$0.004" and m["FeatMax"] == "$-$0.001"
    assert m["HOneDomCoefTest"] == "$-$0.004" and m["HOneDomCiTest"] == "[$-$0.014, 0.006]"
    assert m["HOneDomCoefDev"] == "0.001" and m["HOneSocCoefTest"] == "0.002" and m["HOneSocN"] == "542"
    assert m["HOneDomOrTen"] == "0.960"                      # exp(10 × −0.0041)
    row = next(x for x in (out / "tab_advantage.tex").read_text(encoding="utf-8").splitlines() if "& 20\\%" in x)
    assert "0.834 & 0.831 & 0.828 & 0.832 & 0.826 & $-$0.006 [$-$0.010, $-$0.002]" in row


def test_followup_table_placeholder(tmp_path):
    out = tmp_path / "gen"
    assert xp.main(["--results", str(tmp_path / "results"), "--out-dir", str(out)]) == 0
    assert "\\TBD{" in (out / "tab_advantage.tex").read_text(encoding="utf-8")


def test_within_domain_macros_and_table(tmp_path):
    r, out = tmp_path / "results", tmp_path / "gen"
    g = lambda n, e, a, c: {"n": n, "error_rate": e, "auc_pmax": a, "ece": c}
    _w(r / "exploratory/confidence_within_domain_dev.json", {"models": {"phobert": {
        "groups": {"other_le20": g(734, 0.053, 0.91, 0.031), "social_le20": g(316, 0.334, 0.702, 0.201),
                   "social_gt20": g(413, 0.335, 0.634, 0.187)},
        "within": {"estimate": 0.068, "ci95": [0.0041, 0.139]},
        "domain_low_cmi": {"estimate": 0.208, "ci95": [0.14, 0.279]}}}})
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert m["WithinDeltaPhobert"] == "0.068" and m["WithinCiPhobert"] == "[0.004, 0.139]"
    assert m["DomLowDeltaPhobert"] == "0.208" and m["DomLowCiPhobert"] == "[0.140, 0.279]"
    assert m["WithinDeltaXlmr"].startswith("\\TBD{")
    t = (out / "tab_within.tex").read_text(encoding="utf-8")
    assert " & Social media & $>20$ & 413 & 0.335 & 0.634 & 0.187" in t
    assert xp.main(["--results", str(tmp_path / "none"), "--out-dir", str(out)]) == 0
    assert "\\TBD{" in (out / "tab_within.tex").read_text(encoding="utf-8")


def test_better_llm_and_domain_router_exports(tmp_path):
    r, out = tmp_path / "results", tmp_path / "gen"
    dom = {"education": {"n": 393, "llm_acc": 0.779, "phobert_acc": 0.935, "xlmr_acc": 0.925},
           "social": {"n": 729, "llm_acc": 0.735, "phobert_acc": 0.666, "xlmr_acc": 0.708}}
    _w(r / "exploratory/domain_router_dev.json", {"n": 1122, "by_domain": dom,
       "f1": {"phobert": {"small": 0.803, "llm": 0.798}, "xlmr": {"small": 0.822, "llm": 0.798}},
       "primary": [{"delta_f1": -0.0046, "ci95": [-0.0084, -0.0014]}, {"delta_f1": -0.0024, "ci95": [-0.0066, 0.0022]}]})
    cell = {"rconf_old": 0.834, "rconf_new": 0.836, "rfull_old": 0.829, "rfull_new": 0.832}
    feat = [{"model": "phobert", "budget": 0.2, "delta_f1": -0.0047, "ci95": [-0.0085, -0.001], "p_holm": 1.0}]
    _w(r / "exploratory/better_llm_dev.json", {
        "llm": {"f1_old": 0.798, "f1_new": 0.837, "delta_f1": 0.0393, "ci95": [0.0294, 0.0501]}, "n_changed": 75,
        "high_cmi": {"n": 450, "n_changed": 3, "acc_old": 0.733, "acc_new": 0.736},
        "by_domain": {k: {"n": v["n"], "acc_old": v["llm_acc"], "acc_new": 0.944 if k == "education" else v["llm_acc"],
                          "errors_old": {"negative->neutral": 67, "negative->positive": 20} if k == "education" else {},
                          "errors_new": {"negative->neutral": 6} if k == "education" else {}} for k, v in dom.items()},
        "f1": {"phobert": {"0.2": cell, "small": 0.803}}, "features": feat,
        "rconf_new_minus_old": [{"model": "phobert", "budget": 0.2, "delta_f1": 0.0024, "ci95": [-0.001, 0.0059]}]})
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert m["PromptFoneOld"] == "0.798" and m["PromptFoneNew"] == "0.837" and m["PromptCi"] == "[0.029, 0.050]"
    assert m["PromptEduNegNeuOld"] == "67" and m["PromptEduErrOld"] == "87" and m["PromptEduNegNeuNew"] == "6"
    assert m["PromptFeatMax"] == "$-$0.005" and m["PromptChangedHigh"] == "3"
    assert m["DomRouterMax"] == "$-$0.002" and m["DomRouterUpper"] == "0.002"
    t = (out / "tab_domain.tex").read_text(encoding="utf-8")
    assert "Education & 393 & 0.935 & 0.925 & 0.779 & \\textbf{0.944}" in t and "All (macro-F1) & 1122 & 0.803 & 0.822 & 0.798 & \\textbf{0.837}" in t
    t = (out / "tab_prompt.tex").read_text(encoding="utf-8")
    assert "PhoBERT & 20\\% & 0.834 & 0.836 & 0.832 & $-$0.005 [$-$0.009, $-$0.001]" in t or "PhoBERT & 20\\% & 0.834 & 0.836 & 0.832 & $-$0.005 [$-$0.008, $-$0.001]" in t
    assert xp.main(["--results", str(tmp_path / "none"), "--out-dir", str(out)]) == 0
    assert "\\TBD{" in (out / "tab_domain.tex").read_text(encoding="utf-8")


def test_routing_figure_from_stored_aggregates(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("plot_paper_figures", ROOT / "scripts/plot_paper_figures.py")
    pf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pf)
    at = [{"budget": b, "rate": b - 0.01, "f1": 0.8 + b / 10} for b in (0.5, 0.1)]
    ref = {"B0": {"f1": 0.81}, "B1": {"f1": 0.78}}
    x, y = pf.points({"_reference": ref, "R-full": {"at_budget": at}}, "R-full")
    assert x == pytest.approx([0, 9, 49, 100]) and y == pytest.approx([0.81, 0.81, 0.85, 0.78])
    sm = {m: {"_reference": ref, **{n: {"at_budget": at} for n in ("R-full", "B4", "B7", "B2")}} for m in ("phobert", "xlmr")}
    _w(tmp_path / "t.json", {"rconf": {"phobert": "B4", "xlmr": "B4"}, "seed_mean": sm})
    assert pf.main(["--results", str(tmp_path / "t.json"), "--out", str(tmp_path / "f.pdf")]) == 0
    assert (tmp_path / "f.pdf").stat().st_size > 1000


def test_subgroup_and_seed_exports(tmp_path):
    r, out = tmp_path / "results", tmp_path / "gen"
    e = lambda v, lo, hi, **k: {"estimate": v, "ci95": [lo, hi], **k}
    cell = {"le20": e(0.069, 0.02, 0.119, n=316), "gt20": e(0.07, 0.029, 0.116, n=413)}
    _w(r / "exploratory/subgroups_dev.json", {
        "share_social": 0.486, "gap": {m: {"social": cell, "education": cell} for m in ("phobert", "xlmr")},
        "gap_change_social": {m: e(0.002, -0.067, 0.065) for m in ("phobert", "xlmr")},
        "gap_reweighted": {"phobert": -0.0108, "xlmr": -0.0309},
        "h2": [{"model": m, "subset": s, "n": 450, "budget": b} | e(-0.009, -0.018, -0.001)
               for m in ("phobert", "xlmr") for s in ("cmi_gt20", "social") for b in (0.1, 0.2, 0.3)],
        "social_rule_minus_rconf": [{"model": m, "budget": b, "f1_rule": 0.838} | e(0.01, 0.002, 0.018)
                                    for m in ("phobert", "xlmr") for b in (0.3, 0.5)],
        "new_llm_minus_small": {m: e(0.016, -0.003, 0.033) for m in ("phobert", "xlmr")}})
    at = lambda f, rate=0.1: {"apgr": 0.2, "cpt": {"0.5": 1.0, "0.8": None}, "at_budget": [{"budget": b, "f1": f, "rate": rate} for b in (0.1, 0.2, 0.3, 0.5)]}
    _w(r / "routing/test_results.json", {"n": 1200, "rconf": {"phobert": "B3a"}, "seed_mean": {"phobert": {"B6": at(0.8, 0.011), "B3a": at(0.8, 0.0933), "R-full": at(0.8)}},
       "results": {"phobert_13": {"B3a": at(0.80), "R-full": at(0.79)}, "phobert_42": {"B3a": at(0.80), "R-full": at(0.8047)}}})
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert m["SeedDeltaMin"] == "$-$0.010" and m["SeedDeltaMax"] == "0.005" and m["TextRouterRateTen"] == "1\\%"
    assert m["RateDiffMax"] == "0.7"
    assert m["GapChangePhobert"] == "0.002" and m["GapChangeCiXlmr"] == "[$-$0.067, 0.065]" and m["GapReweightXlmr"] == "$-$0.031"
    assert m["NewLlmGapXlmr"] == "0.016" and m["NewLlmGapCiXlmr"] == "[$-$0.003, 0.033]"
    assert m["SocialRuleFonePhobert"] == "0.838" and m["SocialRuleHalfCiPhobert"] == "[0.002, 0.018]" and m["SocialRuleRate"] == "49\\%"
    t = (out / "tab_gap.tex").read_text(encoding="utf-8")
    assert "Social media & $\\le 20$ & 316 & \\textbf{0.069} [0.020, 0.119] & \\textbf{0.069} [0.020, 0.119]" in t and "Education" in t
    t = (out / "tab_subsets.tex").read_text(encoding="utf-8")
    assert "CMI $>20$ & 450 & 10\\% & $-$0.009 [$-$0.018, $-$0.001] & $-$0.009" in t
    assert "\\Rfull & 0.200 & 1.00 & --" in (out / "tab_apgr.tex").read_text(encoding="utf-8")


def test_matched_and_cmi_audit_exports(tmp_path):
    r, out = tmp_path / "results", tmp_path / "gen"
    ms, bs = ("phobert", "xlmr"), (0.1, 0.2, 0.3)
    t = lambda d, lo, hi: [{"model": m, "budget": b, "delta_f1": d, "ci95": [lo, hi], "p_holm": 1.0} for m in ms for b in bs]
    f = {"rconf": 0.834, "conf": 0.831, "conf_len": 0.83, "conf_len_mix": 0.829, "oracle": 0.895}
    sw = {k: {"n": 10, "beneficial": 0.088, "harmful": 0.098, "net": -0.01} for k in ("all", "social", "education", "ecommerce", "cmi_le20", "cmi_gt20", "gold_negative", "gold_neutral", "gold_positive")}
    _w(r / "exploratory/matched_routers_dev.json", {"f1": {m: {**{str(b): f for b in bs}, "small": 0.8} for m in ms},
       "mixing_given_length": t(-0.0017, -0.0044, 0.0014999), "length_given_conf": t(0.0025, -0.0018, 0.007), "rconf_minus_small": t(0.0312, 0.0184, 0.0441),
       "cost_ratio": [{"ratio": 0.997}, {"ratio": 1.001}], "switches": {m: sw for m in ms}})
    _w(r / "exploratory/matched_routers_test.json", {"f1": {m: {str(b): {k: v for k, v in f.items() if k != "oracle"} for b in bs} for m in ms},
       "mixing_given_length": t(0.0025, -0.0011, 0.0063), "mixing_given_length_exact": t(0.0016, -0.0015, 0.0059),
       "length_given_conf": t(0, 0, 0), "rconf_minus_small": t(0.0183, 0.004, 0.0328)})
    _w(r / "exploratory/lid_cmi_audit.json", {"all": {"spearman": 0.7826, "mae": 3.70, "agree_gt20": 0.926, "precision_gt20": 0.727, "recall_gt20": 0.878},
       "n_unseen": 213, "macro_f1_unseen": 0.7389})
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert m["MixGivenLenMax"] == "$-$0.002" and m["MixGivenLenUpper"] == "0.0015" and m["LenGivenConfMax"] == "0.003"
    assert m["OracleBudgetPhobert"] == "0.895" and m["BenefitPhobert"] == "8.8\\%" and m["HarmXlmr"] == "9.8\\%"
    assert m["GainTwentyPhobert"] == "0.031" and m["GainTwentyCiPhobert"] == "[0.018, 0.044]"
    assert m["CmiRho"] == "0.783" and m["CmiMae"] == "3.7" and m["CmiPrecHigh"] == "73\\%" and m["LidFoneUnseen"] == "0.739" and m["LidNUnseen"] == "213"
    assert m["MixTestMin"] == m["MixTestMax"] == "0.003" and m["MixTestUpper"] == "0.006" and m["MixTestExactUpper"] == "0.006"
    assert m["StepCombXlmrTen"] == "$-$0.003" and m["StepLenPhobertTwenty"] == "$-$0.001"
    assert m["GainTestTwentyPhobert"] == "0.018" and m["GainTestTwentyCiXlmr"] == "[0.004, 0.033]"
    assert m["CostRatioMaxDev"] == "0.3\\%"
    tab = (out / "tab_matched.tex").read_text(encoding="utf-8")
    assert "PhoBERT & 10\\% & 0.834 & 0.831 & 0.830 & 0.829 & $-$0.002 [$-$0.004, 0.001]" in tab
    assert "Test, budget thresholds from dev (post hoc)" in tab and "0.003 [$-$0.001, 0.006]" in tab
    assert "Social media & 10 & 8.8 & 9.8 & 8.8 & 9.8" in (out / "tab_switches.tex").read_text(encoding="utf-8")


def test_sentimix_macros(tmp_path):
    r = tmp_path / "results"
    _w(r / "exploratory/sentimix_cmi_dev.json", {
        "macro_f1": {"13": 0.627, "42": 0.631, "2027": 0.629},
        "main": {"n": 2984, "auc": {"A": 0.6641, "B": 0.6630, "C": 0.6620}, "delta_auc": -0.000998, "ci95": [-0.0029, 0.00099],
                 "descriptive": {"error_rate": {"cmi_le20": 0.3759, "cmi_gt20": 0.3695},
                                 "auc_pmax": {"cmi_le20": 0.6568, "cmi_gt20": 0.6820}}}})
    out = tmp_path / "gen"
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert m["SmixN"] == xp.fmt_int(2984)
    assert m["SmixFone"] == "0.629"
    assert (m["SmixAucBase"], m["SmixAucMix"], m["SmixDelta"]) == ("0.663", "0.662", xp.fmt(-0.000998))
    assert m["SmixCi"] == xp._ci_str([-0.0029, 0.00099])
    assert (m["SmixErrLow"], m["SmixErrHigh"]) == (xp.pct(0.3759), xp.pct(0.3695))
    assert (m["SmixAucLow"], m["SmixAucHigh"]) == ("0.657", "0.682")


def test_hinglish_routing_exports(tmp_path):
    r, out = tmp_path / "results", tmp_path / "gen"
    t = lambda b, d, lo, hi: {"budget": b, "delta_f1": d, "ci95": [lo, hi]}
    _w(r / "exploratory/sentimix_routing_test.json", {
        "n": 2981, "verdict": "no useful gain",
        "main": [t(0.1, -0.0016, -0.0050, 0.0022), t(0.2, -0.0025, -0.0057, 0.0006), t(0.3, -0.0006, -0.0038, 0.0024)],
        "descriptive": {
            "rfull_minus_rconf": [t(0.1, -0.0096, -0.0149, -0.0041), t(0.2, -0.0090, -0.0142, -0.0039), t(0.3, -0.0050, -0.0089, -0.0008)],
            "cmi_le20": {"n": 1530, "f1_small": 0.6872, "f1_llm": 0.6758, "b_minus_a": [t(0.1, -0.0022, -0.0067, 0.0027)]},
            "cmi_gt20": {"n": 1451, "f1_small": 0.6968, "f1_llm": 0.6969, "b_minus_a": [
                t(0.1, 0.0005, -0.0048, 0.0060), t(0.2, 0.0000, -0.0044, 0.0044), t(0.3, 0.0013, -0.0030, 0.0059)]},
            "without_mostly_english": {"n": 2589, "b_minus_a": [t(0.1, -0.0015, -0.0057, 0.0025), t(0.3, 0.0005, -0.0030, 0.0039)]},
            "f1": {"small": [0.7020, 0.6916, 0.6935], "llm": 0.6889, "A@0.1": 0.7023, "A@0.2": 0.7105, "A@0.3": 0.7136,
                   "B@0.1": 0.7007, "B@0.2": 0.7079, "B@0.3": 0.7130}}})
    _w(r / "exploratory/sentimix_routing_dev.json", {"f1_llm": 0.6111, "f1_small": {"13": 0.627, "42": 0.631, "2027": 0.629}, "rconf_minus_small": [t(0.2, 0.0120, 0.0040, 0.0193)]})
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert (m["HinN"], m["HinNHigh"], m["HinShareHigh"]) == (xp.fmt_int(2981), xp.fmt_int(1451), "49\\%")
    assert (m["HinFoneSmall"], m["HinFoneLlm"], m["HinGainTwenty"]) == ("0.696", "0.689", "0.015")
    assert (m["HinGainTen"], m["HinGainThirty"]) == ("0.007", "0.018")
    assert (m["HinMixMin"], m["HinMixMax"], m["HinMixUpper"]) == ("$-$0.003", "$-$0.001", "0.002")
    assert (m["HinHighMax"], m["HinHighUpper"]) == ("0.001", "0.006")
    assert (m["HinFullMin"], m["HinFullMax"], m["HinFullUpper"]) == ("$-$0.010", "$-$0.005", "$-$0.001")
    assert (m["SmixFoneP"], m["HinFoneLlmDev"]) == ("0.629", "0.611")
    assert (m["HinDevGain"], m["HinDevGainCi"], m["HinNoEnUpper"]) == ("0.012", "[0.004, 0.019]", "0.004")
    tab = (out / "tab_hinglish.tex").read_text(encoding="utf-8")
    assert "20\\% & 0.711 & 0.708 & $-$0.003 [$-$0.006, 0.001] & 0.000 [$-$0.004, 0.004] \\\\" in tab


def test_interaction_macros(tmp_path):
    r, out = tmp_path / "results", tmp_path / "gen"
    t = lambda d, hi, **k: {"model": "xlmr", "budget": 0.1, "delta_f1": d, "ci95": [d - 0.005, hi], **k}
    _w(r / "exploratory/interaction_routers_dev.json", {
        "interact_minus_conf_len": [t(-0.0042, 0.0019, p_holm=1.0), t(0.0025, 0.0070, p_holm=0.983)],
        "interact_minus_additive": [t(-0.0010, 0.005), t(0.0051, 0.0099)],
        "gbm_mix_minus_gbm_conf_len": [t(-0.0031, 0.003), t(0.0010, 0.0068)],
        "gbm_mix_minus_additive": [t(-0.0099, -0.0018), t(-0.0003, 0.0065)]})
    _w(r / "routing/cpu_latency.json", {"mean_latency_ms": 42.5, "p95_latency_ms": 91.26})
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert (m["InterMin"], m["InterMax"], m["InterUpper"], m["InterMinP"]) == ("$-$0.004", "0.003", "0.007", "0.983")
    assert (m["InterAddMax"], m["GbmMixMin"], m["GbmMixMax"], m["GbmLinMin"]) == ("0.005", "$-$0.003", "0.001", "$-$0.010")
    assert (m["InterAddTopDelta"], m["InterAddTopCi"]) == ("0.005", "[0.0001, 0.0099]")
    assert m["LatSmallPninefive"] == "91"


def test_stronger_llm_exports(tmp_path):
    r, out = tmp_path / "results", tmp_path / "gen"
    ms, bs = ("phobert", "xlmr"), (0.1, 0.2, 0.3)
    row = lambda d, hi, **k: [{"model": m, "budget": b, "delta_f1": d, "ci95": [d - 0.004, hi], **k} for m in ms for b in bs]
    gap = lambda x: {"n": 450, "diff": x, "ci95": [x - 0.05, x + 0.04]}
    _w(r / "exploratory/stronger_llm_dev.json", {
        "condition": {"met": True, "n_high": 450, "high_cmi": {"phobert": gap(0.1037), "xlmr": gap(0.0711)}},
        "llm": {"f1": 0.8612, "accuracy": {}, "minus_small": {m: {"social_cmi_le20": gap(0.11), "social_cmi_gt20": gap(0.116)} for m in ms}},
        "main": row(-0.0021, 0.0026, p_holm=1.0)[:3] + row(0.0023, 0.0064, p_holm=0.881)[3:],
        "interact_minus_conf_len": row(-0.0031, 0.0063), "rfull_minus_rconf": row(-0.0042, 0.0043),
        "rconf_minus_small": row(0.0247, 0.03)[:3] + row(0.0519, 0.07)[3:],
        "f1": {m: {"0.3": {"rconf": 0.864, "small": 0.8217}} for m in ms}})
    t = lambda b, d: {"budget": b, "delta_f1": d, "ci95": [d - 0.003, d + 0.003]}
    _w(r / "exploratory/sentimix_routing_test.json", {"n": 2981, "main": [t(b, -0.0016) for b in bs], "descriptive": {
        "f1": {"small": [0.7], "llm": 0.69, **{f"{a}@{b}": 0.7 for a in "AB" for b in bs}}, "cmi_gt20": {"n": 1451, "b_minus_a": [t(b, 0.0005) for b in bs]}}})
    tg = lambda d, hi: [{"target": t, "model": m, "budget": b, "delta_f1": d, "ci95": [d - 0.004, hi], "p_holm": 1.0} for t in ("b", "signed") for m in ms for b in bs]
    _w(r / "exploratory/stronger_llm_targets_dev.json", {"main": tg(-0.0037, 0.0007)[:6] + tg(0.0012, 0.0056)[6:],
        "interact_minus_conf_len": tg(-0.0032, 0.0048), "mix_minus_rconf": tg(-0.0057, 0.0039)})
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert (m["TgtMixMin"], m["TgtMixMax"], m["TgtMixUpper"], m["TgtInterUpper"]) == ("$-$0.004", "0.001", "0.006", "0.005")
    assert (m["StrFone"], m["StrGapPhobert"], m["StrGapCiPhobert"], m["StrGapXlmr"]) == ("0.861", "0.104", "[0.054, 0.144]", "0.071")
    assert (m["StrMixMin"], m["StrMixMax"], m["StrMixUpper"], m["StrMixMinP"]) == ("$-$0.002", "0.002", "0.006", "0.881")
    assert (m["StrGainMin"], m["StrGainMax"], m["StrNHigh"], m["StrInterUpper"]) == ("0.025", "0.052", "450", "0.006")
    assert (m["StrSocLowPhobert"], m["StrSocHighPhobert"], m["StrRconfThirtyXlmr"]) == ("0.110", "0.116", "0.864")
    tab = (out / "tab_followups.tex").read_text(encoding="utf-8")
    assert "10\\% & $-$0.002 [$-$0.006, 0.003] & 0.002 [$-$0.002, 0.006] & $-$0.002 [$-$0.005, 0.001] \\\\" in tab


def test_hinglish_table_placeholder(tmp_path):
    out = tmp_path / "gen"
    assert xp.main(["--results", str(tmp_path / "results"), "--out-dir", str(out)]) == 0
    assert "\\TBD{" in (out / "tab_hinglish.tex").read_text(encoding="utf-8")
    assert "\\TBD{" in (out / "tab_followups.tex").read_text(encoding="utf-8")


def test_relabelling_macros(tmp_path):
    r, out = tmp_path / "results", tmp_path / "gen"
    _w(r / "labels/relabel_kappa.json", {"relabel_A1": {
        "all": {"n": 200, "kappa": 0.7095, "agreement": 0.855, "ci95": [0.6036, 0.7973]},
        "cmi_low": {"kappa": 0.6910}, "cmi_high": {"kappa": 0.6909},
        "confusion_original_new": {"negative>negative": 30, "neutral>negative": 13, "neutral>positive": 6}}})
    t = lambda d, hi: {"delta_f1": d, "ci95": [-0.01, hi]}
    acc = lambda llm, sm, d: {"llm": llm, "small": {"phobert": sm, "xlmr": sm}, "llm_minus_small": {
        m: {"diff": d, "ci95": [d - 0.06, d + 0.06]} for m in ("phobert", "xlmr")}}
    _w(r / "exploratory/relabel_sensitivity_A1_dev.json", {
        "original": {"mixing_given_length": [t(-0.004, 0.0015)], "accuracy": acc(0.76, 0.7867, -0.0267)},
        "relabelled": {"mixing_given_length": [t(-0.0033, -0.0004), t(0.0006, 0.0049)], "accuracy": acc(0.73, 0.71, 0.02)}})
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert (m["RelabelN"], m["RelabelKappa"], m["RelabelCi"]) == ("200", "0.710", "[0.604, 0.797]")
    assert (m["RelabelChanged"], m["RelabelNeutralNeg"]) == ("19", "13") and m["RelabelAgree"] == "85.5\\%"
    assert (m["RelabelKappaLow"], m["RelabelKappaHigh"]) == ("0.691", "0.691")
    assert (m["RelabelMixMin"], m["RelabelMixMax"], m["RelabelMixUpper"]) == ("$-$0.003", "0.001", "0.005")
    assert (m["RelabelLlmOld"], m["RelabelLlmNew"], m["RelabelSmallOldXlmr"], m["RelabelSmallNewXlmr"]) == ("0.760", "0.730", "0.787", "0.710")
    assert (m["RelabelGapOldXlmr"], m["RelabelGapNewXlmr"]) == ("$-$0.027", "0.020")
    assert m["RelabelGapNewCiPhobert"] == "[$-$0.040, 0.080]"


def test_undisclosed_dev_runs_macros(tmp_path):
    r, out = tmp_path / "results", tmp_path / "gen"
    ms, bs = ("phobert", "xlmr"), ("0.1", "0.2", "0.3")
    _w(r / "exploratory/correct_student_dev.json", {
        "neutral_share": {"llm_train_labels": 0.413, "human_dev": 0.654, "llm_dev": 0.487, "small_phobert": 0.465, "small_xlmr": 0.490},
        "table": {f"{m}|{a}|{b}": {"f1": f, "acc": c} for m in ms for a, b, f, c in (("llm", 0, 0.71, 0.735), ("small", 0, 0.637, 0.666), ("corr", 0.1, 0.666, 0.747))},
        "contrasts": [{"contrast": "corr - small", "model": m, "budget": 0, "delta_f1": 0.0294, "ci95": [-0.0031, 0.0586]} for m in ms]})
    _w(r / "exploratory/fuse_llm_dev.json", {
        "f1": {m: {"fuse_voi": dict.fromkeys(bs, 0.84), "fuse_voi_cmi": {"0.1": 0.8384, "0.2": 0.84, "0.3": 0.8426}} for m in ms},
        "main": [{"model": m, "budget": 0.1, "delta_f1": d} for m, d in (("phobert", 0.0031), ("xlmr", 0.0081))]})
    _w(r / "exploratory/fuse_llm_learned_dev.json", {
        "contrasts": [{"contrast": "full_cmi - full", "model": "phobert", "budget": 0.1, "delta_f1": -0.0064, "ci95": [-0.01, 0.0]},
                      {"contrast": "full_cmi - full", "model": "xlmr", "budget": 0.1, "delta_f1": -0.0038, "ci95": [-0.01, 0.0]},
                      {"contrast": "recal - small", "model": "phobert", "budget": 0, "delta_f1": 0.0464, "ci95": [0.03, 0.06]},
                      {"contrast": "recal - small", "model": "xlmr", "budget": 0, "delta_f1": 0.0407, "ci95": [0.03, 0.05]}]})
    _w(r / "exploratory/mix_consistency_dev.json", {"models": {m: {"vs": {"pmax": {"delta_auc": -0.0067, "ci95": [-0.0353, 0.0252]}}} for m in ms}})
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert (m["NeutralLlmTrain"], m["NeutralHumanDev"], m["NeutralSmallPhobert"], m["NeutralSmallXlmr"]) == ("41\\%", "65\\%", "46\\%", "49\\%")
    assert (m["CorrAccOldPhobert"], m["CorrAccNewPhobert"], m["CorrFoneOldXlmr"], m["CorrFoneNewXlmr"]) == ("0.666", "0.747", "0.637", "0.666")
    assert m["NeutralLlmDev"] == "49\\%" and m["LlmSocialAcc"] == "0.735"
    assert m["CorrDeltaPhobert"] == "0.029" and m["CorrCiPhobert"] == "[$-$0.003, 0.059]"
    assert (m["FuseGainMin"], m["FuseGainMax"], m["FuseMixMin"], m["FuseMixMax"]) == ("0.003", "0.008", "$-$0.002", "0.003")
    assert (m["RecalMixMin"], m["RecalMixMax"], m["RecalGainPhobert"], m["RecalGainXlmr"]) == ("$-$0.006", "$-$0.004", "0.046", "0.041")
    assert m["ReplDeltaPhobert"] == "$-$0.007" and m["ReplCiXlmr"] == "[$-$0.035, 0.025]"


def test_detectable_gain_uses_strictest_holm_step(tmp_path):
    # SE = width / (2 × 1.96); gain detectable with 80% power = (z(1 − 0.05/6) + z(0.8)) × SE.
    r, out = tmp_path / "results", tmp_path / "gen"
    t = lambda m, w: {"model": m, "budget": 0.1, "delta_f1": 0.0, "ci95": [-w * 1.959964, w * 1.959964], "p_holm": 1.0}
    _w(r / "stats/h2.json", {"decision": "refuted", "tests": [t("phobert", 0.001), t("xlmr", 0.004)]})
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    z = 2.39398 + 0.84162
    assert m["HTwoDetectMin"] == xp.fmt(z * 0.001) and m["HTwoDetectMax"] == xp.fmt(z * 0.004)


def test_compact_tables(tmp_path):
    r, out = tmp_path / "results", tmp_path / "gen"
    ms, bs = ("phobert", "xlmr"), (0.1, 0.2, 0.3)
    t = lambda d, lo, hi: [{"model": m, "budget": b, "delta_f1": d, "ci95": [lo, hi], "p_holm": 1.0} for m in ms for b in bs]
    _w(r / "stats/h2.json", {"decision": "refuted", "tests": t(-0.004, -0.011, 0.002)})
    f = {m: {str(b): dict.fromkeys(("rconf", "conf", "conf_len", "conf_len_mix"), 0.8) for b in bs} for m in ms}
    _w(r / "exploratory/matched_routers_test.json", {"f1": f, "mixing_given_length": t(0.001, -0.001, 0.003),
       "mixing_given_length_exact": t(0.0016, -0.0015, 0.0059),
       "rate": {m: {str(b): {"rconf": 0.087, "conf": 0.09, "conf_len": 0.091, "conf_len_mix": 0.088} for b in bs} for m in ms}})
    _w(r / "exploratory/matched_routers_dev.json", {"f1": f,
                                                    "mixing_given_length": t(-0.002, -0.004, 0.001)})
    e = lambda n: {k: {"estimate": 0.07, "ci95": [0.02, 0.12], "n": n} for k in ("le20", "gt20")}
    _w(r / "exploratory/subgroups_dev.json", {"gap": {m: {a: e(9) for a in ("social", "education", "ecommerce")} for m in ms}})
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    tab = (out / "tab_main.tex").read_text(encoding="utf-8")
    # The highest upper limit of each column is bold (all rows are equal here); the dev numbers are in the text.
    assert "\\emph{PhoBERT}} \\\\\n10\\% & $-$0.004 [$-$0.011, \\textbf{0.002}] & 0.001 [$-$0.001, \\textbf{0.003}] & 0.002 [$-$0.002, \\textbf{0.006}] \\\\" in tab
    assert tab.count("[") == 18
    ex = (out / "tab_exact.tex").read_text(encoding="utf-8")
    assert "PhoBERT & 10\\% & 8.7 & 9.0 & 9.1 & 8.8 & 0.002 [$-$0.002, 0.006]" in ex
    assert "\\textbf{0.070}" in (out / "tab_gap_short.tex").read_text(encoding="utf-8")   # the confidence interval excludes 0
    gap = (out / "tab_gap_short.tex").read_text(encoding="utf-8")
    assert "Social media" in gap and "Education" in gap and "E-commerce" not in gap
    assert "E-commerce" in (out / "tab_gap.tex").read_text(encoding="utf-8")


def test_split_clean_exports(tmp_path):
    r, out = tmp_path / "results", tmp_path / "gen"
    ms, bs = ("phobert", "xlmr"), (0.1, 0.2, 0.3)
    t = lambda d, lo, hi: [{"model": m, "budget": b, "delta_f1": d, "ci95": [lo, hi], "p_holm": 1.0} for m in ms for b in bs]
    def side(res, harm):
        g = {k: {"rescue": res, "harm": harm, "net": res - harm} for k in
             ("all", "social", "education", "ecommerce", "gold_negative", "gold_neutral", "gold_positive")}
        return {"n_sent": 150, "per_seed": [{"seed": 1, **g}, {"seed": 2, **g}]}
    cell = {"rconf": side(50, 20), "conf_len": side(40, 20), "conf_len_mix": side(38, 21), "signed_conf_len": side(40, 20), "signed_conf_len_mix": side(38, 21)}
    _w(r / "exploratory/split_clean_dev.json", {
        "migration": {"n": 1500, "n_changed_cmi": 35}, "mixing_given_length_clean": t(-0.002, -0.005, 0.0015),
        "sent_overlap": [{"share_changed": 0.0289}, {"share_changed": 0.01}], "gold_tags": [{"n": 107, "n_changed": 2.67}, {"n": 107, "n_changed": 0.67}],
        "rescue_harm": {"n": 1500, "counts": {m: {str(b): cell for b in bs} for m in ms}, "signed_target": t(-0.0052, -0.009, 0.0041), "error_target": t(-0.0032, -0.007, 0.0)}})
    tc = {"rconf": side(42, 20), "conf_len": side(30, 20), "conf_len_mix": side(33, 21)}
    _w(r / "exploratory/split_clean_test.json", {"n": 1200, "migration": {"n_changed_cmi": 32}, "mixing_given_length": t(0.0022, -0.001, 0.0058),
        "mixing_given_length_exact": t(0.003, -0.0002, 0.0066),
        "rescue_harm": {"n": 1200, "counts": {h: {m: {str(b): tc for b in bs} for m in ms} for h in ("thr", "exact")}}})
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    m = _macros((out / "numbers.tex").read_text(encoding="utf-8"))
    assert (m["CleanTestChangedCmi"], m["CleanTestMin"], m["CleanTestMax"], m["CleanTestUpper"]) == ("32", "0.002", "0.002", "0.006")
    assert (m["CleanTestExactMax"], m["CleanTestExactUpper"]) == ("0.003", "0.007")
    assert (m["CleanTestTopDelta"], m["CleanTestTopCi"]) == ("0.003", "[$-$0.0002, 0.0066]")
    assert (m["TestNetMin"], m["TestNetMax"], m["TestNetUp"], m["TestNetBelowRconf"]) == ("2.0", "2.0", "6", "6")
    assert "All, test & 30.0 / 20.0 & 33.0 / 21.0 & 30.0 / 20.0" in (out / "tab_rescue_short.tex").read_text(encoding="utf-8")
    assert "All & 30.0 / 20.0 & 33.0 / 21.0" in (out / "tab_rescue_test.tex").read_text(encoding="utf-8")
    assert (m["CleanChangedCmi"], m["CleanMax"], m["CleanUpper"], m["CleanSentMax"]) == ("35", "$-$0.002", "0.0015", "2.9\\%")
    assert (m["SignedMin"], m["SignedMax"], m["SignedUpper"]) == ("$-$0.005", "$-$0.005", "0.004")
    assert (m["GoldTagN"], m["GoldTagFlipMax"]) == ("107", "2.7") and (m["NetLossMin"], m["NetLossMax"]) == ("3.0", "3.0")
    assert (m["RescueWithoutPhobert"], m["HarmWithoutPhobert"], m["RescueWithXlmr"], m["HarmWithXlmr"]) == ("40.0", "20.0", "38.0", "21.0")
    short, full = ((out / f).read_text(encoding="utf-8") for f in ("tab_rescue_short.tex", "tab_rescue.tex"))
    assert "Social media & 40.0 / 20.0 & 38.0 / 21.0 & 40.0 / 20.0 & 38.0 / 21.0" in short
    assert "10\\%" in full and "30\\%" in full and full.count("Neutral") == 3


def test_compact_tables_placeholder(tmp_path):
    out = tmp_path / "gen"
    assert xp.main(["--results", str(tmp_path / "results"), "--out-dir", str(out)]) == 0
    for f in ("tab_main", "tab_gap_short", "tab_routing_short", "tab_rescue_short", "tab_rescue", "tab_rescue_test", "tab_exact"):
        assert "\\TBD{" in (out / f"{f}.tex").read_text(encoding="utf-8")


def test_headers_are_bold():
    t = "\n".join(["\\begin{tabular}{lcc}", "\\toprule", " & & \\multicolumn{2}{c}{Error rate} \\\\", "\\cmidrule(lr){3-4}",
                   "Model & $n$ & A [95\\% CI] & \\\\", "\\midrule", "x & 1 & 2 & 3 \\\\", "\\midrule", "y & 1 & 2 & 3 \\\\"])
    got = xp.bold_header(t).split("\n")
    assert got[2] == " &  & \\multicolumn{2}{c}{\\textbf{Error rate}} \\\\" and got[3] == "\\cmidrule(lr){3-4}"
    assert got[4] == "\\textbf{Model} & \\textbf{\\boldmath $n$} & \\textbf{A [95\\% CI]} &  \\\\"
    assert got[6] == "x & 1 & 2 & 3 \\\\" and got[8] == "y & 1 & 2 & 3 \\\\"
    assert xp.bold_header("\\TBD{x}") == "\\TBD{x}"


def test_within_short_puts_models_side_by_side(tmp_path):
    r, out = tmp_path / "results", tmp_path / "gen"
    g = lambda e, a: {"n": 734, "error_rate": e, "auc_pmax": a, "ece": 0.1}
    _w(r / "exploratory/confidence_within_domain_dev.json", {"models": {m: {"groups": {
        "other_le20": g(0.05, 0.91), "social_le20": g(0.33, 0.70), "social_gt20": g(0.33, 0.63)}} for m in ("phobert", "xlmr")}})
    assert xp.main(["--results", str(r), "--out-dir", str(out)]) == 0
    t = (out / "tab_within_short.tex").read_text(encoding="utf-8")
    assert "Social media & $\\le 20$ & 734 & 0.330 & 0.700 & 0.330 & 0.700" in t and "ECE" not in t
    assert "0.910" in t and "textbf{0" not in t   # compares domains, not methods: no bold
