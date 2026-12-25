"""Generate the paper's numbers and tables from results/.

    python scripts/export_paper.py            # ghi paper/generated/{numbers,tab_routing,tab_hypotheses}.tex

Every number in the paper goes through a macro defined here; each line names its source file. If a file is missing, the
macro is \\TBD{...} (blue in drafts; an error with \\draftfalse), so no number is ever made up. Rerun whenever results/
changes. The script only reads results/ (never data/processed/test.jsonl).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
from statistics import NormalDist
from typing import NamedTuple

MODEL_NAME = {"phobert": "PhoBERT", "xlmr": "XLM-R"}
ROUTER_ORDER = ("B2", "B8", "B7", "B6", "B5a", "B5b", "B3a", "B4", "R-full", "Oracle")   # margin and entropy are not in the table
ROUTER_LABEL = {"B2": "Random", "B3a": "Maximum softmax", "B3b": "Margin", "B3c": "Entropy", "B4": "Scaled softmax",
                "B5a": "Seed disagreement", "B5b": "MC dropout", "B6": "Text router", "B7": "\\Rmix",
                "B8": "Length", "R-full": "\\Rfull", "Oracle": "Oracle"}
TABLE_BUDGETS = (0.1, 0.2, 0.3, 0.5)
# Tied scores make these two routers send almost every comment at most budgets: reported in the APGR table only.
NOT_IN_ROUTING_TABLE = ("B5a", "Oracle")
# The registered decisions stay as they are in results/stats; the paper uses more careful wording.
DECISION_TEXT = {"confirmed": "criterion met", "refuted": "not supported"}
HYPOTHESES = {   # claims and evidence (macros) for the hypothesis table
    "H1a": ("Small-model accuracy falls as CMI rises", "CMI coefficient \\HOneCoefCmi{}, 95\\% CI \\HOneCiCmi{}"),
    "H1b": ("The fall is steeper for PhoBERT than for XLM-R", "Interaction \\HOneCoefInter{}, 95\\% CI \\HOneCiInter{}"),
    "H2": ("\\Rfull{} beats \\Rconf{} at the same budget", "Largest $\\Delta F_1$ \\HTwoMaxDelta{}; highest CI limit \\HTwoMaxUpper{}"),
    "H3": ("With at most 30\\% of calls, 95\\% of the LLM's macro-F1 at no more than 35\\% of its cost",
           "\\HThreeBestFoneShare{} of macro-F1 at \\HThreeBestCostShare{} of cost"),
    "H5": ("LLM labels agree less with human labels at CMI $>20$", "$\\kappa$ \\HFiveKappaRandom{} (random), \\HFiveKappaHigh{} (CMI $>20$)"),
}


class Entry(NamedTuple):
    name: str
    value: str | None
    source: str
    what: str


def fmt(x, digits: int = 3) -> str | None:
    if x is None:
        return None
    s = f"{abs(float(x)):.{digits}f}"
    return f"$-${s}" if float(x) < 0 and float(s) != 0 else s


def fmt_int(n) -> str | None:
    if n is None:
        return None
    s = f"{int(n):,}"
    return s.replace(",", "{,}")


def pct(x) -> str | None:
    return None if x is None else f"{round(100 * float(x))}\\%"


def _pct_range(xs) -> str | None:
    if not xs:
        return None
    lo, hi = round(100 * min(xs)), round(100 * max(xs))
    return f"{lo}\\%" if lo == hi else f"{lo}--{hi}\\%"


def router_tex(name: str) -> str:
    if name == "R-full":
        return "\\Rfull{}"
    if name == "B7":
        return "\\Rmix{}"
    lab = ROUTER_LABEL.get(name, name)
    return lab if lab.startswith("MC") else lab.lower().replace("scaled softmax", "temperature-scaled softmax")


def bold(cell: str) -> str:
    """Bold one cell; formulas need \\boldmath because \\textbf does not affect math mode."""
    if not cell:
        return cell
    return f"\\textbf{{{chr(92) + 'boldmath ' if '$' in cell else ''}{cell}}}"


def bold_header(tab: str) -> str:
    """Bold the column headers, that is, the lines between \\toprule and the first \\midrule."""
    out, head = [], False
    for line in tab.split("\n"):
        if line == "\\midrule":
            head = False
        if head and line.endswith(" \\\\"):
            cells = re.split(r"\s*&\s*", line[:-3].strip(" "))
            for i, c in enumerate(cells):
                k = re.fullmatch(r"(\\multicolumn\{\d+\}\{\w+\})\{(.*)\}", c)
                cells[i] = f"{k[1]}{{{bold(k[2])}}}" if k else bold(c)
            line = " & ".join(cells) + " \\\\"
        out.append(line)
        head = head or line == "\\toprule"
    return "\n".join(out)


def ci_bold_top(tests: list[dict]):
    """Return a formatter for confidence intervals that bolds the highest upper limit of the group (after rounding)."""
    top = max(round(t["ci95"][1], 3) for t in tests if t.get("ci95"))
    return lambda t: f"[{fmt(t['ci95'][0])}, {bold(fmt(t['ci95'][1])) if round(t['ci95'][1], 3) == top else fmt(t['ci95'][1])}]"


def group_rows(rows: list[str]) -> list[str]:
    """Drop repeated model names in the first column and add a small gap between models."""
    out, last = [], None
    for x in rows:
        head, rest = x.split(" & ", 1)
        if last is not None and head != last:
            out.append("\\addlinespace")
        out.append(f" & {rest}" if head == last else x)
        last = head
    return out


def _ci_str(ci) -> str | None:
    return f"[{fmt(ci[0])}, {fmt(ci[1])}]" if ci else None


def _tex_escape(s: str) -> str:
    for c in "%_&#$":
        s = s.replace(c, "\\" + c)
    return s


class Results:
    def __init__(self, root: pathlib.Path, routing: pathlib.Path):
        self.root, self.routing = root, routing

    def path(self, rel: str) -> pathlib.Path:
        if rel.startswith("routing/"):
            return self.routing / rel.split("/", 1)[1]
        return self.root / rel

    def load(self, rel: str):
        p = self.path(rel)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _get(obj, *keys):
    for k in keys:
        if obj is None:
            return None
        obj = obj.get(k) if isinstance(obj, dict) else None
    return obj


def collect(res: Results) -> list[Entry]:
    E: list[Entry] = []

    def add(name, value, source, what):
        E.append(Entry(name, value, source, what))

    lid = res.load("lid/eval.json")
    add("LidMacroFone", fmt(_get(lid, "macro_f1")), "results/lid/eval.json", "LID macro-F1")
    add("LidNTokens", fmt_int(_get(lid, "n_tokens")), "results/lid/eval.json", "LID gold tokens")
    add("LidFoneEn", fmt(_get(lid, "per_label", "en", "f1")), "results/lid/eval.json", "LID F1 for en")
    add("LidFoneUnk", fmt(_get(lid, "per_label", "unk", "f1")), "results/lid/eval.json", "LID F1 for unk")
    lk = res.load("lid/kappa_lid.json")
    add("LidKappa", fmt(_get(lk, "word_tokens", "kappa")), "results/lid/kappa_lid.json", "LID kappa A1-A2")
    add("LidKappaNSent", fmt_int(_get(lk, "n_sentences")), "results/lid/kappa_lid.json", "LID kappa sentences")

    k = res.load("labels/kappa.json")
    add("KappaLlmRandom", fmt(_get(k, "llm_vs_human", "random", "kappa")), "results/labels/kappa.json",
        "LLM-human kappa, random group")
    add("KappaLlmHigh", fmt(_get(k, "llm_vs_human", "high", "kappa")), "results/labels/kappa.json",
        "LLM-human kappa, CMI>20 group")
    add("KappaHumans", fmt(_get(k, "human_vs_human", "kappa")), "results/labels/kappa.json", "human-human kappa")
    add("KappaHumansN", fmt_int(_get(k, "human_vs_human", "n")), "results/labels/kappa.json",
        "comments labelled twice by the author")
    add("KappaHumansCi", _ci_str(_get(k, "human_vs_human", "ci95")), "results/labels/kappa.json",
        "95% CI of the author's two-pass kappa")

    ch = res.load("routing/router_label_choice.json")
    label = _get(ch, "label")
    add("RouterLabel", f"({label})" if label else None, "results/routing/router_label_choice.json", "router label")
    counts = _get(ch, f"counts_{label}") if label else None
    add("NRouterPos", fmt_int(min(counts.values())) if counts else None, "results/routing/router_label_choice.json",
        "router positives on dev, min over (model, seed)")
    cb = _get(ch, "counts_b")
    add("NRouterPosBMax", fmt_int(max(cb.values())) if cb else None, "results/routing/router_label_choice.json",
        "label (b) positives on dev, max over (model, seed)")

    rc = _get(res.load("routing/rconf_choice.json"), "rconf")
    add("RconfChoice", " and ".join(f"{router_tex(v)} for {MODEL_NAME.get(m, m)}" for m, v in sorted(rc.items())) if rc else None,
        "results/routing/rconf_choice.json", "R-conf choice")

    t = res.load("routing/test_results.json")
    add("NTestFinal", fmt_int(_get(t, "n")), "results/routing/test_results.json", "test size used")
    sm = _get(t, "seed_mean") or {}
    first = next(iter(sm.values()), None)
    add("FoneLlm", fmt(_get(first, "_reference", "B1", "f1")), "results/routing/test_results.json",
        "LLM-only macro-F1 on test")
    for m, macro in (("phobert", "FoneSmallPhobert"), ("xlmr", "FoneSmallXlmr")):
        add(macro, fmt(_get(sm, m, "_reference", "B0", "f1")), "results/routing/test_results.json",
            f"{MODEL_NAME[m]}-only macro-F1 on test, mean of seeds")

    h1 = res.load("stats/h1.json")
    add("HOneCoefCmi", fmt(_get(h1, "coef", "cmi")), "results/stats/h1.json", "H1 CMI coefficient")
    ci = _get(h1, "ci95", "cmi")
    add("HOneCiCmi", f"[{fmt(ci[0])}, {fmt(ci[1])}]" if ci else None, "results/stats/h1.json", "H1 CMI 95% CI")
    add("HOneaDecision", DECISION_TEXT.get(_get(h1, "h1a")), "results/stats/h1.json", "H1a decision")
    add("HOnebDecision", DECISION_TEXT.get(_get(h1, "h1b")), "results/stats/h1.json", "H1b decision")

    h2 = res.load("stats/h2.json")
    tests = _get(h2, "tests") or []
    add("HTwoDecision", DECISION_TEXT.get(_get(h2, "decision")), "results/stats/h2.json", "H2 decision")
    add("HTwoMaxDelta", fmt(max(x["delta_f1"] for x in tests)) if tests else None, "results/stats/h2.json",
        "largest Delta F1 (R-full minus R-conf)")
    add("HTwoMinPHolm", fmt(min(x["p_holm"] for x in tests)) if tests else None, "results/stats/h2.json",
        "smallest Holm-adjusted p")
    uppers = [x["ci95"][1] for x in tests if x.get("ci95")]
    add("HTwoMaxUpper", fmt(max(uppers)) if uppers else None, "results/stats/h2.json",
        "largest upper 95% CI bound of Delta F1")
    sm = _get(res.load("routing/test_results.json"), "seed_mean") or {}
    orates = [p["rate"] for v in sm.values() for p in _get(v, "Oracle", "at_budget") or []
              if p["budget"] == 0.1 and p.get("rate") is not None]
    add("OracleRateTen", _pct_range(orates), "results/routing/test_results.json",
        "share the oracle sends on test at the 10% budget")

    h3 = res.load("stats/h3.json")
    add("HThreeDecision", DECISION_TEXT.get(_get(h3, "decision")), "results/stats/h3.json", "H3 decision")
    passing = _get(h3, "passing")
    add("HThreeNPassing", fmt_int(len(passing)) if passing is not None else None, "results/stats/h3.json",
        "H3 passing configurations")

    h5 = res.load("stats/h5.json")
    add("HFiveDecision", DECISION_TEXT.get(_get(h5, "decision")), "results/stats/h5.json", "H5 decision")
    add("HFiveDiff", fmt(_get(h5, "difference")), "results/stats/h5.json", "kappa(random) minus kappa(high)")
    ci5 = _get(h5, "ci95")
    add("HFiveCi", f"[{fmt(ci5[0])}, {fmt(ci5[1])}]" if ci5 else None, "results/stats/h5.json", "H5 95% CI")
    # Macros for the Results section.
    c10 = _get(h1, "coef", "cmi")
    add("HOneOrTenCmi", fmt(math.exp(10 * c10)) if c10 is not None else None, "results/stats/h1.json",
        "odds ratio of being correct per 10 CMI points")
    add("HOneCoefInter", fmt(_get(h1, "coef", "cmi_x_model")), "results/stats/h1.json", "H1 CMI x model coefficient")
    add("HOneCiInter", _ci_str(_get(h1, "ci95", "cmi_x_model")), "results/stats/h1.json", "H1 interaction 95% CI")
    best = max(tests, key=lambda x: x["delta_f1"]) if tests else None
    add("HTwoBestModel", MODEL_NAME.get(best["model"], best["model"]) if best else None, "results/stats/h2.json",
        "model of the largest Delta F1")
    add("HTwoBestBudget", pct(best["budget"]) if best else None, "results/stats/h2.json", "budget of the largest Delta F1")
    add("HTwoBestCi", _ci_str(best.get("ci95")) if best else None, "results/stats/h2.json", "95% CI of the largest Delta F1")
    add("HTwoBestPHolm", fmt(best["p_holm"]) if best else None, "results/stats/h2.json", "Holm p of the largest Delta F1")
    cand = passing if passing else [c for c in (_get(h3, "configs") or []) if float(c["rate"]) <= 0.30]
    b3 = max(cand, key=lambda c: c["f1_share_of_llm"]) if cand else None
    add("HThreeBestConfig", f"{router_tex(b3['router'])} with {MODEL_NAME.get(b3['model'], b3['model'])} at "
        f"{pct(b3['budget'])}" if b3 else None, "results/stats/h3.json", "best configuration with at most 30% to the LLM")
    add("HThreeBestFoneShare", pct(b3["f1_share_of_llm"]) if b3 else None, "results/stats/h3.json",
        "its share of LLM-only macro-F1")
    add("HThreeBestCostShare", pct(b3["cost_share_of_llm"]) if b3 else None, "results/stats/h3.json",
        "its share of LLM-only cost")
    add("HThreeBestRate", pct(b3["rate"]) if b3 else None, "results/stats/h3.json", "its actual share sent to the LLM")
    add("HFiveKappaRandom", fmt(_get(h5, "kappa", "random")), "results/stats/h5.json", "LLM-human kappa, random group")
    add("HFiveKappaHigh", fmt(_get(h5, "kappa", "high")), "results/stats/h5.json", "LLM-human kappa, CMI>20 group")
    add("HThreeNRandomPassing", fmt_int(sum(c["router"] == "B2" for c in passing)) if passing is not None else None,
        "results/stats/h3.json", "H3 passing configurations that use random routing")
    llm_only = _get(h3, "llm_only") or {}
    c_llm = next((v.get("cost_per_1000") for v in llm_only.values()), None)
    add("CostLlmPerK", fmt(c_llm), "results/stats/h3.json", "LLM-only cost in USD per 1,000 test comments")
    f_s, f_l = _get(sm, "phobert", "_reference", "B0", "f1"), _get(sm, "phobert", "_reference", "B1", "f1")
    add("SmallShareOfLlmPhobert", pct(f_s / f_l) if f_s and f_l else None, "results/routing/test_results.json",
        "PhoBERT-only macro-F1 as a share of LLM-only macro-F1")
    return E


# ---- Section 6 (exploratory). Every number here is exploratory; test files are post hoc only. ----
EXPL_BUDGETS = (0.1, 0.2, 0.3)
LID_POLICIES = (("TierEn", "tier3_en"), ("UnkVi", "unk_vi"))


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _f1_at(curve) -> dict:
    return {float(p["budget"]): p["f1"] for p in (curve or {}).get("at_budget", [])}


def _model_of(key: str) -> str:
    return key.split("_")[0]


def _rconf_key(keys) -> str | None:
    return next((k for k in keys if k not in ("B7", "R-full")), None)


def _rescue(cell, router: str, group: str, what: str) -> float:
    """Mean over seeds of the number of rescues/harms in a group."""
    return _mean([p[group][what] for p in cell[router]["per_seed"]])


def collect_exploratory(res: Results) -> list[Entry]:
    E: list[Entry] = []

    def add(name, value, source, what):
        E.append(Entry(name, value, source, what))

    src_c = "results/exploratory/confidence_by_cmi_{dev,test}.json"
    rescues = []
    for split in ("dev", "test"):
        for mm in (_get(res.load(f"exploratory/confidence_by_cmi_{split}.json"), "model_mean") or {}).values():
            rescues += [_get(mm, "groups", g, "llm_rescue") for g in ("le20", "gt20")]
    rescues = [x for x in rescues if x is not None]
    add("RescueMin", pct(min(rescues)) if rescues else None, src_c, "smallest share of small-model errors the LLM fixes")
    add("RescueMax", pct(max(rescues)) if rescues else None, src_c, "largest share of small-model errors the LLM fixes")
    for split in ("dev", "test"):
        cs = res.load(f"exploratory/confidence_by_cmi_{split}.json")
        for m in ("phobert", "xlmr"):
            g = _get(cs, "model_mean", m, "groups", "gt20")
            acc, err = _get(g, "llm_acc"), _get(g, "error_rate")
            add(f"LlmGapHigh{split.capitalize()}{m.capitalize()}",
                fmt(acc - (1 - err)) if acc is not None and err is not None else None,
                f"results/exploratory/confidence_by_cmi_{split}.json",
                f"LLM minus {m} accuracy at CMI > 20 on {split}")
    cdev = res.load("exploratory/confidence_by_cmi_dev.json")
    src_d = "results/exploratory/confidence_by_cmi_dev.json"
    for m in ("phobert", "xlmr"):
        n = m.capitalize()
        add(f"OofConf{n}", fmt(_get(cdev, "model_mean", m, "oof_auc", "conf")), src_d, f"{m} OOF AUC, confidence only")
        add(f"OofMix{n}", fmt(_get(cdev, "model_mean", m, "oof_auc", "conf_mix")), src_d, f"{m} OOF AUC, + mixlid")
    pk = (_get(cdev, "per_key") or {}).values()
    add("SingleAucCmi", fmt(_mean([_get(v, "single_feature_auc", "cmi") for v in pk])), src_d,
        "AUC of CMI alone for errors, mean over models and seeds")
    add("SingleAucLen", fmt(_mean([_get(v, "single_feature_auc", "log_len") for v in pk])), src_d,
        "AUC of log length alone for errors")

    rv = _get(res.load("exploratory/router_variants_dev.json"), "results") or {}
    src_v = "results/exploratory/router_variants_dev.json"
    diffs, gbm = {}, []
    for key, v in rv.items():
        base = _f1_at(_get(v, "R-full", "dev"))
        for name, var in v.items():
            if name.startswith("minus_"):
                f = _f1_at(var.get("dev"))
                for B in EXPL_BUDGETS:
                    if B in f and B in base:
                        diffs.setdefault((_model_of(key), name, B), []).append(f[B] - base[B])
        g = _f1_at(_get(v, "gbm", "dev"))
        gbm += [g[B] - base[B] for B in EXPL_BUDGETS if B in g and B in base]
    abl = [abs(_mean(x)) for x in diffs.values()]
    add("AblMaxAbs", fmt(max(abl)) if abl else None, src_v,
        "largest |F1 change|, mean over seeds, when one mixlid feature is dropped")
    add("GbmDelta", fmt(_mean(gbm)), src_v, "mean F1 of gradient boosting minus logistic R-full")

    cd = _get(res.load("exploratory/cross_domain_dev.json"), "results") or {}
    for pair, nm in (("education->ecommerce", "CrossEduEcom"), ("ecommerce->education", "CrossEcomEdu")):
        for m in ("phobert", "xlmr"):
            vals = []
            for key, v in cd.items():
                if _model_of(key) == m and pair in v:
                    c, i = _f1_at(v[pair].get("cross")), _f1_at(v[pair].get("in_domain"))
                    vals += [c[B] - i[B] for B in EXPL_BUDGETS if B in c and B in i]
            add(f"{nm}{m.capitalize()}", fmt(_mean(vals)), "results/exploratory/cross_domain_dev.json",
                f"{pair}: cross minus in-domain R-full F1, {m}")

    seg = _get(res.load("exploratory/segmenter_dev.json"), "delta_mean") or {}
    add("SegDeltaAll", fmt(seg.get("all")), "results/exploratory/segmenter_dev.json", "underthesea minus RDR, all dev")
    add("SegDeltaHigh", fmt(_mean([seg.get("20-30"), seg.get(">30")])) if seg else None,
        "results/exploratory/segmenter_dev.json", "underthesea minus RDR, CMI > 20 bins")

    main = _get(res.load("routing/dev_results.json"), "results") or {}
    rc_choice = _get(res.load("routing/rconf_choice.json"), "rconf") or {}
    lid_abs, lid_gap, same = {}, {}, []
    for nm, pol in LID_POLICIES:
        f = res.load(f"exploratory/lid_{pol}/features_dev.json")
        add(f"Lid{nm}ChangedCmi", fmt_int(_get(f, "n_changed_cmi")), f"results/exploratory/lid_{pol}/features_dev.json",
            f"dev comments whose CMI changes under {pol}")
        add(f"Lid{nm}ChangedBin", fmt_int(_get(f, "n_changed_bin")), f"results/exploratory/lid_{pol}/features_dev.json",
            f"dev comments whose CMI bin changes under {pol}")
        same.append(_get(res.load(f"exploratory/lid_{pol}/dev_summary.json"), "rconf_same_as_main"))
        for key, v in (_get(res.load(f"exploratory/lid_{pol}/dev_results.json"), "results") or {}).items():
            new, old = _f1_at(v.get("R-full")), _f1_at(_get(main, key, "R-full"))
            rconf = _f1_at(v.get(rc_choice.get(_model_of(key)) or _rconf_key([k for k in v if k[:2] == "B3" or k == "B4"])))
            for B in EXPL_BUDGETS:
                cell = (pol, _model_of(key), B)
                if B in new and B in old:
                    lid_abs.setdefault(cell, []).append(new[B] - old[B])
                if B in new and B in rconf:
                    lid_gap.setdefault(cell, []).append(new[B] - rconf[B])
    lid_abs = [abs(_mean(x)) for x in lid_abs.values()]
    lid_gap = [_mean(x) for x in lid_gap.values()]
    src_l = "results/exploratory/lid_*/dev_results.json"
    add("LidMaxAbsDelta", fmt(max(lid_abs)) if lid_abs else None, src_l, "largest |R-full F1 change|, mean over seeds, under a LID policy")
    add("LidRfullMinusRconfMax", fmt(max(lid_gap)) if lid_gap else None, src_l,
        "largest R-full minus R-conf F1, mean over seeds, under a LID policy")
    add("LidRconfSame", ("unchanged" if all(same) else "changed") if same and None not in same else None,
        "results/exploratory/lid_*/dev_summary.json", "R-conf choice under the LID policies")
    add("AttackN", fmt_int(_get(res.load("exploratory/attack_dev.json"), "n")), "results/exploratory/attack_dev.json",
        "dev comments with CMI 0 used in the attack")
    adv = res.load("exploratory/advantage_router_dev.json")
    src_a = "results/exploratory/advantage_router_dev.json"
    ts = _get(adv, "mix_minus_conf", "adv") or []
    add("AdvMaxDelta", fmt(max(t["delta_f1"] for t in ts)) if ts else None, src_a,
        "largest dev Delta F1 of adding mixlid features, routers trained on the LLM's advantage")
    add("AdvMaxUpper", fmt(max(t["ci95"][1] for t in ts)) if ts else None, src_a, "largest upper CI bound of the same")
    for short, name in (("Comb", "combination"), ("Feat", "features")):
        v = [t["delta_f1"] for t in _get(adv, "decomposition") or [] if t["name"] == name]
        add(f"{short}Min", fmt(min(v)) if v else None, src_a, f"smallest dev Delta F1 due to {name}")
        add(f"{short}Max", fmt(max(v)) if v else None, src_a, f"largest dev Delta F1 due to {name}")
    for split in ("dev", "test"):
        hd = res.load(f"exploratory/h1_domain_{split}.json")
        for short, k in (("Dom", "with_domain"), ("Soc", "social_only")):
            for what, val in (("Coef", fmt(_get(hd, k, "coef", "cmi"))), ("Ci", _ci_str(_get(hd, k, "ci95", "cmi")))):
                add(f"HOne{short}{what}{split.capitalize()}", val, f"results/exploratory/h1_domain_{split}.json",
                    f"CMI {what} on {split}, {k}")
    b = _get(hd, "with_domain", "coef", "cmi")
    add("HOneDomOrTen", fmt(math.exp(10 * b)) if b is not None else None, "results/exploratory/h1_domain_test.json",
        "odds ratio per 10 CMI points with domain")
    add("HOneSocN", fmt_int(_get(hd, "social_only", "n_clusters")), "results/exploratory/h1_domain_test.json",
        "social-media test comments")
    wd, src_w = res.load("exploratory/confidence_within_domain_dev.json"), "results/exploratory/confidence_within_domain_dev.json"
    for m in ("phobert", "xlmr"):
        for short, k in (("Within", "within"), ("DomLow", "domain_low_cmi")):
            c = _get(wd, "models", m, k)
            add(f"{short}Delta{m.capitalize()}", fmt(_get(c, "estimate")), src_w, f"{m} dev AUC difference, {k}")
            add(f"{short}Ci{m.capitalize()}", _ci_str(_get(c, "ci95")), src_w, f"{m} 95% CI, {k}")
    dr, src_d = res.load("exploratory/domain_router_dev.json"), "results/exploratory/domain_router_dev.json"
    ts = _get(dr, "primary") or []
    add("DomRouterMax", fmt(max(t["delta_f1"] for t in ts)) if ts else None, src_d, "domain-aware router minus R-conf, largest of 6")
    add("DomRouterUpper", fmt(max(t["ci95"][1] for t in ts)) if ts else None, src_d, "largest upper CI bound of the same")
    bl, src_b = res.load("exploratory/better_llm_dev.json"), "results/exploratory/better_llm_dev.json"
    edu = _get(bl, "by_domain", "education") or {}
    for name, v, what in (("FoneOld", fmt(_get(bl, "llm", "f1_old")), "LLM macro-F1 on dev, registered prompt"),
                          ("FoneNew", fmt(_get(bl, "llm", "f1_new")), "LLM macro-F1 on dev, education prompt"),
                          ("Delta", fmt(_get(bl, "llm", "delta_f1")), "new minus old"),
                          ("Ci", _ci_str(_get(bl, "llm", "ci95")), "95% CI of the difference"),
                          ("EduAccOld", fmt(edu.get("acc_old")), "LLM accuracy on education, registered prompt"),
                          ("EduAccNew", fmt(edu.get("acc_new")), "LLM accuracy on education, education prompt"),
                          ("EduErrOld", fmt_int(sum(edu["errors_old"].values())) if edu else None, "education errors, registered prompt"),
                          ("EduNegNeuOld", fmt_int(edu["errors_old"].get("negative->neutral", 0)) if edu else None, "of which negative to neutral"),
                          ("EduNegNeuNew", fmt_int(edu["errors_new"].get("negative->neutral", 0)) if edu else None, "same, education prompt"),
                          ("Changed", fmt_int(_get(bl, "n_changed")), "predictions changed by the prompt"),
                          ("ChangedHigh", fmt_int(_get(bl, "high_cmi", "n_changed")), "of which CMI > 20")):
        add(f"Prompt{name}", v, src_b, what)
    for name, key in (("Feat", "features"), ("Sys", "rconf_new_minus_old")):
        ds = [t["delta_f1"] for t in _get(bl, key) or []]
        add(f"Prompt{name}Min", fmt(min(ds)) if ds else None, src_b, f"{key}, smallest of 6")
        add(f"Prompt{name}Max", fmt(max(ds)) if ds else None, src_b, f"{key}, largest of 6")
    for m in ("phobert", "xlmr"):
        add(f"PromptRconfTwenty{m.capitalize()}", fmt(_get(bl, "f1", m, "0.2", "rconf_new")), src_b, f"R-conf {m} at 20%, education prompt")
    sg, src_g = res.load("exploratory/subgroups_dev.json"), "results/exploratory/subgroups_dev.json"
    half = {t["model"]: t for t in _get(sg, "social_rule_minus_rconf") or [] if t["budget"] == 0.5}
    add("SocialRuleRate", pct(_get(sg, "share_social")), src_g, "share sent by the rule: all social media to the LLM")
    for m in ("phobert", "xlmr"):
        M = m.capitalize()
        for name, c in (("GapChange", _get(sg, "gap_change_social", m)), ("NewLlmGap", _get(sg, "new_llm_minus_small", m)),
                        ("SocialRuleHalf", half.get(m))):
            add(f"{name}{M}", fmt(_get(c, "estimate")), src_g, f"{m} {name}")
            add(f"{name}Ci{M}", _ci_str(_get(c, "ci95")), src_g, f"{m} {name}, 95% CI")
        add(f"GapReweight{M}", fmt(_get(sg, "gap_reweighted", m)), src_g, f"{m} dev gap at CMI > 20, test domain mix")
        add(f"SocialRuleFone{M}", fmt(_get(half.get(m), "f1_rule")), src_g, f"{m} macro-F1 of the social-media rule")
    tr = res.load("routing/test_results.json")
    at = lambda v, n: {p["budget"]: p for p in (_get(v, n, "at_budget") or [])}
    ds = [_get(at(v, "R-full"), B, "f1") - _get(at(v, _get(tr, "rconf", _model_of(k))), B, "f1")
          for k, v in (_get(tr, "results") or {}).items() for B in (0.1, 0.2, 0.3)
          if _get(at(v, "R-full"), B, "f1") is not None and _get(at(v, _get(tr, "rconf", _model_of(k))), B, "f1") is not None]
    add("SeedDeltaMin", fmt(min(ds)) if ds else None, "results/routing/test_results.json", "R-full minus R-conf per seed, smallest")
    add("SeedDeltaMax", fmt(max(ds)) if ds else None, "results/routing/test_results.json", "R-full minus R-conf per seed, largest")
    b6 = [_get(at(v, "B6"), 0.1, "rate") for v in (_get(tr, "seed_mean") or {}).values()]
    b6 = [x for x in b6 if x is not None]
    add("TextRouterRateTen", _pct_range(b6) if b6 else None, "results/routing/test_results.json", "text router, share sent at 10%")
    rd = [abs(_get(at(v, "R-full"), B, "rate") - _get(at(v, _get(tr, "rconf", k)), B, "rate"))
          for k, v in (_get(tr, "seed_mean") or {}).items() for B in (0.1, 0.2, 0.3)
          if _get(at(v, "R-full"), B, "rate") is not None and _get(at(v, _get(tr, "rconf", k)), B, "rate") is not None]
    add("RateDiffMax", f"{100 * max(rd):.1f}" if rd else None, "results/routing/test_results.json",
        "share sent on test, R-full vs R-conf, largest gap in percentage points")
    mr, src_m = res.load("exploratory/matched_routers_dev.json"), "results/exploratory/matched_routers_dev.json"
    p1 = lambda x: None if x is None else f"{100 * x:.1f}\\%"
    for name, k in (("MixGivenLen", "mixing_given_length"), ("LenGivenConf", "length_given_conf")):
        ts = _get(mr, k) or []
        add(f"{name}Min", fmt(min(t["delta_f1"] for t in ts)) if ts else None, src_m, f"{k}, smallest of 6")
        add(f"{name}Max", fmt(max(t["delta_f1"] for t in ts)) if ts else None, src_m, f"{k}, largest of 6")
        add(f"{name}Upper", fmt(max(t["ci95"][1] for t in ts), 4 if name == "MixGivenLen" else 3) if ts else None, src_m, f"{k}, largest upper CI bound")
    ratio = [abs(t["ratio"] - 1) for t in _get(mr, "cost_ratio") or [] if t["ratio"]]
    add("CostRatioMaxDev", p1(max(ratio)) if ratio else None, src_m, "billed cost of R-full vs R-conf at equal calls, largest deviation")
    for m in ("phobert", "xlmr"):
        M = m.capitalize()
        add(f"OracleBudget{M}", fmt(_get(mr, "f1", m, "0.1", "oracle")), src_m, f"{m} budget oracle on dev at 10%")
        add(f"Benefit{M}", p1(_get(mr, "switches", m, "all", "beneficial")), src_m, f"{m} beneficial switches")
        add(f"Harm{M}", p1(_get(mr, "switches", m, "all", "harmful")), src_m, f"{m} harmful switches")
        g20 = next((t for t in _get(mr, "rconf_minus_small") or [] if t["model"] == m and t["budget"] == 0.2), None)
        add(f"GainTwenty{M}", fmt(_get(g20, "delta_f1")), src_m, f"{m} R-conf at 20% minus small model, dev")
        add(f"GainTwentyCi{M}", _ci_str(_get(g20, "ci95")), src_m, f"{m} its 95% CI")
    mt, src_t = res.load("exploratory/matched_routers_test.json"), "results/exploratory/matched_routers_test.json"
    for name, m, b, hi, lo in (("StepCombXlmrTen", "xlmr", "0.1", "conf", "rconf"), ("StepLenPhobertTwenty", "phobert", "0.2", "conf_len", "conf")):
        c = _get(mt, "f1", m, b)
        add(name, fmt(c[hi] - c[lo]) if c else None, src_t, f"{m} at {b} on test, {hi} minus {lo}")
        add(name + "Abs", fmt(abs(c[hi] - c[lo])) if c else None, src_t, "same, absolute value")
    ts, tx = _get(mt, "mixing_given_length") or [], _get(mt, "mixing_given_length_exact") or []
    add("MixTestMin", fmt(min(t["delta_f1"] for t in ts)) if ts else None, src_t, "mixing given length on test (post hoc), smallest of 6")
    add("MixTestMax", fmt(max(t["delta_f1"] for t in ts)) if ts else None, src_t, "same, largest of 6")
    add("MixTestUpper", fmt(max(t["ci95"][1] for t in ts)) if ts else None, src_t, "same, largest upper CI bound")
    for name, f in (("Min", lambda t: t["delta_f1"]), ("Max", lambda t: t["delta_f1"]), ("Upper", lambda t: t["ci95"][1])):
        vs = [f(t) for t in tx]
        add(f"MixTestExact{name}", fmt(min(vs) if name == "Min" else max(vs)) if vs else None, src_t, f"at exact budgets, {name}")
    for m in ("phobert", "xlmr"):
        g20 = next((t for t in _get(mt, "rconf_minus_small") or [] if t["model"] == m and t["budget"] == 0.2), None)
        add(f"GainTestTwenty{m.capitalize()}", fmt(_get(g20, "delta_f1")), src_t, f"{m} R-conf at 20% minus small model, test (post hoc)")
        add(f"GainTestTwentyCi{m.capitalize()}", _ci_str(_get(g20, "ci95")), src_t, f"{m} its 95% CI")
    sc, src_s = res.load("exploratory/split_clean_dev.json"), "results/exploratory/split_clean_dev.json"
    add("CleanChangedCmi", fmt_int(_get(sc, "migration", "n_changed_cmi")), src_s, "dev comments whose CMI changes with the split-clean n-gram classifier")
    for name, ts in (("Clean", _get(sc, "mixing_given_length_clean") or []), ("Signed", _get(sc, "rescue_harm", "signed_target") or [])):
        add(f"{name}Min", fmt(min(t["delta_f1"] for t in ts)) if ts else None, src_s, f"{name}: effect of mixing on dev, smallest of 6")
        add(f"{name}Max", fmt(max(t["delta_f1"] for t in ts)) if ts else None, src_s, "same, largest of 6")
        add(f"{name}Upper", fmt(max(t["ci95"][1] for t in ts), 4 if name == "Clean" else 3) if ts else None, src_s, "same, largest upper CI bound")
    so, gt = _get(sc, "sent_overlap") or [], _get(sc, "gold_tags") or []
    add("CleanSentMax", p1(max(t["share_changed"] for t in so)) if so else None, src_s, "largest share of sent comments that changes")
    add("GoldTagN", fmt_int(gt[0]["n"]) if gt else None, src_s, "dev comments with language tags by the author")
    add("GoldTagFlipMax", f"{max(t['n_changed'] for t in gt):.1f}" if gt else None, src_s, "their decisions that change with these tags, largest cell, seed mean")
    cnt = _get(sc, "rescue_harm", "counts") or {}
    loss = [_rescue(v, "conf_len", "all", "net") - _rescue(v, "conf_len_mix", "all", "net") for bm in cnt.values() for v in bm.values()]
    for m in ("phobert", "xlmr"):
        for name, router in (("Without", "conf_len"), ("With", "conf_len_mix")):
            for w, what in (("Rescue", "rescue"), ("Harm", "harm")):
                c = _get(cnt, m, "0.2")
                add(f"{w}{name}{m.capitalize()}", f"{_rescue(c, router, 'all', what):.1f}" if c else None, src_s, f"{what}s among 300 dev comments, {m}, {router}")
    add("NetLossMin", f"{min(loss):.1f}" if loss else None, src_s, "net rescues lost when mixing is added, per 1,500 dev comments, smallest of 6")
    add("NetLossMax", f"{max(loss):.1f}" if loss else None, src_s, "same, largest of 6")
    st, src_st = res.load("exploratory/split_clean_test.json"), "results/exploratory/split_clean_test.json"
    add("CleanTestChangedCmi", fmt_int(_get(st, "migration", "n_changed_cmi")), src_st, "test comments whose CMI changes (post hoc)")
    for name, k in (("CleanTest", "mixing_given_length"), ("CleanTestExact", "mixing_given_length_exact")):
        ts = _get(st, k) or []
        add(f"{name}Min", fmt(min(t["delta_f1"] for t in ts)) if ts else None, src_st, f"{k}, split-clean identifier, smallest of 6")
        add(f"{name}Max", fmt(max(t["delta_f1"] for t in ts)) if ts else None, src_st, "same, largest of 6")
        add(f"{name}Upper", fmt(max(t["ci95"][1] for t in ts)) if ts else None, src_st, "same, largest upper CI bound")
    cells = [v for bm in (_get(st, "rescue_harm", "counts", "exact") or {}).values() for v in bm.values()]
    net = lambda v, r: _rescue(v, r, "all", "net")
    up = [net(v, "conf_len_mix") - net(v, "conf_len") for v in cells]
    sgn = lambda x: f"{x:.1f}".replace("-", "$-$")
    add("TestNetMin", sgn(min(up)) if up else None, src_st, "change in net rescues on test at exact budgets when mixing is added, smallest of 6")
    add("TestNetMax", sgn(max(up)) if up else None, src_st, "same, largest of 6")
    add("TestNetUp", str(sum(x > 1e-9 for x in up)) if up else None, src_st, "settings in which it rises")
    add("TestNetBelowRconf", str(sum(net(v, "conf_len_mix") < net(v, "rconf") - 1e-9 for v in cells)) if cells else None, src_st,
        "settings in which the router with mixing has fewer net rescues than R-conf")
    ca, src_l = res.load("exploratory/lid_cmi_audit.json"), "results/exploratory/lid_cmi_audit.json"
    mae = _get(ca, "all", "mae")
    add("CmiRho", fmt(_get(ca, "all", "spearman")), src_l, "Spearman, gold vs mixlid CMI")
    add("CmiMae", None if mae is None else f"{mae:.1f}", src_l, "mean absolute error in CMI points")
    for name, k in (("CmiAgreeHigh", "agree_gt20"), ("CmiPrecHigh", "precision_gt20"), ("CmiRecHigh", "recall_gt20")):
        add(name, pct(_get(ca, "all", k)), src_l, k)
    add("LidNUnseen", fmt_int(_get(ca, "n_unseen")), src_l, "gold sentences outside the n-gram training files")
    add("LidFoneUnseen", fmt(_get(ca, "macro_f1_unseen")), src_l, "token macro-F1 on them")
    add("HFourNHigh", fmt_int(_get(res.load("exploratory/h4_dev.json"), "n_high")), "results/exploratory/h4_dev.json",
        "dev comments with CMI > 20 used for H4")
    sx, src_x = res.load("exploratory/sentimix_cmi_dev.json"), "results/exploratory/sentimix_cmi_dev.json"
    add("SmixN", fmt_int(_get(sx, "main", "n")), src_x, "SentiMix Hinglish dev posts")
    f1s = list((_get(sx, "macro_f1") or {}).values())
    add("SmixFone", fmt(_mean(f1s)) if f1s else None, src_x, "XLM-R macro-F1, seed mean")
    for name, k in (("Base", "B"), ("Mix", "C")):
        add(f"SmixAuc{name}", fmt(_get(sx, "main", "auc", k)), src_x, f"AUC for errors, feature set {k}")
    add("SmixDelta", fmt(_get(sx, "main", "delta_auc")), src_x, "C minus B")
    add("SmixCi", _ci_str(_get(sx, "main", "ci95")), src_x, "its 95% CI")
    for name, k in (("Low", "cmi_le20"), ("High", "cmi_gt20")):
        add(f"SmixErr{name}", pct(_get(sx, "main", "descriptive", "error_rate", k)), src_x, f"error rate, {k}")
        add(f"SmixAuc{name}", fmt(_get(sx, "main", "descriptive", "auc_pmax", k)), src_x, f"AUC of p_max, {k}")
    iq, src_i = res.load("exploratory/interaction_routers_dev.json"), "results/exploratory/interaction_routers_dev.json"
    for name, k in (("Inter", "interact_minus_conf_len"), ("InterAdd", "interact_minus_additive"), ("GbmMix", "gbm_mix_minus_gbm_conf_len"),
                    ("GbmLin", "gbm_mix_minus_additive")):
        rows = _get(iq, k)
        add(f"{name}Min", fmt(min(t["delta_f1"] for t in rows)) if rows else None, src_i, f"{k}, smallest of 6")
        add(f"{name}Max", fmt(max(t["delta_f1"] for t in rows)) if rows else None, src_i, f"{k}, largest of 6")
        add(f"{name}Upper", fmt(max(t["ci95"][1] for t in rows)) if rows else None, src_i, f"{k}, largest upper 95% limit")
    lin = _get(iq, "gbm_mix_minus_additive")
    add("GbmLinDrop", fmt(-min(t["delta_f1"] for t in lin)) if lin else None, src_i, "largest loss of gradient boosting against logistic")
    ps = [t["p_holm"] for t in _get(iq, "interact_minus_conf_len") or []]
    add("InterMinP", fmt(min(ps)) if ps else None, src_i, "smallest Holm-adjusted p")
    top = max(_get(iq, "interact_minus_additive") or [], key=lambda t: t["delta_f1"], default=None)
    add("InterAddTopDelta", fmt(_get(top, "delta_f1")), src_i, "interaction minus additive router, largest of 6")
    add("InterAddTopCi", f"[{fmt(top['ci95'][0], 4)}, {fmt(top['ci95'][1], 4)}]" if top else None, src_i, "its 95% CI, four digits")
    st_, src_y = res.load("exploratory/split_clean_test.json"), "results/exploratory/split_clean_test.json"
    top = max(_get(st_, "mixing_given_length_exact") or [], key=lambda t: t["ci95"][0], default=None)
    add("CleanTestTopDelta", fmt(_get(top, "delta_f1")), src_y, "split-clean identifier, exact budgets: cell with the highest lower limit")
    add("CleanTestTopCi", f"[{fmt(top['ci95'][0], 4)}, {fmt(top['ci95'][1], 4)}]" if top else None, src_y, "its 95% CI, four digits")
    sl, src_z = res.load("exploratory/stronger_llm_dev.json"), "results/exploratory/stronger_llm_dev.json"
    add("StrFone", fmt(_get(sl, "llm", "f1")), src_z, "stronger LLM, macro-F1 on dev")
    add("StrNHigh", fmt_int(_get(sl, "condition", "n_high")), src_z, "dev comments with CMI > 20")
    for m in ("phobert", "xlmr"):
        c = _get(sl, "condition", "high_cmi", m)
        add(f"StrGap{m.capitalize()}", fmt(_get(c, "diff")), src_z, f"accuracy at CMI > 20, stronger LLM minus {m}")
        add(f"StrGapCi{m.capitalize()}", _ci_str(_get(c, "ci95")), src_z, "its 95% CI")
        for name, k in (("Low", "social_cmi_le20"), ("High", "social_cmi_gt20")):
            add(f"StrSoc{name}{m.capitalize()}", fmt(_get(sl, "llm", "minus_small", m, k, "diff")), src_z, f"same, {k}, {m}")
        add(f"StrRconfThirty{m.capitalize()}", fmt(_get(sl, "f1", m, "0.3", "rconf")), src_z, f"R-conf at 30%, {m}")
    for name, k in (("Mix", "main"), ("Inter", "interact_minus_conf_len"), ("Full", "rfull_minus_rconf"), ("Gain", "rconf_minus_small")):
        rows = _get(sl, k)
        add(f"Str{name}Min", fmt(min(t["delta_f1"] for t in rows)) if rows else None, src_z, f"{k}, smallest of 6")
        add(f"Str{name}Max", fmt(max(t["delta_f1"] for t in rows)) if rows else None, src_z, f"{k}, largest of 6")
        add(f"Str{name}Upper", fmt(max(t["ci95"][1] for t in rows)) if rows else None, src_z, f"{k}, largest upper 95% limit")
    ps = [t["p_holm"] for t in _get(sl, "main") or []]
    add("StrMixMinP", fmt(min(ps)) if ps else None, src_z, "smallest Holm-adjusted p")
    tg, src_t2 = res.load("exploratory/stronger_llm_targets_dev.json"), "results/exploratory/stronger_llm_targets_dev.json"
    for name, k in (("Mix", "main"), ("Inter", "interact_minus_conf_len"), ("Rconf", "mix_minus_rconf")):
        rows = _get(tg, k)
        add(f"Tgt{name}Min", fmt(min(t["delta_f1"] for t in rows)) if rows else None, src_t2, f"{k}, targets that depend on the LLM, smallest of 12")
        add(f"Tgt{name}Max", fmt(max(t["delta_f1"] for t in rows)) if rows else None, src_t2, f"{k}, largest of 12")
        add(f"Tgt{name}Upper", fmt(max(t["ci95"][1] for t in rows)) if rows else None, src_t2, f"{k}, largest upper 95% limit")
    lat = res.load("routing/cpu_latency.json")
    add("LatSmallPninefive", None if lat is None else f"{lat['p95_latency_ms']:.0f}", "results/routing/cpu_latency.json", "95th percentile, ms")
    hin, src_h = res.load("exploratory/sentimix_routing_test.json"), "results/exploratory/sentimix_routing_test.json"
    hd, hf = _get(hin, "descriptive"), _get(hin, "descriptive", "f1")
    n_all, n_high = _get(hin, "n"), _get(hd, "cmi_gt20", "n")
    small = _mean(hf["small"]) if hf else None
    add("HinN", fmt_int(n_all), src_h, "Hinglish test tweets")
    add("HinNHigh", fmt_int(n_high), src_h, "of them with CMI > 20")
    add("HinShareHigh", pct(n_high / n_all) if n_high and n_all else None, src_h, "their share")
    add("HinFoneSmall", fmt(small), src_h, "XLM-R macro-F1, seed mean")
    add("HinFoneLlm", fmt(_get(hf, "llm")), src_h, "LLM macro-F1")
    for name, B in (("Ten", "0.1"), ("Twenty", "0.2"), ("Thirty", "0.3")):
        add(f"HinGain{name}", fmt(hf[f"A@{B}"] - small) if hf else None, src_h, f"router without mixing at {B} minus XLM-R")
    for name, rows, what in (("Mix", _get(hin, "main"), "with minus without mixing, all tweets"),
                             ("High", _get(hd, "cmi_gt20", "b_minus_a"), "same, CMI > 20"),
                             ("NoEn", _get(hd, "without_mostly_english", "b_minus_a"), "same, without mostly English tweets"),
                             ("Full", _get(hd, "rfull_minus_rconf"), "R-full minus R-conf as in H2")):
        add(f"Hin{name}Min", fmt(min(t["delta_f1"] for t in rows)) if rows else None, src_h, f"{what}, smallest of 3 budgets")
        add(f"Hin{name}Max", fmt(max(t["delta_f1"] for t in rows)) if rows else None, src_h, f"{what}, largest")
        add(f"Hin{name}Upper", fmt(max(t["ci95"][1] for t in rows)) if rows else None, src_h, f"{what}, largest upper 95% limit")
    hg, src_g = res.load("exploratory/sentimix_routing_dev.json"), "results/exploratory/sentimix_routing_dev.json"
    f1d = _get(hg, "f1_small")
    add("SmixFoneP", fmt(_mean(list(f1d.values()))) if f1d else None, src_g, "XLM-R macro-F1 on Hinglish dev, seed mean")
    add("HinFoneLlmDev", fmt(_get(hg, "f1_llm")), src_g, "LLM macro-F1 on Hinglish dev")
    g20 = next((t for t in _get(hg, "rconf_minus_small") or [] if t["budget"] == 0.2), None)
    add("HinDevGain", fmt(_get(g20, "delta_f1")), src_g, "R-conf minus XLM-R on Hinglish dev, 20% budget")
    add("HinDevGainCi", _ci_str(_get(g20, "ci95")), src_g, "its 95% CI")
    rk, src_r = _get(res.load("labels/relabel_kappa.json"), "relabel_A1"), "results/labels/relabel_kappa.json"
    add("RelabelN", fmt_int(_get(rk, "all", "n")), src_r, "social-media dev comments labelled again by the author")
    add("RelabelKappa", fmt(_get(rk, "all", "kappa")), src_r, "kappa, first against second pass")
    add("RelabelCi", _ci_str(_get(rk, "all", "ci95")), src_r, "its 95% CI")
    agree, conf = _get(rk, "all", "agreement"), _get(rk, "confusion_original_new")
    add("RelabelAgree", None if agree is None else f"{100 * agree:.1f}\\%", src_r, "raw agreement")
    add("RelabelChanged", str(sum(n for k, n in conf.items() if len(set(k.split(">"))) > 1)) if conf else None, src_r, "labels that differ")
    add("RelabelNeutralNeg", str(conf.get("neutral>negative", 0)) if conf else None, src_r, "neutral first, negative second")
    for name, k in (("Low", "cmi_low"), ("High", "cmi_high")):
        add(f"RelabelKappa{name}", fmt(_get(rk, k, "kappa")), src_r, f"kappa, {k}")
    rs, src_q = res.load("exploratory/relabel_sensitivity_A1_dev.json"), "results/exploratory/relabel_sensitivity_A1_dev.json"
    ts = _get(rs, "relabelled", "mixing_given_length") or []
    add("RelabelMixMin", fmt(min(t["delta_f1"] for t in ts)) if ts else None, src_q, "mixing given length, second labels, smallest of 6")
    add("RelabelMixMax", fmt(max(t["delta_f1"] for t in ts)) if ts else None, src_q, "same, largest of 6")
    add("RelabelMixUpper", fmt(max(t["ci95"][1] for t in ts)) if ts else None, src_q, "same, largest upper 95% limit")
    for name, k in (("Old", "original"), ("New", "relabelled")):
        acc = _get(rs, k, "accuracy")
        add(f"RelabelLlm{name}", fmt(_get(acc, "llm")), src_q, f"LLM accuracy, {k} labels")
        for m in ("phobert", "xlmr"):
            gap = _get(acc, "llm_minus_small", m)
            add(f"RelabelSmall{name}{m.capitalize()}", fmt(_get(acc, "small", m)), src_q, f"{m} accuracy, {k} labels")
            add(f"RelabelGap{name}{m.capitalize()}", fmt(_get(gap, "diff")), src_q, f"LLM minus {m}, {k} labels")
            add(f"RelabelGap{name}Ci{m.capitalize()}", _ci_str(_get(gap, "ci95")), src_q, "its 95% CI")
    h2 = res.load("stats/h2.json")
    # Gain that a one-sided test detects with 80% power at the strictest Holm step (alpha = 0.05/6), normal approximation.
    nd = NormalDist()
    z = (nd.inv_cdf(1 - 0.05 / 6) + nd.inv_cdf(0.8)) / (2 * nd.inv_cdf(0.975))
    det = [z * (t["ci95"][1] - t["ci95"][0]) for t in _get(h2, "tests") or [] if t.get("ci95")]
    add("HTwoDetectMin", fmt(min(det)) if det else None, "results/stats/h2.json", "gain detectable with 80% power, smallest of 6")
    add("HTwoDetectMax", fmt(max(det)) if det else None, "results/stats/h2.json", "gain detectable with 80% power, largest of 6")
    cs, src_s = res.load("exploratory/correct_student_dev.json"), "results/exploratory/correct_student_dev.json"
    for name, k in (("LlmTrain", "llm_train_labels"), ("LlmDev", "llm_dev"), ("HumanDev", "human_dev"), ("SmallPhobert", "small_phobert"), ("SmallXlmr", "small_xlmr")):
        add(f"Neutral{name}", pct(_get(cs, "neutral_share", k)), src_s, f"neutral share in social media, {k}")
    add("LlmSocialAcc", fmt(_get(cs, "table", "phobert|llm|0", "acc")), src_s, "LLM accuracy on social media, dev")
    for m in ("phobert", "xlmr"):
        M = m.capitalize()
        for what, k in (("Acc", "acc"), ("Fone", "f1")):
            add(f"Corr{what}Old{M}", fmt(_get(cs, "table", f"{m}|small|0", k)), src_s, f"{m} on social media, {k}")
            add(f"Corr{what}New{M}", fmt(_get(cs, "table", f"{m}|corr|0.1", k)), src_s, f"{m} on social media, corrected, {k}")
        c = next((t for t in _get(cs, "contrasts") or [] if t["contrast"] == "corr - small" and t["model"] == m), None)
        add(f"CorrDelta{M}", fmt(_get(c, "delta_f1")), src_s, f"{m} macro-F1 gain of the correction")
        add(f"CorrCi{M}", _ci_str(_get(c, "ci95")), src_s, f"{m} its 95% CI")
    fj, src_j = res.load("exploratory/fuse_llm_dev.json"), "results/exploratory/fuse_llm_dev.json"
    ds = [t["delta_f1"] for t in _get(fj, "main") or []]
    mx = [v["fuse_voi_cmi"][b] - v["fuse_voi"][b] for v in (_get(fj, "f1") or {}).values() for b in ("0.1", "0.2", "0.3")]
    fl, src_f = res.load("exploratory/fuse_llm_learned_dev.json"), "results/exploratory/fuse_llm_learned_dev.json"
    rc = [t["delta_f1"] for t in _get(fl, "contrasts") or [] if t["contrast"] == "full_cmi - full"]
    for name, vs, src, what in (("FuseGain", ds, src_j, "fusion with the LLM label minus R-conf"),
                                ("FuseMix", mx, src_j, "adding CMI to that fusion"),
                                ("RecalMix", rc, src_f, "adding the mixing features to the learned correction")):
        add(f"{name}Min", fmt(min(vs)) if vs else None, src, f"{what}, smallest of 6")
        add(f"{name}Max", fmt(max(vs)) if vs else None, src, f"{what}, largest of 6")
    mk, src_k = res.load("exploratory/mix_consistency_dev.json"), "results/exploratory/mix_consistency_dev.json"
    for m in ("phobert", "xlmr"):
        M = m.capitalize()
        c = next((t for t in _get(fl, "contrasts") or [] if t["contrast"] == "recal - small" and t["model"] == m), None)
        add(f"RecalGain{M}", fmt(_get(c, "delta_f1")), src_f, f"{m} pooled macro-F1 gain of the correction with domain")
        c = _get(mk, "models", m, "vs", "pmax")
        add(f"ReplDelta{M}", fmt(_get(c, "delta_auc")), src_k, f"{m} AUC change, averaging confidence with an English-replaced copy")
        add(f"ReplCi{M}", _ci_str(_get(c, "ci95")), src_k, f"{m} its 95% CI")
    return E


def render_numbers(entries: list[Entry]) -> str:
    lines = ["% GENERATED by scripts/export_paper.py from results/. Do not edit; rerun the script.", ""]
    for e in entries:
        val = e.value if e.value is not None else f"\\TBD{{{_tex_escape(e.what)}, {_tex_escape(e.source)}}}"
        lines.append(f"\\newcommand{{\\{e.name}}}{{{val}}} % {e.source}")
    return "\n".join(lines) + "\n"


def _placeholder(what: str, source: str) -> str:
    return ("% GENERATED by scripts/export_paper.py. Do not edit.\n"
            f"\\TBD{{{_tex_escape(what)}: run the script after {_tex_escape(source)} exists}}\n")


def routing_table(res: Results, budgets: tuple[float, ...] = TABLE_BUDGETS, sent: bool = False) -> str:
    t = res.load("routing/test_results.json")
    sm = _get(t, "seed_mean")
    if not sm:
        return _placeholder("routing table", "results/routing/test_results.json")
    models = sorted(sm)
    nb = len(budgets)
    routers = [n for n in ROUTER_ORDER if n not in NOT_IN_ROUTING_TABLE]
    head = " & ".join(" & ".join(f"{int(100 * B)}\\%" for B in budgets) for _ in models)
    span = lambda i: f"{2 + i * nb}-{1 + (i + 1) * nb}"
    at = {(m, n): {p["budget"]: p for p in v.get("at_budget", [])} for m in models for n, v in sm[m].items() if n in routers}
    f1 = lambda m, n, B: _get(at.get((m, n)), B, "f1")
    best = {(m, B): max((round(f1(m, n, B), 3) for n in routers if f1(m, n, B) is not None), default=None)
            for m in models for B in budgets}
    out = ["% GENERATED by scripts/export_paper.py from results/routing/test_results.json (seed_mean). Do not edit.",
           "\\begin{tabular}{@{}l" + ("c" * nb) * len(models) + "@{}}", "\\toprule",
           "".join(f" & \\multicolumn{{{nb}}}{{c}}{{{MODEL_NAME.get(m, m)}}}" for m in models) + " \\\\",
           "".join(f"\\cmidrule(lr){{{span(i)}}}" for i in range(len(models))), f"Router & {head} \\\\", "\\midrule"]
    for b, lab in (("B0", "Small model only"), ("B1", "LLM only")):
        out.append(lab + "".join(f" & \\multicolumn{{{nb}}}{{c}}{{{fmt(_get(sm[m], '_reference', b, 'f1')) or '--'}}}"
                                 for m in models) + " \\\\")
    out.append("\\midrule")
    for name in routers:
        if not any((m, name) in at for m in models):
            continue
        cells = []
        for m in models:
            for B in budgets:
                v = f1(m, name, B)
                c = fmt(v) or "--"
                if v is not None and round(v, 3) == best[(m, B)]:
                    c = f"\\textbf{{{c}}}"
                if (_get(at.get((m, name)), B, "rate") or 0) >= 0.99:
                    c += "$^{\\ast}$"
                cells.append(c)
        mark = "".join(s for s, m in zip(("\\dagger", "\\ddagger"), models) if _get(t, "rconf", m) == name)   # R-conf of each model
        out.append(ROUTER_LABEL.get(name, name) + (f"$^{{{mark}}}$" if mark else "") + " & " + " & ".join(cells) + " \\\\")
    if sent:
        out.append("\\midrule")
        for lab, pick in (("\\Rconf", lambda m: _get(t, "rconf", m)), ("\\Rfull", lambda m: "R-full")):
            r = [_get(at.get((m, pick(m))), B, "rate") for m in models for B in budgets]
            out.append(f"Sent by {lab} (\\%) & " + " & ".join("--" if x is None else f"{100 * x:.1f}" for x in r) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def apgr_table(res: Results) -> str:
    sm = _get(res.load("routing/test_results.json"), "seed_mean")
    if not sm:
        return _placeholder("APGR table", "results/routing/test_results.json")
    models = sorted(sm)
    c2 = lambda v: "--" if v is None else f"{v:.2f}"
    out = ["% GENERATED by scripts/export_paper.py from results/routing/test_results.json (seed_mean). Do not edit.",
           "\\begin{tabular}{@{}l" + "ccc" * len(models) + "@{}}", "\\toprule",
           "".join(f" & \\multicolumn{{3}}{{c}}{{{MODEL_NAME.get(m, m)}}}" for m in models) + " \\\\",
           "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(models))),
           "Router" + " & APGR & CPT(50) & CPT(80)" * len(models) + " \\\\", "\\midrule"]
    for n in ROUTER_ORDER:
        if any(n in sm[m] for m in models):
            out.append(f"{ROUTER_LABEL.get(n, n)}" + "".join(
                f" & {fmt(_get(sm[m], n, 'apgr')) or '--'} & {c2(_get(sm[m], n, 'cpt', '0.5'))} & {c2(_get(sm[m], n, 'cpt', '0.8'))}"
                for m in models) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


DOMAIN_NAME = {"social": "Social media", "education": "Education", "ecommerce": "E-commerce", "cmi_gt20": "CMI $>20$"}


def gap_table(res: Results, domains: tuple[str, ...] = ("social", "education", "ecommerce")) -> str:
    g = _get(res.load("exploratory/subgroups_dev.json"), "gap")
    if not g:
        return _placeholder("LLM advantage by domain", "results/exploratory/subgroups_dev.json")
    ms = sorted(g)
    # Bold the differences whose confidence interval excludes 0.
    cell = lambda c: f"{bold(fmt(c['estimate'])) if c['ci95'][0] > 0 or c['ci95'][1] < 0 else fmt(c['estimate'])} {_ci_str(c['ci95'])}"
    rows = [f"{DOMAIN_NAME[a]} & {lab} & {g[ms[0]][a][k]['n']} & " + " & ".join(cell(g[m][a][k]) for m in ms) + " \\\\"
            for a in domains if a in g[ms[0]]
            for k, lab in (("le20", "$\\le 20$"), ("gt20", "$>20$")) if k in g[ms[0]][a]]
    out = ["% GENERATED by scripts/export_paper.py from results/exploratory/subgroups_dev.json. Do not edit.",
           "\\begin{tabular}{@{}llr" + "c" * len(ms) + "@{}}", "\\toprule",
           "Domain & CMI & $n$ & " + " & ".join(f"LLM minus {MODEL_NAME.get(m, m)}" for m in ms) + " \\\\", "\\midrule"]
    return "\n".join(out + group_rows(rows) + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def subsets_table(res: Results) -> str:
    h = _get(res.load("exploratory/subgroups_dev.json"), "h2")
    if not h:
        return _placeholder("H2 in subgroups", "results/exploratory/subgroups_dev.json")
    by = {(t["subset"], t["budget"], t["model"]): t for t in h}
    ms = sorted({t["model"] for t in h})
    rows = []
    for a in ("cmi_gt20", "social", "education", "ecommerce"):
        for i, B in enumerate((0.1, 0.2, 0.3)):
            if (a, B, ms[0]) in by:
                n = by[a, B, ms[0]]["n"] if i == 0 else ""
                rows.append(f"{DOMAIN_NAME[a]} & {n} & {pct(B)} & " + " & ".join(
                    f"{fmt(by[a, B, m]['estimate'])} {_ci_str(by[a, B, m]['ci95'])}" for m in ms) + " \\\\")
    out = ["% GENERATED by scripts/export_paper.py from results/exploratory/subgroups_dev.json. Do not edit.",
           "\\begin{tabular}{@{}lrl" + "c" * len(ms) + "@{}}", "\\toprule",
           "Comments & $n$ & Budget & " + " & ".join(MODEL_NAME.get(m, m) for m in ms) + " \\\\", "\\midrule"]
    return "\n".join(out + group_rows(rows) + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def main_table(res: Results) -> str:
    """Compact table of the submission, on test: registered H2 next to the effect of the mixing features alone."""
    mt = res.load("exploratory/matched_routers_test.json")
    cols = [_get(res.load("stats/h2.json"), "tests"), _get(mt, "mixing_given_length")]
    if not all(cols):
        return _placeholder("main comparison", "results/stats/h2.json and results/exploratory/matched_routers_test.json")
    by = [{(t["model"], float(t["budget"])): t for t in c} for c in cols]
    ex = _get(mt, "mixing_given_length_exact") or []
    exact, ex_ci = {(t["model"], float(t["budget"])): t for t in ex}, ci_bold_top(ex) if ex else None
    cell = lambda t: f"{fmt(t['delta_f1'])} {ex_ci(t)}" if t else "--"
    cis = [ci_bold_top(c) for c in cols]
    rows, last = [], None
    for m, B in sorted(by[0]):
        if m != last:   # model name as a group row, so that three intervals fit the width
            rows += (["\\addlinespace"] if last else []) + [f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{MODEL_NAME.get(m, m)}}}}} \\\\"]
            last = m
        rows.append(f"{pct(B)} & " + " & ".join(f"{fmt(d[m, B]['delta_f1'])} {ci(d[m, B])}" for d, ci in zip(by, cis))
                    + f" & {cell(exact.get((m, B)))} \\\\")
    out = ["% GENERATED by scripts/export_paper.py from results/stats/h2.json and results/exploratory/matched_routers_test.json. Do not edit.",
           "\\begin{tabular}{@{}lccc@{}}", "\\toprule",
           " & \\Rfull{} minus \\Rconf{} & \\multicolumn{2}{c}{Mixing features alone (post hoc)} \\\\",
           "\\cmidrule(l){3-4}",
           "Budget & (registered) & dev thresholds & exact \\\\", "\\midrule"]
    return "\n".join(out + rows + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def _rate(mt, model: str, budget: float, router: str) -> str:
    v = _get(mt, "rate", model, str(budget), router)
    return "--" if v is None else f"{100 * v:.1f}"


def exact_table(res: Results) -> str:
    mt = res.load("exploratory/matched_routers_test.json")
    ts = _get(mt, "mixing_given_length_exact")
    if not ts:
        return _placeholder("exact budgets on test", "results/exploratory/matched_routers_test.json")
    rows = [f"{MODEL_NAME.get(t['model'], t['model'])} & {pct(t['budget'])} & "
            + " & ".join(_rate(mt, t["model"], t["budget"], k) for k in ("rconf", "conf", "conf_len", "conf_len_mix"))
            + f" & {fmt(t['delta_f1'])} {_ci_str(t['ci95'])} \\\\" for t in ts]
    out = ["% GENERATED by scripts/export_paper.py from results/exploratory/matched_routers_test.json. Do not edit.",
           "\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
           " & & \\multicolumn{4}{c}{Share sent with dev thresholds (\\%)} & Effect of mixing \\\\", "\\cmidrule(lr){3-6}",
           "Model & Budget & \\Rconf{} & conf. & +\\,length & +\\,mixing & exact [95\\% CI] \\\\", "\\midrule"]
    return "\n".join(out + group_rows(rows) + ["\\bottomrule", "\\end{tabular}"]) + "\n"


RESCUE_ROWS = (("all", "All"), ("social", "Social media"), ("education", "Education"), ("ecommerce", "E-commerce"),
               ("gold_negative", "Negative"), ("gold_neutral", "Neutral"), ("gold_positive", "Positive"))


def rescue_table(res: Results, budgets: tuple[float, ...] = (0.1, 0.2, 0.3), split: str = "dev") -> str:
    """Rescues / harms among the comments sent (exact budgets, mean of three seeds). The one-budget version adds a total row for test."""
    test = _get(res.load("exploratory/split_clean_test.json"), "rescue_harm", "counts", "exact")
    cnt = test if split == "test" else _get(res.load("exploratory/split_clean_dev.json"), "rescue_harm", "counts")
    if not cnt:
        return _placeholder("rescues and harms", f"results/exploratory/split_clean_{split}.json")
    ms, pair = sorted(cnt), ("conf_len", "conf_len_mix")
    out = ["% GENERATED by scripts/export_paper.py from results/exploratory/split_clean_*.json. Do not edit.",
           "\\begin{tabular}{@{}l" + "cc" * len(ms) + "@{}}", "\\toprule",
           "".join(f" & \\multicolumn{{2}}{{c}}{{{MODEL_NAME.get(m, m)}}}" for m in ms) + " \\\\",
           "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(ms))),
           "Comments" + " & without & with mixing" * len(ms) + " \\\\", "\\midrule"]
    line = lambda lab, c, B, k: f"{lab} & " + " & ".join(
        f"{_rescue(c[m][str(B)], r, k, 'rescue'):.1f} / {_rescue(c[m][str(B)], r, k, 'harm'):.1f}" for m in ms for r in pair) + " \\\\"
    for j, B in enumerate(budgets):
        if len(budgets) > 1:
            out += (["\\midrule"] if j else []) + [f"\\multicolumn{{{1 + 2 * len(ms)}}}{{@{{}}l}}{{\\textit{{Budget {pct(B)}}}}} \\\\"]
        for k, lab in RESCUE_ROWS:
            if k in ("social", "gold_negative"):
                out.append("\\addlinespace")
            out.append(line(lab, cnt, B, k))
    if len(budgets) == 1 and split == "dev" and test:
        out += ["\\midrule", line("All, test", test, budgets[0], "all")]
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def matched_table(res: Results) -> str:
    d = res.load("exploratory/matched_routers_dev.json")
    if d is None:
        return _placeholder("matched routers", "results/exploratory/matched_routers_dev.json")
    def rows(x):
        out = []
        for t in x["mixing_given_length"]:
            f = x["f1"][t["model"]][str(t["budget"])]
            out.append(f"{MODEL_NAME.get(t['model'], t['model'])} & {pct(t['budget'])} & " +
                       " & ".join(fmt(f[k]) for k in ("rconf", "conf", "conf_len", "conf_len_mix")) +
                       f" & {fmt(t['delta_f1'])} {_ci_str(t['ci95'])} \\\\")
        return group_rows(out)
    out = ["% GENERATED by scripts/export_paper.py from results/exploratory/matched_routers_{dev,test}.json. Do not edit.",
           "\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
           " & & & \\multicolumn{3}{c}{Logistic router} & Effect of mixing \\\\", "\\cmidrule(lr){4-6}",
           "Model & Budget & \\Rconf{} & conf. & +\\,length & +\\,mixing & given length [95\\% CI] \\\\", "\\midrule",
           "\\multicolumn{7}{@{}l}{\\textit{Dev, exact budgets (out-of-fold)}} \\\\"] + rows(d)
    t = res.load("exploratory/matched_routers_test.json")
    if t is not None:
        out += ["\\midrule", "\\multicolumn{7}{@{}l}{\\textit{Test, budget thresholds from dev (post hoc)}} \\\\"] + rows(t)
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def switches_table(res: Results) -> str:
    sw = _get(res.load("exploratory/matched_routers_dev.json"), "switches")
    if not sw:
        return _placeholder("switches", "results/exploratory/matched_routers_dev.json")
    ms = sorted(sw)
    names = (("all", "All"), ("social", "Social media"), ("education", "Education"), ("ecommerce", "E-commerce"),
             ("cmi_le20", "CMI $\\le 20$"), ("cmi_gt20", "CMI $>20$"), ("gold_negative", "Negative"),
             ("gold_neutral", "Neutral"), ("gold_positive", "Positive"))
    out = ["% GENERATED by scripts/export_paper.py from results/exploratory/matched_routers_dev.json. Do not edit.",
           "\\begin{tabular}{@{}lr" + "cc" * len(ms) + "@{}}", "\\toprule",
           " & " + "".join(f" & \\multicolumn{{2}}{{c}}{{{MODEL_NAME.get(m, m)}}}" for m in ms) + " \\\\",
           "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(ms))),
           "Comments & $n$" + " & corrected & overturned" * len(ms) + " \\\\", "\\midrule"]
    for k, lab in names:
        if k in sw[ms[0]]:
            if k in ("social", "cmi_le20", "gold_negative"):
                out.append("\\addlinespace")
            out.append(f"{lab} & {fmt_int(sw[ms[0]][k]['n'])} & " + " & ".join(
                f"{100 * sw[m][k]['beneficial']:.1f} & {100 * sw[m][k]['harmful']:.1f}" for m in ms) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def h2_table(res: Results) -> str:
    tests = _get(res.load("stats/h2.json"), "tests")
    if not tests:
        return _placeholder("H2 table", "results/stats/h2.json")
    t = res.load("routing/test_results.json")
    sm, rconf = _get(t, "seed_mean") or {}, _get(t, "rconf") or {}

    def rate(model, router, B):
        at = {p["budget"]: p for p in (_get(sm, model, router, "at_budget") or [])}
        return pct(_get(at, B, "rate")) or "--"

    out = ["% GENERATED by scripts/export_paper.py from results/stats/h2.json and results/routing/test_results.json."
           " Do not edit.",
           "\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
           "Model & Budget & $\\Delta F_1$ & 95\\% CI & $p_{\\text{Holm}}$ & $p_{\\text{McN}}$ & Sent \\\\",
           "\\midrule"]
    ci = ci_bold_top(tests) if any(x.get("ci95") for x in tests) else None
    for x in sorted(tests, key=lambda x: (x["model"], float(x["budget"]))):
        m, B = x["model"], float(x["budget"])
        out.append(f"{MODEL_NAME.get(m, m)} & {pct(B)} & {fmt(x['delta_f1'])} & {ci(x) if x.get('ci95') else '--'} & "
                   f"{fmt(x['p_holm'])} & {fmt(x.get('p_mcnemar')) or '--'} & "
                   f"{rate(m, rconf.get(m), B)} / {rate(m, 'R-full', B)} \\\\")
    k = out.index("\\midrule") + 1
    out = out[:k] + group_rows(out[k:])
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def confidence_table(res: Results) -> str:
    rows = []
    for split in ("dev", "test"):
        mm = _get(res.load(f"exploratory/confidence_by_cmi_{split}.json"), "model_mean") or {}
        for m in sorted(mm):
            g = lambda grp, k: fmt(_get(mm[m], "groups", grp, k)) or "--"
            d = _get(mm[m], "delta_auc") or {}
            dauc = f"{fmt(d.get('estimate'))} {_ci_str(d.get('ci95')) or ''}".strip() if d else "--"
            rows.append((m, split, f"{MODEL_NAME.get(m, m)} & {split} & {g('le20', 'error_rate')} & {g('gt20', 'error_rate')} & "
                         f"{g('le20', 'auc_pmax')} & {g('gt20', 'auc_pmax')} & {dauc} & "
                         f"{g('le20', 'ece')} & {g('gt20', 'ece')} & {g('le20', 'llm_acc')} & {g('gt20', 'llm_acc')} \\\\"))
    if not rows:
        return _placeholder("confidence table", "results/exploratory/confidence_by_cmi_{dev,test}.json")
    out = ["% GENERATED by scripts/export_paper.py from results/exploratory/confidence_by_cmi_{dev,test}.json"
           " (test: post hoc). Do not edit.",
           "\\begin{tabular}{@{}llccccccccc@{}}", "\\toprule",
           " & & \\multicolumn{2}{c}{Error rate} & \\multicolumn{2}{c}{AUC of $p_{\\max}$} & $\\Delta$AUC"
           " & \\multicolumn{2}{c}{ECE} & \\multicolumn{2}{c}{LLM accuracy} \\\\",
           "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}",
           "Model & Split & $\\le 20$ & $>20$ & $\\le 20$ & $>20$ & [95\\% CI] & $\\le 20$ & $>20$ & $\\le 20$ & $>20$ \\\\",
           "\\midrule"]
    out += [r for _, _, r in sorted(rows, key=lambda x: (x[0], x[1]))]
    k = out.index("\\midrule") + 1
    out = out[:k] + group_rows(out[k:])
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def attack_table(res: Results, budget: str = "0.2") -> str:
    a = res.load("exploratory/attack_dev.json")
    rs = _get(a, "results")
    if not rs:
        return _placeholder("attack table", "results/exploratory/attack_dev.json")
    by = {}
    for key, v in rs.items():
        m = _model_of(key)
        for router, d in v.items():
            name = "R-conf" if router not in ("B7", "R-full") else router
            for k in range(4):
                by.setdefault((m, name, k), []).append(_get(d, "full", f"k{k}", budget))
    lab = {"R-conf": "\\Rconf", "B7": "\\Rmix", "R-full": "\\Rfull"}
    out = ["% GENERATED by scripts/export_paper.py from results/exploratory/attack_dev.json. Do not edit.",
           "\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
           "Model & Router & $k=0$ & $k=1$ & $k=2$ & $k=3$ \\\\", "\\midrule"]
    for m in sorted({m for m, _, _ in by}):
        for name in ("R-conf", "B7", "R-full"):
            if (m, name, 0) in by:
                cells = [pct(_mean(by[(m, name, k)])) or "--" for k in range(4)]
                out.append(f"{MODEL_NAME.get(m, m)} & {lab[name]} & " + " & ".join(cells) + " \\\\")
    k = out.index("\\midrule") + 1
    out = out[:k] + group_rows(out[k:])
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def h4_table(res: Results) -> str:
    h = res.load("exploratory/h4_dev.json")
    rs = _get(h, "results")
    if not rs:
        return _placeholder("H4 table", "results/exploratory/h4_dev.json")
    conds = ("N0", "N1", "N2", "N3")
    out = ["% GENERATED by scripts/export_paper.py from results/exploratory/h4_dev.json. Do not edit.",
           "\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
           "Model & CMI $\\le 20$ & \\multicolumn{4}{c}{CMI $>20$} \\\\", "\\cmidrule(lr){3-6}",
           " & original & N0 & N1 & N2 & N3 \\\\", "\\midrule"]
    for m in sorted({_model_of(k) for k in rs}):
        vs = [v for k, v in rs.items() if _model_of(k) == m]
        cells = [fmt(_mean([v.get("f1_low") for v in vs]))] + \
                [fmt(_mean([_get(v, "conditions", c, "f1_high") for v in vs])) for c in conds]
        out.append(f"{MODEL_NAME.get(m, m)} & " + " & ".join(c or "--" for c in cells) + " \\\\")
    out.append(f"LLM & -- & {fmt(h.get('f1_llm_high')) or '--'} & & & \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def advantage_table(res: Results) -> str:
    d = res.load("exploratory/advantage_router_dev.json")
    if d is None:
        return _placeholder("advantage routers", "results/exploratory/advantage_router_dev.json")
    out = ["% GENERATED by scripts/export_paper.py from results/exploratory/advantage_router_dev.json. Do not edit.",
           "\\begin{tabular}{@{}llcccccc@{}}", "\\toprule",
           " & & & \\multicolumn{2}{c}{Trained on errors} & \\multicolumn{3}{c}{Trained on the advantage} \\\\",
           "\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}",
           "Model & Budget & \\Rconf{} & conf. & +\\,mix & conf. & +\\,mix & $\\Delta F_1$ [95\\% CI] \\\\",
           "\\midrule"]
    for t in d["mix_minus_conf"]["adv"]:
        f = d["f1"][t["model"]][str(t["budget"])]
        cells = [fmt(f[k]) for k in ("rconf", "a:conf", "a:mix", "adv:conf", "adv:mix")]
        out.append(f"{MODEL_NAME.get(t['model'], t['model'])} & {pct(t['budget'])} & " + " & ".join(cells) +
                   f" & {fmt(t['delta_f1'])} {_ci_str(t['ci95'])} \\\\")
    k = out.index("\\midrule") + 1
    out = out[:k] + group_rows(out[k:])
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def within_table(res: Results) -> str:
    ms = _get(res.load("exploratory/confidence_within_domain_dev.json"), "models")
    if not ms:
        return _placeholder("confidence within domain", "results/exploratory/confidence_within_domain_dev.json")
    out = ["% GENERATED by scripts/export_paper.py from results/exploratory/confidence_within_domain_dev.json. Do not edit.",
           "\\begin{tabular}{@{}lllcccc@{}}", "\\toprule",
           "Model & Domain & CMI & $n$ & Error rate & AUC of $p_{\\max}$ & ECE \\\\", "\\midrule"]
    for m in sorted(ms):
        for g, dom, cmi in (("other_le20", "Other two", "$\\le 20$"), ("social_le20", "Social media", "$\\le 20$"),
                            ("social_gt20", "Social media", "$>20$")):
            v = ms[m]["groups"][g]
            out.append(f"{MODEL_NAME.get(m, m)} & {dom} & {cmi} & {v['n']} & " +
                       " & ".join(fmt(v[k]) for k in ("error_rate", "auc_pmax", "ece")) + " \\\\")
    k = out.index("\\midrule") + 1
    out = out[:k] + group_rows(out[k:])
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def within_short_table(res: Results) -> str:
    """Compact within_table: models side by side, no ECE; no bold, because the table compares domains."""
    ms = _get(res.load("exploratory/confidence_within_domain_dev.json"), "models")
    if not ms:
        return _placeholder("confidence within domain", "results/exploratory/confidence_within_domain_dev.json")
    keys, names = ("other_le20", "social_le20", "social_gt20"), sorted(ms)
    out = ["% GENERATED by scripts/export_paper.py from results/exploratory/confidence_within_domain_dev.json. Do not edit.",
           "\\begin{tabular}{@{}llr" + "cc" * len(names) + "@{}}", "\\toprule",
           " & & " + "".join(f" & \\multicolumn{{2}}{{c}}{{{MODEL_NAME.get(m, m)}}}" for m in names) + " \\\\",
           "".join(f"\\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(names))),
           "Domain & CMI & $n$" + " & Error rate & AUC" * len(names) + " \\\\", "\\midrule"]
    for g, dom, cmi in zip(keys, ("Education, e-commerce", "Social media", "Social media"), ("$\\le 20$", "$\\le 20$", "$>20$")):
        cells = [fmt(ms[m]["groups"][g][k]) for m in names for k in ("error_rate", "auc_pmax")]
        out.append(f"{dom} & {cmi} & {ms[names[0]]['groups'][g]['n']} & " + " & ".join(cells) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def hinglish_table(res: Results) -> str:
    """Rule P: routers with and without code-mixing features on the Hinglish test set, exact budgets."""
    src = "results/exploratory/sentimix_routing_test.json"
    d = res.load("exploratory/sentimix_routing_test.json")
    if d is None:
        return _placeholder("routing on Hinglish", src)
    out = [f"% GENERATED by scripts/export_paper.py from {src}. Do not edit.",
           "\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
           " & \\multicolumn{2}{c}{Macro-F1, all} & \\multicolumn{2}{c}{Effect of mixing [95\\% CI]} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
           "Budget & without & with & all & CMI $>20$ \\\\", "\\midrule"]
    f, high = d["descriptive"]["f1"], d["descriptive"]["cmi_gt20"]["b_minus_a"]
    for t, h in zip(d["main"], high):
        B = t["budget"]
        out.append(f"{pct(B)} & {fmt(f[f'A@{B}'])} & {fmt(f[f'B@{B}'])} & " +
                   " & ".join(f"{fmt(x['delta_f1'])} {_ci_str(x['ci95'])}" for x in (t, h)) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def followups_table(res: Results) -> str:
    """Effect of mixing in the two follow-ups: stronger LLM (dev) and Hinglish (test), exact budgets."""
    sl, hi = res.load("exploratory/stronger_llm_dev.json"), res.load("exploratory/sentimix_routing_test.json")
    if sl is None or hi is None:
        return _placeholder("follow-ups", "results/exploratory/stronger_llm_dev.json and sentimix_routing_test.json")
    out = ["% GENERATED by scripts/export_paper.py from results/exploratory/{stronger_llm_dev,sentimix_routing_test}.json. Do not edit.",
           "\\begin{tabular}{@{}lccc@{}}", "\\toprule",
           " & \\multicolumn{2}{c}{Stronger LLM, Vietnamese dev} & Hinglish test \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-4}",
           "Budget & PhoBERT & XLM-R & XLM-R \\\\", "\\midrule"]
    for j, B in enumerate((0.1, 0.2, 0.3)):
        cells = [next(t for t in sl["main"] if t["model"] == m and t["budget"] == B) for m in ("phobert", "xlmr")] + [hi["main"][j]]
        out.append(f"{pct(B)} & " + " & ".join(f"{fmt(t['delta_f1'])} {_ci_str(t['ci95'])}" for t in cells) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def domain_table(res: Results) -> str:
    dr, bl = res.load("exploratory/domain_router_dev.json"), res.load("exploratory/better_llm_dev.json")
    if dr is None or bl is None:
        return _placeholder("accuracy by domain", "results/exploratory/domain_router_dev.json and better_llm_dev.json")
    out = ["% GENERATED by scripts/export_paper.py from results/exploratory/{domain_router,better_llm}_dev.json. Do not edit.",
           "\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
           " & & & & \\multicolumn{2}{c}{LLM, by prompt} \\\\", "\\cmidrule(lr){5-6}",
           "Domain & $n$ & PhoBERT & XLM-R & registered & education \\\\", "\\midrule"]
    best = lambda cs: [bold(fmt(c)) if round(c, 3) == max(round(x, 3) for x in cs) else fmt(c) for c in cs]
    names = {"education": "Education", "ecommerce": "E-commerce", "social": "Social media"}
    for k, name in names.items():
        if k in dr["by_domain"]:
            v = dr["by_domain"][k]
            cells = (v["phobert_acc"], v["xlmr_acc"], v["llm_acc"], bl["by_domain"][k]["acc_new"])
            out.append(f"{name} & {v['n']} & " + " & ".join(best(cells)) + " \\\\")
    cells = (dr["f1"]["phobert"]["small"], dr["f1"]["xlmr"]["small"], bl["llm"]["f1_old"], bl["llm"]["f1_new"])
    out += ["\\midrule", f"All (macro-F1) & {dr['n']} & " + " & ".join(best(cells)) + " \\\\"]
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def prompt_table(res: Results) -> str:
    d = res.load("exploratory/better_llm_dev.json")
    if d is None:
        return _placeholder("routing with the education prompt", "results/exploratory/better_llm_dev.json")
    out = ["% GENERATED by scripts/export_paper.py from results/exploratory/better_llm_dev.json. Do not edit.",
           "\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
           " & & registered prompt & \\multicolumn{3}{c}{education prompt} \\\\", "\\cmidrule(lr){3-3}\\cmidrule(lr){4-6}",
           "Model & Budget & \\Rconf{} & \\Rconf{} & \\Rfull{} & $\\Delta F_1$ [95\\% CI] \\\\", "\\midrule"]
    for t in d["features"]:
        f = d["f1"][t["model"]][str(t["budget"])]
        out.append(f"{MODEL_NAME.get(t['model'], t['model'])} & {pct(t['budget'])} & " +
                   " & ".join(fmt(f[k]) for k in ("rconf_old", "rconf_new", "rfull_new")) +
                   f" & {fmt(t['delta_f1'])} {_ci_str(t['ci95'])} \\\\")
    k = out.index("\\midrule") + 1
    out = out[:k] + group_rows(out[k:])
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def hypotheses_table(res: Results) -> str:
    rows = []
    for h, file in (("H1a", "h1"), ("H1b", "h1"), ("H2", "h2"), ("H3", "h3"), ("H5", "h5")):
        d = res.load(f"stats/{file}.json")
        if d is None:
            rows.append((h, None))
            continue
        dec = d.get("h1a" if h == "H1a" else "h1b") if file == "h1" else d.get("decision")
        rows.append((h, DECISION_TEXT.get(dec, dec)))
    if all(v is None for _, v in rows):
        return _placeholder("hypothesis table", "results/stats/h*.json")
    out = ["% GENERATED by scripts/export_paper.py from results/stats/h*.json. Do not edit.",
           "\\begin{tabular}{@{}l>{\\raggedright\\arraybackslash}p{0.33\\linewidth}>{\\raggedright\\arraybackslash}p{0.34\\linewidth}l@{}}", "\\toprule",
           " & Registered claim & Evidence & Decision \\\\", "\\midrule"]
    for h, v in rows:
        claim, ev = HYPOTHESES[h]
        cells = [h, claim, ev, v if v is not None else "\\TBD{not run}"]
        out.append(" & ".join(map(bold, cells) if h == "H2" else cells) + " \\\\")   # H2 is the main hypothesis
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=pathlib.Path, default=pathlib.Path("results"))
    ap.add_argument("--routing-dir", type=pathlib.Path, default=None, help="default <results>/routing")
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("paper/generated"))
    args = ap.parse_args(argv)
    res = Results(args.results, args.routing_dir or args.results / "routing")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    entries = collect(res) + collect_exploratory(res)
    files = {"numbers.tex": render_numbers(entries), "tab_routing.tex": routing_table(res), "tab_apgr.tex": apgr_table(res),
             "tab_matched.tex": matched_table(res), "tab_switches.tex": switches_table(res), "tab_gap.tex": gap_table(res), "tab_subsets.tex": subsets_table(res),
             "tab_hypotheses.tex": hypotheses_table(res), "tab_h2.tex": h2_table(res),
             "tab_confidence.tex": confidence_table(res), "tab_attack.tex": attack_table(res), "tab_h4.tex": h4_table(res),
             "tab_advantage.tex": advantage_table(res), "tab_within.tex": within_table(res),
              "tab_domain.tex": domain_table(res), "tab_prompt.tex": prompt_table(res),
             "tab_main.tex": main_table(res), "tab_exact.tex": exact_table(res), "tab_rescue.tex": rescue_table(res),
             "tab_rescue_short.tex": rescue_table(res, (0.2,)), "tab_rescue_test.tex": rescue_table(res, split="test"), "tab_routing_short.tex": routing_table(res, TABLE_BUDGETS[:3], sent=True),
             "tab_gap_short.tex": gap_table(res, ("social", "education")), "tab_within_short.tex": within_short_table(res),
             "tab_hinglish.tex": hinglish_table(res), "tab_followups.tex": followups_table(res)}
    files = {k: v if k == "numbers.tex" else bold_header(v) for k, v in files.items()}
    for name, text in files.items():
        (args.out_dir / name).write_text(text, encoding="utf-8", newline="\n")
    missing = sum(e.value is None for e in entries)
    print(f"{len(entries)} macros ({missing} still \\TBD), {len(files) - 1} tables -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
