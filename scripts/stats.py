"""Tests of H1, H2, H3 and H5 as registered in the plan (SRS FR-ST-1; plan Task 8).

HUMAN-OWNED file (SRS §1.3): not edited by the agent, except that its comments and messages were translated into English for this repository. The points marked [DECISION S1–S4] are recorded in the log (commit 2fdd14d).

    python scripts/stats.py                 # reads results/stats/inputs/, writes results/stats/h{1,2,3,5}.json, summary.md

Tests (pre-registered plan, table of hypotheses):
- H1: logistic regression `correct ~ CMI × model + log(length)` on test, 3 seeds pooled, 95% CI from a cluster
  bootstrap over samples (1,000 resamples). H1a is refuted if the CI of the CMI coefficient contains 0 or is positive;
  H1b is refuted if the CI of the CMI × model interaction contains 0 or has the opposite sign.
- H2: 2 models × 3 budgets {0.1, 0.2, 0.3} = 6 tests. Paired bootstrap with 1,000 resamples on ΔF1
  (R-full − R-conf) + McNemar, Holm correction over the 6 tests. Supported if at least 1 test has ΔF1 > 0
  and p_Holm < 0.05.
- H3: some configuration sending ≤ 30% of samples to the LLM reaches ≥ 95% of LLM-only macro-F1 at ≤ 35% of LLM-only cost.
- H5: bootstrap CI for κ(random) − κ(CMI > 20); refuted if the CI contains 0 or is negative.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score

from mixlens.routing.metrics import macro_f1

SEED = 2027
N_BOOT = 1000
ALPHA = 0.05
H2_BUDGETS = (0.1, 0.2, 0.3)           # confirmatory; 0.5 is for reporting only
# [DECISION S1] Effect coding: phobert = +0.5, xlmr = −0.5. The CMI coefficient is then the MEAN slope of the two
# models (H1a is about "small models" in general) and the interaction = PhoBERT slope − XLM-R slope (H1b predicts < 0).
# With 0/1 coding the CMI coefficient would be the slope of the reference model only.
MODEL_CODE = {"phobert": 0.5, "xlmr": -0.5}
H3_MAX_RATE, H3_MIN_F1_SHARE, H3_MAX_COST_SHARE = 0.30, 0.95, 0.35
H3_EXCLUDE = {"Oracle", "B0", "B1"}   # [DECISION S4] the oracle uses true labels, so it does not count as a router


def _read_csv(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _ci(boots: np.ndarray) -> list[float]:
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


# ---------- tools ----------

def holm(pvals) -> list[float]:
    """Holm–Bonferroni correction (step-down), monotone, capped at 1."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def mcnemar_exact(a_ok: np.ndarray, b_ok: np.ndarray) -> float:
    """Exact McNemar test (two-sided binomial on the discordant pairs)."""
    a_ok, b_ok = np.asarray(a_ok, bool), np.asarray(b_ok, bool)
    n01 = int(np.sum(a_ok & ~b_ok))
    n10 = int(np.sum(~a_ok & b_ok))
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided").pvalue)


# ---------- H1 ----------

H1_TERMS = ("cmi", "model", "cmi_x_model", "log_len")


def _h1_design(cmi, code, ll) -> np.ndarray:
    return np.column_stack([cmi, code, cmi * code, ll])


def _logit_coef(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    m = LogisticRegression(C=np.inf, max_iter=1000)   # C=∞: no penalty, MLE coefficients as in ordinary logistic regression
    m.fit(X, y)
    return np.concatenate([m.coef_[0], m.intercept_])


def h1(rows: list[dict], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    ids = np.asarray([r["id"] for r in rows])
    y = np.asarray([int(r["correct"]) for r in rows])
    cmi = np.asarray([float(r["cmi"]) for r in rows])
    code = np.asarray([MODEL_CODE[r["model"]] for r in rows])
    ll = np.asarray([float(r["log_len"]) for r in rows])
    X = _h1_design(cmi, code, ll)
    coef = _logit_coef(X, y)
    clusters = sorted(set(ids.tolist()))
    pos = defaultdict(list)
    for j, i in enumerate(ids):
        pos[i].append(j)
    pos_arr = [np.asarray(pos[c]) for c in clusters]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(clusters), len(clusters))     # resample SAMPLES (clusters), keeping every row of a sample
        idx = np.concatenate([pos_arr[k] for k in pick])
        boots.append(_logit_coef(X[idx], y[idx]))
    boots = np.asarray(boots)
    names = H1_TERMS + ("intercept",)
    ci = {n: _ci(boots[:, k]) for k, n in enumerate(names)}
    res = {"formula": "correct ~ cmi * model + log_len (logistic, 3 seeds pooled)",
           "coding": MODEL_CODE, "n_rows": len(rows), "n_clusters": len(clusters), "n_boot": n_boot, "seed": seed,
           "coef": {n: float(coef[k]) for k, n in enumerate(names)}, "ci95": ci,
           "coef_per_10_cmi": {"cmi": float(10 * coef[0]), "cmi_x_model": float(10 * coef[2])}}
    res["h1a"] = "confirmed" if ci["cmi"][1] < 0 else "refuted"
    res["h1b"] = "confirmed" if ci["cmi_x_model"][1] < 0 else "refuted"
    return res


# ---------- H2 ----------

def _h2_arrays(rows: list[dict]):
    """{(model, budget): {"ids", "gold", "seeds", "full": {seed: preds}, "conf": {seed: preds}}}, only B ∈ H2_BUDGETS."""
    cell = defaultdict(lambda: {"gold": {}, "R-full": defaultdict(dict), "R-conf": defaultdict(dict)})
    for r in rows:
        B = float(r["budget"])
        if B not in H2_BUDGETS:
            continue
        c = cell[(r["model"], B)]
        c["gold"][r["id"]] = r["gold"]
        c[r["router"]][r["seed"]][r["id"]] = r["pred"] or None
    out = {}
    for key, c in cell.items():
        ids = sorted(c["gold"])
        seeds = sorted(c["R-full"])
        if sorted(c["R-conf"]) != seeds:
            raise ValueError(f"{key}: R-full and R-conf have different seeds")
        out[key] = {"ids": ids, "gold": [c["gold"][i] for i in ids], "seeds": seeds,
                    "full": {s: [c["R-full"][s][i] for i in ids] for s in seeds},
                    "conf": {s: [c["R-conf"][s][i] for i in ids] for s in seeds}}
    return out


def _delta(gold, full, conf, idx) -> float:
    """ΔF1 = mean over seeds of F1(R-full) − mean over seeds of F1(R-conf) (decision R1)."""
    g = [gold[k] for k in idx]
    f = np.mean([macro_f1(g, [p[k] for k in idx]) for p in full.values()])
    c = np.mean([macro_f1(g, [p[k] for k in idx]) for p in conf.values()])
    return float(f - c)


def h2(rows: list[dict], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    cells = _h2_arrays(rows)
    rng = np.random.default_rng(seed)
    tests = []
    for (model, B) in sorted(cells):
        c = cells[(model, B)]
        n = len(c["ids"])
        full_idx = np.arange(n)
        d = _delta(c["gold"], c["full"], c["conf"], full_idx)
        boots = np.asarray([_delta(c["gold"], c["full"], c["conf"], rng.integers(0, n, n)) for _ in range(n_boot)])
        # [DECISION S2] one-sided p for the directional hypothesis ΔF1 > 0: share of resamples with Δ* ≤ 0, with a +1 correction.
        p_boot = (1 + int(np.sum(boots <= 0))) / (n_boot + 1)
        # [DECISION S3] McNemar on right/wrong by majority of the 3 seeds (right if ≥ 2/3 seeds are right), two-sided.
        maj = lambda preds: np.mean([[p == g for p, g in zip(v, c["gold"])] for v in preds.values()], axis=0) >= 0.5
        tests.append({"model": model, "budget": B, "n": n, "seeds": c["seeds"], "delta_f1": d, "ci95": _ci(boots),
                      "p_boot": p_boot, "p_mcnemar": mcnemar_exact(maj(c["full"]), maj(c["conf"]))})
    if len(tests) != 6:
        raise ValueError(f"H2 needs exactly 6 tests (2 models × 3 budgets), got {len(tests)}")
    for t, p in zip(tests, holm([t["p_boot"] for t in tests])):
        t["p_holm"] = p
    ok = any(t["delta_f1"] > 0 and t["p_holm"] < ALPHA for t in tests)
    return {"n_boot": n_boot, "seed": seed, "alpha": ALPHA, "correction": "Holm over 6 p_boot",
            "tests": tests, "decision": "confirmed" if ok else "refuted"}


# ---------- H3 ----------

def h3(rows: list[dict]) -> dict:
    ref = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["router"] in ("B0", "B1") and r["seed"] != "mean":
            ref[r["model"]][r["router"]].append((float(r["f1"]), float(r["cost_per_1000"])))
    llm = {m: (float(np.mean([x[0] for x in v["B1"]])), float(np.mean([x[1] for x in v["B1"]]))) for m, v in ref.items()}
    configs, passing = [], []
    for r in rows:
        if r["seed"] != "mean" or r["router"] in H3_EXCLUDE or r["model"] not in llm:
            continue
        rate, f1, cost = float(r["rate"]), float(r["f1"]), float(r["cost_per_1000"])
        f_llm, c_llm = llm[r["model"]]
        c = {"model": r["model"], "router": r["router"], "budget": r["budget"], "rate": rate, "f1": f1, "cost_per_1000": cost,
             "f1_share_of_llm": f1 / f_llm, "cost_share_of_llm": cost / c_llm}
        c["passes"] = rate <= H3_MAX_RATE and f1 >= H3_MIN_F1_SHARE * f_llm and cost <= H3_MAX_COST_SHARE * c_llm
        configs.append(c)
        if c["passes"]:
            passing.append(c)
    return {"rule": f"actual share sent ≤ {H3_MAX_RATE}, F1 ≥ {H3_MIN_F1_SHARE} × F1(LLM-only), "
                    f"cost ≤ {H3_MAX_COST_SHARE} × cost(LLM-only); mean over 3 seeds",
            "llm_only": {m: {"f1": v[0], "cost_per_1000": v[1]} for m, v in llm.items()},
            "configs": configs, "passing": passing, "decision": "confirmed" if passing else "refuted"}


# ---------- H5 ----------

def _kappa(a, b) -> float:
    if a == b:
        return 1.0
    k = cohen_kappa_score(a, b)
    return float(k) if np.isfinite(k) else 0.0


def h5(ids_path, llm_path, human_path, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Same pairing as scripts/kappa.py: LLM run 1, annotator A1."""
    groups = {}
    with open(ids_path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#") and not s.startswith("id\t"):
                i, g, _ = s.split("\t")
                groups[i] = g
    with open(llm_path, encoding="utf-8") as f:
        llm = {r["id"]: r["label"] for r in map(json.loads, filter(str.strip, f)) if int(r.get("run", 1)) == 1}
    with open(human_path, encoding="utf-8") as f:
        a1 = {r["id"]: r["label"] for r in map(json.loads, filter(str.strip, f)) if r.get("annotator", "A1") == "A1"}
    pairs = {}
    for g in ("random", "high"):
        both = sorted(i for i, gg in groups.items() if gg == g and i in a1 and llm.get(i))
        pairs[g] = ([llm[i] for i in both], [a1[i] for i in both])
    empty = [g for g, p in pairs.items() if not p[0]]
    if empty:   # no pairs: κ is undefined (avoids a false κ = 1.0 from [] == [])
        return {"decision": "inconclusive", "reason": f"groups without LLM–human pairs: {', '.join(empty)}",
                "n": {g: len(p[0]) for g, p in pairs.items()}}
    k = {g: _kappa(*pairs[g]) for g in pairs}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        kb = {}
        for g, (a, b) in pairs.items():      # two independent groups: resampled separately
            idx = rng.integers(0, len(a), len(a))
            kb[g] = _kappa([a[j] for j in idx], [b[j] for j in idx])
        diffs.append(kb["random"] - kb["high"])
    ci = _ci(np.asarray(diffs))
    return {"kappa": k, "n": {g: len(p[0]) for g, p in pairs.items()}, "difference": k["random"] - k["high"],
            "ci95": ci, "n_boot": n_boot, "seed": seed, "decision": "confirmed" if ci[0] > 0 else "refuted"}


# ---------- summary ----------

def summary_md(res: dict) -> str:
    def fmt(x):
        return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"
    lines = ["# Test results (confirmatory)", "", "| Hypothesis | Decision | Details |", "|---|---|---|"]
    r1 = res["h1"]
    if r1.get("decision") == "inconclusive":
        lines += [f"| H1a | inconclusive | {r1['reason']} |", f"| H1b | inconclusive | {r1['reason']} |"]
    else:
        lines.append(f"| H1a | {r1['h1a']} | β_CMI = {fmt(r1['coef']['cmi'])}, CI95 [{fmt(r1['ci95']['cmi'][0])}, {fmt(r1['ci95']['cmi'][1])}] |")
        lines.append(f"| H1b | {r1['h1b']} | β_CMI×model = {fmt(r1['coef']['cmi_x_model'])}, CI95 "
                     f"[{fmt(r1['ci95']['cmi_x_model'][0])}, {fmt(r1['ci95']['cmi_x_model'][1])}] |")
    r2 = res["h2"]
    det = r2.get("reason") or "; ".join(f"{t['model']} B={t['budget']}: ΔF1 {fmt(t['delta_f1'])}, p_Holm {fmt(t['p_holm'])}"
                                        for t in r2.get("tests", []))
    lines.append(f"| H2 | {r2['decision']} | {det} |")
    r3 = res["h3"]
    det = r3.get("reason") or (", ".join(f"{c['model']}/{c['router']}@{c['budget']}" for c in r3["passing"]) or "no configuration passes")
    lines.append(f"| H3 | {r3['decision']} | {det} |")
    r5 = res["h5"]
    det = r5.get("reason") or f"κ random − κ CMI>20 = {fmt(r5['difference'])}, CI95 [{fmt(r5['ci95'][0])}, {fmt(r5['ci95'][1])}]"
    lines.append(f"| H5 | {r5['decision']} | {det} |")
    lines += ["", "H4 and all other analyses are exploratory and are not in this table."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", type=pathlib.Path, default=pathlib.Path("results/stats/inputs"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/stats"))
    ap.add_argument("--check-ids", type=pathlib.Path, default=pathlib.Path("annotation/check_ids.txt"))
    ap.add_argument("--llm-labels", type=pathlib.Path, default=pathlib.Path("results/llm_labels/train.jsonl"))
    ap.add_argument("--human-labels", type=pathlib.Path, default=pathlib.Path("annotation/sentiment_check.jsonl"))
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    def run(fn, needs):
        missing = [str(p) for p in needs if not pathlib.Path(p).exists()]
        if missing:
            return {"decision": "inconclusive", "reason": f"missing inputs: {', '.join(missing)}"}
        return fn()

    inp = args.inputs
    res = {
        "h1": run(lambda: h1(_read_csv(inp / "h1.csv"), args.n_boot, args.seed), [inp / "h1.csv"]),
        "h2": run(lambda: h2(_read_csv(inp / "h2.csv"), args.n_boot, args.seed), [inp / "h2.csv"]),
        "h3": run(lambda: h3(_read_csv(inp / "h3.csv")), [inp / "h3.csv"]),
        "h5": run(lambda: h5(args.check_ids, args.llm_labels, args.human_labels, args.n_boot, args.seed),
                  [args.check_ids, args.llm_labels, args.human_labels]),
    }
    from mixlid import api
    meta_src = inp / "h1.csv" if (inp / "h1.csv").exists() else args.check_ids
    meta = api.run_meta(str(meta_src), args.seed) if pathlib.Path(meta_src).exists() else {"seed": args.seed}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, r in res.items():
        (args.out_dir / f"{name}.json").write_text(json.dumps({**r, "meta": meta}, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8", newline="\n")
    (args.out_dir / "summary.md").write_text(summary_md(res), encoding="utf-8", newline="\n")
    print(summary_md(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
