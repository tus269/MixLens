"""Routing evaluation on dev (choice of R-conf, thresholds) and once on test (SRS FR-RT-3/4, FR-EV-1/2).

On test, a learned router uses the mean of the 5 fold routers, refitted deterministically from dev exactly as in the
dev run; the recomputed thresholds are compared with the saved `thresholds.json` to make sure both runs agree.
"""
from __future__ import annotations

import json
import math
import pathlib
import time
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from mixlens.cost import Prices, latency_percentiles, routing_cost_per_1000
from mixlens.data.features import read_mix
from mixlens.data.schema import LABELS
from mixlens.routing import metrics as M
from mixlens.routing import routers as R
from mixlens.routing import router_data as RD
from mixlens.routing.preds import Pred, align, read_gold, read_preds

LEARNED = ("B4", "B7", "R-full")
BASE_ROUTERS = ("B2", "B3a", "B3b", "B3c", "B4", "B5a", "B5b", "B6", "B7", "B8", "Oracle")
Key = RD.Key


@dataclass
class SplitData:
    ids: list[str]
    gold: list[str]
    small: dict[Key, list[Pred]]
    llm: list[Pred]
    mix: dict[str, dict]
    b6: dict[Key, dict[str, float]] = field(default_factory=dict)


def load_split(data_dir: pathlib.Path, preds_dir: pathlib.Path, split: str, models: Sequence[str],
               seeds: Sequence[int], routing_dir: pathlib.Path | None = None) -> SplitData:
    gold = read_gold(data_dir / f"{split}.jsonl")
    ids = sorted(gold)
    small = {}
    for m in models:
        for s in seeds:
            f = preds_dir / f"{m}_{s}_{split}.jsonl"
            if not f.exists():
                raise SystemExit(f"Missing {f}")
            small[(m, s)] = align(ids, read_preds(f))
    llm = align(ids, read_preds(preds_dir / f"llm_{split}.jsonl"))
    b6 = {}
    if routing_dir is not None:
        for key in small:
            f = routing_dir / f"b6_scores_{RD.key_name(key)}.jsonl"
            if f.exists():
                with open(f, encoding="utf-8") as fh:
                    rows = [json.loads(x) for x in fh if x.strip()]
                b6[key] = {r["id"]: float(r["score"]) for r in rows if r["split"] == split}
    return SplitData(ids, [gold[i] for i in ids], small, llm, read_mix(data_dir / f"{split}_mix.jsonl"), b6)


def make_batch(d: SplitData, key: Key, oracle: np.ndarray | None) -> R.Batch:
    rows = d.small[key]
    mixm, ntok = RD.mix_arrays(d.ids, d.mix)
    same_model = sorted(k for k in d.small if k[0] == key[0])
    seed_preds = np.column_stack([[LABELS.index(p.pred) if p.pred in LABELS else -1 for p in d.small[k]]
                                  for k in same_model])
    mc = np.asarray([p.mc_probs for p in rows], dtype=float) if all(p.mc_probs for p in rows) else None
    ext = None
    if key in d.b6 and all(i in d.b6[key] for i in d.ids):
        ext = np.asarray([d.b6[key][i] for i in d.ids])
    return R.Batch(ids=d.ids, probs=np.asarray([p.probs for p in rows], dtype=float), mix=mixm, n_tokens=ntok,
                   gold_idx=RD.gold_index(d.gold), seed_preds=seed_preds, mc_probs=mc, ext_score=ext, oracle=oracle)


def available(name: str, X: R.Batch) -> bool:
    need = {"B5b": X.mc_probs, "B6": X.ext_score}
    return name not in need or need[name] is not None


@dataclass
class DevState:
    rd: RD.RouterData
    label: str
    batches: dict[Key, R.Batch]
    rconf: dict[str, str]
    oof: dict[Key, dict[str, np.ndarray]]
    fitted: dict[Key, dict[str, list[R.Router]]]
    skipped: dict[str, list[str]]


def _factory(name: str, rconf: str | None):
    return lambda: R.make(name, rconf=rconf)


def fit_dev(d: SplitData, label: str) -> DevState:
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    batches, oof, fitted, skipped = {}, {}, {}, {}
    for key in rd.keys:
        y = rd.label(label, key)
        X = make_batch(d, key, oracle=y.astype(float))
        batches[key], oof[key], fitted[key] = X, {}, {}
        for name in BASE_ROUTERS:
            if not available(name, X):
                skipped.setdefault(RD.key_name(key), []).append(name)
                continue
            oof[key][name], fitted[key][name] = R.crossfit(_factory(name, None), X, y, rd.folds)
    rconf = {}
    for model in sorted({k[0] for k in rd.keys}):
        keys = [k for k in rd.keys if k[0] == model]
        ap = {n: float(np.mean([M.mean_f1(M.rank_curve(d.gold, [p.pred for p in d.small[k]], [p.pred for p in d.llm],
                                                    oof[k][n], d.ids, M.APGR_BUDGETS)) for k in keys]))
              for n in R.RCONF_CANDIDATES}
        rconf[model] = R.select_rconf(ap)
    for key in rd.keys:
        y = rd.label(label, key)
        oof[key]["R-full"], fitted[key]["R-full"] = R.crossfit(_factory("R-full", rconf[key[0]]), batches[key], y,
                                                               rd.folds)
    return DevState(rd, label, batches, rconf, oof, fitted, skipped)


def dev_report(d: SplitData, st: DevState) -> tuple[dict, dict, dict]:
    """(dev_results, rconf_choice, thresholds)."""
    llm = [p.pred for p in d.llm]
    res, thr = {}, {"grid": list(M.GRID), "thresholds": {}}
    apgr_tab, f1_tab = {}, {}
    for key in st.rd.keys:
        kn = RD.key_name(key)
        small = [p.pred for p in d.small[key]]
        res[kn], thr["thresholds"][kn], apgr_tab[kn] = {}, {}, {}
        for name, s in st.oof[key].items():
            curve = M.rank_curve(d.gold, small, llm, s, d.ids, M.GRID)
            ap = M.apgr([p for p in curve if p["budget"] in M.APGR_BUDGETS])
            res[kn][name] = {"_apgr_curve": [p for p in curve if p["budget"] in M.APGR_BUDGETS], "apgr": ap, "cpt": {str(t): M.cpt(curve, t) for t in M.CPT_TARGETS},
                             "at_budget": [p for p in curve if p["budget"] in M.REPORT_BUDGETS]}
            thr["thresholds"][kn][name] = [M.threshold_for_budget(s, d.ids, B) for B in M.GRID]
            apgr_tab[kn][name] = ap
        res[kn]["_reference"] = {"f1_small": M.macro_f1(d.gold, small), "f1_llm": M.macro_f1(d.gold, llm)}
    for model in sorted({k[0] for k in st.rd.keys}):
        kns = [RD.key_name(k) for k in st.rd.keys if k[0] == model]
        f1_tab[model] = {n: float(np.mean([np.mean([p["f1"] for p in res[kn][n]["_apgr_curve"]]) for kn in kns]))
                         for n in R.RCONF_CANDIDATES}
    for kn in res:
        for v in res[kn].values():
            v.pop("_apgr_curve", None)
    choice = {"rconf": st.rconf, "candidates": list(R.RCONF_CANDIDATES), "mean_f1_dev": f1_tab, "apgr_dev": apgr_tab,
              "rule": ("highest macro-F1 averaged over the grid B = 0.1…1.0 and over the model's seeds, among "
                       "{B3a, B3b, B3c, B4}; ties in that order (deviation 2026-12-20: replaces APGR because F1_llm < F1_small "
                       "on dev reverses PGR)")}
    out = {"split": "dev", "router_label": st.label, "skipped": st.skipped, "results": res,
           "n": len(d.ids), "scores": "out-of-fold, 5 fold"}
    return out, choice, thr


def check_thresholds(st: DevState, d: SplitData, stored: Mapping) -> None:
    for key in st.rd.keys:
        kn = RD.key_name(key)
        for name, s in st.oof[key].items():
            now = [M.threshold_for_budget(s, d.ids, B) for B in M.GRID]
            old = stored["thresholds"][kn][name]
            same = all((a is None and b is None) or (a is not None and b is not None and math.isclose(a, b, rel_tol=1e-9,
                       abs_tol=1e-12)) for a, b in zip(now, old))
            if not same:
                raise RuntimeError(f"Recomputed threshold of {kn}/{name} differs from thresholds.json: the dev data or the code has changed")


def _mean_or_none(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.mean(vals)) if vals else None


def test_report(dev: SplitData, st: DevState, test: SplitData, stored_thr: Mapping, prices: Prices):
    """(test_results, per_sample_rows, curves) for the single test run."""
    grid = list(stored_thr["grid"])
    llm = [p.pred for p in test.llm]
    tin = [p.input_tokens or 0 for p in test.llm]
    tout = [p.output_tokens or 0 for p in test.llm]
    llm_ok = np.array([p == g for p, g in zip(llm, test.gold)])
    f_llm = M.macro_f1(test.gold, llm)
    results, curves, latency_router = {}, {}, {}
    # Holds gold and predicted labels (needed for the macro-F1 bootstrap in H2); no text. The file is gitignored.
    per_sample = {i: {"id": i, "gold": test.gold[j], "llm_pred": llm[j], "llm_correct": bool(llm_ok[j]),
                      "small_pred": {}, "small_correct": {}, "routes": {}} for j, i in enumerate(test.ids)}
    for key in st.rd.keys:
        kn = RD.key_name(key)
        small = [p.pred for p in test.small[key]]
        small_ok = np.array([p == g for p, g in zip(small, test.gold)])
        a, b = RD.router_labels(small_ok, llm_ok)
        X = make_batch(test, key, oracle=(b if st.label == "b" else a).astype(float))
        f_small = M.macro_f1(test.gold, small)
        results[kn] = {"_reference": {
            "B0": {"f1": f_small, "rate": 0.0, "cost_per_1000": routing_cost_per_1000(np.zeros(len(llm), bool), tin, tout, prices)},
            "B1": {"f1": f_llm, "rate": 1.0, "cost_per_1000": routing_cost_per_1000(np.ones(len(llm), bool), tin, tout, prices,
                                                                                   small_used=False)}}}
        curves[kn] = {}
        for j, i in enumerate(test.ids):
            per_sample[i]["small_correct"][kn] = bool(small_ok[j])
            per_sample[i]["small_pred"][kn] = small[j]
        for name, fitted in st.fitted[key].items():
            if not available(name, X):
                continue
            t0 = time.perf_counter()
            s = R.score_test(fitted, X)
            latency_router.setdefault(name, []).append(1000 * (time.perf_counter() - t0) / len(test.ids))
            thr = stored_thr["thresholds"][kn][name]
            curve = M.threshold_curve(test.gold, small, llm, s, grid, thr)
            curves[kn][name] = curve
            at = {p["budget"]: p for p in curve}
            rep = []
            for B in M.REPORT_BUDGETS:
                send = M.apply_threshold(s, at[B]["threshold"])
                final = M.route(small, llm, send)
                rep.append({**at[B], "cost_per_1000": routing_cost_per_1000(send, tin, tout, prices)})
                for j, i in enumerate(test.ids):
                    per_sample[i]["routes"][f"{kn}|{name}|{B}"] = [bool(send[j]), final[j] == test.gold[j], final[j]]
            results[kn][name] = {"at_budget": rep, "apgr": M.apgr([at[B] for B in M.APGR_BUDGETS]),
                                 "cpt": {str(t): M.cpt(curve, t) for t in M.CPT_TARGETS}}
    seed_mean = {}
    for model in sorted({k[0] for k in st.rd.keys}):
        kns = [RD.key_name(k) for k in st.rd.keys if k[0] == model]
        names = sorted(set.intersection(*[set(results[k]) - {"_reference"} for k in kns]))
        seed_mean[model] = {"_reference": {r: {"f1": _mean_or_none([results[k]["_reference"][r]["f1"] for k in kns])}
                                           for r in ("B0", "B1")}}
        for name in names:
            seed_mean[model][name] = {
                "apgr": _mean_or_none([results[k][name]["apgr"] for k in kns]),
                "cpt": {str(t): _mean_or_none([results[k][name]["cpt"][str(t)] for k in kns]) for t in M.CPT_TARGETS},
                "at_budget": [{f: _mean_or_none([results[k][name]["at_budget"][bi][f] for k in kns])
                               for f in ("rate", "f1", "pgr", "cost_per_1000")} | {"budget": B}
                              for bi, B in enumerate(M.REPORT_BUDGETS)]}
    latency = {"small": {kn: latency_percentiles([p.latency_ms for p in test.small[k]])
                         for k, kn in ((k, RD.key_name(k)) for k in st.rd.keys)},
               "llm": latency_percentiles([p.latency_ms for p in test.llm]),
               "router_ms_per_sample": {n: _mean_or_none(v) for n, v in latency_router.items()}}
    out = {"split": "test", "n": len(test.ids), "router_label": st.label, "rconf": st.rconf,
           "results": results, "seed_mean": seed_mean, "latency": latency}
    return out, [per_sample[i] for i in test.ids], curves


def plot_curves(curves: Mapping, results: Mapping, rconf: Mapping[str, str], path: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = sorted({kn.rsplit("_", 1)[0] for kn in curves})
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), squeeze=False)
    for ax, model in zip(axes[0], models):
        kns = [kn for kn in curves if kn.rsplit("_", 1)[0] == model]
        show = [("R-full", "R-full"), (rconf[model], f"R-conf ({rconf[model]})"), ("B7", "R-mix (B7)"),
                ("B6", "Text router (B6)"), ("B2", "Random"), ("Oracle", "Oracle")]
        for name, label in show:
            if not all(name in curves[kn] for kn in kns):
                continue
            pts = [curves[kn][name] for kn in kns]
            x = np.mean([[p["rate"] for p in c] for c in pts], axis=0)
            y = np.mean([[p["f1"] for p in c] for c in pts], axis=0)
            ax.plot(x, y, label=label, linestyle="--" if name in ("B2", "Oracle") else "-")
        f_s = np.mean([results[kn]["_reference"]["B0"]["f1"] for kn in kns])
        f_l = np.mean([results[kn]["_reference"]["B1"]["f1"] for kn in kns])
        ax.axhline(f_s, color="grey", linewidth=0.8, label="Small model only")
        ax.axhline(f_l, color="black", linewidth=0.8, label="LLM only")
        ax.set_title(model)
        ax.set_xlabel("Share sent to the LLM (test)")
        ax.set_ylabel("Macro-F1")
        ax.legend(fontsize=7)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
