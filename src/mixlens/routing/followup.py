"""Exploratory analyses requested in the internal reviews (rules logged beforehand unless the log says otherwise).

A. Router trained on the LLM's advantage: do mixlid features help when the target allows it (dev only).
B. R-conf-LR: splits R-full − R-conf into the logistic combination and the features (dev only).
C. H1 with domain (dev; test is post hoc, on stored predictions).
D. Reliability of confidence by CMI within social media only (dev only).
E. Domain-aware router compared with R-conf (dev only).
F. R-conf and R-full when the fallback LLM uses the new prompt (dev only).
G. The LLM's advantage by domain × CMI, and H2 in subgroups (dev only).
I. Matched routers that add length and then mixing; headroom; cost (dev; matched routers also post hoc on test).
M. Identifier that saw no dev or test comment; rescues and harms; signed target (dev; the first two also post hoc on test).
None of these tests H1–H5.
"""
from __future__ import annotations

import dataclasses
from collections import Counter, defaultdict
from typing import Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from mixlens.data.schema import LABELS
from mixlens.routing import evaluate as E
from mixlens.routing import metrics as M
from mixlens.routing import router_data as RD
from mixlens.routing import routers as R
from mixlens.routing.exploratory import HIGH_CMI, STATUS, RFullAblated, _auc, _delta_auc, _score_by_fold, ece
from mixlens.routing.exploratory import RFullGBM
from mixlens.routing.exploratory import _auc as auc

BUDGETS = (0.1, 0.2, 0.3)
TARGETS = ("a", "b", "adv")
FEATURE_SETS = {"conf": RD.MIX_FEATURES, "mix": ()}          # name → mixlid features dropped
MODEL_CODE = {"phobert": 0.5, "xlmr": -0.5}                  # as S1 in scripts/stats.py
REF_DOMAIN = "social"
ALPHA = 0.05


def holm(pvals: Sequence[float]) -> list[float]:
    p = np.asarray(pvals, float)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def f1_idx(g: np.ndarray, p: np.ndarray) -> float:
    """Macro-F1 on label indices; −1 is an unparseable prediction (counted as wrong)."""
    k = len(LABELS)
    ng, npred = np.bincount(g, minlength=k), np.bincount(p[p >= 0], minlength=k)
    tp = np.bincount(g[g == p], minlength=k)
    den = ng + npred
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


def _ci(b) -> list[float]:
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


# ---------------- A, B ----------------

def oof_scores(X: R.Batch, rd: RD.RouterData, key, rconf: str) -> dict[str, np.ndarray]:
    """Out-of-fold scores of R-conf and 6 logistic routers (target × feature set), same folds as R-full."""
    fit = lambda y, drop: R.crossfit(lambda: RFullAblated(rconf, drop=drop), X, y, rd.folds)[0]
    out = {"rconf": R.crossfit(lambda: R.make(rconf), X, rd.label("a", key), rd.folds)[0]}
    for name, drop in FEATURE_SETS.items():
        out[f"a:{name}"] = fit(rd.label("a", key), drop)
        out[f"b:{name}"] = fit(rd.label("b", key), drop)
        out[f"adv:{name}"] = fit(rd.llm_ok.astype(int), drop) - fit(rd.small_ok[key].astype(int), drop)
    return out


def advantage_report(d: E.SplitData, rconf: Mapping[str, str], n_boot: int = 1000, seed: int = RD.SEED) -> dict:
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    ix = lambda preds: np.asarray([LABELS.index(p.pred) if p.pred in LABELS else -1 for p in preds])
    g, llm = RD.gold_index(d.gold), ix(d.llm)
    high = rd.mix[:, RD.MIX_FEATURES.index("cmi")] > HIGH_CMI
    n = len(g)
    f1s, share, routed, counts_b = {}, {}, {}, {}
    for model in sorted({k[0] for k in rd.keys}):
        keys = [k for k in rd.keys if k[0] == model]
        per: dict = defaultdict(list)
        sh: dict = defaultdict(list)
        for key in keys:
            small = ix(d.small[key])
            counts_b[RD.key_name(key)] = int(rd.label_b[key].sum())
            for name, s in oof_scores(E.make_batch(d, key, None), rd, key, rconf[model]).items():
                for B in BUDGETS:
                    send = M.rank_send(s, d.ids, B)
                    per[(name, B)].append(np.where(send, llm, small))
                    sh[(name, B)].append(float(send[high].mean()) if high.any() else 0.0)
        routed[model] = per
        names = sorted({k[0] for k in per})
        f1s[model] = {str(B): {m: float(np.mean([f1_idx(g, p) for p in per[(m, B)]])) for m in names}
                      for B in BUDGETS}
        f1s[model] |= {"small": float(np.mean([f1_idx(g, ix(d.small[k])) for k in keys])), "llm": f1_idx(g, llm)}
        share[model] = {str(B): {m: float(np.mean(sh[(m, B)])) for m in names} for B in BUDGETS}

    draws = np.random.default_rng(seed).integers(0, n, (n_boot, n))        # same bootstrap draws for every comparison

    def compare(model, B, x, y) -> dict:
        px, py = routed[model][(x, B)], routed[model][(y, B)]
        delta = lambda i: float(np.mean([f1_idx(g[i], a[i]) - f1_idx(g[i], b[i]) for a, b in zip(px, py)]))
        boots = np.asarray([delta(i) for i in draws])
        return {"model": model, "budget": B, "delta_f1": delta(np.arange(n)), "ci95": _ci(boots),
                "p_one_sided": float((1 + np.sum(boots <= 0)) / (n_boot + 1))}

    fam = {}
    for t in ("adv", "b"):
        ts = [compare(m, B, f"{t}:mix", f"{t}:conf") for m in routed for B in BUDGETS]
        for x, p in zip(ts, holm([x["p_one_sided"] for x in ts])):
            x["p_holm"] = p
        fam[t] = ts
    dec = []
    for m in routed:
        for B in BUDGETS:
            for name, x, y in (("combination", "a:conf", "rconf"), ("features", "a:mix", "a:conf")):
                c = compare(m, B, x, y)
                c.pop("p_one_sided")
                dec.append({"name": name} | c)
    gain = any(x["delta_f1"] > 0 and x["p_holm"] < ALPHA for x in fam["adv"])
    return {"status": STATUS, "split": "dev", "n": n, "n_high": int(high.sum()), "n_boot": n_boot, "seed": seed,
            "rconf": dict(rconf), "positives_b": counts_b, "f1": f1s, "share_high_sent": share,
            "mix_minus_conf": fam, "decomposition": dec,
            "verdict": "a gain on dev worth testing on new data" if gain else "no gain found on dev"}


# ---------------- C ----------------

def _fit_h1(rows: Sequence[Mapping], domains: Sequence[str], n_boot: int, seed: int) -> dict:
    """correct ~ cmi × model + log_len (+ domain dummies), unpenalised logistic regression, cluster bootstrap by comment."""
    col = lambda f: np.asarray([float(r[f]) for r in rows])
    cmi, code = col("cmi"), np.asarray([MODEL_CODE[r["model"]] for r in rows])
    names = ["cmi", "model", "cmi_x_model", "log_len"] + [f"domain_{x}" for x in domains]
    X = np.column_stack([cmi, code, cmi * code, col("log_len")] +
                        [np.asarray([float(r["domain"] == x) for r in rows]) for x in domains])
    y = np.asarray([int(r["correct"]) for r in rows])

    def coef(i):
        m = LogisticRegression(C=np.inf, max_iter=1000).fit(X[i], y[i])
        return np.concatenate([m.coef_[0], m.intercept_])

    pos = defaultdict(list)
    for j, r in enumerate(rows):
        pos[r["id"]].append(j)
    cl = [np.asarray(pos[c]) for c in sorted(pos)]
    rng = np.random.default_rng(seed)
    est = coef(np.arange(len(rows)))
    boots = np.asarray([coef(np.concatenate([cl[k] for k in rng.integers(0, len(cl), len(cl))]))
                        for _ in range(n_boot)])
    names.append("intercept")
    return {"n_rows": len(rows), "n_clusters": len(cl), "coef": {t: float(est[k]) for k, t in enumerate(names)},
            "ci95": {t: _ci(boots[:, k]) for k, t in enumerate(names)}}


def h1_domain(rows: Sequence[Mapping], n_boot: int = 1000, seed: int = RD.SEED) -> dict:
    n_by = Counter({r["id"]: r["domain"] for r in rows}.values())
    others = sorted(x for x in n_by if x != REF_DOMAIN)
    adj = _fit_h1(rows, others, n_boot, seed)
    return {"status": STATUS, "reference_domain": REF_DOMAIN, "n_boot": n_boot, "seed": seed, "n_by_domain": dict(n_by),
            "base": _fit_h1(rows, (), n_boot, seed), "with_domain": adj,
            "social_only": _fit_h1([r for r in rows if r["domain"] == REF_DOMAIN], (), n_boot, seed),
            "verdict": "the association remains after adjusting for domain" if adj["ci95"]["cmi"][1] < 0
            else "cannot be separated from domain"}


# ---------------- D ----------------

def confidence_within_domain(rows: Sequence[Mapping], domains: Mapping[str, str], keys: Sequence[str],
                             n_boot: int = 1000, seed: int = RD.SEED) -> dict:
    """ΔAUC of −p_max for errors: (i) CMI ≤ 20 minus > 20 within social; (ii) other domains minus social, both at CMI ≤ 20."""
    social = np.asarray([domains[r["id"]] == REF_DOMAIN for r in rows])
    high = np.asarray([float(r["cmi"]) > HIGH_CMI for r in rows])
    masks = {"social_le20": social & ~high, "social_gt20": social & high, "other_le20": ~social & ~high}

    def contrast(ys, pms, keep, second) -> dict:
        """AUC(first group) − AUC(group `second`), on the comments in `keep` only."""
        ys, pms, sec = [y[keep] for y in ys], [p[keep] for p in pms], second[keep]
        n, rng = int(keep.sum()), np.random.default_rng(seed)
        boots = [_delta_auc(ys, pms, sec, rng.integers(0, n, n)) for _ in range(n_boot)]
        boots = [b for b in boots if b is not None]
        return {"estimate": _delta_auc(ys, pms, sec, np.arange(n)), "ci95": _ci(boots), "n_valid": len(boots)}

    models = {}
    for model in sorted({k.rsplit("_", 1)[0] for k in keys}):
        ks = [k for k in keys if k.rsplit("_", 1)[0] == model]
        ys = [np.asarray([int(r[f"{k}.label_a"]) for r in rows]) for k in ks]
        pms = [np.asarray([float(r[f"{k}.p_max"]) for r in rows]) for k in ks]
        mean = lambda f, m: float(np.mean([f(y[m], p[m]) for y, p in zip(ys, pms)]))
        groups = {g: {"n": int(m.sum()), "error_rate": mean(lambda y, p: y.mean(), m),
                      "auc_pmax": mean(lambda y, p: _auc(y, -p), m), "ece": mean(lambda y, p: ece(p, 1 - y), m)}
                  for g, m in masks.items()}
        within = contrast(ys, pms, social, high)
        models[model] = {"groups": groups, "within": within, "domain_low_cmi": contrast(ys, pms, ~high, social),
                         "verdict": ("present" if within["ci95"][0] > 0 else "not detectable") + " within social media"}
    return {"status": STATUS, "split": "dev", "high_cmi": HIGH_CMI, "n_boot": n_boot, "seed": seed, "models": models}


# ---------------- E ----------------

class _DomainLogistic(R._Logistic):
    """Logistic regression on R-conf features, domain dummies, optional interactions and mixlid features."""

    def __init__(self, rconf: str, dom: Mapping[str, str], others: Sequence[str], interact: bool, mix: bool):
        super().__init__()
        self.rconf, self.dom, self.others, self.interact, self.mix = R.make(rconf), dom, others, interact, mix

    def fit(self, X, y):
        self.rconf.fit(X, y)
        return super().fit(X, y)

    def features(self, X):
        conf = np.column_stack([self.rconf.score(X), RD.conf_features(X.probs)])
        z = np.asarray([[float(self.dom[i] == o) for o in self.others] for i in X.ids])
        cols = [conf, z] + ([conf * z[:, [j]] for j in range(z.shape[1])] if self.interact else []) + ([X.mix] if self.mix else [])
        return np.column_stack(cols)


DOMAIN_ROUTERS = {"adv_domx": ("adv", True, False), "adv_dom": ("adv", False, False),
                  "a_domx": ("a", True, False), "adv_domx_mix": ("adv", True, True)}


def domain_router_report(d: E.SplitData, domains: Mapping[str, str], rconf: Mapping[str, str], n_boot: int = 1000,
                         seed: int = RD.SEED) -> dict:
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    ix = lambda preds: np.asarray([LABELS.index(p.pred) if p.pred in LABELS else -1 for p in preds])
    g, llm, n = RD.gold_index(d.gold), ix(d.llm), len(d.ids)
    dom = np.asarray([domains[i] for i in d.ids])
    others = sorted(set(dom) - {REF_DOMAIN})
    social = dom == REF_DOMAIN
    draws = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    by_dom = {x: {"n": int((dom == x).sum()), "llm_acc": float((llm == g)[dom == x].mean())} for x in sorted(set(dom))}
    f1s, comp = {}, defaultdict(list)
    for model in sorted({k[0] for k in rd.keys}):
        keys = [k for k in rd.keys if k[0] == model]
        smalls = {k: ix(d.small[k]) for k in keys}
        per = defaultdict(list)
        for key in keys:
            X = E.make_batch(d, key, None)
            cf = lambda y, inter, mix: R.crossfit(
                lambda: _DomainLogistic(rconf[model], domains, others, inter, mix), X, y, rd.folds)[0]
            scores = {"rconf": R.crossfit(lambda: R.make(rconf[model]), X, rd.label("a", key), rd.folds)[0]}
            for name, (target, inter, mix) in DOMAIN_ROUTERS.items():
                scores[name] = cf(rd.label("a", key), inter, mix) if target == "a" else \
                    cf(rd.llm_ok.astype(int), inter, mix) - cf(rd.small_ok[key].astype(int), inter, mix)
            for name, s in scores.items():
                for B in BUDGETS:
                    per[(name, B)].append(np.where(M.rank_send(s, d.ids, B), llm, smalls[key]))
        mf = lambda ps: float(np.mean([f1_idx(g, p) for p in ps]))
        f1s[model] = {str(B): {m: mf(per[(m, B)]) for m in ("rconf", *DOMAIN_ROUTERS)} for B in BUDGETS} | {
            "small": mf(smalls.values()), "llm": f1_idx(g, llm),
            "social_to_llm": {"rate": float(social.mean()), "f1": mf([np.where(social, llm, p) for p in smalls.values()])}}
        for x in by_dom:
            by_dom[x][f"{model}_acc"] = float(np.mean([(p == g)[dom == x].mean() for p in smalls.values()]))
        for name in DOMAIN_ROUTERS:
            for B in BUDGETS:
                pairs = list(zip(per[(name, B)], per[("rconf", B)]))
                delta = lambda i: float(np.mean([f1_idx(g[i], a[i]) - f1_idx(g[i], b[i]) for a, b in pairs]))
                boots = np.asarray([delta(i) for i in draws])
                comp[name].append({"model": model, "budget": B, "delta_f1": delta(np.arange(n)), "ci95": _ci(boots),
                                   "p_one_sided": float((1 + np.sum(boots <= 0)) / (n_boot + 1))})
    prim = comp.pop("adv_domx")
    for t, p in zip(prim, holm([t["p_one_sided"] for t in prim])):
        t["p_holm"] = p
    for ts in comp.values():
        for t in ts:
            t.pop("p_one_sided")
    gain = any(t["delta_f1"] > 0 and t["p_holm"] < ALPHA for t in prim)
    return {"status": STATUS, "split": "dev", "n": n, "n_boot": n_boot, "seed": seed, "rconf": dict(rconf),
            "by_domain": by_dom, "f1": f1s, "primary": prim, "secondary": dict(comp),
            "verdict": "gain on dev" if gain else "no gain found on dev"}


# ---------------- F ----------------

def better_llm_report(d: E.SplitData, llm_new: Sequence, rconf: Mapping[str, str], n_boot: int = 1000,
                      seed: int = RD.SEED) -> dict:
    """New vs. old LLM; R-full − R-conf with the new LLM. Router label (a) does not depend on the LLM, so router scores stay the same."""
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    ix = lambda preds: np.asarray([LABELS.index(p.pred) if p.pred in LABELS else -1 for p in preds])
    g, n = RD.gold_index(d.gold), len(d.ids)
    llm = {"old": ix(d.llm), "new": ix(llm_new)}
    high = rd.mix[:, RD.MIX_FEATURES.index("cmi")] > HIGH_CMI
    draws = np.random.default_rng(seed).integers(0, n, (n_boot, n))

    def compare(px, py) -> dict:
        delta = lambda i: float(np.mean([f1_idx(g[i], a[i]) - f1_idx(g[i], b[i]) for a, b in zip(px, py)]))
        boots = np.asarray([delta(i) for i in draws])
        return {"delta_f1": delta(np.arange(n)), "ci95": _ci(boots),
                "p_one_sided": float((1 + np.sum(boots <= 0)) / (n_boot + 1))}

    main = compare([llm["new"]], [llm["old"]])
    f1s, feats, sys_ = {}, [], []
    for model in sorted({k[0] for k in rd.keys}):
        keys = [k for k in rd.keys if k[0] == model]
        per = defaultdict(list)
        for key in keys:
            X, small = E.make_batch(d, key, None), ix(d.small[key])
            make = {"rconf": lambda: R.make(rconf[model]), "rfull": lambda: R.make("R-full", rconf=rconf[model])}
            for name, mk in make.items():
                s = R.crossfit(mk, X, rd.label("a", key), rd.folds)[0]
                for B in BUDGETS:
                    send = M.rank_send(s, d.ids, B)
                    for v, p in llm.items():
                        per[(f"{name}_{v}", B)].append(np.where(send, p, small))
        names = sorted({k[0] for k in per})
        mean = lambda ps: float(np.mean([f1_idx(g, p) for p in ps]))
        f1s[model] = {str(B): {m: mean(per[(m, B)]) for m in names} for B in BUDGETS} | {
            "small": mean([ix(d.small[k]) for k in keys])}
        for B in BUDGETS:
            at = {"model": model, "budget": B}
            feats.append(at | compare(per[("rfull_new", B)], per[("rconf_new", B)]))
            c = compare(per[("rconf_new", B)], per[("rconf_old", B)])
            c.pop("p_one_sided")
            sys_.append(at | c)
    for t, p in zip(feats, holm([t["p_one_sided"] for t in feats])):
        t["p_holm"] = p
    helps = any(t["delta_f1"] > 0 and t["p_holm"] < ALPHA for t in feats)
    return {"status": STATUS, "split": "dev", "n": n, "n_boot": n_boot, "seed": seed, "rconf": dict(rconf),
            "n_changed": int((llm["old"] != llm["new"]).sum()),
            "high_cmi": {"n": int(high.sum()), "n_changed": int((llm["old"] != llm["new"])[high].sum()),
                         **{f"acc_{v}": float((p == g)[high].mean()) for v, p in llm.items()}},
            "llm": main | {f"f1_{v}": f1_idx(g, p) for v, p in llm.items()},
            "f1": f1s, "features": feats, "rconf_new_minus_old": sys_,
            "verdict_llm": "better on dev" if main["ci95"][0] > 0 else "not better on dev",
            "verdict_features": "features help with the new LLM on dev" if helps else "no gain from features on dev"}


# ---------------- G ----------------

def subgroup_report(d: E.SplitData, domains: Mapping[str, str], rconf: Mapping[str, str], llm_new: Sequence,
                    high_mix: Mapping[str, int], n_boot: int = 1000, seed: int = RD.SEED) -> dict:
    """`high_mix`: number of test comments with CMI > 20 per domain (metadata only), to reweight the dev advantage."""
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    ix = lambda preds: np.asarray([LABELS.index(p.pred) if p.pred in LABELS else -1 for p in preds])
    g, llm, new, n = RD.gold_index(d.gold), ix(d.llm), ix(llm_new), len(d.ids)
    dom = np.asarray([domains[i] for i in d.ids])
    high = rd.mix[:, RD.MIX_FEATURES.index("cmi")] > HIGH_CMI
    names = sorted(set(dom), key=lambda x: (x != REF_DOMAIN, x))
    draws = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    est = lambda f: {"estimate": f(np.arange(n)), "ci95": _ci([v for v in map(f, draws) if v is not None])}
    out = {"gap": {}, "gap_change_social": {}, "gap_reweighted": {}, "verdict_gap": {}, "h2": [],
           "social_rule_minus_rconf": [], "new_llm_minus_small": {}}
    total = sum(high_mix.values())
    for model in sorted({k[0] for k in rd.keys}):
        keys = [k for k in rd.keys if k[0] == model]
        smalls = [ix(d.small[k]) for k in keys]
        x = (llm == g).astype(float) - np.mean([p == g for p in smalls], axis=0)

        def mean_on(mask):
            return lambda i: float(x[i][mask[i]].mean()) if mask[i].any() else None
        gap = {a: {lab: {"n": int((dom == a)[h].sum())} | est(mean_on((dom == a) & h))
                   for lab, h in (("le20", ~high), ("gt20", high)) if ((dom == a) & h).any()} for a in names}
        out["gap"][model] = gap
        lo, hi = mean_on((dom == REF_DOMAIN) & ~high), mean_on((dom == REF_DOMAIN) & high)
        both = lambda i: None if lo(i) is None or hi(i) is None else hi(i) - lo(i)
        ch = est(both) if both(np.arange(n)) is not None else {"estimate": None, "ci95": [float("nan")] * 2}
        out["gap_change_social"][model] = ch
        out["verdict_gap"][model] = "advantage follows domain" if ch["ci95"][0] <= 0 <= ch["ci95"][1] else "advantage changes with CMI"
        cells = {a: gap[a].get("gt20", {}).get("estimate") for a in high_mix}
        out["gap_reweighted"][model] = None if None in cells.values() or not total else \
            sum(high_mix[a] * cells[a] for a in high_mix) / total
        routed = {}
        for name, mk in (("rconf", lambda: R.make(rconf[model])), ("rfull", lambda: R.make("R-full", rconf=rconf[model]))):
            sc = [R.crossfit(mk, E.make_batch(d, k, None), rd.label("a", k), rd.folds)[0] for k in keys]
            for B in (*BUDGETS, 0.5):
                routed[name, B] = [np.where(M.rank_send(s, d.ids, B), llm, p) for s, p in zip(sc, smalls)]

        def diff(px, py, mask=None):
            def f(i):
                i = i if mask is None else i[mask[i]]
                return float(np.mean([f1_idx(g[i], a[i]) - f1_idx(g[i], b[i]) for a, b in zip(px, py)])) if len(i) else None
            return est(f)
        for sub, mask in {"cmi_gt20": high, **{a: dom == a for a in names}}.items():
            if mask.any():
                out["h2"] += [{"model": model, "subset": sub, "n": int(mask.sum()), "budget": B}
                              | diff(routed["rfull", B], routed["rconf", B], mask) for B in BUDGETS]
        rule = [np.where(dom == REF_DOMAIN, llm, p) for p in smalls]
        out["social_rule_minus_rconf"] += [{"model": model, "budget": B, "f1_rule": float(np.mean([f1_idx(g, p) for p in rule]))}
                                           | diff(rule, routed["rconf", B]) for B in (0.3, 0.5)]
        out["new_llm_minus_small"][model] = diff([new] * len(smalls), smalls)
    gain = any(t["ci95"][0] > 0 for t in out["h2"])
    return {"status": STATUS, "split": "dev", "n": n, "n_boot": n_boot, "seed": seed, "rconf": dict(rconf),
            "high_mix_test": dict(sorted(high_mix.items())), "share_social": float((dom == REF_DOMAIN).mean()), **out,
            "verdict_h2": "a subgroup gain on dev" if gain else "no subgroup gain on dev"}


# ---------------- I ----------------

MIXING_ONLY = tuple(f for f in RD.MIX_FEATURES if f != "log_len")
MATCHED = {"conf": RD.MIX_FEATURES, "conf_len": MIXING_ONLY, "conf_len_mix": ()}      # name → features dropped


def budget_oracle(gain: np.ndarray, ids: Sequence[str], budget: float) -> np.ndarray:
    """Send at most round(B·n) comments, beneficial ones only (gain > 0), ties to the smaller id."""
    n = len(gain)
    good = sorted((i for i in range(n) if gain[i] > 0), key=lambda i: ids[i])[:int(round(budget * n))]
    out = np.zeros(n, bool)
    out[good] = True
    return out


def matched_report(d: E.SplitData, domains: Mapping[str, str], rconf: Mapping[str, str], price: tuple[float, float],
                   n_boot: int = 1000, seed: int = RD.SEED) -> dict:
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    ix = lambda preds: np.asarray([LABELS.index(p.pred) if p.pred in LABELS else -1 for p in preds])
    g, llm, n = RD.gold_index(d.gold), ix(d.llm), len(d.ids)
    dom = np.asarray([domains[i] for i in d.ids])
    high = rd.mix[:, RD.MIX_FEATURES.index("cmi")] > HIGH_CMI
    usd = np.asarray([(p.input_tokens or 0) * price[0] + (p.output_tokens or 0) * price[1] for p in d.llm]) / 1e6
    groups = {"all": np.ones(n, bool), **{a: dom == a for a in sorted(set(dom))}, "cmi_le20": ~high, "cmi_gt20": high,
              **{f"gold_{lab}": g == k for k, lab in enumerate(LABELS)}}
    draws = np.random.default_rng(seed).integers(0, n, (n_boot, n))

    def compare(px, py) -> dict:
        f = lambda i: float(np.mean([f1_idx(g[i], a[i]) - f1_idx(g[i], b[i]) for a, b in zip(px, py)]))
        boots = np.asarray([f(i) for i in draws])
        return {"delta_f1": f(np.arange(n)), "ci95": _ci(boots), "p_one_sided": float((1 + np.sum(boots <= 0)) / (n_boot + 1))}

    out: dict = {"f1": {}, "mixing_given_length": [], "length_given_conf": [], "rconf_minus_small": [], "cost_ratio": [],
                 "switches": {}}
    for model in sorted({k[0] for k in rd.keys}):
        keys = [k for k in rd.keys if k[0] == model]
        smalls = [ix(d.small[k]) for k in keys]
        sent, per = defaultdict(list), {}
        for key, small in zip(keys, smalls):
            X = E.make_batch(d, key, None)
            y = rd.label("a", key)
            sc = {"rconf": R.crossfit(lambda: R.make(rconf[model]), X, y, rd.folds)[0]}
            for name, drop in MATCHED.items():
                sc[name] = R.crossfit(lambda: RFullAblated(rconf[model], drop=drop), X, y, rd.folds)[0]
            gain = (llm == g).astype(int) - (small == g).astype(int)
            for B in BUDGETS:
                for name, v in sc.items():
                    sent[name, B].append(M.rank_send(v, d.ids, B))
                sent["oracle", B].append(budget_oracle(gain, d.ids, B))
        for (name, B), ss in sent.items():
            per[name, B] = [np.where(s, llm, p) for s, p in zip(ss, smalls)]
        mean = lambda ps: float(np.mean([f1_idx(g, p) for p in ps]))
        out["f1"][model] = {str(B): {nm: mean(per[nm, b]) for nm, b in per if b == B} for B in BUDGETS} | {"small": mean(smalls)}
        for B in BUDGETS:
            at = {"model": model, "budget": B}
            out["mixing_given_length"].append(at | compare(per["conf_len_mix", B], per["conf_len", B]))
            for dst, a, b in (("length_given_conf", per["conf_len", B], per["conf", B]), ("rconf_minus_small", per["rconf", B], smalls)):
                c = compare(a, b)
                c.pop("p_one_sided")
                out[dst].append(at | c)
            cost = {nm: float(np.mean([usd[s].sum() for s in sent[nm, B]])) for nm in ("rconf", "conf_len_mix")}
            out["cost_ratio"].append(at | {"ratio": cost["conf_len_mix"] / cost["rconf"] if cost["rconf"] else None}
                                     | {f"usd_per_1000_{k}": 1000 * v / n for k, v in cost.items()})
        ben = np.mean([(llm == g) & (p != g) for p in smalls], axis=0)
        harm = np.mean([(llm != g) & (p == g) for p in smalls], axis=0)
        out["switches"][model] = {k: {"n": int(m.sum()), "beneficial": float(ben[m].mean()), "harmful": float(harm[m].mean()),
                                      "net": float((ben - harm)[m].mean())} for k, m in groups.items() if m.any()}
    ts = out["mixing_given_length"]
    for t, p in zip(ts, holm([t["p_one_sided"] for t in ts])):
        t["p_holm"] = p
    adds = any(t["delta_f1"] > 0 and t["p_holm"] < ALPHA for t in ts)
    return {"status": STATUS, "split": "dev", "n": n, "n_boot": n_boot, "seed": seed, "rconf": dict(rconf), **out,
            "verdict": "mixing adds on dev" if adds else "no gain from mixing found on dev"}


def _test_sends(dev: E.SplitData, test: E.SplitData, rconf: Mapping[str, str], stored: Mapping,
                check: Sequence[str] = ("rconf", "conf_len_mix")):
    """(rd, gold labels, LLM, comments sent) on test: fitted and thresholded on dev; the routers in `check` must reproduce the stored numbers."""
    rd = RD.build(dev.ids, dev.gold, dev.small, dev.llm, dev.mix)
    ix = lambda preds: np.asarray([LABELS.index(p.pred) if p.pred in LABELS else -1 for p in preds])
    g, llm, n = RD.gold_index(test.gold), ix(test.llm), len(test.ids)
    names = {"rconf": None, **MATCHED}
    send: dict = defaultdict(list)
    for key in rd.keys:
        model, Xd, Xt, small = key[0], E.make_batch(dev, key, None), E.make_batch(test, key, None), ix(test.small[key])
        for name, drop in names.items():
            mk = (lambda: R.make(rconf[model])) if name == "rconf" else (lambda: RFullAblated(rconf[model], drop=drop))
            oof, fitted = R.crossfit(mk, Xd, rd.label("a", key), rd.folds)
            sc = R.score_test(fitted, Xt)
            for B in BUDGETS:
                send["thr", model, name, B].append(M.apply_threshold(sc, M.threshold_for_budget(oof, dev.ids, B)))
                send["exact", model, name, B].append(M.rank_send(sc, test.ids, B))
        for name, ref in (("rconf", rconf[model]), ("conf_len_mix", "R-full")):
            if name not in check:
                continue
            saved = {p["budget"]: p["f1"] for p in stored[RD.key_name(key)][ref]["at_budget"]}
            for B in BUDGETS:
                got = f1_idx(g, np.where(send["thr", model, name, B][-1], llm, small))
                if abs(got - saved[B]) > 1e-9:
                    raise ValueError(f"{RD.key_name(key)} {ref} B={B}: {got:.6f} differs from the stored {saved[B]:.6f}")
    return rd, g, llm, send


def matched_test_report(dev: E.SplitData, test: E.SplitData, rconf: Mapping[str, str], stored: Mapping,
                        n_boot: int = 1000, seed: int = RD.SEED, check: Sequence[str] = ("rconf", "conf_len_mix")) -> dict:
    """I1 on test (post hoc): fitted and thresholded on dev with the registered procedure. `stored` = test_results["results"];
    the routers in `check` must reproduce the stored numbers; otherwise ValueError before anything else is computed."""
    rd, g, llm, send = _test_sends(dev, test, rconf, stored, check)
    ix = lambda preds: np.asarray([LABELS.index(p.pred) if p.pred in LABELS else -1 for p in preds])
    n, names = len(test.ids), {"rconf": None, **MATCHED}
    draws = np.random.default_rng(seed).integers(0, n, (n_boot, n))

    def compare(px, py) -> dict:
        f = lambda i: float(np.mean([f1_idx(g[i], a[i]) - f1_idx(g[i], b[i]) for a, b in zip(px, py)]))
        boots = np.asarray([f(i) for i in draws])
        return {"delta_f1": f(np.arange(n)), "ci95": _ci(boots), "p_one_sided": float((1 + np.sum(boots <= 0)) / (n_boot + 1))}

    out: dict = {"f1": {}, "rate": {}, "mixing_given_length": [], "mixing_given_length_exact": [], "length_given_conf": [],
                 "rconf_minus_small": [], "rfull_minus_rconf": []}
    for model in sorted({k[0] for k in rd.keys}):
        smalls = [ix(test.small[k]) for k in rd.keys if k[0] == model]
        final = lambda how, name, B: [np.where(s, llm, p) for s, p in zip(send[how, model, name, B], smalls)]
        out["f1"][model] = {str(B): {nm: float(np.mean([f1_idx(g, p) for p in final("thr", nm, B)])) for nm in names} for B in BUDGETS}
        out["rate"][model] = {str(B): {nm: float(np.mean([s.mean() for s in send["thr", model, nm, B]])) for nm in names} for B in BUDGETS}
        for B in BUDGETS:
            at = {"model": model, "budget": B}
            out["mixing_given_length"].append(at | compare(final("thr", "conf_len_mix", B), final("thr", "conf_len", B)))
            for dst, a, b in (("mixing_given_length_exact", final("exact", "conf_len_mix", B), final("exact", "conf_len", B)),
                              ("length_given_conf", final("thr", "conf_len", B), final("thr", "conf", B)),
                              ("rconf_minus_small", final("thr", "rconf", B), smalls),
                              ("rfull_minus_rconf", final("thr", "conf_len_mix", B), final("thr", "rconf", B))):
                c = compare(a, b)
                c.pop("p_one_sided")
                out[dst].append(at | c)
    ts = out["mixing_given_length"]
    for t, p in zip(ts, holm([t["p_one_sided"] for t in ts])):
        t["p_holm"] = p
    adds = any(t["delta_f1"] > 0 and t["p_holm"] < ALPHA for t in ts)
    return {"status": STATUS, "split": "test", "post_hoc": True, "n": n, "n_boot": n_boot, "seed": seed, "rconf": dict(rconf), **out,
            "verdict": "disagrees with the dev result" if adds else "agrees with the dev result"}


# ---------------- M (log 2026-12-24): rescues and harms, signed target, split-clean identifier ----------------

PAIR = ("conf_len", "conf_len_mix")


def _signed_scores(X: R.Batch, rd: RD.RouterData, key, rconf: str) -> dict[str, np.ndarray]:
    """P(LLM right) − P(small model right) = P(rescue) − P(harm), out of fold."""
    fit = lambda y, drop: R.crossfit(lambda: RFullAblated(rconf, drop=drop), X, y, rd.folds)[0]
    return {f"signed_{n}": fit(rd.llm_ok.astype(int), MATCHED[n]) - fit(rd.small_ok[key].astype(int), MATCHED[n]) for n in PAIR}


def _f1_class(g: np.ndarray, p: np.ndarray, c: int) -> float:
    den = int((g == c).sum() + (p == c).sum())
    return 2 * int(((g == c) & (p == c)).sum()) / den if den else 0.0


def rescue_harm_report(d: E.SplitData, domains: Mapping[str, str], rconf: Mapping[str, str], n_boot: int = 1000,
                       seed: int = RD.SEED) -> dict:
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    ix = lambda preds: np.asarray([LABELS.index(p.pred) if p.pred in LABELS else -1 for p in preds])
    g, llm, n = RD.gold_index(d.gold), ix(d.llm), len(d.ids)
    dom = np.asarray([domains[i] for i in d.ids])
    groups = {"all": np.ones(n, bool), **{a: dom == a for a in sorted(set(dom))},
              **{f"gold_{lab}": g == k for k, lab in enumerate(LABELS)}}
    draws = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    counts: dict = {}
    out: dict = {"error_target": [], "signed_target": []}
    for model in sorted({k[0] for k in rd.keys}):
        per, rows = defaultdict(list), defaultdict(list)
        for key in (k for k in rd.keys if k[0] == model):
            X, y, small = E.make_batch(d, key, None), rd.label("a", key), ix(d.small[key])
            sc = {"rconf": R.crossfit(lambda: R.make(rconf[model]), X, y, rd.folds)[0]}
            for name in PAIR:
                sc[name] = R.crossfit(lambda: RFullAblated(rconf[model], drop=MATCHED[name]), X, y, rd.folds)[0]
            sc |= _signed_scores(X, rd, key, rconf[model])
            res, harm = (llm == g) & (small != g), (llm != g) & (small == g)
            for B in BUDGETS:
                for name, s in sc.items():
                    send = M.rank_send(s, d.ids, B)
                    per[name, B].append(np.where(send, llm, small))
                    cell = {k: {"rescue": int((send & res & m).sum()), "harm": int((send & harm & m).sum())} for k, m in groups.items()}
                    for v in cell.values():
                        v["net"] = v["rescue"] - v["harm"]
                    rows[name, B].append(({"seed": key[1]} | cell, int(send.sum())))
        counts[model] = {str(B): {nm: {"n_sent": rows[nm, B][0][1], "per_seed": [r for r, _ in rows[nm, B]]}
                                  for nm, b in rows if b == B} for B in BUDGETS}
        for dst, (y_, x_) in (("error_target", PAIR), ("signed_target", tuple(f"signed_{p}" for p in PAIR))):
            for B in BUDGETS:
                pairs = list(zip(per[x_, B], per[y_, B]))
                f1 = lambda i: float(np.mean([f1_idx(g[i], a[i]) - f1_idx(g[i], b[i]) for a, b in pairs]))
                acc = np.mean([(a == g).astype(float) - (b == g) for a, b in pairs], axis=0)
                boots = np.asarray([f1(i) for i in draws])
                out[dst].append({"model": model, "budget": B, "delta_f1": f1(np.arange(n)), "ci95": _ci(boots),
                                 "p_one_sided": float((1 + np.sum(boots <= 0)) / (n_boot + 1)),
                                 "delta_acc": float(acc.mean()), "ci95_acc": _ci(np.asarray([acc[i].mean() for i in draws])),
                                 "f1": {nm: float(np.mean([f1_idx(g, p) for p in per[nm, B]])) for nm in (x_, y_)},
                                 "delta_f1_class": {lab: float(np.mean([_f1_class(g, a, c) - _f1_class(g, b, c) for a, b in pairs]))
                                                    for c, lab in enumerate(LABELS)}})
    ts = out["signed_target"]
    for t, p in zip(ts, holm([t["p_one_sided"] for t in ts])):
        t["p_holm"] = p
    adds = any(t["delta_f1"] > 0 and t["p_holm"] < ALPHA for t in ts)
    return {"status": STATUS, "split": "dev", "n": n, "n_boot": n_boot, "seed": seed, "counts": counts, **out,
            "verdict_signed": "mixing adds under the signed target on dev" if adds else "no gain from mixing under the signed target on dev"}


def _full_fits(d: E.SplitData, rconf: Mapping[str, str]):
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    for key in rd.keys:
        X = E.make_batch(d, key, None)
        yield (key, rd, X, *R.crossfit(lambda: RFullAblated(rconf[key[0]], drop=()), X, rd.label("a", key), rd.folds))


def _with_mix(d: E.SplitData, mix: Mapping[str, dict]) -> E.SplitData:
    return dataclasses.replace(d, mix=dict(mix))


def sent_overlap(d: E.SplitData, mix_new: Mapping[str, dict], rconf: Mapping[str, str]) -> list[dict]:
    """Share of comments sent by R-full (dev, exact budgets) that change with the feature set; the router is refitted."""
    old, new = ({f[0]: f[3] for f in _full_fits(x, rconf)} for x in (d, _with_mix(d, mix_new)))
    out = []
    for model in sorted({k[0] for k in old}):
        for B in BUDGETS:
            ch = []
            for k in (k for k in old if k[0] == model):
                a, b = M.rank_send(old[k], d.ids, B), M.rank_send(new[k], d.ids, B)
                ch.append(float((a & ~b).sum() / a.sum()))
            out.append({"model": model, "budget": B, "share_changed": float(np.mean(ch))})
    return out


def gold_tag_decisions(d: E.SplitData, gold_mix: Mapping[str, dict], rconf: Mapping[str, str]) -> list[dict]:
    """Replace mixlid features by features from gold tags where available; the router is unchanged. Counts changed decisions."""
    sub = np.asarray([i in gold_mix for i in d.ids])
    swapped = _with_mix(d, {**d.mix, **gold_mix})
    cells = defaultdict(list)
    for key, rd, X, oof, fitted in _full_fits(d, rconf):
        s2 = _score_by_fold(fitted, E.make_batch(swapped, key, None), rd.folds)
        for B in BUDGETS:
            send = M.rank_send(oof, d.ids, B)
            cut = oof[send].min()
            flip = (send != (s2 >= cut)) & (np.abs(s2 - oof) > 1e-12) & sub
            cells[key[0], B].append((int(flip.sum()), int((send & sub).sum())))
    return [{"model": m, "budget": B, "n": int(sub.sum()), "n_changed": float(np.mean([x for x, _ in v])),
             "n_sent": float(np.mean([y for _, y in v]))} for (m, B), v in sorted(cells.items())]


def rescue_harm_test_report(dev: E.SplitData, test: E.SplitData, domains: Mapping[str, str], rconf: Mapping[str, str],
                            stored: Mapping) -> dict:
    """N2 (log 2026-12-24), post hoc on test: rescues and harms among the comments sent. Descriptive only."""
    rd, g, llm, send = _test_sends(dev, test, rconf, stored)
    ix = lambda preds: np.asarray([LABELS.index(p.pred) if p.pred in LABELS else -1 for p in preds])
    n = len(test.ids)
    dom = np.asarray([domains[i] for i in test.ids])
    groups = {"all": np.ones(n, bool), **{a: dom == a for a in sorted(set(dom))},
              **{f"gold_{lab}": g == k for k, lab in enumerate(LABELS)}}
    counts: dict = {}
    for how in ("thr", "exact"):
        for model in sorted({k[0] for k in rd.keys}):
            keys = [k for k in rd.keys if k[0] == model]
            for B in BUDGETS:
                for name in ("rconf", *PAIR):
                    per = []
                    for key, s in zip(keys, send[how, model, name, B]):
                        small = ix(test.small[key])
                        res, harm = s & (llm == g) & (small != g), s & (llm != g) & (small == g)
                        cell = {k: {"rescue": int((res & m).sum()), "harm": int((harm & m).sum())} for k, m in groups.items()}
                        for v in cell.values():
                            v["net"] = v["rescue"] - v["harm"]
                        per.append({"seed": key[1], "n_sent": int(s.sum())} | cell)
                    counts.setdefault(how, {}).setdefault(model, {}).setdefault(str(B), {})[name] = {"per_seed": per}
    return {"n": n, "counts": counts}


# ---------------- Q (log 2026-12-24): interaction of CMI and confidence ----------------

class RFullInteract(RFullAblated):
    """R-full plus the products of CMI with p_max, margin and entropy; each factor standardised on the fitting rows."""
    name = "R-full-interact"

    def _parts(self, X) -> np.ndarray:
        return np.column_stack([np.asarray(X.mix, dtype=float)[:, RD.MIX_FEATURES.index("cmi")], RD.conf_features(X.probs)])

    def fit(self, X, y):
        a = self._parts(X)
        sd = a.std(axis=0)
        self.scale = (a.mean(axis=0), np.where(sd > 0, sd, 1.0))
        return super().fit(X, y)

    def features(self, X):
        z = (self._parts(X) - self.scale[0]) / self.scale[1]
        return np.column_stack([super().features(X), z[:, :1] * z[:, 1:]])


def interaction_report(d: E.SplitData, domains: Mapping[str, str], rconf: Mapping[str, str], n_boot: int = 1000,
                       seed: int = RD.SEED) -> dict:
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    ix = lambda preds: np.asarray([LABELS.index(p.pred) if p.pred in LABELS else -1 for p in preds])
    g, llm, n = RD.gold_index(d.gold), ix(d.llm), len(d.ids)
    groups = {"all": np.ones(n, bool), "social": np.asarray([domains[i] == REF_DOMAIN for i in d.ids])}
    draws = np.random.default_rng(seed).integers(0, n, (n_boot, n))

    def compare(px, py) -> dict:
        f = lambda i: float(np.mean([f1_idx(g[i], a[i]) - f1_idx(g[i], b[i]) for a, b in zip(px, py)]))
        boots = np.asarray([f(i) for i in draws])
        return {"delta_f1": f(np.arange(n)), "ci95": _ci(boots), "p_one_sided": float((1 + np.sum(boots <= 0)) / (n_boot + 1))}

    contrasts = {"interact_minus_conf_len": ("interact", "conf_len"), "additive_minus_conf_len": ("conf_len_mix", "conf_len"),
                 "interact_minus_additive": ("interact", "conf_len_mix"), "gbm_mix_minus_gbm_conf_len": ("gbm_mix", "gbm_conf_len"),
                 "gbm_mix_minus_additive": ("gbm_mix", "conf_len_mix")}
    out: dict = {"f1": {}, "auc": {}, **{c: [] for c in contrasts}}
    for model in sorted({k[0] for k in rd.keys}):
        rc, drop = rconf[model], MATCHED["conf_len"]
        mk = {"conf_len": lambda: RFullAblated(rc, drop=drop), "conf_len_mix": lambda: RFullAblated(rc), "interact": lambda: RFullInteract(rc),
              "gbm_conf_len": lambda: RFullGBM(rc, drop=drop), "gbm_mix": lambda: RFullGBM(rc)}
        per, aucs = defaultdict(list), defaultdict(list)
        for key in (k for k in rd.keys if k[0] == model):
            X, y, small = E.make_batch(d, key, None), rd.label("a", key), ix(d.small[key])
            for name, f in mk.items():
                s = R.crossfit(f, X, y, rd.folds)[0]
                for B in BUDGETS:
                    per[name, B].append(np.where(M.rank_send(s, d.ids, B), llm, small))
                for q, m in groups.items():
                    aucs[q, name].append(auc(y[m], s[m]))
        out["f1"][model] = {str(B): {nm: float(np.mean([f1_idx(g, p) for p in per[nm, B]])) for nm in mk} for B in BUDGETS}
        out["auc"][model] = {q: {nm: float(np.mean(aucs[q, nm])) for nm in mk} for q in groups}
        for c, (a, b) in contrasts.items():
            for B in BUDGETS:
                t = compare(per[a, B], per[b, B])
                if c != "interact_minus_conf_len":
                    t.pop("p_one_sided")
                out[c].append({"model": model, "budget": B} | t)
    ts = out["interact_minus_conf_len"]
    for t, p in zip(ts, holm([t["p_one_sided"] for t in ts])):
        t["p_holm"] = p
    adds = any(t["delta_f1"] > 0 and t["p_holm"] < ALPHA for t in ts)
    return {"status": STATUS, "split": "dev", "n": n, "n_boot": n_boot, "seed": seed, "rconf": dict(rconf), **out,
            "verdict": "mixing adds when it can change the weight of confidence, on dev" if adds else "no gain found on dev"}


# ---------------- S (log 2026-12-24): a stronger LLM ----------------

MAX_UNPARSEABLE = 0.01


def stronger_llm_report(d: E.SplitData, llm_new: Sequence, domains: Mapping[str, str], rconf: Mapping[str, str], n_boot: int = 1000,
                        seed: int = RD.SEED, label: str | None = None) -> dict:
    """Condition (the new LLM beats both small models at CMI > 20), then I1 with the new LLM. `label=None`: registered rule."""
    d = dataclasses.replace(d, llm=list(llm_new))
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    pos = {RD.key_name(k): int(v.sum()) for k, v in rd.label_b.items()}
    label = label or RD.choose_label(pos)
    ix = lambda preds: np.asarray([LABELS.index(p.pred) if p.pred in LABELS else -1 for p in preds])
    g, llm, n = RD.gold_index(d.gold), ix(d.llm), len(d.ids)
    dom = np.asarray([domains[i] for i in d.ids])
    high = rd.mix[:, RD.MIX_FEATURES.index("cmi")] > HIGH_CMI
    groups = {"all": np.ones(n, bool), "cmi_le20": ~high, "cmi_gt20": high, **{a: dom == a for a in sorted(set(dom))},
              **{f"{a}_{c}": (dom == a) & m for a in sorted(set(dom)) for c, m in (("cmi_le20", ~high), ("cmi_gt20", high))}}
    groups = {k: m for k, m in groups.items() if m.any()}
    draws = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    bad = float(np.mean(llm < 0))

    def compare(px, py) -> dict:
        f = lambda i: float(np.mean([f1_idx(g[i], a[i]) - f1_idx(g[i], b[i]) for a, b in zip(px, py)]))
        boots = np.asarray([f(i) for i in draws])
        return {"delta_f1": f(np.arange(n)), "ci95": _ci(boots), "p_one_sided": float((1 + np.sum(boots <= 0)) / (n_boot + 1))}

    contrasts = {"main": ("conf_len_mix", "conf_len"), "interact_minus_conf_len": ("interact", "conf_len"),
                 "rfull_minus_rconf": ("conf_len_mix", "rconf"), "rconf_minus_small": ("rconf", "small")}
    cond, gaps, switches, f1s = {}, {}, {}, {}
    out: dict = {c: [] for c in contrasts}
    for model in sorted({k[0] for k in rd.keys}):
        keys, rc = [k for k in rd.keys if k[0] == model], rconf[model]
        smalls = [ix(d.small[k]) for k in keys]
        diff = (llm == g).astype(float) - np.mean([p == g for p in smalls], axis=0)
        gaps[model] = {}
        for q, m in groups.items():
            v = diff[m]
            b = v[np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))].mean(1)
            gaps[model][q] = {"n": int(m.sum()), "diff": float(v.mean()), "ci95": _ci(b)}
        cond[model] = gaps[model].get("cmi_gt20")
        mk = {"rconf": lambda: R.make(rc), "conf_len": lambda: RFullAblated(rc, drop=MATCHED["conf_len"]), "conf_len_mix": lambda: RFullAblated(rc),
              "interact": lambda: RFullInteract(rc)}
        per, sw = defaultdict(list), defaultdict(list)
        for key, small in zip(keys, smalls):
            X, y = E.make_batch(d, key, None), rd.label(label, key)
            for name, f in mk.items():
                s = R.crossfit(f, X, y, rd.folds)[0]
                for B in BUDGETS:
                    send = M.rank_send(s, d.ids, B)
                    per[name, B].append(np.where(send, llm, small))
                    sw[name, B].append((int((send & (llm == g) & (small != g)).sum()), int((send & (llm != g) & (small == g)).sum())))
        for B in BUDGETS:
            per["small", B] = smalls
        mean = lambda ps: float(np.mean([f1_idx(g, p) for p in ps]))
        f1s[model] = {str(B): {nm: mean(per[nm, B]) for nm in (*mk, "small")} for B in BUDGETS}
        switches[model] = {str(B): {nm: dict(zip(("rescue", "harm"), map(float, np.mean(sw[nm, B], axis=0)))) for nm in mk} for B in BUDGETS}
        for c, (a, b) in contrasts.items():
            for B in BUDGETS:
                t = compare(per[a, B], per[b, B])
                if c != "main":
                    t.pop("p_one_sided")
                out[c].append({"model": model, "budget": B} | t)
    for t, p in zip(out["main"], holm([t["p_one_sided"] for t in out["main"]])):
        t["p_holm"] = p
    met = bad < MAX_UNPARSEABLE and all(c is not None and c["ci95"][0] > 0 for c in cond.values())
    helps = any(t["delta_f1"] > 0 and t["p_holm"] < ALPHA for t in out["main"])
    return {"status": STATUS, "split": "dev", "n": n, "n_boot": n_boot, "seed": seed, "rconf": dict(rconf), "router_label": label, "positives_b": pos,
            "unparseable": bad, "condition": {"met": met, "n_high": int(high.sum()), "high_cmi": cond},
            "llm": {"f1": f1_idx(g, llm), "accuracy": {q: float(np.mean(llm[m] == g[m])) for q, m in groups.items()}, "minus_small": gaps},
            "f1": f1s, "switches": switches, **out,
            "verdict": ("mixing helps on dev" if helps else "no gain found on dev") + ("" if met else "; the LLM is not clearly stronger at CMI > 20")}


# ---------------- T (log 2026-12-25): stronger LLM, targets that depend on it ----------------

def llm_target_report(d: E.SplitData, llm_new: Sequence, rconf: Mapping[str, str], n_boot: int = 1000, seed: int = RD.SEED) -> dict:
    """I1 with two targets: (b) small model wrong and LLM right; (signed) P(LLM right) − P(small model right). Holm over all 12 comparisons."""
    d = dataclasses.replace(d, llm=list(llm_new))
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    ix = lambda preds: np.asarray([LABELS.index(p.pred) if p.pred in LABELS else -1 for p in preds])
    g, llm, n = RD.gold_index(d.gold), ix(d.llm), len(d.ids)
    draws = np.random.default_rng(seed).integers(0, n, (n_boot, n))

    def compare(px, py) -> dict:
        f = lambda i: float(np.mean([f1_idx(g[i], a[i]) - f1_idx(g[i], b[i]) for a, b in zip(px, py)]))
        boots = np.asarray([f(i) for i in draws])
        return {"delta_f1": f(np.arange(n)), "ci95": _ci(boots), "p_one_sided": float((1 + np.sum(boots <= 0)) / (n_boot + 1))}

    out: dict = {"f1": {}, "main": [], "interact_minus_conf_len": [], "mix_minus_rconf": []}
    for model in sorted({k[0] for k in rd.keys}):
        rc, per = rconf[model], defaultdict(list)
        mk = {"conf_len": lambda: RFullAblated(rc, drop=MATCHED["conf_len"]), "conf_len_mix": lambda: RFullAblated(rc), "interact": lambda: RFullInteract(rc)}
        for key in (k for k in rd.keys if k[0] == model):
            X, small = E.make_batch(d, key, None), ix(d.small[key])
            fit = lambda f, y: R.crossfit(f, X, y, rd.folds)[0]
            sc = {"rconf": fit(lambda: R.make(rc), rd.label("a", key))}
            for nm, f in mk.items():
                sc[f"b:{nm}"] = fit(f, rd.label("b", key))
                sc[f"signed:{nm}"] = fit(f, rd.llm_ok.astype(int)) - fit(f, rd.small_ok[key].astype(int))
            for nm, v in sc.items():
                for B in BUDGETS:
                    per[nm, B].append(np.where(M.rank_send(v, d.ids, B), llm, small))
        out["f1"][model] = {str(B): {nm: float(np.mean([f1_idx(g, p) for p in per[nm, B]])) for nm in sc} for B in BUDGETS}
        for dst, a, b in (("main", "{t}:conf_len_mix", "{t}:conf_len"), ("interact_minus_conf_len", "{t}:interact", "{t}:conf_len"),
                          ("mix_minus_rconf", "{t}:conf_len_mix", "rconf")):
            for t in ("b", "signed"):
                for B in BUDGETS:
                    c = compare(per[a.format(t=t), B], per[b.format(t=t), B])
                    if dst != "main":
                        c.pop("p_one_sided")
                    out[dst].append({"target": t, "model": model, "budget": B} | c)
    for t, p in zip(out["main"], holm([t["p_one_sided"] for t in out["main"]])):
        t["p_holm"] = p
    helps = any(t["delta_f1"] > 0 and t["p_holm"] < ALPHA for t in out["main"])
    return {"status": STATUS, "split": "dev", "n": n, "n_boot": n_boot, "seed": seed, "rconf": dict(rconf),
            "positives_b": {RD.key_name(k): int(v.sum()) for k, v in rd.label_b.items()}, **out,
            "verdict": "mixing helps on dev" if helps else "no gain found on dev"}
