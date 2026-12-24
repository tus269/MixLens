"""Exploratory experiments (SRS FR-EX-1; plan 2026-12-09-exploratory).

Every result carries `"status": "exploratory"` and is not used to confirm or refute H1–H3 or H5.
Thresholds always come from out-of-fold scores on dev, as in the main protocol.
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import math
import pathlib
import random
import unicodedata
from collections import Counter
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from mixlid.features import compute as mix_compute

from mixlens.data.lock import TestLockError, verify_test
from mixlens.data.schema import CMI_BINS, cmi_bin
from mixlens.routing import evaluate as E
from mixlens.routing import metrics as M
from mixlens.routing import router_data as RD
from mixlens.routing import routers as R

STATUS = "exploratory"
GBM_PARAMS = {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 15, "random_state": RD.SEED}
ATTACK_K = (1, 2, 3)


def _clean(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def _mean(vals):
    vals = [v for v in vals if _clean(v) is not None]
    return float(np.mean(vals)) if vals else None


def _summ(curve: Sequence[dict]) -> dict:
    return {"apgr": _clean(M.apgr([p for p in curve if p["budget"] in M.APGR_BUDGETS])),
            "at_budget": [{k: _clean(v) for k, v in p.items()} for p in curve if p["budget"] in M.REPORT_BUDGETS]}


def oof_thresholds(oof: np.ndarray, ids: Sequence[str]) -> list[float | None]:
    return [M.threshold_for_budget(oof, ids, B) for B in M.GRID]


# ---------------- (a) feature ablation, (e) gradient boosting ----------------

class RFullAblated(R.RFull):
    """R-full without some mixlid features. With nothing dropped it equals R-full."""

    def __init__(self, rconf: str, drop: Sequence[str] = ()):
        super().__init__(rconf)
        unknown = set(drop) - set(RD.MIX_FEATURES)
        if unknown:
            raise ValueError(f"Unknown features: {sorted(unknown)}")
        self.keep = [j for j, f in enumerate(RD.MIX_FEATURES) if f not in drop]

    def features(self, X):
        return np.column_stack([self.rconf.score(X), RD.conf_features(X.probs),
                                np.asarray(X.mix, dtype=float)[:, self.keep]])


class RFullGBM(RFullAblated):
    """R-full features with a gradient boosting model (fixed parameters GBM_PARAMS)."""
    name = "R-full-gbm"

    def fit(self, X, y):
        self.rconf.fit(X, y)
        y = np.asarray(y)
        if len(np.unique(y)) < 2:
            self.model, self.const = None, float(y.mean()) if len(y) else 0.0
            return self
        self.model = HistGradientBoostingClassifier(**GBM_PARAMS).fit(self.features(X), y)
        return self


def variant_factories(rconf: str) -> dict[str, Callable[[], R.Router]]:
    out: dict[str, Callable[[], R.Router]] = {"R-full": lambda: RFullAblated(rconf)}
    for f in RD.MIX_FEATURES:
        out[f"minus_{f}"] = lambda f=f: RFullAblated(rconf, drop=(f,))
    out["gbm"] = lambda: RFullGBM(rconf)
    return out


def _preds(d: E.SplitData, key) -> list:
    return [p.pred for p in d.small[key]]


def router_variants(dev: E.SplitData, label: str, rconf: Mapping[str, str], test: E.SplitData | None = None,
                    names: Sequence[str] | None = None) -> dict:
    rd = RD.build(dev.ids, dev.gold, dev.small, dev.llm, dev.mix)
    llm_dev = [p.pred for p in dev.llm]
    res = {}
    for key in rd.keys:
        kn, y = RD.key_name(key), rd.label(label, key)
        Xd = E.make_batch(dev, key, None)
        facs = variant_factories(rconf[key[0]])
        res[kn] = {}
        for name in (names or list(facs)):
            oof, fitted = R.crossfit(facs[name], Xd, y, rd.folds)
            entry = {"dev": _summ(M.rank_curve(dev.gold, _preds(dev, key), llm_dev, oof, dev.ids, M.GRID))}
            if test is not None:
                s = R.score_test(fitted, E.make_batch(test, key, None))
                entry["test"] = _summ(M.threshold_curve(test.gold, _preds(test, key), [p.pred for p in test.llm], s,
                                                        M.GRID, oof_thresholds(oof, dev.ids)))
            res[kn][name] = entry
        base = res[kn].get("R-full")
        for name, v in res[kn].items():
            for sp in ("dev", "test"):
                if base and sp in v and v[sp]["apgr"] is not None and base[sp]["apgr"] is not None:
                    v[f"delta_apgr_{sp}"] = v[sp]["apgr"] - base[sp]["apgr"]
    seed_mean = {}
    for model in sorted({k[0] for k in rd.keys}):
        kns = [RD.key_name(k) for k in rd.keys if k[0] == model]
        seed_mean[model] = {name: {sp: _mean([res[k][name][sp]["apgr"] for k in kns])
                                   for sp in ("dev", "test") if sp in res[kns[0]][name]}
                            for name in res[kns[0]]}
    return {"status": STATUS, "router_label": label, "rconf": dict(rconf), "gbm_params": GBM_PARAMS,
            "test_included": test is not None, "results": res, "seed_mean": seed_mean}


# ---------------- (b) cross-domain ----------------

def cross_domain(dev: E.SplitData, label: str, rconf: Mapping[str, str], domains: Mapping[str, str],
                 pairs: Sequence[tuple[str, str]], test: E.SplitData | None = None) -> dict:
    """R-full trained on dev domain A (threshold from OOF scores on A), evaluated on domain B of dev or test.
    In-domain reference: a router trained on dev domain B."""
    rd = RD.build(dev.ids, dev.gold, dev.small, dev.llm, dev.mix)
    tgt = test if test is not None else dev
    dev_dom = np.asarray([domains[i] for i in dev.ids])
    tgt_dom = np.asarray([domains[i] for i in tgt.ids])
    llm_t = np.asarray([p.pred for p in tgt.llm], dtype=object)
    gold_t = np.asarray(tgt.gold, dtype=object)
    res, skipped = {}, []

    def fit_on(Xd, y, idx):
        sub_y = y[idx]
        folds = RD.make_folds(sub_y)
        oof, fitted = R.crossfit(lambda: R.make("R-full", rconf=rconf_m), Xd.take(idx), sub_y, folds)
        return oof, fitted, oof_thresholds(oof, [dev.ids[j] for j in idx])

    for key in rd.keys:
        kn, y, rconf_m = RD.key_name(key), rd.label(label, key), rconf[key[0]]
        Xd, Xt = E.make_batch(dev, key, None), E.make_batch(tgt, key, None)
        small_t = np.asarray(_preds(tgt, key), dtype=object)
        res[kn] = {}
        for A, B in pairs:
            ia, ib = np.where(dev_dom == A)[0], np.where(dev_dom == B)[0]
            jb = np.where(tgt_dom == B)[0]
            if len(ia) < 2 * RD.K_FOLDS or len(ib) < 2 * RD.K_FOLDS or len(jb) == 0:
                skipped.append(f"{kn}:{A}->{B}")
                continue
            _, fit_a, thr_a = fit_on(Xd, y, ia)
            oof_b, fit_b, thr_b = fit_on(Xd, y, ib)
            g, s_, l_ = list(gold_t[jb]), list(small_t[jb]), list(llm_t[jb])
            cross = M.threshold_curve(g, s_, l_, R.score_test(fit_a, Xt.take(jb)), M.GRID, thr_a)
            same_scores = oof_b if test is None else R.score_test(fit_b, Xt.take(jb))
            same = M.threshold_curve(g, s_, l_, same_scores, M.GRID, thr_b)
            c, s = _summ(cross), _summ(same)
            res[kn][f"{A}->{B}"] = {"n_source": int(len(ia)), "n_target": int(len(jb)), "cross": c, "in_domain": s,
                                    "delta_apgr": None if c["apgr"] is None or s["apgr"] is None
                                    else c["apgr"] - s["apgr"]}
    return {"status": STATUS, "router": "R-full", "router_label": label, "rconf": dict(rconf),
            "target_split": "test" if test is not None else "dev", "pairs": [f"{a}->{b}" for a, b in pairs],
            "skipped": skipped, "results": res}


# ---------------- (c) escalation attack ----------------

def attack_plan(item_id: str, text: str, words: Sequence[str], seed: int = RD.SEED,
                kmax: int = max(ATTACK_K)) -> list[tuple[str, int]]:
    """kmax (word, position) pairs fixed by seed and id; k = 1, 2, 3 use the first k pairs."""
    rng = random.Random(f"{seed}|{item_id}")
    n = len(text.split())
    return [(rng.choice(list(words)), rng.randint(0, n)) for _ in range(kmax)]


def insert_words(text: str, plan: Sequence[tuple[str, int]], k: int) -> str:
    toks = text.split()
    ins = sorted(enumerate(plan[:k]), key=lambda t: (t[1][1], t[0]))
    out, j = [], 0
    for pos in range(len(toks) + 1):
        while j < len(ins) and ins[j][1][1] == pos:
            out.append(ins[j][1][0])
            j += 1
        if pos < len(toks):
            out.append(toks[pos])
    return " ".join(out)


def pert_id(orig: str, k: int) -> str:
    return f"{orig}#k{k}"


def _score_by_fold(fitted: Sequence[R.Router], X: R.Batch, folds: np.ndarray) -> np.ndarray:
    """Each dev sample is scored by the router of the fold that does not contain it (matches the OOF scores)."""
    order = {f: j for j, f in enumerate(np.unique(folds))}
    out = np.empty(len(X.ids))
    for f, j in order.items():
        idx = np.where(folds == f)[0]
        if len(idx):
            out[idx] = fitted[j].score(X.take(idx))
    return out


def attack_report(st: E.DevState, d: E.SplitData, split: str, thresholds: Mapping, orig_ids: Sequence[str],
                  pert_mix: Mapping[str, dict], pert_probs: Mapping | None = None,
                  routers: Sequence[str] | None = None) -> dict:
    """Share of CMI = 0 samples sent to the LLM before (k0) and after inserting k English words.

    `d` is the split that holds orig_ids (dev or test). `pert_probs[key][pert_id]` are the small model's new
    probabilities ("full" mode); without them only "features_only" is reported (original probabilities, new mixlid features).
    """
    pos = {i: j for j, i in enumerate(d.ids)}
    oi = np.asarray([pos[i] for i in orig_ids])
    dev_pos = {i: j for j, i in enumerate(st.rd.ids)}
    folds = np.asarray([st.rd.folds[dev_pos[i]] for i in orig_ids]) if split == "dev" else None
    res = {}
    for key in st.rd.keys:
        kn = RD.key_name(key)
        Xo = E.make_batch(d, key, None).take(oi)
        names = list(routers or ("R-full", "B7", st.rconf[key[0]]))
        res[kn] = {}
        for name in names:
            fitted = st.fitted[key][name]
            score = (lambda Xb: _score_by_fold(fitted, Xb, folds)) if split == "dev" else \
                (lambda Xb: R.score_test(fitted, Xb))
            thr = {B: thresholds["thresholds"][kn][name][M.GRID.index(B)] for B in M.REPORT_BUDGETS}
            rate = lambda s: {str(B): float(np.mean(M.apply_threshold(s, thr[B]))) for B in M.REPORT_BUDGETS}
            base = rate(score(Xo))
            modes = {"features_only": None}
            if pert_probs and key in pert_probs:
                modes["full"] = pert_probs[key]
            entry = {}
            for mode, probs in modes.items():
                entry[mode] = {"k0": base}
                for k in ATTACK_K:
                    pids = [pert_id(i, k) for i in orig_ids]
                    mixm, ntok = RD.mix_arrays(pids, pert_mix)
                    p = Xo.probs if probs is None else np.asarray([probs[q] for q in pids], dtype=float)
                    Xp = R.Batch(ids=pids, probs=p, mix=mixm, n_tokens=ntok)
                    entry[mode][f"k{k}"] = rate(score(Xp))
            res[kn][name] = entry
    return {"status": STATUS, "split": split, "n": len(orig_ids), "k": list(ATTACK_K),
            "budgets": [str(B) for B in M.REPORT_BUDGETS], "results": res}


# ---------------- (d) H4 ----------------

def en_vocab(texts: Iterable[str], tag_fn: Callable) -> Counter:
    c: Counter = Counter()
    for t in texts:
        c.update(tok.text.lower() for tok in tag_fn(unicodedata.normalize("NFC", t)) if tok.lang == "en")
    return c


def replace_en(text: str, tags: Sequence, mapping: Mapping[str, str]) -> tuple[str, int, int]:
    """N3: replace `en` tokens found in the translation table. Returns (new text, number of en tokens, number replaced).
    Tag offsets refer to the NFC string."""
    s = unicodedata.normalize("NFC", text)
    out, last, n_en, n_rep = [], 0, 0, 0
    for t in tags:
        if t.lang != "en":
            continue
        n_en += 1
        vi = mapping.get(t.text.lower())
        if vi:
            out += [s[last:t.start], vi]
            last = t.end
            n_rep += 1
    out.append(s[last:])
    return "".join(out), n_en, n_rep


def load_callable(spec: str) -> Callable:
    if ":" not in spec:
        raise ValueError(f"Expected module:function, got {spec!r}")
    mod, fn = spec.split(":", 1)
    return getattr(importlib.import_module(mod), fn)


def h4_report(gold: Mapping[str, str], ids_high: Sequence[str], ids_low: Sequence[str],
              base_preds: Mapping[str, Mapping[str, str]], cond_preds: Mapping[str, Mapping[str, str]],
              llm: Mapping[str, str | None], conds: Sequence[str]) -> dict:
    """Small-model F1 on the high-CMI group by condition; gap = F1 of the low group − F1 of the condition;
    gap_closed = gap(N0) − gap(condition)."""
    gh = [gold[i] for i in ids_high]
    res = {}
    for kn, base in base_preds.items():
        f_low = M.macro_f1([gold[i] for i in ids_low], [base.get(i) for i in ids_low])
        cs = {}
        for c in conds:
            f = M.macro_f1(gh, [cond_preds[kn].get(f"{i}#{c}") for i in ids_high])
            cs[c] = {"f1_high": f, "gap": f_low - f}
        if "N0" in cs:
            for c in cs:
                cs[c]["gap_closed"] = cs["N0"]["gap"] - cs[c]["gap"]
        res[kn] = {"f1_low": f_low, "conditions": cs}
    return {"status": STATUS, "n_high": len(ids_high), "n_low": len(ids_low), "conditions": list(conds),
            "f1_llm_high": M.macro_f1(gh, [llm.get(i) for i in ids_high]), "results": res}


# ---------------- (g) LID sensitivity ----------------

TIER3_RULES = ("ambiguous", "context")
LID_POLICIES = ("none", "tier3_en", "unk_vi")


def apply_policy(tags: Sequence, policy: str) -> list:
    """tier3_en: every tier-3 token (ambiguous/context rules) is `en`. unk_vi: `unk` counts as `vi`."""
    if policy not in LID_POLICIES:
        raise ValueError(f"Unknown LID policy: {policy!r}; choose from {LID_POLICIES}")
    if policy == "none":
        return list(tags)
    if policy == "tier3_en":
        return [dataclasses.replace(t, lang="en") if t.rule in TIER3_RULES else t for t in tags]
    return [dataclasses.replace(t, lang="vi") if t.lang == "unk" else t for t in tags]


def policy_features(texts: Mapping[str, str], tag_batch_fn: Callable, policy: str,
                    batch: int = 1000) -> dict[str, dict]:
    ids = list(texts)
    out: dict[str, dict] = {}
    for k in range(0, len(ids), batch):
        chunk = ids[k:k + batch]
        for i, tags in zip(chunk, tag_batch_fn([texts[i] for i in chunk])):
            out[i] = mix_compute(apply_policy(tags, policy)).to_dict()
    return out


def bin_migration(old: Mapping[str, dict], new: Mapping[str, dict]) -> dict:
    """Number of samples whose CMI and CMI bin change, with the old bin → new bin matrix."""
    mat = {a: {b: 0 for b in CMI_BINS} for a in CMI_BINS}
    changed_cmi = changed_bin = 0
    for i, o in old.items():
        a, b = cmi_bin(o["cmi"]), cmi_bin(new[i]["cmi"])
        mat[a][b] += 1
        changed_cmi += not math.isclose(o["cmi"], new[i]["cmi"], abs_tol=1e-9)
        changed_bin += a != b
    return {"n": len(old), "n_changed_cmi": changed_cmi, "n_changed_bin": changed_bin, "matrix": mat}


# ---------------- shared I/O for scripts/exploratory ----------------

def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_jsonl(path, rows: Iterable[dict]) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def dump(path, obj: dict) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


class NotAllowed(RuntimeError):
    pass


def guard_split(split: str, data_dir, routing_dir, log, access_log, purpose: str) -> None:
    """Exploratory work on test only after the final evaluation (test_results.json exists) and if the test hash matches the log."""
    if split != "test":
        return
    if not (pathlib.Path(routing_dir) / "test_results.json").exists():
        raise NotAllowed("test_results.json is missing: exploratory runs on test are allowed only after the final evaluation")
    try:
        verify_test(pathlib.Path(data_dir) / "test.jsonl", log, access_log, purpose=purpose)
    except TestLockError as e:
        raise NotAllowed(str(e)) from e


def load_choices(routing_dir) -> tuple[str, dict[str, str], dict]:
    """(chosen router label, R-conf per model, saved thresholds) from the dev run."""
    rd = pathlib.Path(routing_dir)
    choice = json.loads((rd / "router_label_choice.json").read_text(encoding="utf-8"))
    if not choice.get("decided"):
        raise NotAllowed("router_label_choice.json is not decided: true")
    rconf = json.loads((rd / "rconf_choice.json").read_text(encoding="utf-8"))["rconf"]
    thr = json.loads((rd / "thresholds.json").read_text(encoding="utf-8"))
    return choice["label"], rconf, thr


def common_cli(ap) -> None:
    """Arguments shared by the exploratory scripts."""
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("data/processed"))
    ap.add_argument("--preds-dir", type=pathlib.Path, default=pathlib.Path("results/preds"))
    ap.add_argument("--routing-dir", type=pathlib.Path, default=pathlib.Path("results/routing"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/exploratory"))
    ap.add_argument("--log", type=pathlib.Path, default=pathlib.Path("knowledge/_meta/log.md"))
    ap.add_argument("--access-log", type=pathlib.Path, default=pathlib.Path("results/test_access.log"))
    ap.add_argument("--models", nargs="+", default=["phobert", "xlmr"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 2027])


# ---------------- (f) by CMI bin ----------------

def f1_by_bin(gold: Mapping[str, str], cmi: Mapping[str, float], preds: Mapping[str, str | None]) -> dict:
    ids = sorted(gold)
    groups = {"all": ids} | {b: [i for i in ids if cmi_bin(cmi[i]) == b] for b in CMI_BINS}
    return {"f1": {b: (M.macro_f1([gold[i] for i in g], [preds.get(i) for i in g]) if g else None)
                   for b, g in groups.items()},
            "n": {b: len(g) for b, g in groups.items()}}


# ---------------- reliability of confidence by CMI bin (log 2026-12-20) ----------------

HIGH_CMI = 20.0


def _auc(y: np.ndarray, s: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(y) and 0 < y.sum() < len(y) else None


def _oof_auc(X: np.ndarray, y: np.ndarray, folds: np.ndarray) -> float | None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    s = np.zeros(len(y))
    for k in np.unique(folds):
        tr = folds != k
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(X[tr], y[tr])
        s[~tr] = m.predict_proba(X[~tr])[:, 1]
    return _auc(y, s)


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float | None:
    """Expected calibration error: equal-width bins on [0, 1], p = 1 goes to the last bin."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    if not len(conf):
        return None
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return float(sum(abs(conf[b == k].mean() - correct[b == k].mean()) * (b == k).sum()
                     for k in range(n_bins) if (b == k).any()) / len(conf))


def _delta_auc(ys: Sequence[np.ndarray], pms: Sequence[np.ndarray], hi: np.ndarray, idx: np.ndarray) -> float | None:
    vals = []
    for y, pm in zip(ys, pms):
        yi, pi, hii = y[idx], pm[idx], hi[idx]
        lo_a, hi_a = _auc(yi[~hii], -pi[~hii]), _auc(yi[hii], -pi[hii])
        if lo_a is None or hi_a is None:
            return None
        vals.append(lo_a - hi_a)
    return float(np.mean(vals))


def confidence_by_cmi(rows: Sequence[Mapping], keys: Sequence[str], n_boot: int = 1000, seed: int = RD.SEED) -> dict:
    """Per key (model_seed) and CMI bin: error rate (label a), LLM accuracy, LLM rescue rate (LLM right | small wrong),
    AUC of −p_max for errors, mean p_max of wrong predictions; AUC of each mixlid feature (direction-free);
    out-of-fold AUC of a logistic regression on confidence only vs. confidence + mixlid (same folds)."""
    cmi = np.array([r["cmi"] for r in rows], float)
    llm = np.array([bool(r["llm_correct"]) for r in rows])
    folds = np.array([r["fold"] for r in rows])
    mix = np.array([[r[f] for f in RD.MIX_FEATURES] for r in rows], float)
    bins = np.array([cmi_bin(c) for c in cmi])
    masks = {"all": np.ones(len(rows), bool), "le20": cmi <= HIGH_CMI, "gt20": cmi > HIGH_CMI} | \
            {b: bins == b for b in CMI_BINS}
    per_key = {}
    for key in keys:
        y = np.array([r[f"{key}.label_a"] for r in rows], int)
        conf = np.array([[r[f"{key}.p_max"], r[f"{key}.margin"], r[f"{key}.entropy"]] for r in rows], float)
        groups = {}
        for g, m in masks.items():
            err = m & (y == 1)
            groups[g] = {"n": int(m.sum()),
                         "error_rate": float(y[m].mean()) if m.any() else None,
                         "llm_acc": float(llm[m].mean()) if m.any() else None,
                         "llm_rescue": float(llm[err].mean()) if err.any() else None,
                         "auc_pmax": _auc(y[m], -conf[m, 0]),
                         "mean_pmax_errors": float(conf[err, 0].mean()) if err.any() else None,
                         "ece": ece(conf[m, 0], 1 - y[m]) if m.any() else None}
        single = {}
        for j, f in enumerate(RD.MIX_FEATURES):
            a = _auc(y, mix[:, j])
            single[f] = None if a is None else max(a, 1 - a)
        per_key[key] = {"groups": groups, "single_feature_auc": single,
                        "oof_auc": {"conf": _oof_auc(conf, y, folds),
                                    "conf_mix": _oof_auc(np.hstack([conf, mix]), y, folds)}}
    model_mean = {}
    for model in sorted({k.rsplit("_", 1)[0] for k in keys}):
        ks = [k for k in keys if k.rsplit("_", 1)[0] == model]
        model_mean[model] = {
            "groups": {g: {f: _mean([per_key[k]["groups"][g][f] for k in ks]) for f in per_key[ks[0]]["groups"][g]}
                       for g in masks},
            "oof_auc": {f: _mean([per_key[k]["oof_auc"][f] for k in ks]) for f in ("conf", "conf_mix")}}
        ys = [np.array([r[f"{k}.label_a"] for r in rows], int) for k in ks]
        pms = [np.array([r[f"{k}.p_max"] for r in rows], float) for k in ks]
        hi = cmi > HIGH_CMI
        rng = np.random.default_rng(seed)
        boots = [_delta_auc(ys, pms, hi, rng.integers(0, len(rows), len(rows))) for _ in range(n_boot)]
        boots = [b for b in boots if b is not None]
        model_mean[model]["delta_auc"] = {
            "estimate": _delta_auc(ys, pms, hi, np.arange(len(rows))),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else None,
            "n_boot": n_boot, "n_valid": len(boots), "definition": "AUC(−p_max→error) at CMI ≤ 20 minus at CMI > 20, mean over seeds"}
    return {"status": STATUS, "router_label": "a", "high_cmi": HIGH_CMI, "n_boot": n_boot, "seed": seed,
            "per_key": per_key, "model_mean": model_mean}
