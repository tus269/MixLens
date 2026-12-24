"""Exploratory J2 (log 2026-12-23): correct the small model with few human labels, then fuse the LLM label. Dev only.

    python scripts/exploratory/fuse_llm_learned.py

Writes results/exploratory/fuse_llm_learned_dev.json (no text).
"""
from __future__ import annotations

import csv
import json
import pathlib
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from mixlens.data.schema import LABELS
from mixlens.routing import evaluate as E
from mixlens.routing import exploratory as X
from mixlens.routing import followup as F
from mixlens.routing import fusion as U
from mixlens.routing import metrics as M
from mixlens.routing import router_data as RD
from mixlens.routing import routers as R

MAIN, BUDGETS, N_BOOT = (0.1, 0.2, 0.3), (0.1, 0.2, 0.3, 0.5, 1.0), 1000
MODELS, SEEDS = ("phobert", "xlmr"), (13, 42, 2027)


def load():
    _, rconf, _ = X.load_choices(pathlib.Path("results/routing"))
    d = E.load_split(pathlib.Path("data/processed"), pathlib.Path("results/preds"), "dev", list(MODELS), list(SEEDS))
    with open("data/interim/pipeline/assignment.csv", encoding="utf-8") as f:
        dmap = {r["id"]: r["domain"] for r in csv.DictReader(f)}
    names = sorted({dmap[i] for i in d.ids})
    dom = np.asarray([names.index(dmap[i]) for i in d.ids])
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    ix = lambda ps: np.asarray([LABELS.index(p.pred) if p.pred in LABELS else -1 for p in ps])
    return d, rd, rconf, names, dom, ix


def run_key(key):
    d, rd, rconf, names, dom, ix = load()
    g, h, s, n = RD.gold_index(d.gold), ix(d.llm), ix(d.small[key]), len(d.ids)
    p = np.asarray([x.probs for x in d.small[key]], float)
    mixz = (rd.mix - rd.mix.mean(0)) / rd.mix.std(0)
    conf = R.crossfit(lambda: R.make(rconf[key[0]]), E.make_batch(d, key, None), rd.label("a", key), rd.folds)[0]

    def oof(size=None, mix=False, hh=h, rng=None):
        s0, s1, v = np.empty((n, 3)), np.empty((n, 3)), np.empty(n)
        for f in range(RD.K_FOLDS):
            tr, te = np.flatnonzero(rd.folds != f), np.flatnonzero(rd.folds == f)
            if size:
                tr = rng.choice(tr, size, replace=False)
            fz = U.LearnedFusion(len(names)).fit(p[tr], dom[tr], hh[tr], g[tr], mixz[tr] if mix else None)
            s0[te], s1[te], v[te] = fz.predict(p[te], dom[te], hh[te], mixz[te] if mix else None)
        return s0, s1, v

    def route(sc, ans, base, B):
        return np.where(M.rank_send(sc, d.ids, B), ans, base)

    s0, s1, v = oof()
    c0, c1, cv = oof(mix=True)
    r0, r1 = s0.argmax(1), s1.argmax(1)
    out = {}
    for B in BUDGETS:
        out["rep_conf", B] = route(conf, h, s, B)
        out["recal", B] = r0
        out["recal_rep", B] = route(-s0.max(1), h, r0, B)
        out["recal_fuse_conf", B] = route(-s0.max(1), r1, r0, B)
        out["full", B] = route(v, r1, r0, B)
        out["full_cmi", B] = route(cv, c1.argmax(1), c0.argmax(1), B)
    rng = np.random.default_rng(RD.SEED)
    sh = h.copy()
    for j in range(len(names)):
        w = np.flatnonzero(dom == j)
        sh[w] = rng.permutation(h[w])
    shuf = F.f1_idx(g, oof(hh=sh)[1].argmax(1))
    eff = defaultdict(list)
    for size in (100, 200, 400):
        for _ in range(10):
            a, b, w = oof(size, rng=rng)
            eff["recal", size].append(F.f1_idx(g, a.argmax(1)))
            eff["recal_rep", size].append(F.f1_idx(g, route(-a.max(1), h, a.argmax(1), 0.2)))
            eff["full", size].append(F.f1_idx(g, route(w, b.argmax(1), a.argmax(1), 0.2)))
    return key, s, out, shuf, dict(eff)


def boot(args):
    a, b, g, only_ci = args
    n = len(g)
    draws = np.random.default_rng(RD.SEED).integers(0, n, (N_BOOT, n))
    f = lambda i: float(np.mean([F.f1_idx(g[i], x[i]) - F.f1_idx(g[i], y[i]) for x, y in zip(a, b)]))
    bs = np.asarray([f(i) for i in draws])
    r = {"delta_f1": f(np.arange(n)), "ci95": F._ci(bs)}
    return r if only_ci else r | {"p_one_sided": float((1 + (bs <= 0).sum()) / (N_BOOT + 1))}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d, rd, _, names, dom, ix = load()
    g, h = RD.gold_index(d.gold), ix(d.llm)
    preds, small, shuf, eff = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    with ProcessPoolExecutor(4) as ex:
        for key, s, out, sf, e in ex.map(run_key, rd.keys):
            m = key[0]
            small[m].append(s)
            shuf[m].append(sf)
            for (a, B), q in out.items():
                preds[m, a, B].append(q)
            for (a, z), q in e.items():
                eff[f"{m}|{a}|{z}"] += q
        jobs = [("main", f"full - {b}", m, B, preds[m, "full", B], preds[m, b, B]) for b in ("rep_conf", "recal_rep") for m in MODELS for B in MAIN]
        jobs += [("comp", "recal - small", m, 0, preds[m, "recal", 0.1], small[m]) for m in MODELS]
        jobs += [("comp", f"{a} - {b}", m, B, preds[m, a, B], preds[m, b, B])
                 for a, b in (("full", "recal"), ("full", "recal_fuse_conf"), ("full_cmi", "full")) for m in MODELS for B in MAIN]
        res = [{"kind": k, "contrast": c, "model": m, "budget": B} | r for (k, c, m, B, _, _), r in
               zip(jobs, ex.map(boot, [(x[4], x[5], g, x[0] != "main") for x in jobs]))]
    mt = [r for r in res if r["kind"] == "main"]
    for t, q in zip(mt, F.holm([t["p_one_sided"] for t in mt])):
        t["p_holm"] = q
    hard = [t for t in mt if t["contrast"] == "full - recal_rep"]
    good = all(any(t["p_holm"] < 0.05 and t["delta_f1"] > 0 for t in hard if t["model"] == m) for m in MODELS) \
        and all(t["delta_f1"] >= 0 for t in hard)
    f1 = lambda ps, w=slice(None): float(np.mean([F.f1_idx(g[w], x[w]) for x in ps]))
    arms = sorted({k[1] for k in preds})
    by_dom = {f"{m}|{a}": {nm: f1(ps, dom == j) for j, nm in enumerate(names)}
              for m in MODELS for a, ps in {"small": small[m], "llm": [h], **{a: preds[m, a, 0.2] for a in arms}}.items()}
    out = {"status": X.STATUS, "split": "dev", "n": len(g), "domains": names,
           "f1": {m: {"small": f1(small[m]), "llm": f1([h])} | {a: {str(B): f1(preds[m, a, B]) for B in BUDGETS} for a in arms} for m in MODELS},
           "contrasts": res, "f1_by_domain_b0.2": by_dom, "shuffled_llm_s1": {m: float(np.mean(v)) for m, v in shuf.items()},
           "label_efficiency_b0.2": {k: {"mean": float(np.mean(v)), "p10": float(np.percentile(v, 10))} for k, v in eff.items()},
           "verdict": "fusion worth pursuing" if good else "fusion not shown to help over recalibration"}
    pathlib.Path("results/exploratory/fuse_llm_learned_dev.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in MODELS:
        print(m, f"small {out['f1'][m]['small']:.3f} llm {out['f1'][m]['llm']:.3f} shuffled {out['shuffled_llm_s1'][m]:.3f}")
        for a in arms:
            print("  %-16s" % a, " ".join(f"{v:.3f}" for v in out["f1"][m][a].values()))
    for t in res:
        print(t["contrast"], t["model"], t["budget"], f"{t['delta_f1']:+.4f} [{t['ci95'][0]:+.4f},{t['ci95'][1]:+.4f}]", t.get("p_holm", ""))
    for k, v in by_dom.items():
        print(k, {a: round(b, 3) for a, b in v.items()})
    print({k: round(v["mean"], 3) for k, v in out["label_efficiency_b0.2"].items()}, out["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
