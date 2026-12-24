"""Exploratory J (log 2026-12-23): fuse the LLM label with the small model instead of replacing it. Dev only.

    python scripts/exploratory/fuse_llm.py

Writes results/exploratory/fuse_llm_dev.json (no text).
"""
from __future__ import annotations

import csv
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression

from mixlens.data.schema import LABELS
from mixlens.routing import evaluate as E
from mixlens.routing import exploratory as X
from mixlens.routing import followup as F
from mixlens.routing import fusion as U
from mixlens.routing import metrics as M
from mixlens.routing import router_data as RD
from mixlens.routing import routers as R

BUDGETS, MAIN = (0.1, 0.2, 0.3, 0.5, 1.0), (0.1, 0.2, 0.3)
COMPONENTS = (("fuse_voi", "rep_gain"), ("fuse_voi", "fuse_conf"), ("fuse_conf", "rep_conf"),
              ("fuse_conf", "fuse_conf_pooled"), ("fuse_voi", "stack_conf"), ("fuse_voi_cmi", "fuse_voi"))
N_BOOT = 1000


def stack_features(m, h, dom, n_dom):
    one = np.zeros((len(h), n_dom, 3))
    ok = h >= 0
    one[np.flatnonzero(ok), dom[ok], h[ok]] = 1
    return np.hstack([np.log(np.clip(m, 1e-6, 1)), one.reshape(len(h), -1), np.eye(n_dom)[dom]])


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _, rconf, _ = X.load_choices(pathlib.Path("results/routing"))
    d = E.load_split(pathlib.Path("data/processed"), pathlib.Path("results/preds"), "dev", ["phobert", "xlmr"], [13, 42, 2027])
    with open("data/interim/pipeline/assignment.csv", encoding="utf-8") as f:
        dmap = {r["id"]: r["domain"] for r in csv.DictReader(f)}
    names = sorted({dmap[i] for i in d.ids})
    dom = np.asarray([names.index(dmap[i]) for i in d.ids])
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    ix = lambda ps: np.asarray([LABELS.index(p.pred) if p.pred in LABELS else -1 for p in ps])
    g, h, n = RD.gold_index(d.gold), ix(d.llm), len(d.ids)
    high = (rd.mix[:, 0] > X.HIGH_CMI).astype(int)
    groups = {"pooled": (np.zeros(n, int), 1), "dom": (dom, len(names)), "domcmi": (dom * 2 + high, 2 * len(names))}
    preds, sent_by_dom, eff = defaultdict(list), defaultdict(list), defaultdict(list)
    rng = np.random.default_rng(RD.SEED)
    small = {}
    for key in rd.keys:
        model, s = key[0], ix(d.small[key])
        small.setdefault(model, []).append(s)
        p = np.asarray([x.probs for x in d.small[key]], float)
        assert (p.argmax(1) == s).mean() > 0.999
        conf = R.crossfit(lambda: R.make(rconf[model]), E.make_batch(d, key, None), rd.label("a", key), rd.folds)[0]
        fused = {k: np.empty(n, int) for k in (*groups, "stack")}
        score = {k: np.empty(n) for k in ("gain", "dom", "domcmi")}
        for f in range(RD.K_FOLDS):
            tr, te = np.flatnonzero(rd.folds != f), np.flatnonzero(rd.folds == f)
            m = U._soft(p, U.fit_temperature(p[tr], g[tr]))
            for k, (grp, ng) in groups.items():
                phi = U.fit_confusion(g[tr], h[tr], grp[tr], ng)
                fused[k][te] = U.posterior(m[te], h[te], phi, grp[te]).argmax(1)
                if k in score:
                    score[k][te] = U.voi(m[te], phi, grp[te])
                if k == "dom":
                    score["gain"][te] = U.replace_gain(m[te], phi, grp[te])
            Z = stack_features(m, h, dom, len(names))
            fused["stack"][te] = LogisticRegression(max_iter=3000).fit(Z[tr], g[tr]).predict(Z[te])
        arms = {"rep_conf": (conf, h), "rep_gain": (score["gain"], h), "fuse_conf_pooled": (conf, fused["pooled"]),
                "fuse_conf": (conf, fused["dom"]), "fuse_voi": (score["dom"], fused["dom"]),
                "stack_conf": (conf, fused["stack"]), "fuse_voi_cmi": (score["domcmi"], fused["domcmi"])}
        for a, (sc, ans) in arms.items():
            for B in BUDGETS:
                send = M.rank_send(sc, d.ids, B)
                preds[model, a, B].append(np.where(send, ans, s))
                sent_by_dom[model, a, B].append([float(send[dom == j].mean()) for j in range(len(names))])
        for size in (50, 100, 200, 400):
            for _ in range(20):
                sc, ans = np.empty(n), np.empty(n, int)
                for f in range(RD.K_FOLDS):
                    te = np.flatnonzero(rd.folds == f)
                    tr = rng.choice(np.flatnonzero(rd.folds != f), size, replace=False)
                    m = U._soft(p[te], U.fit_temperature(p[tr], g[tr]))
                    phi = U.fit_confusion(g[tr], h[tr], dom[tr], len(names))
                    sc[te], ans[te] = U.voi(m, phi, dom[te]), U.posterior(m, h[te], phi, dom[te]).argmax(1)
                eff[model, size].append(F.f1_idx(g, np.where(M.rank_send(sc, d.ids, 0.2), ans, s)))
    draws = np.random.default_rng(RD.SEED).integers(0, n, (N_BOOT, n))

    def cmp(a, b):
        f = lambda i: float(np.mean([F.f1_idx(g[i], x[i]) - F.f1_idx(g[i], y[i]) for x, y in zip(a, b)]))
        bs = np.asarray([f(i) for i in draws])
        return {"delta_f1": f(np.arange(n)), "ci95": F._ci(bs), "p_one_sided": float((1 + (bs <= 0).sum()) / (N_BOOT + 1))}

    models = ("phobert", "xlmr")
    main_t = [{"model": m, "budget": B} | cmp(preds[m, "fuse_voi", B], preds[m, "rep_conf", B]) for m in models for B in MAIN]
    for t, q in zip(main_t, F.holm([t["p_one_sided"] for t in main_t])):
        t["p_holm"] = q
    good = all(any(t["p_holm"] < 0.05 and t["delta_f1"] > 0 for t in main_t if t["model"] == m) for m in models) \
        and all(t["delta_f1"] >= 0 for t in main_t)
    comp = []
    for a, b in COMPONENTS:
        for m in models:
            for B in MAIN:
                c = cmp(preds[m, a, B], preds[m, b, B])
                c.pop("p_one_sided")
                comp.append({"contrast": f"{a} - {b}", "model": m, "budget": B} | c)
    f1 = lambda ps: float(np.mean([F.f1_idx(g, x) for x in ps]))
    arms = sorted({k[1] for k in preds})
    out = {"status": X.STATUS, "split": "dev", "n": n, "domains": names,
           "f1": {m: {a: {str(B): f1(preds[m, a, B]) for B in BUDGETS} for a in arms} | {"small": f1(small[m]), "llm": F.f1_idx(g, h)} for m in models},
           "main": main_t, "components": comp,
           "sent_share_by_domain": {f"{m}|{a}|{B}": np.mean(v, axis=0).round(4).tolist() for (m, a, B), v in sent_by_dom.items()},
           "label_efficiency_b0.2": {f"{m}|{s}": {"mean": float(np.mean(v)), "p10": float(np.percentile(v, 10))} for (m, s), v in eff.items()},
           "verdict": "promising" if good else "not promising"}
    pathlib.Path("results/exploratory/fuse_llm_dev.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in models:
        print(m, "small %.3f llm %.3f" % (out["f1"][m]["small"], out["f1"][m]["llm"]))
        for a in arms:
            print("  %-17s" % a, " ".join(f"{v:.3f}" for v in out["f1"][m][a].values()), out["sent_share_by_domain"][f"{m}|{a}|0.2"])
    for t in main_t + comp:
        print(t.get("contrast", "MAIN"), t["model"], t["budget"], f"{t['delta_f1']:+.4f} [{t['ci95'][0]:+.4f},{t['ci95'][1]:+.4f}]", t.get("p_holm", ""))
    print(names, out["label_efficiency_b0.2"], out["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
