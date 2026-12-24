"""Exploratory J3 (log 2026-12-23): correct the small model in the domain whose training labels came from the LLM, then fuse with the LLM. Dev only.

    python scripts/exploratory/correct_student.py

Writes results/exploratory/correct_student_dev.json (no text).
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from fuse_llm_learned import MODELS, N_BOOT, load  # noqa: E402

from mixlens.data.schema import LABELS  # noqa: E402
from mixlens.routing import exploratory as X  # noqa: E402
from mixlens.routing import followup as F  # noqa: E402
from mixlens.routing import fusion as U  # noqa: E402
from mixlens.routing import metrics as M  # noqa: E402
from mixlens.routing import router_data as RD  # noqa: E402

BUDGETS, MAIN, SIZES = (0.1, 0.2, 0.3, 0.5, 1.0), (0.1, 0.2, 0.3), (50, 100, 200, 400)


def run_key(key):
    d, rd, _, names, dom, ix = load()
    w = np.flatnonzero(dom == names.index("social"))
    ids, g, h, fold = [d.ids[i] for i in w], RD.gold_index(d.gold)[w], ix(d.llm)[w], rd.folds[w]
    s = ix(d.small[key])[w]
    p = np.asarray([x.probs for x in d.small[key]], float)[w]
    zero, n = np.zeros(len(w), int), len(w)

    def oof(size=None, rng=None):
        s0, s1, b = np.empty((n, 3)), np.empty((n, 3)), np.empty((n, 3))
        for f in range(RD.K_FOLDS):
            tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            if size:
                tr = rng.choice(tr, size, replace=False)
            fz = U.LearnedFusion(1).fit(p[tr], zero[tr], h[tr], g[tr])
            s0[te], s1[te], _ = fz.predict(p[te], zero[te], h[te])
            b[te] = U.apply_bias(p[te], *U.fit_bias(p[tr], g[tr]))
        return s0, s1, b

    def arms(s0, s1, b, B):
        send0, send = M.rank_send(-p.max(1), ids, B), M.rank_send(-s0.max(1), ids, B)
        r0 = s0.argmax(1)
        return {"rep": np.where(send0, h, s), "corr_rep": np.where(send, h, r0), "corr_fuse": np.where(send, s1.argmax(1), r0),
                "corr": r0, "corr_bias": b.argmax(1)}

    full = oof()
    out = {(a, B): q for B in BUDGETS for a, q in arms(*full, B).items()}
    rng, eff = np.random.default_rng(RD.SEED), defaultdict(list)
    for z in SIZES:
        for _ in range(10):
            for a, q in arms(*oof(z, rng), 0.2).items():
                if a != "rep":
                    eff[a, z].append(F.f1_idx(g, q))
    return key, s, out, dict(eff)


def boot(args):
    a, b, g, only_ci = args
    n = len(g)
    draws = np.random.default_rng(RD.SEED).integers(0, n, (N_BOOT, n))
    f = lambda i: float(np.mean([F.f1_idx(g[i], x[i]) - F.f1_idx(g[i], y[i]) for x, y in zip(a, b)]))
    acc = float(np.mean([(x == g).mean() - (y == g).mean() for x, y in zip(a, b)]))
    bs = np.asarray([f(i) for i in draws])
    r = {"delta_f1": f(np.arange(n)), "ci95": F._ci(bs), "delta_acc": acc}
    return r if only_ci else r | {"p_one_sided": float((1 + (bs <= 0).sum()) / (N_BOOT + 1))}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d, rd, _, names, dom, ix = load()
    w = dom == names.index("social")
    g, h = RD.gold_index(d.gold)[w], ix(d.llm)[w]
    P, eff = defaultdict(list), defaultdict(list)
    with ProcessPoolExecutor(4) as ex:
        for key, s, out, e in ex.map(run_key, rd.keys):
            P[key[0], "small", 0].append(s)
            P[key[0], "llm", 0].append(h)
            for (a, B), q in out.items():
                P[key[0], a, B].append(q)
            for (a, z), v in e.items():
                eff[f"{key[0]}|{a}|{z}"] += v
        jobs = [("main", f"corr_fuse - {b}", m, B, P[m, "corr_fuse", B], P[m, b, B]) for b in ("rep", "corr_rep") for m in MODELS for B in MAIN]
        for m in MODELS:
            jobs += [("ci", "corr - small", m, 0, P[m, "corr", 0.1], P[m, "small", 0]),
                     ("ci", "corr_bias - small", m, 0, P[m, "corr_bias", 0.1], P[m, "small", 0]),
                     ("ci", "corr_fuse - llm", m, 1.0, P[m, "corr_fuse", 1.0], P[m, "llm", 0])]
        res = [dict(zip(("kind", "contrast", "model", "budget"), j)) | r
               for j, r in zip(jobs, ex.map(boot, [(j[4], j[5], g, j[0] != "main") for j in jobs]))]
    mt = [r for r in res if r["kind"] == "main"]
    for t, q in zip(mt, F.holm([t["p_one_sided"] for t in mt])):
        t["p_holm"] = q
    with open("data/processed/train.jsonl", encoding="utf-8") as f:
        c = Counter(r["label"] for r in map(json.loads, f) if r["domain"] == "social")
    share = {"llm_train_labels": c["neutral"] / sum(c.values()), "human_dev": float((g == 1).mean()), "llm_dev": float((h == 1).mean())}
    share |= {f"{a}_{m}": float(np.mean([(q == 1).mean() for q in P[m, a, B]])) for m in MODELS for a, B in (("small", 0), ("corr", 0.1))}
    tab = {f"{m}|{a}|{B}": {"f1": float(np.mean([F.f1_idx(g, q) for q in v])), "acc": float(np.mean([(q == g).mean() for q in v])),
                            "recall": [float(np.mean([(q == k)[g == k].mean() for q in v])) for k in range(3)]}
           for (m, a, B), v in P.items()}
    out = {"status": X.STATUS, "split": "dev", "domain": "social", "n": int(w.sum()), "labels": list(LABELS), "table": tab, "contrasts": res,
           "neutral_share": share, "label_efficiency_b0.2": {k: {"mean": float(np.mean(v)), "sd": float(np.std(v))} for k, v in eff.items()}}
    pathlib.Path("results/exploratory/correct_student_dev.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in tab.items():
        print(f"{k:24s} F1 {v['f1']:.3f} acc {v['acc']:.3f} recall", np.round(v["recall"], 2))
    for t in res:
        print(t["contrast"], t["model"], t["budget"], f"{t['delta_f1']:+.4f} [{t['ci95'][0]:+.4f},{t['ci95'][1]:+.4f}] acc {t['delta_acc']:+.3f}", t.get("p_holm", ""))
    print(share, {k: round(v["mean"], 3) for k, v in out["label_efficiency_b0.2"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
