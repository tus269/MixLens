"""Exploratory K (log 2026-12-23): stability when English words are replaced by Vietnamese, on dev comments with CMI > 20.

    python scripts/exploratory/mix_consistency.py

Writes results/exploratory/mix_consistency_dev.json (no text).
"""
import json
import pathlib
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from mixlens.data.schema import LABELS
from mixlens.routing import exploratory as X
from mixlens.routing import followup as F
from mixlens.routing import metrics as M
from mixlens.routing.preds import read_preds

PREDS, N_BOOT = pathlib.Path("results/preds"), 1000


def view_confidence(p0: np.ndarray, others: list[np.ndarray]) -> np.ndarray:
    """Mean probability of the label predicted on the original text, over the original and the other versions."""
    y = p0.argmax(1)
    at = lambda p: p[np.arange(len(y)), y]
    return np.mean([at(p0)] + [at(p) for p in others], axis=0)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rec = {r["id"]: r for r in X.read_jsonl(pathlib.Path("data/processed/dev.jsonl"))}
    inp = {r["id"]: r["text"] for r in X.read_jsonl(pathlib.Path("data/interim/exploratory/h4_dev.jsonl"))}
    llm = read_preds(PREDS / "llm_dev.jsonl")
    ids = sorted(i[:-3] for i in inp if i.endswith("#N0"))
    g = np.array([LABELS.index(rec[i]["label"]) for i in ids])
    h = np.array([LABELS.index(llm[i].pred) if llm[i].pred in LABELS else -1 for i in ids])
    social = np.array([rec[i]["domain"] == "social" for i in ids])
    changed = np.array([inp[i + "#N3"] != inp[i + "#N0"] for i in ids])
    rng = np.random.default_rng(2027)
    draws = rng.integers(0, len(ids), (N_BOOT, len(ids)))
    out = {"status": X.STATUS, "split": "dev", "n": len(ids), "n_social": int(social.sum()), "n3_changed": float(changed.mean()), "models": {}}
    for m in ("phobert", "xlmr"):
        S, err, flip, f1 = {k: [] for k in ("pmax", "mixconf", "n2conf", "mcconf")}, [], [], {}
        for s in (13, 42, 2027):
            q = read_preds(PREDS / f"{m}_{s}_h4_dev.jsonl")
            P = {v: np.array([q[f"{i}#{v}"].probs for i in ids], float) for v in ("N0", "N2", "N3")}
            mc = np.array([q[f"{i}#N0"].mc_probs for i in ids], float)
            y = P["N0"].argmax(1)
            err.append(y != g)
            flip.append(P["N3"].argmax(1) != y)
            sc = {"pmax": view_confidence(P["N0"], []), "mixconf": view_confidence(P["N0"], [P["N3"]]),
                  "n2conf": view_confidence(P["N0"], [P["N2"]]), "mcconf": view_confidence(P["N0"], [mc.mean(1)])}
            for k, v in sc.items():
                S[k].append(-v)
                for B in (0.1, 0.2, 0.3):
                    f1.setdefault((k, B), []).append(F.f1_idx(g, np.where(M.rank_send(-v, ids, B), h, y)))
            f1.setdefault(("small", 0), []).append(F.f1_idx(g, y))
        auc = lambda k, i: float(np.mean([roc_auc_score(e[i], v[i]) for e, v in zip(err, S[k])]))
        full = np.arange(len(ids))
        r = {"auc": {k: auc(k, full) for k in S}, "auc_social": {k: auc(k, np.flatnonzero(social)) for k in S}, "vs": {}}
        for k in ("pmax", "n2conf", "mcconf"):
            bs = np.array([auc("mixconf", i) - auc(k, i) for i in draws])
            r["vs"][k] = {"delta_auc": r["auc"]["mixconf"] - r["auc"][k], "ci95": F._ci(bs), "p_one_sided": float((1 + (bs <= 0).sum()) / (N_BOOT + 1))}
        r["f1"] = {f"{k}@{B}": float(np.mean(v)) for (k, B), v in f1.items()}
        r["flip"] = {"rate": float(np.mean(flip)), "error_if_flip": float(np.mean([e[f].mean() for e, f in zip(err, flip)])),
                     "error_if_hold": float(np.mean([e[~f].mean() for e, f in zip(err, flip)]))}
        out["models"][m] = r
    ps = F.holm([out["models"][m]["vs"]["pmax"]["p_one_sided"] for m in out["models"]])
    for m, p in zip(out["models"], ps):
        out["models"][m]["vs"]["pmax"]["p_holm"] = p
    ok = all(r["vs"]["pmax"]["p_holm"] < 0.05 and r["vs"]["n2conf"]["delta_auc"] > 0 and r["vs"]["mcconf"]["delta_auc"] > 0 for r in out["models"].values())
    out["verdict"] = "worth a study" if ok else "no signal found on dev"
    pathlib.Path("results/exploratory/mix_consistency_dev.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
