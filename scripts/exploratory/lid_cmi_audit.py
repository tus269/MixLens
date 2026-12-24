"""Exploratory I4 (log 2026-12-22): comment-level CMI from gold labels vs. CMI from mixlid on the LID gold set.

    python scripts/exploratory/lid_cmi_audit.py

Needs annotation/lid_gold.jsonl (with text, not committed). Writes results/exploratory/lid_cmi_audit.json (no text).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
from scipy.stats import spearmanr

import mixlid.metrics
from mixlid import api
from mixlid.evaluate import _macro_f1
from mixlid.normalize import nfc

HIGH = 20.0


def _stats(gold: np.ndarray, pred: np.ndarray) -> dict:
    g, p = gold > HIGH, pred > HIGH
    rho = float(spearmanr(gold, pred)[0]) if len(gold) > 1 and np.ptp(gold) and np.ptp(pred) else None
    return {"n": len(gold), "spearman": rho, "mae": float(np.abs(gold - pred).mean()), "bias": float((pred - gold).mean()),
            "agree_gt20": float((g == p).mean()), "n_gold_gt20": int(g.sum()), "n_pred_gt20": int(p.sum()),
            "precision_gt20": float(g[p].mean()) if p.any() else None, "recall_gt20": float(p[g].mean()) if g.any() else None}


def audit(rows: list[dict], tagger, seen: set[str]) -> dict:
    """`seen`: IDs of sentences in the files used to train the n-gram classifier."""
    tagged = tagger.tag_batch([nfc(r["text"]) for r in rows])
    gold = np.asarray([mixlid.metrics.cmi([t["lang"] for t in r["tokens"]]) for r in rows], float)
    pred = np.asarray([mixlid.metrics.cmi([t.lang for t in tags]) for tags in tagged], float)
    src = np.asarray([r["id"].split("-")[0] for r in rows])
    unseen = [i for i, r in enumerate(rows) if r["id"] not in seen]
    gl, pl = [], []
    for i in unseen:
        by = {(t.start, t.end): t.lang for t in tagged[i]}
        gl += [t["lang"] for t in rows[i]["tokens"]]
        pl += [by.get((t["start"], t["end"]), "_none") for t in rows[i]["tokens"]]
    return {"status": "exploratory", "all": _stats(gold, pred), "by_source": {s: _stats(gold[src == s], pred[src == s]) for s in sorted(set(src))},
            "n_unseen": len(unseen), "n_tokens_unseen": len(gl), "macro_f1_unseen": _macro_f1(gl, pl)}


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gold", type=pathlib.Path, default=pathlib.Path("annotation/lid_gold.jsonl"))
    ap.add_argument("--ngram-input", type=pathlib.Path, default=pathlib.Path("data/interim/pipeline/charngram_input.jsonl"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/exploratory/lid_cmi_audit.json"))
    args = ap.parse_args(argv)
    read = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    res = audit(read(args.gold), api.default_tagger(require_charngram=True), {r["id"] for r in read(args.ngram_input)})
    res["meta"] = api.run_meta(str(args.gold), 2027)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in res.items() if k != "meta"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
