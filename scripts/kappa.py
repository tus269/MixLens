"""Agreement on sentiment labels (SRS FR-DATA-8): LLM–human kappa by group and human–human kappa, bootstrap CIs.

    python scripts/kappa.py --task sentiment
Writes results/labels/kappa.json. The H5 test (CI of the kappa difference) is in scripts/stats.py
(HUMAN-OWNED); this file only provides its input.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
from sklearn.metrics import cohen_kappa_score


def _kappa(a: list[str], b: list[str]) -> float:
    if not a:
        return float("nan")
    if a == b:
        return 1.0
    k = cohen_kappa_score(a, b)
    return float(k) if np.isfinite(k) else 0.0


def kappa_ci(a: list[str], b: list[str], n_boot: int = 1000, seed: int = 2027) -> dict:
    a, b = list(a), list(b)
    n = len(a)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boots.append(_kappa([a[i] for i in idx], [b[i] for i in idx]))
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if n else (float("nan"),) * 2
    return {"n": n, "kappa": _kappa(a, b), "agreement": sum(x == y for x, y in zip(a, b)) / max(1, n),
            "ci95": [lo, hi], "n_boot": n_boot}


def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _read_ids(path) -> dict[str, dict]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("id\t"):
                continue
            i, g, a2 = s.split("\t")
            out[i] = {"group": g, "a2": a2 == "1"}
    return out


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True, choices=["sentiment"])
    ap.add_argument("--ids", default="annotation/check_ids.txt")
    ap.add_argument("--llm", default="results/llm_labels/train.jsonl")
    ap.add_argument("--human", default="annotation/sentiment_check.jsonl")
    ap.add_argument("--out", default="results/labels/kappa.json")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args(argv)
    ids = _read_ids(args.ids)
    llm = {r["id"]: r["label"] for r in _read_jsonl(args.llm) if int(r.get("run", 1)) == 1}
    human = _read_jsonl(args.human)
    a1 = {r["id"]: r["label"] for r in human if r.get("annotator", "A1") == "A1"}
    a2 = {r["id"]: r["label"] for r in human if r.get("annotator") == "A2"}
    res: dict = {"llm_vs_human": {}}
    for g in ("random", "high"):
        both = sorted(i for i, v in ids.items() if v["group"] == g and i in a1 and llm.get(i))
        res["llm_vs_human"][g] = kappa_ci([llm[i] for i in both], [a1[i] for i in both], args.n_boot, args.seed)
        res["llm_vs_human"][g]["n_expected"] = sum(v["group"] == g for v in ids.values())
    pair = sorted(i for i, v in ids.items() if v["a2"] and i in a1 and i in a2)
    res["human_vs_human"] = kappa_ci([a1[i] for i in pair], [a2[i] for i in pair], args.n_boot, args.seed)
    from mixlid import api
    res["meta"] = api.run_meta(args.human, args.seed)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    for g, r in res["llm_vs_human"].items():
        print(f"LLM–human, group {g}: kappa {r['kappa']:.3f} CI95 [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}], n={r['n']}")
    r = res["human_vs_human"]
    print(f"human–human: kappa {r['kappa']:.3f}, n={r['n']} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
