"""Exploratory C (log 2026-12-05, rule 2026-12-22): H1 regression with domain added.

    python scripts/exploratory/h1_domain.py                 # dev
    python scripts/exploratory/h1_domain.py --split test    # post hoc, only after the final evaluation

Test re-reads stored predictions after guard_split (hash match, access log). Writes results/exploratory/h1_domain_{split}.json.
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

from mixlid import api
from mixlens.routing import evaluate as E
from mixlens.routing import exploratory as X
from mixlens.routing import followup as F
from mixlens.routing import router_data as RD


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    X.common_cli(ap)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--assignment", type=pathlib.Path, default=pathlib.Path("data/interim/pipeline/assignment.csv"))
    args = ap.parse_args(argv)
    try:
        X.guard_split(args.split, args.data_dir, args.routing_dir, args.log, args.access_log,
                      "exploratory h1_domain (post-hoc)")
    except X.NotAllowed as e:
        print(f"Stopped: {e}")
        return 2
    with open(args.assignment, encoding="utf-8") as f:
        dom = {r["id"]: r["domain"] for r in csv.DictReader(f)}
    d = E.load_split(args.data_dir, args.preds_dir, args.split, args.models, args.seeds)
    missing = [i for i in d.ids if i not in dom]
    if missing:
        print(f"Stopped: {len(missing)} samples have no domain in {args.assignment}")
        return 2
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    rows = [{"id": i, "model": k[0], "seed": k[1], "correct": int(rd.small_ok[k][j]), "cmi": d.mix[i]["cmi"],
             "log_len": d.mix[i]["log_len"], "domain": dom[i]} for k in rd.keys for j, i in enumerate(d.ids)]
    res = F.h1_domain(rows, n_boot=args.n_boot) | {
        "split": args.split, "post_hoc": args.split == "test",
        "meta": api.run_meta(str(args.data_dir / f"{args.split}_mix.jsonl"), 2027)}
    out = args.out_dir / f"h1_domain_{args.split}.json"
    X.dump(out, res)
    for name in ("base", "with_domain", "social_only"):
        c = res[name]
        print(f"{name} (n = {c['n_clusters']}): β_CMI {c['coef']['cmi']:+.4f} "
              f"[{c['ci95']['cmi'][0]:+.4f}, {c['ci95']['cmi'][1]:+.4f}]")
    print(f"{res['verdict']} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
