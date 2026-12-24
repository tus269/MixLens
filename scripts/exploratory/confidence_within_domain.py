"""Exploratory D (log 2026-12-22): is confidence still less reliable at CMI > 20 within social media alone. Dev only.

    python scripts/exploratory/confidence_within_domain.py

Reads results/routing/router_data_dev.jsonl and the domains from assignment.csv (no text).
Ghi results/exploratory/confidence_within_domain_dev.json.
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

from mixlid import api
from mixlens.routing import exploratory as X
from mixlens.routing import followup as F


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    X.common_cli(ap)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--assignment", type=pathlib.Path, default=pathlib.Path("data/interim/pipeline/assignment.csv"))
    args = ap.parse_args(argv)
    if args.split != "dev":
        print("Stopped: this analysis runs on dev only (log 2026-12-22)")
        return 2
    src = args.routing_dir / "router_data_dev.jsonl"
    rows = X.read_jsonl(src)
    with open(args.assignment, encoding="utf-8") as f:
        dom = {r["id"]: r["domain"] for r in csv.DictReader(f)}
    missing = [r["id"] for r in rows if r["id"] not in dom]
    if missing:
        print(f"Stopped: {len(missing)} samples have no domain in {args.assignment}")
        return 2
    keys = [f"{m}_{s}" for m in args.models for s in args.seeds if f"{m}_{s}.label_a" in rows[0]]
    res = F.confidence_within_domain(rows, dom, keys, n_boot=args.n_boot) | {"meta": api.run_meta(str(src), 2027)}
    out = args.out_dir / "confidence_within_domain_dev.json"
    X.dump(out, res)
    for m, v in res["models"].items():
        for g, x in v["groups"].items():
            print(f"{m} {g}: n {x['n']}, sai {x['error_rate']:.3f}, AUC {x['auc_pmax']:.3f}, ECE {x['ece']:.3f}")
        for k in ("within", "domain_low_cmi"):
            print(f"  {k}: ΔAUC {v[k]['estimate']:+.3f} [{v[k]['ci95'][0]:+.3f}, {v[k]['ci95'][1]:+.3f}]")
        print(f"  {v['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
