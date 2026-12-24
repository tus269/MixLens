"""Exploratory E (log 2026-12-22): does a router that knows the domain beat R-conf. Dev only.

    python scripts/exploratory/domain_router.py

Writes results/exploratory/domain_router_dev.json (no text).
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
    try:
        _, rconf, _ = X.load_choices(args.routing_dir)
    except (X.NotAllowed, FileNotFoundError) as e:
        print(f"Stopped: {e}")
        return 2
    with open(args.assignment, encoding="utf-8") as f:
        dom = {r["id"]: r["domain"] for r in csv.DictReader(f)}
    d = E.load_split(args.data_dir, args.preds_dir, "dev", args.models, args.seeds)
    missing = [i for i in d.ids if i not in dom]
    if missing:
        print(f"Stopped: {len(missing)} samples have no domain in {args.assignment}")
        return 2
    res = F.domain_router_report(d, dom, rconf, n_boot=args.n_boot)
    res["meta"] = api.run_meta(str(args.data_dir / "dev_mix.jsonl"), 2027)
    out = args.out_dir / "domain_router_dev.json"
    X.dump(out, res)
    for name, ts in {"adv_domx": res["primary"], **res["secondary"]}.items():
        for t in ts:
            f = res["f1"][t["model"]][str(t["budget"])]
            print(f"{name} {t['model']} B={t['budget']}: F1 {f[name]:.3f} (R-conf {f['rconf']:.3f}) Δ {t['delta_f1']:+.4f} "
                  f"[{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}]" + (f" p_Holm {t['p_holm']:.3f}" if "p_holm" in t else ""))
    for m, v in res["f1"].items():
        print(f"{m}: small {v['small']:.3f}, LLM {v['llm']:.3f}, social→LLM {v['social_to_llm']}")
    print(f"{res['verdict']} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
