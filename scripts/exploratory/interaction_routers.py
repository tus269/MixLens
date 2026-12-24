"""Exploratory Q (log 2026-12-24): CMI may change the weight of confidence; gradient boosting on the same inputs. Dev only.

    PYTHONPATH=src python scripts/exploratory/interaction_routers.py

Writes results/exploratory/interaction_routers_dev.json (no text).
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np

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
        print("Stop: rule Q uses dev only")
        return 2
    _, rconf, _ = X.load_choices(args.routing_dir)
    with open(args.assignment, encoding="utf-8") as f:
        dom = {r["id"]: r["domain"] for r in csv.DictReader(f)}
    res = F.interaction_report(E.load_split(args.data_dir, args.preds_dir, "dev", args.models, args.seeds), dom, rconf, n_boot=args.n_boot)
    stored = args.out_dir / "matched_routers_dev.json"
    ref = json.loads(stored.read_text(encoding="utf-8"))["mixing_given_length"]
    if not np.allclose([t["delta_f1"] for t in ref], [t["delta_f1"] for t in res["additive_minus_conf_len"]]):
        print(f"Stop: {stored} is not reproduced")
        return 2
    res["gbm_params"] = X.GBM_PARAMS
    res["meta"] = api.run_meta(str(args.data_dir / "dev_mix.jsonl"), 2027)
    X.dump(args.out_dir / "interaction_routers_dev.json", res)
    for k, v in res.items():
        if "_minus_" in k:
            for t in v:
                print(k, t["model"], t["budget"], f"{t['delta_f1']:+.4f} [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}]",
                      f"p_Holm {t['p_holm']:.3f}" if "p_holm" in t else "")
    print(json.dumps(res["auc"], indent=1))
    print(res["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
