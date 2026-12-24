"""Exploratory G (log 2026-12-22): the LLM's advantage by domain × CMI, and H2 in subgroups. Dev only.

    python scripts/exploratory/subgroups.py

From test it only counts comments with CMI > 20 per domain in assignment.csv (no labels, predictions or text).
Writes results/exploratory/subgroups_dev.json.
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys
from collections import Counter

from mixlid import api
from mixlens.routing import evaluate as E
from mixlens.routing import exploratory as X
from mixlens.routing import followup as F
from mixlens.routing.preds import read_preds


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    X.common_cli(ap)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--assignment", type=pathlib.Path, default=pathlib.Path("data/interim/pipeline/assignment.csv"))
    ap.add_argument("--new-preds", type=pathlib.Path, default=pathlib.Path("results/preds/llm_edu_prompt_dev.jsonl"))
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
        rows = list(csv.DictReader(f))
    dom = {r["id"]: r["domain"] for r in rows}
    high_mix = Counter(r["domain"] for r in rows if r["split"] == "test" and r["cmi_bin"] in ("20-30", ">30"))
    d = E.load_split(args.data_dir, args.preds_dir, "dev", args.models, args.seeds)
    preds = read_preds(args.new_preds)
    new = {p.id: p for p in (preds.values() if isinstance(preds, dict) else preds)}
    res = F.subgroup_report(d, dom, rconf, [new.get(i, p) for i, p in zip(d.ids, d.llm)], high_mix, n_boot=args.n_boot)
    res["meta"] = api.run_meta(str(args.data_dir / "dev_mix.jsonl"), 2027)
    X.dump(args.out_dir / "subgroups_dev.json", res)
    ci = lambda t: f"{t['estimate']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]"
    for m, g in res["gap"].items():
        for a, v in g.items():
            print(m, a, "; ".join(f"{k} n={x['n']} {ci(x)}" for k, x in v.items()))
        if res["gap_change_social"][m]["estimate"] is not None:
            print(f"  social, > 20 minus ≤ 20: {ci(res['gap_change_social'][m])}; {res['verdict_gap'][m]}; "
                  f"with the domain mix of test: {res['gap_reweighted'][m]}")
        print(f"  LLM with new prompt minus small model: {ci(res['new_llm_minus_small'][m])}")
    for t in res["h2"]:
        print(t["model"], t["subset"], t["n"], t["budget"], ci(t))
    for t in res["social_rule_minus_rconf"]:
        print("social→LLM", t["model"], f"{t['f1_rule']:.3f}", "minus R-conf", t["budget"], ci(t))
    print(res["verdict_h2"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
