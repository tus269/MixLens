"""Exploratory I1–I3 (log 2026-12-22): matched routers that add length and then mixing; headroom; cost.

    python scripts/exploratory/matched_routers.py                 # dev
    python scripts/exploratory/matched_routers.py --split test    # POST HOC (log 2026-12-23), run once

On test only I1 and R-conf minus the small model are computed, from stored predictions. Writes
results/exploratory/matched_routers_{split}.json (no text).
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

from mixlid import api
from mixlens.cost import load_prices
from mixlens.routing import evaluate as E
from mixlens.routing import exploratory as X
from mixlens.routing import followup as F


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    X.common_cli(ap)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--prices", type=pathlib.Path, default=pathlib.Path("configs/prices.yaml"))
    ap.add_argument("--assignment", type=pathlib.Path, default=pathlib.Path("data/interim/pipeline/assignment.csv"))
    args = ap.parse_args(argv)
    out = args.out_dir / f"matched_routers_{args.split}.json"
    if args.split == "test" and out.exists():
        raise SystemExit(f"Stopped: {out} already exists; the post-hoc analysis on test runs only once (log 2026-12-23)")
    try:
        X.guard_split(args.split, args.data_dir, args.routing_dir, args.log, args.access_log,
                      "exploratory matched_routers (post-hoc)")
        _, rconf, _ = X.load_choices(args.routing_dir)
    except (X.NotAllowed, FileNotFoundError) as e:
        print(f"Stopped: {e}")
        return 2
    ci = lambda t: f"{t['delta_f1']:+.4f} [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}]"
    if args.split == "test":
        dev, test = (E.load_split(args.data_dir, args.preds_dir, s, args.models, args.seeds) for s in ("dev", "test"))
        stored = json.loads((args.routing_dir / "test_results.json").read_text(encoding="utf-8"))["results"]
        try:
            res = F.matched_test_report(dev, test, rconf, stored, n_boot=args.n_boot)
        except ValueError as e:
            print(f"Stopped: could not reproduce test_results.json: {e}")
            return 2
        res["meta"] = api.run_meta(str(args.data_dir / "test_mix.jsonl"), 2027)
        X.dump(out, res)
        for k in ("mixing_given_length", "mixing_given_length_exact", "length_given_conf", "rconf_minus_small"):
            for t in res[k]:
                print(k, t["model"], t["budget"], ci(t), f"p_Holm {t['p_holm']:.3f}" if "p_holm" in t else "")
        for m, v in res["f1"].items():
            for b, x in v.items():
                print(m, b, {k: f"{y:.3f} ({res['rate'][m][b][k]:.1%})" for k, y in x.items()})
        print(f"{res['verdict']} → {out}")
        return 0
    with open(args.assignment, encoding="utf-8") as f:
        dom = {r["id"]: r["domain"] for r in csv.DictReader(f)}
    d = E.load_split(args.data_dir, args.preds_dir, "dev", args.models, args.seeds)
    pr = load_prices(args.prices)
    res = F.matched_report(d, dom, rconf, (pr.llm_in_usd_per_mtok, pr.llm_out_usd_per_mtok), n_boot=args.n_boot)
    res["meta"] = api.run_meta(str(args.data_dir / "dev_mix.jsonl"), 2027)
    X.dump(out, res)
    for k in ("mixing_given_length", "length_given_conf", "rconf_minus_small"):
        for t in res[k]:
            print(k, t["model"], t["budget"], ci(t), f"p_Holm {t['p_holm']:.3f}" if "p_holm" in t else "")
    for m, v in res["f1"].items():
        for b in ("0.1", "0.2", "0.3"):
            print(m, b, {k: round(x, 3) for k, x in v[b].items()})
        for k, x in res["switches"][m].items():
            print("  ", k, x["n"], f"beneficial {x['beneficial']:.3f} harmful {x['harmful']:.3f}")
    for t in res["cost_ratio"]:
        print("cost R-full / R-conf", t["model"], t["budget"], round(t["ratio"], 3) if t["ratio"] else None)
    print(res["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
