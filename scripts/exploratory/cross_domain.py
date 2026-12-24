"""Exploratory (b): R-full router trained on domain A, evaluated on domain B (SRS FR-EX-1).

    python scripts/exploratory/cross_domain.py                    # target: dev, domain B
    python scripts/exploratory/cross_domain.py --split test       # target: test, domain B, after the final evaluation

Domains come from assignment.csv. Default pair: education↔ecommerce (VSFC ↔ ViSFD).
Ghi results/exploratory/cross_domain_{split}.json.
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

from mixlid import api
from mixlens.routing import evaluate as E
from mixlens.routing import exploratory as X

DEFAULT_PAIRS = ["education:ecommerce", "ecommerce:education"]


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    X.common_cli(ap)
    ap.add_argument("--assignment", type=pathlib.Path, default=pathlib.Path("data/interim/pipeline/assignment.csv"))
    ap.add_argument("--pairs", nargs="+", default=DEFAULT_PAIRS, help="source:target, for example education:social")
    args = ap.parse_args(argv)
    try:
        X.guard_split(args.split, args.data_dir, args.routing_dir, args.log, args.access_log, "exploratory cross_domain")
        label, rconf, _ = X.load_choices(args.routing_dir)
    except (X.NotAllowed, FileNotFoundError) as e:
        print(f"Stopped: {e}")
        return 2
    with open(args.assignment, encoding="utf-8") as f:
        domains = {r["id"]: r["domain"] for r in csv.DictReader(f)}
    pairs = [tuple(p.split(":", 1)) for p in args.pairs]
    dev = E.load_split(args.data_dir, args.preds_dir, "dev", args.models, args.seeds, args.routing_dir)
    test = E.load_split(args.data_dir, args.preds_dir, "test", args.models, args.seeds, args.routing_dir) \
        if args.split == "test" else None
    missing = [i for i in dev.ids + (test.ids if test else []) if i not in domains]
    if missing:
        print(f"Stopped: {len(missing)} samples are not in {args.assignment}")
        return 2
    res = X.cross_domain(dev, label, rconf, domains, pairs, test=test)
    res["meta"] = api.run_meta(str(args.data_dir / "dev_mix.jsonl"), 2027)
    out = args.out_dir / f"cross_domain_{args.split}.json"
    X.dump(out, res)
    print(f"cross_domain: wrote {out}" + (f"; skipped {res['skipped']}" if res["skipped"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
