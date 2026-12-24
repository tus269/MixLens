"""Exploratory (a)+(e): ablation of each mixlid feature from R-full, and a gradient boosting router (SRS FR-EX-1).

    python scripts/exploratory/router_variants.py                 # dev, out-of-fold scores
    python scripts/exploratory/router_variants.py --split test    # only after the final test evaluation

Ghi results/exploratory/router_variants_{split}.json (status: exploratory).
"""
from __future__ import annotations

import argparse
import sys

from mixlid import api
from mixlens.routing import evaluate as E
from mixlens.routing import exploratory as X


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    X.common_cli(ap)
    ap.add_argument("--only", nargs="+", help="run only these variants (default: all)")
    args = ap.parse_args(argv)
    try:
        X.guard_split(args.split, args.data_dir, args.routing_dir, args.log, args.access_log,
                      "exploratory router_variants")
        label, rconf, _ = X.load_choices(args.routing_dir)
    except (X.NotAllowed, FileNotFoundError) as e:
        print(f"Stopped: {e}")
        return 2
    dev = E.load_split(args.data_dir, args.preds_dir, "dev", args.models, args.seeds, args.routing_dir)
    test = E.load_split(args.data_dir, args.preds_dir, "test", args.models, args.seeds, args.routing_dir) \
        if args.split == "test" else None
    res = X.router_variants(dev, label, rconf, test=test, names=args.only)
    res["meta"] = api.run_meta(str(args.data_dir / "dev_mix.jsonl"), 2027)
    out = args.out_dir / f"router_variants_{args.split}.json"
    X.dump(out, res)
    print(f"router_variants: ghi {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
