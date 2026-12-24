"""Exploratory A, B (log 2026-12-22): router trained on the LLM's advantage, and the R-conf-LR control. Dev only.

    python scripts/exploratory/advantage_router.py

Writes results/exploratory/advantage_router_dev.json (no text).
"""
from __future__ import annotations

import argparse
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
    args = ap.parse_args(argv)
    if args.split != "dev":
        print("Stopped: this analysis runs on dev only (log 2026-12-22)")
        return 2
    try:
        _, rconf, _ = X.load_choices(args.routing_dir)
    except (X.NotAllowed, FileNotFoundError) as e:
        print(f"Stopped: {e}")
        return 2
    d = E.load_split(args.data_dir, args.preds_dir, "dev", args.models, args.seeds)
    res = F.advantage_report(d, rconf, n_boot=args.n_boot)
    res["meta"] = api.run_meta(str(args.data_dir / "dev_mix.jsonl"), 2027)
    out = args.out_dir / "advantage_router_dev.json"
    X.dump(out, res)
    line = lambda t: (f"  {t['model']} B={t['budget']}: Δ {t['delta_f1']:+.4f} "
                      f"[{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}]" + (f" p_Holm {t['p_holm']:.3f}" if "p_holm" in t else ""))
    for fam, ts in res["mix_minus_conf"].items():
        print(f"mix − conf, target {fam}:", *map(line, ts), sep="\n")
    for name in ("combination", "features"):
        print(f"{name}:", *(line(t) for t in res["decomposition"] if t["name"] == name), sep="\n")
    print(f"{res['verdict']} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
