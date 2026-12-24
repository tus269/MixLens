"""Exploratory: is the small model's confidence still reliable on heavily mixed comments (log 2026-12-20).

    python scripts/exploratory/confidence_by_cmi.py                 # dev, from router_data_dev.jsonl
    python scripts/exploratory/confidence_by_cmi.py --split test    # post hoc, only after the final evaluation

Dev reads results/routing/router_data_dev.jsonl (no text). Test (post hoc, log 2026-12-20) builds the same columns
from the test predictions, after guard_split (needs test_results.json, a matching test hash, writes the access log). By CMI bin
(CMI_BINS, ≤ 20, > 20): error rate, LLM accuracy, LLM rescue rate, AUC of −p_max for errors; AUC of each mixlid feature;
out-of-fold AUC of a logistic regression on confidence only vs. confidence + mixlid. Writes results/exploratory/confidence_by_cmi_dev.json.
Explains why R-full does not beat R-conf; not a hypothesis test.
"""
from __future__ import annotations

import argparse
import sys

from mixlid import api
from mixlens.routing import evaluate as E
from mixlens.routing import exploratory as X
from mixlens.routing import router_data as RD


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    X.common_cli(ap)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)
    try:
        X.guard_split(args.split, args.data_dir, args.routing_dir, args.log, args.access_log,
                      "exploratory confidence_by_cmi (post-hoc)")
    except X.NotAllowed as e:
        print(f"Stopped: {e}")
        return 2
    if args.split == "dev":
        src = args.routing_dir / "router_data_dev.jsonl"
        rows = X.read_jsonl(src)
    else:
        d = E.load_split(args.data_dir, args.preds_dir, "test", args.models, args.seeds)
        rows = RD.to_rows(RD.build(d.ids, d.gold, d.small, d.llm, d.mix))
        src = args.data_dir / "test_mix.jsonl"
    keys = [f"{m}_{s}" for m in args.models for s in args.seeds if f"{m}_{s}.label_a" in rows[0]]
    if not keys:
        print(f"Stopped: no key of {args.models} × {args.seeds} in {src}")
        return 2
    res = X.confidence_by_cmi(rows, keys, n_boot=args.n_boot) | {
        "split": args.split, "post_hoc": args.split == "test", "meta": api.run_meta(str(src), 2027)}
    out = args.out_dir / f"confidence_by_cmi_{args.split}.json"
    X.dump(out, res)
    for m, v in res["model_mean"].items():
        g = v["groups"]
        print(f"{m}: sai ≤20 {g['le20']['error_rate']:.3f} / >20 {g['gt20']['error_rate']:.3f}; "
              f"AUC p_max ≤20 {g['le20']['auc_pmax']:.3f} / >20 {g['gt20']['auc_pmax']:.3f}; "
              f"ΔAUC {v['delta_auc']['estimate']:.3f} CI95 {[round(x, 3) for x in v['delta_auc']['ci95']]}; "
              f"ECE ≤20 {g['le20']['ece']:.3f} / >20 {g['gt20']['ece']:.3f}")
    print(f"confidence_by_cmi: {len(keys)} keys → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
