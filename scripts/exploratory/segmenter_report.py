"""Exploratory (f): macro-F1 by CMI bin for PhoBERT with RDRSegmenter vs. another word segmenter (SRS FR-EX-1).

    # (GPU) train_small.py --model phobert --seed 13 --segmenter underthesea --run-name phobert_uts
    python scripts/exploratory/segmenter_report.py --alt phobert_uts

Reads results/preds/{base}_{seed}_{split}.jsonl and {alt}_{seed}_{split}.jsonl for the seeds that have both files.
Ghi results/exploratory/segmenter_{split}.json.
"""
from __future__ import annotations

import argparse
import sys

from mixlid import api
from mixlens.data.features import read_mix
from mixlens.routing import exploratory as X
from mixlens.routing.preds import read_gold, read_preds


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    X.common_cli(ap)
    ap.add_argument("--base", default="phobert")
    ap.add_argument("--alt", required=True)
    args = ap.parse_args(argv)
    try:
        X.guard_split(args.split, args.data_dir, args.routing_dir, args.log, args.access_log,
                      "exploratory segmenter_report")
    except X.NotAllowed as e:
        print(f"Stopped: {e}")
        return 2
    gold = read_gold(args.data_dir / f"{args.split}.jsonl")
    cmi = {i: m["cmi"] for i, m in read_mix(args.data_dir / f"{args.split}_mix.jsonl").items()}
    per_seed = {}
    for s in args.seeds:
        fb = args.preds_dir / f"{args.base}_{s}_{args.split}.jsonl"
        fa = args.preds_dir / f"{args.alt}_{s}_{args.split}.jsonl"
        if not (fb.exists() and fa.exists()):
            continue
        b = X.f1_by_bin(gold, cmi, {i: p.pred for i, p in read_preds(fb).items()})
        a = X.f1_by_bin(gold, cmi, {i: p.pred for i, p in read_preds(fa).items()})
        per_seed[str(s)] = {"base": b, "alt": a,
                            "delta": {k: None if a["f1"][k] is None or b["f1"][k] is None else a["f1"][k] - b["f1"][k]
                                      for k in b["f1"]}}
    if not per_seed:
        print(f"Stopped: no seed has predictions of both {args.base} and {args.alt} on {args.split}")
        return 2
    bins = list(next(iter(per_seed.values()))["delta"])
    res = {"status": X.STATUS, "split": args.split, "base": args.base, "alt": args.alt, "per_seed": per_seed,
           "delta_mean": {k: X._mean([v["delta"][k] for v in per_seed.values()]) for k in bins},
           "meta": api.run_meta(str(args.data_dir / f"{args.split}_mix.jsonl"), 2027)}
    out = args.out_dir / f"segmenter_{args.split}.json"
    X.dump(out, res)
    print(f"segmenter_report: {len(per_seed)} seed → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
