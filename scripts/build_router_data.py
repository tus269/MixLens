"""Router data on dev with 5-fold cross-fitting (SRS FR-RT-1; plan routing-eval Task 5).

    python scripts/build_router_data.py

Reads data/processed/dev.jsonl, dev_mix.jsonl, results/preds/{model}_{seed}_dev.jsonl and llm_dev.jsonl.
Writes results/routing/router_data_dev.jsonl (no text) and router_label_choice.json. The label choice is
written with `decided: false`: a human records the decision in knowledge/_meta/log.md and sets it to true
before running evaluate_routing.py.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from mixlid import api
from mixlens.data.features import read_mix
from mixlens.routing import router_data as RD
from mixlens.routing.preds import read_gold, read_preds


def load(data_dir: pathlib.Path, preds_dir: pathlib.Path, split: str, models, seeds):
    gold = read_gold(data_dir / f"{split}.jsonl")
    ids = sorted(gold)
    small = {}
    for m in models:
        for s in seeds:
            f = preds_dir / f"{m}_{s}_{split}.jsonl"
            if not f.exists():
                raise SystemExit(f"Missing {f}")
            small[(m, s)] = list(read_preds(f).values())
    llm = list(read_preds(preds_dir / f"llm_{split}.jsonl").values())
    mix = read_mix(data_dir / f"{split}_mix.jsonl")
    return ids, [gold[i] for i in ids], small, llm, mix


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("data/processed"))
    ap.add_argument("--preds-dir", type=pathlib.Path, default=pathlib.Path("results/preds"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/routing"))
    ap.add_argument("--models", nargs="+", default=["phobert", "xlmr"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 2027])
    args = ap.parse_args(argv)
    ids, gold, small, llm, mix = load(args.data_dir, args.preds_dir, "dev", args.models, args.seeds)
    rd = RD.build(ids, gold, small, llm, mix)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "router_data_dev.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in RD.to_rows(rd):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts_a = {RD.key_name(k): int(rd.label_a[k].sum()) for k in rd.keys}
    counts_b = {RD.key_name(k): int(rd.label_b[k].sum()) for k in rd.keys}
    choice = {"label": RD.choose_label(counts_b), "rule": f"b if every (model, seed) has ≥ {RD.MIN_POSITIVES} "
              "positives under (b) on dev, otherwise a", "n_dev": len(ids), "counts_a": counts_a,
              "counts_b": counts_b, "decided": False,
              "meta": api.run_meta(str(args.data_dir / "dev_mix.jsonl"), RD.SEED)}
    (args.out_dir / "router_label_choice.json").write_text(json.dumps(choice, ensure_ascii=False, indent=2) + "\n",
                                                          encoding="utf-8", newline="\n")
    print(f"router data: {len(ids)} dev samples, 5 fold")
    for k in rd.keys:
        n = RD.key_name(k)
        print(f"  {n}: positives (a) {counts_a[n]}, positives (b) {counts_b[n]}")
    print(f"→ proposed label: ({choice['label']}). Record the decision in the log, then set decided: true.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
