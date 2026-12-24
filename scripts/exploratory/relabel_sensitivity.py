"""Exploratory O, sensitivity part (log 2026-12-24): matched routers on dev when the relabelled comments take their new labels. Test is not touched.

    PYTHONPATH=src python scripts/exploratory/relabel_sensitivity.py --sheet data/interim/annotation/relabel_A1.csv

The features are those of M1 (language identifier without dev or test text). With the original labels the result must equal split_clean_dev.json.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import pathlib
import sys

import numpy as np

from mixlens.cost import load_prices
from mixlens.data.features import read_mix
from mixlens.routing import evaluate as E
from mixlens.routing import exploratory as X
from mixlens.routing import followup as F

SEED = 2027


def with_labels(d: E.SplitData, new: dict[str, str]) -> E.SplitData:
    if set(new) - set(d.ids):
        raise SystemExit("Stop: some relabelled ids are not in dev")
    return dataclasses.replace(d, gold=[new.get(i, g) for i, g in zip(d.ids, d.gold)])


def accuracy(d: E.SplitData, ids, n_boot: int = 1000) -> dict:
    """Accuracy of the LLM and of each small model (seed mean) on `ids`; differences with 95% intervals."""
    at = [d.ids.index(i) for i in ids]
    ok = lambda preds: np.asarray([preds[j].pred == d.gold[j] for j in at], float)
    draws = np.random.default_rng(SEED).integers(0, len(at), (n_boot, len(at)))
    llm, out = ok(d.llm), {"n": len(at), "small": {}, "llm_minus_small": {}}
    for m in sorted({k[0] for k in d.small}):
        s = np.mean([ok(p) for k, p in d.small.items() if k[0] == m], axis=0)
        out["small"][m] = float(s.mean())
        out["llm_minus_small"][m] = {"diff": float((llm - s).mean()), "ci95": F._ci((llm - s)[draws].mean(1))}
    return out | {"llm": float(llm.mean())}


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    X.common_cli(ap)
    ap.add_argument("--sheet", type=pathlib.Path, required=True)
    ap.add_argument("--clean-mix", type=pathlib.Path, default=pathlib.Path("data/interim/exploratory/lid_clean/dev_mix.jsonl"))
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)
    if args.split != "dev":
        print("Stop: rule O uses dev only")
        return 2
    _, rconf, _ = X.load_choices(args.routing_dir)
    with open(args.sheet, encoding="utf-8-sig", newline="") as f:
        new = {r["id"]: r["label"].strip().lower() for r in csv.DictReader(f)}
    if not all(new.values()):
        raise SystemExit("Stop: the sheet still has unlabelled comments")
    with open("data/interim/pipeline/assignment.csv", encoding="utf-8") as f:
        dom = {r["id"]: r["domain"] for r in csv.DictReader(f)}
    pr = load_prices("configs/prices.yaml")
    d = F._with_mix(E.load_split(args.data_dir, args.preds_dir, "dev", args.models, args.seeds), read_mix(args.clean_mix))
    res = {"status": X.STATUS, "split": "dev", "n": len(d.ids), "n_relabelled": len(new),
           "n_changed": sum(new[i] != g for i, g in zip(d.ids, d.gold) if i in new)}
    for name, x in (("original", d), ("relabelled", with_labels(d, new))):
        m = F.matched_report(x, dom, rconf, (pr.llm_in_usd_per_mtok, pr.llm_out_usd_per_mtok), n_boot=args.n_boot)
        res[name] = {"mixing_given_length": m["mixing_given_length"], "rconf_minus_small": m["rconf_minus_small"],
                     "verdict": m["verdict"], "accuracy": accuracy(x, sorted(new), args.n_boot)}
    stored = json.loads((args.out_dir / "split_clean_dev.json").read_text(encoding="utf-8"))["mixing_given_length_clean"]
    if not np.allclose([t["delta_f1"] for t in stored], [t["delta_f1"] for t in res["original"]["mixing_given_length"]]):
        raise SystemExit("Stop: the original labels do not reproduce M1 (split_clean_dev.json)")
    X.dump(args.out_dir / f"relabel_sensitivity_{args.sheet.stem.split('_')[-1]}_dev.json", res)
    print("labels changed", res["n_changed"], "/", len(new))
    for name in ("original", "relabelled"):
        print(name, res[name]["verdict"], json.dumps(res[name]["accuracy"]))
        for k in ("mixing_given_length", "rconf_minus_small"):
            for t in res[name][k]:
                print("  ", k, t["model"], t["budget"], f"{t['delta_f1']:+.4f} [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}]",
                      f"p_Holm {t['p_holm']:.3f}" if "p_holm" in t else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
