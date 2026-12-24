"""Exploratory (g): sensitivity of the results to LID decisions (SRS FR-EX-1 (g); plan 2026-12-09-exploratory).

Policies: tier3_en (every tier-3 token, ambiguous/context rules, is `en`), unk_vi (`unk` counts as `vi`).
(iii) H1 with unk_ratio as a control: h1.csv already has the unk_ratio column; the model is in scripts/stats.py.

    python scripts/exploratory/lid_sensitivity.py features --policy tier3_en            # dev
    python scripts/exploratory/lid_sensitivity.py run --policy tier3_en                 # routers on dev, compare APGR
    # after the final test evaluation:
    python scripts/exploratory/lid_sensitivity.py features --policy tier3_en --split test
    python scripts/exploratory/lid_sensitivity.py run --policy tier3_en --split test    # + H1/H2 inputs
    python scripts/stats.py --inputs results/exploratory/lid_tier3_en/stats_inputs --out-dir results/exploratory/lid_tier3_en/stats

Recomputed features go to data/interim/exploratory/lid_{policy}/{split}_mix.jsonl. Results go to
results/exploratory/lid_{policy}/. per_sample_test.jsonl and stats_inputs/ hold gold labels, so they are gitignored.
Router thresholds come from dev OOF scores recomputed with the new features (not from the locked thresholds.json).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

import numpy as np

from mixlid import api
from mixlens.cost import load_prices
from mixlens.data.features import read_mix, write_mix
from mixlens.routing import evaluate as E
from mixlens.routing import exploratory as X

COMPARE = ("R-full", "B7")


def _alt_mix(args, split: str) -> pathlib.Path:
    return args.interim_dir / f"lid_{args.policy}" / f"{split}_mix.jsonl"


def cmd_features(args, tag_batch_fn) -> int:
    texts = {r["id"]: r["text"] for r in X.read_jsonl(args.data_dir / f"{args.split}.jsonl")}
    new = X.policy_features(texts, tag_batch_fn, args.policy)
    out = _alt_mix(args, args.split)
    write_mix(out, new, sorted(new))
    old = read_mix(args.data_dir / f"{args.split}_mix.jsonl")
    summary = {"status": X.STATUS, "policy": args.policy, "split": args.split,
               "mean_abs_cmi_change": float(np.mean([abs(new[i]["cmi"] - old[i]["cmi"]) for i in new])),
               **X.bin_migration({i: old[i] for i in new}, new),
               "meta": api.run_meta(str(args.data_dir / f"{args.split}.jsonl"), 2027)}
    X.dump(args.out_dir / f"lid_{args.policy}" / f"features_{args.split}.json", summary)
    print(f"lid features {args.policy}/{args.split}: {len(new)} samples, {summary['n_changed_cmi']} change CMI, "
          f"{summary['n_changed_bin']} change bin → {out}")
    return 0


def _load(args, split: str) -> E.SplitData:
    d = E.load_split(args.data_dir, args.preds_dir, split, args.models, args.seeds, args.routing_dir)
    d.mix = read_mix(_alt_mix(args, split))
    return d


def _export(args, alt_dir: pathlib.Path) -> int:
    path = pathlib.Path(__file__).resolve().parents[1] / "export_stats_inputs.py"
    spec = importlib.util.spec_from_file_location("export_stats_inputs", path)
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    return ex.main(["--routing-dir", str(alt_dir), "--data-dir", str(args.data_dir), "--mix", str(_alt_mix(args, "test")),
                    "--assignment", str(args.assignment), "--kappa", str(args.kappa),
                    "--out-dir", str(alt_dir / "stats_inputs")])


def cmd_run(args) -> int:
    label, rconf_main, _ = X.load_choices(args.routing_dir)
    alt_dir = args.out_dir / f"lid_{args.policy}"
    dev = _load(args, "dev")
    st = E.fit_dev(dev, label)
    dev_res, rconf, thr = E.dev_report(dev, st)
    base = json.loads((args.routing_dir / "dev_results.json").read_text(encoding="utf-8"))["results"]
    apgr = {}
    for kn, routers in dev_res["results"].items():
        apgr[kn] = {}
        for name in (*COMPARE, st.rconf[kn.rsplit("_", 1)[0]]):
            a, b = routers[name]["apgr"], base[kn][name]["apgr"]
            apgr[kn][name] = {"main": b, "policy": a, "delta": None if a is None or b is None else a - b}
    meta = api.run_meta(str(_alt_mix(args, "dev")), 2027)
    X.dump(alt_dir / "dev_results.json", {**dev_res, "status": X.STATUS, "policy": args.policy, "meta": meta})
    X.dump(alt_dir / "dev_summary.json", {"status": X.STATUS, "policy": args.policy, "rconf": st.rconf,
                                          "rconf_same_as_main": st.rconf == rconf_main, "apgr": apgr, "meta": meta})
    print(f"lid run {args.policy}/dev: ghi {alt_dir / 'dev_summary.json'}")
    if args.split == "dev":
        return 0
    prices = load_prices(args.prices)
    if prices.c_cpu_usd_per_sample is None:
        print(f"Stopped: {args.prices} has no c_cpu_usd_per_sample")
        return 2
    test = _load(args, "test")
    res, per_sample, _ = E.test_report(dev, st, test, thr, prices)
    res.update(status=X.STATUS, policy=args.policy, meta=api.run_meta(str(_alt_mix(args, "test")), 2027))
    X.dump(alt_dir / "test_results.json", res)
    X.write_jsonl(alt_dir / "per_sample_test.jsonl", per_sample)
    print(f"lid run {args.policy}/test: ghi {alt_dir / 'test_results.json'}")
    return _export(args, alt_dir)


def main(argv: list[str] | None = None, tag_batch_fn=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["features", "run"])
    X.common_cli(ap)
    ap.add_argument("--policy", required=True, choices=[p for p in X.LID_POLICIES if p != "none"])
    ap.add_argument("--interim-dir", type=pathlib.Path, default=pathlib.Path("data/interim/exploratory"))
    ap.add_argument("--prices", type=pathlib.Path, default=pathlib.Path("configs/prices.yaml"))
    ap.add_argument("--assignment", type=pathlib.Path, default=pathlib.Path("data/interim/pipeline/assignment.csv"))
    ap.add_argument("--kappa", type=pathlib.Path, default=pathlib.Path("results/labels/kappa.json"))
    args = ap.parse_args(argv)
    try:
        X.guard_split(args.split, args.data_dir, args.routing_dir, args.log, args.access_log,
                      f"exploratory lid_sensitivity {args.cmd} {args.policy}")
        if args.cmd == "features":
            return cmd_features(args, tag_batch_fn or api.tag_batch)
        return cmd_run(args)
    except (X.NotAllowed, FileNotFoundError) as e:
        print(f"Stopped: {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
