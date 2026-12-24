"""Routing evaluation (SRS FR-RT-3/4, FR-EV-1/2, FR-COST-1; plan routing-eval Task 9).

    python scripts/evaluate_routing.py --split dev    # OOF scores, choose R-conf, write thresholds
    python scripts/evaluate_routing.py --split test   # ONCE only, after committing the protocol and the 2 files below

--split dev ghi results/routing/dev_results.json, rconf_choice.json, thresholds.json.
--split test needs: router_label_choice.json with decided: true; committed rconf_choice.json and thresholds.json;
c_cpu in configs/prices.yaml; no test_results.json yet; a test hash that matches the log. Writes test_results.json,
per_sample_test.jsonl (no text) and results/figures/deferral_curves.pdf. No test metric is printed,
only a confirmation line.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

from mixlid import api
from mixlens.cost import load_prices
from mixlens.data.lock import TestLockError, verify_test
from mixlens.routing import evaluate as E


def _dump(path: pathlib.Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def _load(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"))


def committed(path: pathlib.Path) -> bool:
    """The file is tracked by git and has no uncommitted changes."""
    try:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], capture_output=True).returncode == 0
        clean = subprocess.run(["git", "status", "--porcelain", "--", str(path)], capture_output=True,
                               text=True).stdout.strip() == ""
        return tracked and clean
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("data/processed"))
    ap.add_argument("--preds-dir", type=pathlib.Path, default=pathlib.Path("results/preds"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/routing"))
    ap.add_argument("--figure", type=pathlib.Path, default=pathlib.Path("results/figures/deferral_curves.pdf"))
    ap.add_argument("--prices", type=pathlib.Path, default=pathlib.Path("configs/prices.yaml"))
    ap.add_argument("--log", type=pathlib.Path, default=pathlib.Path("knowledge/_meta/log.md"))
    ap.add_argument("--access-log", type=pathlib.Path, default=pathlib.Path("results/test_access.log"))
    ap.add_argument("--models", nargs="+", default=["phobert", "xlmr"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 2027])
    ap.add_argument("--allow-uncommitted", action="store_true", help="for automated tests only")
    args = ap.parse_args(argv)
    out = args.out_dir
    choice_path = out / "router_label_choice.json"
    if not choice_path.exists():
        print(f"Stopped: {choice_path} is missing (run build_router_data.py first)")
        return 2
    choice = _load(choice_path)
    dev = E.load_split(args.data_dir, args.preds_dir, "dev", args.models, args.seeds, out)

    if args.split == "dev":
        st = E.fit_dev(dev, choice["label"])
        res, rconf, thr = E.dev_report(dev, st)
        meta = api.run_meta(str(args.data_dir / "dev_mix.jsonl"), 2027)
        _dump(out / "dev_results.json", {**res, "meta": meta})
        _dump(out / "rconf_choice.json", {**rconf, "meta": meta})
        _dump(out / "thresholds.json", {**thr, "meta": meta})
        if not choice.get("decided"):
            print("Note: the router label is not decided (decided: false); decide and log it before running on test.")
        print(f"dev: R-conf = {st.rconf}; skipped {st.skipped or 'none'}; wrote {out}")
        return 0

    # ---------- test: once only ----------
    test_out = out / "test_results.json"
    rconf_path, thr_path = out / "rconf_choice.json", out / "thresholds.json"
    if test_out.exists():
        print(f"Stopped: {test_out} already exists. The test evaluation runs only once.")
        return 2
    if not choice.get("decided"):
        print("Stopped: router_label_choice.json is not decided: true (record the decision in the log first).")
        return 2
    for p in (rconf_path, thr_path):
        if not p.exists():
            print(f"Stopped: {p} is missing (run --split dev first)")
            return 2
        if not args.allow_uncommitted and not committed(p):
            print(f"Stopped: {p} is not committed. Commit it with the protocol before opening the test set.")
            return 2
    prices = load_prices(args.prices)
    if prices.c_cpu_usd_per_sample is None:
        print(f"Stopped: {args.prices} has no c_cpu_usd_per_sample (decision R3).")
        return 2
    try:
        verify_test(args.data_dir / "test.jsonl", args.log, args.access_log, purpose="final routing evaluation")
    except TestLockError as e:
        print(f"Stopped: {e}")
        return 2
    stored_thr = _load(thr_path)
    st = E.fit_dev(dev, choice["label"])
    if st.rconf != {k: v for k, v in _load(rconf_path)["rconf"].items()}:
        print("Stopped: the recomputed R-conf differs from rconf_choice.json")
        return 2
    E.check_thresholds(st, dev, stored_thr)
    test = E.load_split(args.data_dir, args.preds_dir, "test", args.models, args.seeds, out)
    res, per_sample, curves = E.test_report(dev, st, test, stored_thr, prices)
    res["meta"] = api.run_meta(str(args.data_dir / "test_mix.jsonl"), 2027)
    with (out / "per_sample_test.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in per_sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    _dump(test_out, res)
    E.plot_curves(curves, res["results"], st.rconf, args.figure)
    print(f"test: wrote {test_out}, per_sample_test.jsonl and {args.figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
