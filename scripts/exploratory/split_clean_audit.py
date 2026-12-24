"""Exploratory M1–M4 (dev) and N1–N2 (test, post hoc, run once), log 2026-12-24: identifier without dev/test, rescues and harms, signed target.

    python scripts/train_charngram.py --corpus data/processed/train.jsonl --out models/charngram_clean.joblib --seed 2027
    MIXLID_CHARNGRAM=models/charngram_clean.joblib python scripts/exploratory/split_clean_audit.py

The recomputed dev features go to data/interim/exploratory/lid_clean/dev_mix.jsonl; `--clean-mix` reads an existing file instead.
Writes results/exploratory/split_clean_{split}.json (no text).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys

from mixlid import api
from mixlid.evaluate import _macro_f1
from mixlid.features import compute
from mixlid.normalize import nfc
from mixlid.types import TokenTag
from mixlens.cost import load_prices
from mixlens.data.features import read_mix, write_mix
from mixlens.routing import evaluate as E
from mixlens.routing import exploratory as X
from mixlens.routing import followup as F


def _gold_mix(rows: list[dict]) -> dict[str, dict]:
    return {r["id"]: compute([TokenTag(t["text"], t["start"], t["end"], t["lang"], "fallback") for t in r["tokens"]]).to_dict()
            for r in rows}


def _token_f1(rows: list[dict], tagger) -> float:
    gold, pred = [], []
    for r, tags in zip(rows, tagger.tag_batch([nfc(r["text"]) for r in rows])):
        by = {(t.start, t.end): t.lang for t in tags}
        gold += [t["lang"] for t in r["tokens"]]
        pred += [by.get((t["start"], t["end"]), "_none") for t in r["tokens"]]
    return _macro_f1(gold, pred)


def _run_test(args, rconf, dom) -> int:
    out = args.out_dir / "split_clean_test.json"
    if out.exists():
        raise SystemExit(f"Stopped: {out} exists; the post-hoc analysis on test runs only once (log 2026-12-24)")
    if not (args.clean_mix and args.clean_mix_test) and "clean" not in (os.environ.get(api.ENV_CHARNGRAM) or ""):
        print(f"Stopped: {api.ENV_CHARNGRAM} must point to the n-gram model trained on the train split only")
        return 2
    try:
        X.guard_split("test", args.data_dir, args.routing_dir, args.log, args.access_log, "exploratory split_clean_audit (post-hoc)")
    except X.NotAllowed as e:
        print(f"Stopped: {e}")
        return 2
    dev, test = (E.load_split(args.data_dir, args.preds_dir, s, args.models, args.seeds) for s in ("dev", "test"))
    if args.clean_mix and args.clean_mix_test:
        clean = {"dev": read_mix(args.clean_mix), "test": read_mix(args.clean_mix_test)}
    else:
        tagger, clean = api.default_tagger(require_charngram=True), {}
        for s in ("dev", "test"):
            texts = {r["id"]: r["text"] for r in X.read_jsonl(args.data_dir / f"{s}.jsonl")}
            clean[s] = X.policy_features(texts, tagger.tag_batch, "none")
            write_mix(args.interim.with_name(f"{s}_mix.jsonl"), clean[s], sorted(clean[s]))
    stored = json.loads((args.routing_dir / "test_results.json").read_text(encoding="utf-8"))["results"]
    try:
        rh = F.rescue_harm_test_report(dev, test, dom, rconf, stored)
        m = F.matched_test_report(F._with_mix(dev, clean["dev"]), F._with_mix(test, clean["test"]), rconf, stored,
                                  n_boot=args.n_boot, check=("rconf",))
    except ValueError as e:
        print(f"Stopped: test_results.json was not reproduced: {e}")
        return 2
    adds = any(t["delta_f1"] > 0 and t["p_holm"] < F.ALPHA for t in m["mixing_given_length"])
    res = {"status": X.STATUS, "split": "test", "post_hoc": True, "n": m["n"], "n_boot": m["n_boot"], "seed": m["seed"],
           "migration": X.bin_migration({i: test.mix[i] for i in test.ids}, clean["test"]),
           **{k: m[k] for k in ("f1", "rate", "mixing_given_length", "mixing_given_length_exact", "rfull_minus_rconf")},
           "verdict_clean": "does not persist" if adds else "the test result persists", "rescue_harm": rh,
           "meta": api.run_meta(str(args.data_dir / "test_mix.jsonl"), 2027)}
    X.dump(out, res)
    print(res["verdict_clean"], "→", out)
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    X.common_cli(ap)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--prices", type=pathlib.Path, default=pathlib.Path("configs/prices.yaml"))
    ap.add_argument("--assignment", type=pathlib.Path, default=pathlib.Path("data/interim/pipeline/assignment.csv"))
    ap.add_argument("--gold", type=pathlib.Path, default=pathlib.Path("annotation/lid_gold.jsonl"))
    ap.add_argument("--clean-mix", type=pathlib.Path)
    ap.add_argument("--clean-mix-test", type=pathlib.Path)
    ap.add_argument("--interim", type=pathlib.Path, default=pathlib.Path("data/interim/exploratory/lid_clean/dev_mix.jsonl"))
    args = ap.parse_args(argv)
    try:
        _, rconf, _ = X.load_choices(args.routing_dir)
    except (X.NotAllowed, FileNotFoundError) as e:
        print(f"Stopped: {e}")
        return 2
    with open(args.assignment, encoding="utf-8") as f:
        dom = {r["id"]: r["domain"] for r in csv.DictReader(f)}
    if args.split == "test":
        return _run_test(args, rconf, dom)
    d = E.load_split(args.data_dir, args.preds_dir, "dev", args.models, args.seeds)
    tagger = None
    if args.clean_mix:
        clean = read_mix(args.clean_mix)
    else:
        tagger = api.default_tagger(require_charngram=True)
        texts = {r["id"]: r["text"] for r in X.read_jsonl(args.data_dir / "dev.jsonl")}
        clean = X.policy_features(texts, tagger.tag_batch, "none")
        write_mix(args.interim, clean, sorted(clean))
    pr = load_prices(args.prices)
    m = F.matched_report(F._with_mix(d, clean), dom, rconf, (pr.llm_in_usd_per_mtok, pr.llm_out_usd_per_mtok), n_boot=args.n_boot)
    ts = m["mixing_given_length"]
    adds = any(t["delta_f1"] > 0 and t["p_holm"] < F.ALPHA for t in ts)
    res = {"status": X.STATUS, "split": "dev", "migration": X.bin_migration({i: d.mix[i] for i in d.ids}, clean),
           "mixing_given_length_clean": ts, "f1_clean": m["f1"], "sent_overlap": F.sent_overlap(d, clean, rconf),
           "verdict_clean": "does not persist" if adds else "the dev result persists",
           "rescue_harm": F.rescue_harm_report(d, dom, rconf, n_boot=args.n_boot)}
    if args.gold.exists():
        ids = set(d.ids)
        rows = [r for r in X.read_jsonl(args.gold) if r["id"] in ids]
        res["gold_tags"] = F.gold_tag_decisions(d, _gold_mix(rows), rconf)
        if tagger is not None:
            res["token_f1_clean_dev_gold"] = {"n": len(rows), "n_tokens": sum(len(r["tokens"]) for r in rows), "macro_f1": _token_f1(rows, tagger)}
    res["meta"] = api.run_meta(str(args.data_dir / "dev_mix.jsonl"), 2027)
    X.dump(args.out_dir / "split_clean_dev.json", res)
    print(res["verdict_clean"], "|", res["rescue_harm"]["verdict_signed"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
