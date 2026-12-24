"""Exploratory S (rule: docs/stronger-llm-rule.md): does code-mixing help routing when the LLM is stronger? Dev only.

    PYTHONPATH=src python scripts/exploratory/stronger_llm.py
    PYTHONPATH=src python scripts/exploratory/stronger_llm.py --llm-targets     # rule T (log 2026-12-25)

Needs two prediction files of the new LLM: education (education prompt) and the other two domains (registered prompt).
Writes results/exploratory/stronger_llm_dev.json or stronger_llm_targets_dev.json (no text).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import sys
from collections import Counter

from mixlid import api
from mixlens.routing import evaluate as E
from mixlens.routing import exploratory as X
from mixlens.routing import followup as F
from mixlens.routing.preds import read_preds

P = pathlib.Path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    X.common_cli(ap)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--assignment", type=P, default=P("data/interim/pipeline/assignment.csv"))
    ap.add_argument("--llm-targets", action="store_true", help="rule T: two targets that depend on the LLM")
    ap.add_argument("--edu-preds", type=P, default=P("results/preds/deepseek_v4_pro_edu_dev.jsonl"))
    ap.add_argument("--rest-preds", type=P, default=P("results/preds/deepseek_v4_pro_rest_dev.jsonl"))
    ap.add_argument("--edu-prompt", type=P, default=P("configs/llm_prompt_education.txt"))
    ap.add_argument("--rest-prompt", type=P, default=P("configs/llm_prompt.txt"))
    args = ap.parse_args(argv)
    if args.split != "dev":
        print("Stop: rule S uses dev only")
        return 2
    _, rconf, _ = X.load_choices(args.routing_dir)
    with open(args.assignment, encoding="utf-8") as f:
        dom = {r["id"]: r["domain"] for r in csv.DictReader(f)}
    d = E.load_split(args.data_dir, args.preds_dir, "dev", args.models, args.seeds)
    preds, raw = {}, []
    for path, prompt, edu in ((args.edu_preds, args.edu_prompt, True), (args.rest_preds, args.rest_prompt, False)):
        want = {i for i in d.ids if (dom[i] == "education") == edu}
        rows = X.read_jsonl(path) if path.exists() else []
        if {r["id"] for r in rows} != want or len(rows) != len(want):
            print(f"Stop: {path} has {len(rows)} rows, exactly {len(want)} comments are needed; rerun predict")
            return 2
        if {r["prompt_sha256"] for r in rows} != {hashlib.sha256(prompt.read_text(encoding="utf-8").encode("utf-8")).hexdigest()}:
            print(f"Stop: {path} does not use the prompt {prompt}")
            return 2
        got = read_preds(path)
        preds |= {p.id: p for p in (got.values() if isinstance(got, dict) else got)}
        raw += rows
    if len({r["name"] for r in raw}) != 1:
        print("Stop: the two files come from different models")
        return 2
    if args.llm_targets:
        res = F.llm_target_report(d, [preds[i] for i in d.ids], rconf, n_boot=args.n_boot)
        res |= {"model": raw[0]["name"], "meta": api.run_meta(str(args.data_dir / "dev_mix.jsonl"), 2027)}
        X.dump(args.out_dir / "stronger_llm_targets_dev.json", res)
        for c in ("main", "interact_minus_conf_len", "mix_minus_rconf"):
            for t in res[c]:
                print(c, t["target"], t["model"], t["budget"], f"{t['delta_f1']:+.4f} [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}]",
                      f"p_Holm {t['p_holm']:.3f}" if "p_holm" in t else "")
        print(json.dumps(res["f1"], indent=1))
        print(res["verdict"])
        return 0
    res = F.stronger_llm_report(d, [preds[i] for i in d.ids], dom, rconf, n_boot=args.n_boot)
    res |= {"model": raw[0]["name"], "served": dict(Counter(str(r["served_provider"]) for r in raw)),
            "input_tokens": sum(r["input_tokens"] or 0 for r in raw), "output_tokens": sum(r["output_tokens"] or 0 for r in raw),
            "meta": api.run_meta(str(args.data_dir / "dev_mix.jsonl"), 2027)}
    X.dump(args.out_dir / "stronger_llm_dev.json", res)
    print(json.dumps({k: res[k] for k in ("condition", "unparseable", "router_label", "positives_b", "f1")}, indent=1))
    print(json.dumps(res["llm"]["accuracy"]), res["llm"]["f1"])
    for c in ("main", "interact_minus_conf_len", "rfull_minus_rconf", "rconf_minus_small"):
        for t in res[c]:
            print(c, t["model"], t["budget"], f"{t['delta_f1']:+.4f} [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}]",
                  f"p_Holm {t['p_holm']:.3f}" if "p_holm" in t else "")
    print(res["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
