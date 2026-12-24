"""Exploratory F (log 2026-12-22): Qwen with a prompt that states the education label convention, and H2 with that LLM. Dev only.

    python scripts/exploratory/better_llm.py

New predictions for the education domain; the other two keep results/preds/llm_dev.jsonl.
Writes results/exploratory/better_llm_dev.json (no text).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import pathlib
import sys
from collections import Counter

from mixlid import api
from mixlens.routing import evaluate as E
from mixlens.routing import exploratory as X
from mixlens.routing import followup as F
from mixlens.routing.preds import read_preds


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    X.common_cli(ap)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--assignment", type=pathlib.Path, default=pathlib.Path("data/interim/pipeline/assignment.csv"))
    ap.add_argument("--new-preds", type=pathlib.Path, default=pathlib.Path("results/preds/llm_edu_prompt_dev.jsonl"))
    ap.add_argument("--prompt", type=pathlib.Path, default=pathlib.Path("configs/llm_prompt_education.txt"))
    ap.add_argument("--domain", default="education")
    args = ap.parse_args(argv)
    if args.split != "dev":
        print("Stopped: this analysis runs on dev only (log 2026-12-22)")
        return 2
    if not args.new_preds.exists():
        print(f"Stopped: {args.new_preds} does not exist")
        return 2
    try:
        _, rconf, _ = X.load_choices(args.routing_dir)
    except (X.NotAllowed, FileNotFoundError) as e:
        print(f"Stopped: {e}")
        return 2
    with open(args.assignment, encoding="utf-8") as f:
        dom = {r["id"]: r["domain"] for r in csv.DictReader(f)}
    d = E.load_split(args.data_dir, args.preds_dir, "dev", args.models, args.seeds)
    want = {i for i in d.ids if dom.get(i) == args.domain}
    raw = X.read_jsonl(args.new_preds)
    if {r["id"] for r in raw} != want or len(raw) != len(want):
        print(f"Stopped: {args.new_preds} has {len(raw)} rows, exactly {len(want)} {args.domain} comments are needed; rerun predict")
        return 2
    sha = hashlib.sha256(args.prompt.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    if {r["prompt_sha256"] for r in raw} != {sha}:
        print("Stopped: the predictions do not use the approved prompt")
        return 2
    preds = read_preds(args.new_preds)
    new = {p.id: p for p in (preds.values() if isinstance(preds, dict) else preds)}
    llm_new = [new.get(i, p) for i, p in zip(d.ids, d.llm)]
    res = F.better_llm_report(d, llm_new, rconf, n_boot=args.n_boot)
    res["by_domain"] = {}
    for x in sorted({dom[i] for i in d.ids}):
        k = [j for j, i in enumerate(d.ids) if dom[i] == x]
        acc = lambda ps: sum(ps[j].pred == d.gold[j] for j in k) / len(k)
        conf = lambda ps: {f"{a}->{b}": c for (a, b), c in
                           Counter((d.gold[j], ps[j].pred) for j in k if ps[j].pred != d.gold[j]).most_common()}
        res["by_domain"][x] = {"n": len(k), "acc_old": acc(d.llm), "acc_new": acc(llm_new),
                               "errors_old": conf(d.llm), "errors_new": conf(llm_new)}
    res |= {"prompt_sha256": sha, "n_unparseable": sum(r["pred"] is None for r in raw),
            "input_tokens": sum(r["input_tokens"] or 0 for r in raw),
            "output_tokens": sum(r["output_tokens"] or 0 for r in raw),
            "served": dict(Counter(f"{r.get('served_provider')}/{r.get('service_tier')}" for r in raw)),
            "meta": api.run_meta(str(args.data_dir / "dev_mix.jsonl"), 2027)}
    out = args.out_dir / "better_llm_dev.json"
    X.dump(out, res)
    ci = lambda t: f"{t['delta_f1']:+.4f} [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}]"
    v = res["llm"]
    print(f"LLM macro-F1 {v['f1_old']:.3f} → {v['f1_new']:.3f}, Δ {ci(v)}: {res['verdict_llm']}")
    for x, b in res["by_domain"].items():
        print(f"  {x} (n {b['n']}): acc {b['acc_old']:.3f} → {b['acc_new']:.3f}")
    for t, s in zip(res["features"], res["rconf_new_minus_old"]):
        f = res["f1"][t["model"]][str(t["budget"])]
        print(f"{t['model']} B={t['budget']}: R-conf {f['rconf_old']:.3f} → {f['rconf_new']:.3f} (Δ {ci(s)}); "
              f"R-full − R-conf {ci(t)} p_Holm {t['p_holm']:.3f}")
    print(f"{res['verdict_features']} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
