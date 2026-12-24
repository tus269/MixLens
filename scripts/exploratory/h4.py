"""Exploratory (d), H4: normalisers N1/N2 and replacement of English tokens (N3) on the CMI > 20 group (SRS FR-EX-1).

    python scripts/exploratory/h4.py vocab --vocab-splits train dev   # table of en tokens (word, count, vi) → configs/h4_en_vi.tsv
    python scripts/exploratory/h4.py inputs --map configs/h4_en_vi.tsv [--normalizer N1=module:function ...]
    # (GPU) train_small.py ... --extra h4_dev=data/interim/exploratory/h4_dev.jsonl
    python scripts/exploratory/h4.py report    # small-model F1 by condition, gap to the low-CMI group

N0 is the original text. N1/N2 are external normalisers (VietNormalizer, nom-vn), imported lazily; check their licences first.
Transformed texts go to data/interim/exploratory/ (gitignored). H4 is descriptive only, not a test.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

from mixlid import api
from mixlens.data.features import read_mix
from mixlens.routing import exploratory as X
from mixlens.routing.preds import read_gold, read_preds


def _high(args, split: str | None = None) -> tuple[dict, list[str]]:
    split = split or args.split
    recs = {r["id"]: r for r in X.read_jsonl(args.data_dir / f"{split}.jsonl")}
    mix = read_mix(args.data_dir / f"{split}_mix.jsonl")
    return recs, sorted(i for i in recs if mix[i]["cmi"] > args.min_cmi)


def load_map(path: pathlib.Path) -> dict[str, str]:
    with open(path, encoding="utf-8") as f:
        return {r["word"].strip().lower(): r["vi"].strip() for r in csv.DictReader(f, delimiter="\t")
                if (r.get("vi") or "").strip()}


def cmd_vocab(args, tag_fn) -> int:
    splits = args.vocab_splits or [args.split]
    texts = []
    for sp in splits:
        recs, high = _high(args, sp)
        texts += [recs[i]["text"] for i in high]
    high = texts
    c = X.en_vocab(texts, tag_fn)
    out = args.interim_dir / f"h4_en_vocab_{'+'.join(splits)}.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["word", "count", "vi"])
        for word, n in sorted(c.items(), key=lambda t: (-t[1], t[0])):
            w.writerow([word, n, ""])
    print(f"h4 vocab: {len(high)} samples with CMI > {args.min_cmi}, {len(c)} distinct en words, {sum(c.values())} occurrences → {out}")
    return 0


def cmd_inputs(args, tag_fn) -> int:
    recs, high = _high(args)
    norms = {}
    for spec in args.normalizer or []:
        name, fn = spec.split("=", 1)
        if name in ("N0", "N3"):
            raise SystemExit(f"{name} is a reserved name")
        norms[name] = X.load_callable(fn)
    mapping = load_map(args.map) if args.map else None
    rows, n_en, n_rep = [], 0, 0
    for i in high:
        t = recs[i]["text"]
        conds = {"N0": t}
        for name, fn in norms.items():
            conds[name] = str(fn(t))
        if mapping is not None:
            conds["N3"], a, b = X.replace_en(t, tag_fn(t), mapping)
            n_en, n_rep = n_en + a, n_rep + b
        for c in sorted(conds):
            rows.append({"id": f"{i}#{c}", "orig": i, "cond": c, "text": conds[c], "label": recs[i]["label"]})
    out = args.interim_dir / f"h4_{args.split}.jsonl"
    X.write_jsonl(out, rows)
    summary = {"status": X.STATUS, "split": args.split, "min_cmi": args.min_cmi, "n_high": len(high),
               "conditions": sorted({r["cond"] for r in rows}), "normalizers": args.normalizer or [],
               "map": str(args.map) if args.map else None, "n3_en_tokens": n_en, "n3_replaced": n_rep,
               "n3_coverage": n_rep / n_en if n_en else None}
    X.dump(args.out_dir / f"h4_inputs_{args.split}.json", summary)
    print(f"h4 inputs: {len(high)} samples × {len(summary['conditions'])} conditions → {out}; "
          f"N3 thay {n_rep}/{n_en} token en")
    return 0


def cmd_report(args) -> int:
    rows = X.read_jsonl(args.interim_dir / f"h4_{args.split}.jsonl")
    conds = sorted({r["cond"] for r in rows})
    gold = read_gold(args.data_dir / f"{args.split}.jsonl")
    mix = read_mix(args.data_dir / f"{args.split}_mix.jsonl")
    high = sorted({r["orig"] for r in rows})
    low = sorted(i for i in gold if mix[i]["cmi"] <= args.min_cmi)
    base, cond = {}, {}
    for m in args.models:
        for s in args.seeds:
            f = args.preds_dir / f"{m}_{s}_h4_{args.split}.jsonl"
            if not f.exists():
                continue
            kn = f"{m}_{s}"
            base[kn] = {i: p.pred for i, p in read_preds(args.preds_dir / f"{m}_{s}_{args.split}.jsonl").items()}
            cond[kn] = {i: p.pred for i, p in read_preds(f).items()}
    if not cond:
        print(f"Stopped: no predictions results/preds/*_h4_{args.split}.jsonl (run train_small.py --extra)")
        return 2
    llm = {i: p.pred for i, p in read_preds(args.preds_dir / f"llm_{args.split}.jsonl").items()}
    res = X.h4_report(gold, high, low, base, cond, llm, conds)
    res["min_cmi"] = args.min_cmi
    inputs = args.out_dir / f"h4_inputs_{args.split}.json"
    if inputs.exists():
        res["inputs"] = json.loads(inputs.read_text(encoding="utf-8"))
    res["meta"] = api.run_meta(str(args.data_dir / f"{args.split}_mix.jsonl"), 2027)
    out = args.out_dir / f"h4_{args.split}.json"
    X.dump(out, res)
    print(f"h4 report: wrote {out} ({len(cond)} model × seed)")
    return 0


def main(argv: list[str] | None = None, tag_fn=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["vocab", "inputs", "report"])
    X.common_cli(ap)
    ap.add_argument("--interim-dir", type=pathlib.Path, default=pathlib.Path("data/interim/exploratory"))
    ap.add_argument("--min-cmi", type=float, default=20.0)
    ap.add_argument("--map", type=pathlib.Path, help="table word<TAB>count<TAB>vi for N3")
    ap.add_argument("--normalizer", action="append", help="NAME=module:function, for example N1=vietnormalizer:normalize")
    ap.add_argument("--vocab-splits", nargs="+", choices=["train", "dev"],
                    help="vocab: count on these splits (decision B3: train dev); never test")
    args = ap.parse_args(argv)
    try:
        X.guard_split(args.split, args.data_dir, args.routing_dir, args.log, args.access_log,
                      f"exploratory h4 {args.cmd}")
        if args.cmd == "vocab":
            return cmd_vocab(args, tag_fn or api.tag)
        if args.cmd == "inputs":
            return cmd_inputs(args, tag_fn or api.tag)
        return cmd_report(args)
    except (X.NotAllowed, FileNotFoundError) as e:
        print(f"Stopped: {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
