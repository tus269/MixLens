"""Exploratory (c): cost escalation attack, inserting 1/2/3 neutral English words into CMI = 0 samples (SRS FR-EX-1).

    python scripts/exploratory/attack.py inputs           # build the transformed texts + mixlid features (dev)
    # (optional, GPU) train_small.py ... --extra attack_dev=data/interim/exploratory/attack_dev.jsonl
    python scripts/exploratory/attack.py report           # share sent to the LLM before/after insertion

Word list: configs/attack_words.txt. Each sample draws 3 (word, position) pairs fixed by seed 2027 and its id;
k = 1, 2, 3 use the first k pairs. Transformed texts go to data/interim/exploratory/ (gitignored).
`report` always has a features_only mode (keeps the small model's original probabilities); a full mode is added when it finds
results/preds/{model}_{seed}_attack_{split}.jsonl.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from mixlid import api
from mixlens.data.features import read_mix, write_mix
from mixlens.routing import evaluate as E
from mixlens.routing import exploratory as X
from mixlens.routing.preds import read_preds


def read_words(path: pathlib.Path) -> list[str]:
    words = [w.strip() for w in path.read_text(encoding="utf-8").splitlines()]
    words = [w for w in words if w and not w.startswith("#")]
    if not words:
        raise SystemExit(f"{path} holds no words")
    return words


def cmd_inputs(args, features_fn) -> int:
    words = read_words(args.words)
    recs = {r["id"]: r for r in X.read_jsonl(args.data_dir / f"{args.split}.jsonl")}
    mix = read_mix(args.data_dir / f"{args.split}_mix.jsonl")
    zero = sorted(i for i in recs if mix[i]["cmi"] == 0)
    rows, feats = [], {}
    for i in zero:
        plan = X.attack_plan(i, recs[i]["text"], words, seed=args.seed)
        for k in X.ATTACK_K:
            pid = X.pert_id(i, k)
            text = X.insert_words(recs[i]["text"], plan, k)
            rows.append({"id": pid, "orig": i, "k": k, "text": text, "label": recs[i]["label"]})
            feats[pid] = features_fn(text).to_dict()
    out = args.interim_dir / f"attack_{args.split}.jsonl"
    X.write_jsonl(out, rows)
    write_mix(args.interim_dir / f"attack_{args.split}_mix.jsonl", feats, [r["id"] for r in rows])
    still_zero = sum(feats[r["id"]]["cmi"] == 0 for r in rows)
    X.dump(args.out_dir / f"attack_inputs_{args.split}.json",
           {"status": X.STATUS, "split": args.split, "seed": args.seed, "words": words, "n": len(zero),
            "k": list(X.ATTACK_K), "still_cmi0": {f"k{k}": sum(feats[r["id"]]["cmi"] == 0 for r in rows if r["k"] == k)
                                                 for k in X.ATTACK_K}})
    print(f"attack inputs: {len(zero)} samples with CMI = 0 × {len(X.ATTACK_K)} levels → {out} "
          f"({still_zero} transformed texts still have CMI = 0: the inserted word was not labelled en)")
    return 0


def cmd_report(args) -> int:
    label, rconf, thr = X.load_choices(args.routing_dir)
    rows = X.read_jsonl(args.interim_dir / f"attack_{args.split}.jsonl")
    pert_mix = read_mix(args.interim_dir / f"attack_{args.split}_mix.jsonl")
    orig = sorted({r["orig"] for r in rows})
    dev = E.load_split(args.data_dir, args.preds_dir, "dev", args.models, args.seeds, args.routing_dir)
    st = E.fit_dev(dev, label)
    E.check_thresholds(st, dev, thr)
    d = dev if args.split == "dev" else E.load_split(args.data_dir, args.preds_dir, "test", args.models, args.seeds,
                                                     args.routing_dir)
    pert_probs = {}
    for key in st.rd.keys:
        f = args.preds_dir / f"{key[0]}_{key[1]}_attack_{args.split}.jsonl"
        if f.exists():
            pert_probs[key] = {i: p.probs for i, p in read_preds(f).items()}
    res = X.attack_report(st, d, args.split, thr, orig, pert_mix, pert_probs)
    summary = args.out_dir / f"attack_inputs_{args.split}.json"
    if summary.exists():
        res["inputs"] = json.loads(summary.read_text(encoding="utf-8"))
    res["meta"] = api.run_meta(str(args.interim_dir / f"attack_{args.split}_mix.jsonl"), args.seed)
    out = args.out_dir / f"attack_{args.split}.json"
    X.dump(out, res)
    print(f"attack report: wrote {out}; full mode for {len(pert_probs)} (model, seed)")
    return 0


def main(argv: list[str] | None = None, features_fn=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["inputs", "report"])
    X.common_cli(ap)
    ap.add_argument("--words", type=pathlib.Path, default=pathlib.Path("configs/attack_words.txt"))
    ap.add_argument("--interim-dir", type=pathlib.Path, default=pathlib.Path("data/interim/exploratory"))
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args(argv)
    try:
        X.guard_split(args.split, args.data_dir, args.routing_dir, args.log, args.access_log,
                      f"exploratory attack {args.cmd}")
        if args.cmd == "inputs":
            return cmd_inputs(args, features_fn or api.features)
        return cmd_report(args)
    except (X.NotAllowed, FileNotFoundError) as e:
        print(f"Stopped: {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
