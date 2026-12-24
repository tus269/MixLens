"""CLI: python -m mixlid tag|features|eval (SRS FR-LID-8, FR-LID-9)."""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys

from mixlid import api
from mixlid.features import compute as compute_features
from mixlid.evaluate import evaluate


def _read_jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: str, rows) -> None:
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mixlid")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("tag", "features"):
        p = sub.add_parser(name)
        p.add_argument("--in", dest="inp", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--text-field", default="text")
        p.add_argument("--seed", type=int, default=2027)
    p = sub.add_parser("eval")
    p.add_argument("--gold", default="annotation/lid_gold.jsonl")
    p.add_argument("--out", default="results/lid/eval.json")
    p.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args(argv)

    tagger = api.get_tagger()
    if args.cmd in ("tag", "features"):
        rows = _read_jsonl(args.inp)
        tagged = tagger.tag_batch([r[args.text_field] for r in rows])
        out = []
        for r, tags in zip(rows, tagged):
            rec = {k: v for k, v in r.items() if k != args.text_field}
            if args.cmd == "tag":
                rec["tags"] = [dataclasses.asdict(t) for t in tags]
            else:
                rec["features"] = compute_features(tags, metrics=api._METRICS).to_dict()
            out.append(rec)
        _write_jsonl(args.out, out)
        return 0

    res = evaluate(args.gold, tagger)
    res["meta"] = api.run_meta(args.gold, args.seed)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(f"macro-F1 {res['macro_f1']:.4f} on {res['n_tokens']} tokens → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
