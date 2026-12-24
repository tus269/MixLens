"""Relabel a sample of social-media dev comments to measure label reliability (log 2026-12-24, rule O). Test is not touched.

    python scripts/relabel_sample.py make
    python scripts/relabel_sample.py score --sheet data/interim/annotation/relabel_A2.csv
make: relabel_A1.csv and relabel_A2.csv (with text, never committed, old labels hidden) and annotation/relabel_dev_ids.txt.
score: kappa against the original labels, added to results/labels/relabel_kappa.json (no text). The original labels are never changed.
"""
from __future__ import annotations

import argparse
import collections
import csv
import importlib.util
import json
import pathlib
import random
import sys

LABELS = ("negative", "neutral", "positive")
HIGH, MIN_N = 20.0, 100
_spec = importlib.util.spec_from_file_location("kappa", pathlib.Path(__file__).with_name("kappa.py"))
_kappa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kappa)


def _read_ids(path) -> list[str]:
    return [x.strip() for x in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]


def make(args) -> int:
    out = pathlib.Path(args.out_dir)
    sheets = [out / f"relabel_{a}.csv" for a in ("A1", "A2")]
    if any(p.exists() for p in sheets):
        print("Stopped: the relabelling sheets exist and are not overwritten")
        return 2
    text = {r["id"]: r["text"] for r in _kappa._read_jsonl(args.dev) if r["domain"] == "social"}
    order = random.Random(args.seed).sample(sorted(text), args.n)       # random sample in random order
    out.mkdir(parents=True, exist_ok=True)
    for p in sheets:
        with p.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "text", "label", "note"])
            w.writerows([i, text[i], "", ""] for i in order)
    with open(args.ids, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Dev social-media comments to relabel, in sheet order; seed={args.seed}. No text.\n" + "\n".join(order) + "\n")
    print(f"relabel_sample: {len(order)} of {len(text)} comments → {out}")
    return 0


def score(args) -> int:
    order = _read_ids(args.ids)
    with open(args.sheet, encoding="utf-8-sig", newline="") as f:
        new = {r["id"]: r["label"].strip().lower() for r in csv.DictReader(f)}
    if set(new) != set(order):
        raise SystemExit("Stopped: the ids of the sheet do not match the sample")
    bad = sorted({v for v in new.values() if v and v not in LABELS})
    if bad:
        raise SystemExit(f"Stopped: unknown labels {bad}")
    ids = order[:next((k for k, i in enumerate(order) if not new[i]), len(order))]
    if not ids:
        print("Stopped: the first comment of the sheet has no label")
        return 2
    gold = {r["id"]: r["label"] for r in _kappa._read_jsonl(args.dev)}
    cmi = {r["id"]: float(r["mix"]["cmi"]) for r in _kappa._read_jsonl(args.mix)}
    k = lambda xs: _kappa.kappa_ci([gold[i] for i in xs], [new[i] for i in xs], args.n_boot, args.seed)
    res = {"n_sample": len(order), "n_labelled": sum(bool(v) for v in new.values()), "enough": len(ids) >= MIN_N, "all": k(ids),
           "cmi_low": k([i for i in ids if cmi[i] <= HIGH]), "cmi_high": k([i for i in ids if cmi[i] > HIGH]),
           "confusion_original_new": {f"{a}>{b}": n for (a, b), n in sorted(collections.Counter((gold[i], new[i]) for i in ids).items())}}
    out = pathlib.Path(args.out)
    done = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    done[pathlib.Path(args.sheet).stem] = res
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(done, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    r = res["all"]
    print(f"kappa {r['kappa']:.3f} CI95 [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}], agreement {r['agreement']:.1%}, n={r['n']} → {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("--dev", default="data/processed/dev.jsonl")
    ap.add_argument("--mix", default="data/processed/dev_mix.jsonl")
    ap.add_argument("--ids", default="annotation/relabel_dev_ids.txt")
    ap.add_argument("--out-dir", default="data/interim/annotation")
    ap.add_argument("--sheet")
    ap.add_argument("--out", default="results/labels/relabel_kappa.json")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args(argv)
    if args.cmd == "score" and not args.sheet:
        ap.error("score needs --sheet")
    return make(args) if args.cmd == "make" else score(args)


if __name__ == "__main__":
    raise SystemExit(main())
