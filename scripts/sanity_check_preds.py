"""Check prediction files (SRS FR-SM-3). Exits with 1 on errors.

    python scripts/sanity_check_preds.py results/preds/phobert_13_dev.jsonl results/preds/phobert_13_test.jsonl

The split comes from the file name (`*_dev.jsonl`, `*_test.jsonl`). Dev files also get a macro-F1 (must be ≥ 0.5);
test files are checked only for NaN, probability sums and a dominant class, without reading test labels.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

from mixlens.routing.preds import align, read_gold, read_preds
from mixlens.routing.sanity import problems


def split_of(path: pathlib.Path) -> str:
    stem = path.stem
    for s in ("dev", "test"):
        if stem.endswith("_" + s):
            return s
    raise SystemExit(f"Cannot tell the split from the file name {path.name} (expected *_dev.jsonl or *_test.jsonl)")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", type=pathlib.Path)
    ap.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("data/processed"))
    args = ap.parse_args(argv)
    bad = 0
    for f in args.files:
        preds = read_preds(f)
        if split_of(f) == "dev":
            gold = read_gold(args.data_dir / "dev.jsonl")
            ids = sorted(gold)
            errs = problems(align(ids, preds), [gold[i] for i in ids])
        else:
            errs = problems(list(preds.values()), None)
        print(f"{f.name}: {'OK' if not errs else 'ERROR'}")
        for e in errs:
            print("  - " + e)
        bad += bool(errs)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
