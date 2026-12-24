"""Check sample for LLM labels (SRS FR-DATA-7): 200 random + 100 with CMI > 20 from the LLM-labelled training data.

50 samples (25 per group) are marked for the second annotation. The sheet hides the LLM label to avoid anchoring.

    python scripts/sample_for_check.py
Output: data/interim/annotation/check_A1.csv, check_A2.csv (with text, not committed) and
annotation/check_ids.txt (id, group, a2; no text). Once labelled:
    python scripts/prepare_data.py collect-sentiment --sheet data/interim/annotation/check_A1.csv \\
        --annotator A1 --gold annotation/sentiment_check.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import random
import sys

HIGH = 20.0


def draw(ids: list[str], high: set[str], n_random: int, n_high: int, n_a2_random: int, n_a2_high: int,
         seed: int) -> dict[str, dict]:
    rng = random.Random(seed)
    ids = sorted(ids)
    rnd = rng.sample(ids, min(n_random, len(ids)))
    rest_high = sorted(set(high) & set(ids) - set(rnd))
    hi = rng.sample(rest_high, min(n_high, len(rest_high)))
    a2 = set(rng.sample(sorted(rnd), min(n_a2_random, len(rnd)))) | set(rng.sample(sorted(hi), min(n_a2_high, len(hi))))
    out = {i: {"group": "random", "a2": i in a2} for i in rnd}
    out.update({i: {"group": "high", "a2": i in a2} for i in hi})
    return out


def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _sheet(path: pathlib.Path, ids: list[str], text: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "label", "note"])
        w.writeheader()
        for i in ids:
            w.writerow({"id": i, "text": text[i], "label": "", "note": ""})


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", default="data/interim/pipeline")
    ap.add_argument("--llm", default="results/llm_labels/train.jsonl")
    ap.add_argument("--out-dir", default="data/interim/annotation")
    ap.add_argument("--ids-out", default="annotation/check_ids.txt")
    ap.add_argument("--n-random", type=int, default=200)
    ap.add_argument("--n-high", type=int, default=100)
    ap.add_argument("--n-a2", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args(argv)
    work = pathlib.Path(args.work)
    text = {r["id"]: r["text"] for r in _read_jsonl(work / "pool.jsonl")}
    cmi = {r["id"]: float(r["mix"]["cmi"]) for r in _read_jsonl(work / "pool_mix.jsonl")}
    with open(work / "assignment.csv", encoding="utf-8") as f:
        train = {r["id"] for r in csv.DictReader(f) if r["split"] == "train"}
    labelled = sorted({r["id"] for r in _read_jsonl(args.llm) if int(r.get("run", 1)) == 1 and r.get("label")} & train)
    high = {i for i in labelled if cmi[i] > HIGH}
    g = draw(labelled, high, args.n_random, args.n_high, args.n_a2 // 2, args.n_a2 - args.n_a2 // 2, args.seed)
    order = sorted(g)
    random.Random(args.seed + 1).shuffle(order)      # mix the two groups so that the annotator does not know the group
    out = pathlib.Path(args.out_dir)
    _sheet(out / "check_A1.csv", order, text)
    _sheet(out / "check_A2.csv", [i for i in order if g[i]["a2"]], text)
    ids_out = pathlib.Path(args.ids_out)
    ids_out.parent.mkdir(parents=True, exist_ok=True)
    with ids_out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Check sample for LLM labels (FR-DATA-7), seed={args.seed}. No text.\n")
        f.write("id\tgroup\ta2\n")
        for i in sorted(g):
            f.write(f"{i}\t{g[i]['group']}\t{int(g[i]['a2'])}\n")
    n_hi = sum(v["group"] == "high" for v in g.values())
    print(f"sample_for_check: {len(g) - n_hi} random + {n_hi} CMI > 20, {sum(v['a2'] for v in g.values())} for A2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
