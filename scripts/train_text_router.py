"""B6: router learned from the text, 5-fold cross-fitting on dev (SRS FR-RT-2; plan routing-eval Task 7). Runs on a GPU.

    python scripts/train_text_router.py --key phobert_13

Folds and router labels come from results/routing/router_data_dev.jsonl and router_label_choice.json (must be
decided: true). For each fold k: fine-tune XLM-R-base (decision R4) on the other 4 folds, score fold k
(out-of-fold) and score test; the test score is the mean over 5 folds. Writes results/routing/b6_scores_{key}.jsonl
(id, split, score). Prints no metric; test is read after verify_test.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

from mixlens.data.lock import TestLockError, verify_test

R4 = {"model_name": "FacebookAI/xlm-roberta-base", "lr": 2e-5, "epochs": 3, "max_len": 256, "seed": 2027}


def _jsonl(path: pathlib.Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def main(argv: list[str] | None = None, trainer=None) -> int:
    """`trainer` (for tests): an object with .fit(texts, labels) and .predict(texts) -> scores (probability of class 1)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--key", required=True, help="e.g. phobert_13: router label of this (model, seed)")
    ap.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("data/processed"))
    ap.add_argument("--routing-dir", type=pathlib.Path, default=pathlib.Path("results/routing"))
    ap.add_argument("--log", type=pathlib.Path, default=pathlib.Path("knowledge/_meta/log.md"))
    ap.add_argument("--access-log", type=pathlib.Path, default=pathlib.Path("results/test_access.log"))
    args = ap.parse_args(argv)
    choice = json.loads((args.routing_dir / "router_label_choice.json").read_text(encoding="utf-8"))
    if not choice.get("decided"):
        print("Stopped: the router label is not decided (router_label_choice.json decided: false)")
        return 2
    try:
        verify_test(args.data_dir / "test.jsonl", args.log, args.access_log, purpose=f"train_text_router {args.key}")
    except TestLockError as e:
        print(f"Stopped: {e}")
        return 2
    rd = {r["id"]: r for r in _jsonl(args.routing_dir / "router_data_dev.jsonl")}
    col = f"{args.key}.label_{choice['label']}"
    dev = [r for r in _jsonl(args.data_dir / "dev.jsonl") if r["id"] in rd]
    test = _jsonl(args.data_dir / "test.jsonl")
    if trainer is None:
        from mixlens.routing import hf

        class _HF:
            def fit(self, texts, labels):
                cfg = hf.TrainConfig(R4["model_name"], 2, R4["seed"], lr=R4["lr"], epochs=R4["epochs"],
                                     max_len=R4["max_len"])
                self.model, self.tok = hf.fine_tune(cfg, texts, labels)

            def predict(self, texts):
                return hf.predict(self.model, self.tok, texts, R4["max_len"])[0][:, 1]
        trainer = _HF()
    oof = {}
    test_scores = []
    for k in sorted({rd[r["id"]]["fold"] for r in dev}):
        tr = [r for r in dev if rd[r["id"]]["fold"] != k]
        te = [r for r in dev if rd[r["id"]]["fold"] == k]
        trainer.fit([r["text"] for r in tr], [int(rd[r["id"]][col]) for r in tr])
        oof.update(zip([r["id"] for r in te], map(float, trainer.predict([r["text"] for r in te]))))
        test_scores.append(np.asarray(trainer.predict([r["text"] for r in test]), dtype=float))
        print(f"  fold {k}: train {len(tr)}, scored {len(te)} dev and {len(test)} test samples")
    mean_test = np.mean(test_scores, axis=0)
    out = args.routing_dir / f"b6_scores_{args.key}.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for i in sorted(oof):
            f.write(json.dumps({"id": i, "split": "dev", "score": oof[i]}) + "\n")
        for r, s in zip(test, mean_test):
            f.write(json.dumps({"id": r["id"], "split": "test", "score": float(s)}) + "\n")
    print(f"B6 {args.key}: wrote {out} (label {col})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
