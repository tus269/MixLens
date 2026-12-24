"""Fine-tune a small model and write dev/test predictions (SRS FR-SM-1, FR-SM-2; plan routing-eval Task 2). Runs on a GPU.

    python scripts/train_small.py --model phobert --seed 13 --mc-dropout 20
    python scripts/train_small.py --model xlmr --seed 42 --mc-dropout 20

Trains on data/processed/train.jsonl for a fixed number of epochs (no early stopping), predicts dev and test, and
writes results/preds/{model}_{seed}_{dev,test}.jsonl (SRS §4.3). Prints macro-F1 on dev only; calls verify_test before
reading test (needs knowledge/_meta/log.md in the uploaded repo). PhoBERT needs RDRSegmenter word segmentation
(py_vncorenlp); check its licence before use (FR-SM-1) and record it in the protocol.

Exploratory (SRS FR-EX-1, plan 2026-12-09-exploratory):
    --segmenter underthesea --run-name phobert_uts   # another segmenter; underthesea (Apache-2.0) is imported lazily, only here
    --extra attack_dev=data/interim/exploratory/attack_dev.jsonl   # also predict a file (id, text) after training
Predictions are named after the run: results/preds/{run}_{seed}_{dev,test,NAME}.jsonl.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from mixlens.data.lock import TestLockError, verify_test
from mixlens.data.schema import LABELS
from mixlens.routing.metrics import macro_f1
from mixlens.routing.preds import Pred, write_preds

MODELS = {"phobert": "vinai/phobert-base", "xlmr": "FacebookAI/xlm-roberta-base"}
DEFAULT_SEGMENTER = {"phobert": "rdrsegmenter", "xlmr": "none"}


def load_split(path: pathlib.Path) -> tuple[list[str], list[str], list[int]]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    return [r["id"] for r in rows], [r["text"] for r in rows], [LABELS.index(r["label"]) for r in rows]


def make_segmenter(name: str, save_dir: str | None = None):
    if name == "none":
        return lambda texts: list(texts)
    if name == "rdrsegmenter":
        import py_vncorenlp   # on Colab/Kaggle only; check the licence first (FR-SM-1)
        seg = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=save_dir or "./vncorenlp")
        return lambda texts: [" ".join(seg.word_segment(t)) for t in texts]
    if name == "underthesea":
        # Apache-2.0 (checked 2026-12-09). Only for exploratory experiment (f), installed on Kaggle only
        from underthesea import word_tokenize
        return lambda texts: [word_tokenize(t, format="text") for t in texts]
    raise SystemExit(f"Unsupported segmenter: {name}")


def to_preds(ids, model: str, seed: int, probs, mc=None, latency_ms=None) -> list[Pred]:
    out = []
    for j, i in enumerate(ids):
        p = [float(x) for x in probs[j]]
        out.append(Pred(i, model, seed, LABELS[int(max(range(len(p)), key=p.__getitem__))], p,
                        mc_probs=None if mc is None else [[float(x) for x in row] for row in mc[j]],
                        latency_ms=None if latency_ms is None else float(latency_ms[j])))
    return out


def main(argv: list[str] | None = None, trainer=None) -> int:
    """`trainer` (for tests) replaces hf.fine_tune/hf.predict: an object with .fit(texts, labels, cfg) and .predict(texts, mc)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--seed", required=True, type=int, choices=[13, 42, 2027])
    ap.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("data/processed"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/preds"))
    ap.add_argument("--log", type=pathlib.Path, default=pathlib.Path("knowledge/_meta/log.md"))
    ap.add_argument("--access-log", type=pathlib.Path, default=pathlib.Path("results/test_access.log"))
    ap.add_argument("--mc-dropout", type=int, default=0)
    ap.add_argument("--segmenter", choices=["rdrsegmenter", "none", "underthesea"])
    ap.add_argument("--run-name", help="name in the prediction files (default = --model), for example phobert_uts")
    ap.add_argument("--extra", action="append", default=[], metavar="NAME=PATH",
                    help="also predict a jsonl file (id, text) after training; writes {run}_{seed}_{NAME}.jsonl")
    ap.add_argument("--vncorenlp-dir")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=256)
    args = ap.parse_args(argv)
    run_name = args.run_name or args.model
    extras = []
    for spec in args.extra:
        name, _, path = spec.partition("=")
        if not name or not path or name in ("train", "dev", "test") or not name.replace("_", "").isalnum():
            print(f"Stopped: --extra {spec!r} must be NAME=PATH, with NAME other than train/dev/test")
            return 2
        extras.append((name, pathlib.Path(path)))
    test_path = args.data_dir / "test.jsonl"
    try:   # check the lock before spending GPU time
        verify_test(test_path, args.log, args.access_log, purpose=f"train_small {args.model} {args.seed} predict")
    except TestLockError as e:
        print(f"Stopped: {e}")
        return 2
    seg = make_segmenter(args.segmenter or DEFAULT_SEGMENTER[args.model], args.vncorenlp_dir)
    tr_ids, tr_txt, tr_y = load_split(args.data_dir / "train.jsonl")
    if trainer is None:
        from mixlens.routing import hf
        cfg = hf.TrainConfig(MODELS[args.model], len(LABELS), args.seed, lr=args.lr, epochs=args.epochs,
                             batch_size=args.batch_size, max_len=args.max_len)
        model, tok = hf.fine_tune(cfg, seg(tr_txt), tr_y)
        run = lambda texts: hf.predict(model, tok, seg(texts), args.max_len, mc_passes=args.mc_dropout)
    else:
        trainer.fit(seg(tr_txt), tr_y)
        run = lambda texts: trainer.predict(seg(texts), args.mc_dropout)
    for split in ("dev", "test"):
        ids, txt, y = load_split(args.data_dir / f"{split}.jsonl")
        probs, mc, lat = run(txt)
        preds = to_preds(ids, run_name, args.seed, probs, mc, lat)
        out = args.out / f"{run_name}_{args.seed}_{split}.jsonl"
        write_preds(out, preds)
        if split == "dev":   # never print test metrics
            print(f"{run_name} seed {args.seed}: macro-F1 dev {macro_f1([LABELS[k] for k in y], [p.pred for p in preds]):.3f}")
        print(f"  ghi {out}")
    for name, path in extras:   # transformed texts (exploratory); no metric printed
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(x) for x in f if x.strip()]
        probs, mc, lat = run([r["text"] for r in rows])
        out = args.out / f"{run_name}_{args.seed}_{name}.jsonl"
        write_preds(out, to_preds([r["id"] for r in rows], run_name, args.seed, probs, mc, lat))
        print(f"  ghi {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
