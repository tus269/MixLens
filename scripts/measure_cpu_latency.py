"""Measure PhoBERT's CPU latency on the first dev comments (decision R3).

Each comment runs alone (batch 1): rdrsegmenter word segmentation + tokenisation + forward pass, as a router would run it.
Uses vinai/phobert-base with an untrained 3-class head: same architecture as the fine-tuned model,
so the time is the same (fine-tuned weights were not kept from Kaggle). Reads dev only, never test.

    $env:HF_TOKEN = Read-Host "HF token"     # vinai/phobert-base is a gated repo
    $env:PYTHONPATH = "src"; python -E -P scripts/measure_cpu_latency.py --vncorenlp-dir vncorenlp

Writes results/routing/cpu_latency.json (summary). Does not edit configs/prices.yaml: fill it in by hand after checking.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import platform
import statistics
import sys
import time
from typing import Callable, Sequence

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train_small import MODELS, make_segmenter  # noqa: E402

N_LABELS = 3


def first_n_dev(data_dir: pathlib.Path, n: int) -> list[str]:
    with open(pathlib.Path(data_dir) / "dev.jsonl", encoding="utf-8") as f:
        texts = [json.loads(x)["text"] for x in f if x.strip()]
    if n > len(texts):
        raise ValueError(f"dev has only {len(texts)} comments, {n} needed")
    return texts[:n]


def measure(texts: Sequence[str], seg_one: Callable[[str], str], infer_one: Callable[[str], object],
            warmup: int = 20, clock: Callable[[], float] = time.perf_counter) -> dict:
    """Warm up on the first `warmup` comments (not counted), then time each comment: word segmentation + forward pass."""
    if not texts:
        raise ValueError("at least 1 comment is needed")
    if not 0 <= warmup <= len(texts):
        raise ValueError(f"warmup={warmup} must be in [0, {len(texts)}]")
    for t in texts[:warmup]:
        infer_one(seg_one(t))
    lat = []
    for t in texts:
        t0 = clock()
        infer_one(seg_one(t))
        lat.append((clock() - t0) * 1000)
    srt = sorted(lat)
    return {"n": len(lat), "warmup": warmup, "mean_latency_ms": statistics.fmean(lat),
            "median_latency_ms": statistics.median(lat), "p95_latency_ms": srt[min(len(srt) - 1, int(0.95 * len(srt)))],
            "latencies_ms": lat}


def hf_backend(args):
    """Return (seg_one, infer_one, env). torch/transformers are imported only here."""
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_id = MODELS["phobert"]
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=N_LABELS).eval()
    seg_batch = make_segmenter("rdrsegmenter", args.vncorenlp_dir)   # changes cwd to vncorenlp_dir

    def infer_one(text: str):
        with torch.no_grad():
            enc = tok([text], truncation=True, max_length=args.max_len, return_tensors="pt")
            return model(**enc).logits

    env = {"torch": torch.__version__, "transformers": transformers.__version__, "threads": torch.get_num_threads()}
    return (lambda t: seg_batch([t])[0]), infer_one, env


def main(argv: list[str] | None = None, backend=hf_backend) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("data/processed"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/routing/cpu_latency.json"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--vncorenlp-dir", default="vncorenlp")
    args = ap.parse_args(argv)
    # py_vncorenlp changes the working directory: resolve absolute paths first
    args.data_dir, args.out = args.data_dir.resolve(), args.out.resolve()
    args.vncorenlp_dir = str(pathlib.Path(args.vncorenlp_dir).resolve())
    texts = first_n_dev(args.data_dir, args.n)
    seg_one, infer_one, env = backend(args)
    res = measure(texts, seg_one, infer_one, warmup=args.warmup)
    res.pop("latencies_ms")
    env.update({"python": platform.python_version(), "platform": platform.platform(),
                "processor": platform.processor()})
    res.update({"model_id": MODELS["phobert"], "segmenter": "rdrsegmenter", "head": "untrained", "batch_size": 1,
                "max_len": args.max_len, "split": "dev", "selection": f"first {args.n} rows of dev.jsonl",
                "measured_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "env": env})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"PhoBERT CPU: mean {res['mean_latency_ms']:.1f} ms/comment, median {res['median_latency_ms']:.1f}, "
          f"p95 {res['p95_latency_ms']:.1f} (n={res['n']}) → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
