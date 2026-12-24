"""Label sentiment with an LLM for the self-collected training data (SRS FR-LLM-1; plan data-pipeline Task 10).

    # Batched vs. per-sample check on 200 original dev samples (only samples in our train/dev, never test)
    python scripts/run_llm.py batch-check --model qwen3.6-27b

    # Label train (self_collected samples in the train split); resumes by (id, run)
    python scripts/run_llm.py label --split train --model qwen3.6-27b --batch-size 20

    # Predictions on dev/test for routing (plan routing-eval Task 4): always one sample per call
    python scripts/run_llm.py predict --split dev --model qwen3.6-27b
    python scripts/run_llm.py predict --split test --model qwen3.6-27b   # checks the test hash first

`label` accepts only --split train. The key is read only from OPENROUTER_API_KEY. Result files hold no sample text.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import pathlib
import random
import re
import sys
import time
from typing import Callable

_HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("compare_llms", _HERE / "compare_llms.py")
cl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cl)

LABELS = cl.LABELS
_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)
DEV_ORIGIN_PREFIXES = ("vsfc-validation-", "visfd-Dev-")
BATCH_F1_TOLERANCE = 0.03


def parse_batch(text: str, k: int) -> list[str] | None:
    m = _ARRAY_RE.search(text or "")
    if not m:
        return None
    try:
        arr = json.loads(m.group())
    except json.JSONDecodeError:
        return None
    if not isinstance(arr, list) or len(arr) != k:
        return None
    out = []
    for idx, el in enumerate(arr):
        if not isinstance(el, dict) or el.get("i") != idx + 1:
            return None
        lab = str(el.get("label", "")).strip().lower()
        if lab not in LABELS:
            return None
        out.append(lab)
    return out


def batch_message(texts: list[str]) -> str:
    return "\n".join(f"{i + 1}. {' '.join(t.split())}" for i, t in enumerate(texts))


def _read_jsonl(path: pathlib.Path) -> list[dict]:
    if not pathlib.Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _candidate(name: str, path: pathlib.Path) -> dict:
    cands = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))["candidates"]
    for c in cands:
        if c["name"] == name:
            return c
    raise SystemExit(f"No model {name!r} in {path}")


class Labeller:
    def __init__(self, cand: dict, prompt: str, suffix: str, api_key: str, post: Callable, sleep: Callable):
        self.cand, self.api_key, self.post, self.sleep = cand, api_key, post, sleep
        self.system, self.system_batch = prompt, prompt + suffix
        self.prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        self.batch_sha = hashlib.sha256(self.system_batch.encode("utf-8")).hexdigest()

    def _base(self, out: dict) -> dict:
        return {"name": self.cand["name"], "model": self.cand["model"],
                "input_tokens": out["input_tokens"], "output_tokens": out["output_tokens"],
                "served_provider": out.get("served_provider"), "service_tier": out.get("service_tier"),
                "latency_ms": round(1000 * out.get("latency_s", 0.0), 1),
                "params": cl._params(self.cand)}

    def single(self, sid: str, text: str) -> dict:
        out = cl.call_openrouter(cl.build_request(self.cand, self.system, text), self.api_key,
                                 post=self.post, sleep=self.sleep)
        return {"id": sid, "label": cl.parse_label(out["text"]), "output": out["text"][:200], "batch_size": 1,
                "batch_id": None, "prompt_sha256": self.prompt_sha, **self._base(out)}

    def batch(self, items: list[tuple[str, str]]) -> list[dict]:
        if len(items) == 1:
            return [self.single(*items[0])]
        cand = {**self.cand, "max_tokens": max(int(self.cand.get("max_tokens", 256)), 40 * len(items))}
        out = cl.call_openrouter(cl.build_request(cand, self.system_batch, batch_message([t for _, t in items])),
                                 self.api_key, post=self.post, sleep=self.sleep)
        labels = parse_batch(out["text"], len(items))
        if labels is None:
            return [self.single(*it) for it in items]   # broken batch → call each sample again
        bid = hashlib.sha256("|".join(i for i, _ in items).encode("utf-8")).hexdigest()[:16]
        base = self._base(out)   # tokens are for the whole call; group by batch_id when computing cost
        return [{"id": sid, "label": lab, "output": None, "batch_size": len(items), "batch_id": bid,
                 "prompt_sha256": self.batch_sha, **base} for (sid, _), lab in zip(items, labels)]


def _setup(args, post, sleep) -> Labeller:
    key = os.environ.get(cl.API_KEY_ENV)
    if not key:
        raise SystemExit(f"Environment variable not set: {cl.API_KEY_ENV}")
    cand = _candidate(args.model, pathlib.Path(args.candidates))
    prompt = pathlib.Path(args.prompt).read_text(encoding="utf-8")
    suffix = pathlib.Path(args.batch_suffix).read_text(encoding="utf-8")
    return Labeller(cand, prompt, suffix, key, post or cl._post_json, sleep)


def _work(work: pathlib.Path) -> tuple[dict[str, dict], dict[str, str]]:
    pool = {r["id"]: r for r in _read_jsonl(work / "pool.jsonl")}
    with open(work / "assignment.csv", encoding="utf-8") as f:
        split = {r["id"]: r["split"] for r in csv.DictReader(f)}
    return pool, split


def cmd_label(args, post=None, sleep=time.sleep) -> int:
    if args.split != "train":
        print("Stopped: use the `predict` command for dev/test (one sample per call).")
        return 2
    lab = _setup(args, post, sleep)
    pool, split = _work(pathlib.Path(args.work))
    ids = sorted(i for i, s in split.items() if s == "train" and pool[i].get("role") == "self_collected")
    if args.limit:
        random.Random(args.seed).shuffle(ids)
        ids = sorted(ids[: args.limit])
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["id"], int(r["run"])) for r in _read_jsonl(out)}
    runs = (1, 2) if args.twice else (1,)
    n_new = 0
    with out.open("a", encoding="utf-8", newline="\n") as f:
        for run in runs:
            todo = [(i, pool[i]["text"]) for i in ids if (i, run) not in done]
            for k in range(0, len(todo), args.batch_size):
                for rec in lab.batch(todo[k:k + args.batch_size]):
                    f.write(json.dumps({**rec, "run": run}, ensure_ascii=False) + "\n")
                    n_new += 1
                f.flush()
    print(f"label: {n_new} new labels → {out} ({len(ids)} samples × {len(runs)} runs)")
    return 0


def cmd_batch_check(args, post=None, sleep=time.sleep) -> int:
    lab = _setup(args, post, sleep)
    work = pathlib.Path(args.work)
    pool, split = _work(work)
    cands = sorted(i for i, r in pool.items() if i.startswith(DEV_ORIGIN_PREFIXES) and r.get("label")
                   and split.get(i) in ("train", "dev"))          # never use test samples
    ids = sorted(random.Random(args.seed).sample(cands, min(args.n, len(cands))))
    calls_path = pathlib.Path(args.calls)
    calls_path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["id"], r["mode"]): r for r in _read_jsonl(calls_path)}
    with calls_path.open("a", encoding="utf-8", newline="\n") as f:
        todo = [(i, pool[i]["text"]) for i in ids if (i, "batch") not in done]
        for k in range(0, len(todo), args.batch_size):
            for rec in lab.batch(todo[k:k + args.batch_size]):
                rec["mode"] = "batch"
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[(rec["id"], "batch")] = rec
        for i in ids:
            if (i, "single") not in done:
                rec = {**lab.single(i, pool[i]["text"]), "mode": "single"}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[(i, "single")] = rec
    gold = [pool[i]["label"] for i in ids]
    pb = [done[(i, "batch")]["label"] for i in ids]
    ps = [done[(i, "single")]["label"] for i in ids]
    f_b, f_s = cl.macro_f1(gold, pb), cl.macro_f1(gold, ps)
    from mixlid import api
    res = {"n": len(ids), "batch_size": args.batch_size, "model": args.model,
           "agreement": cl.agreement(pb, ps),
           "batch": {"macro_f1": f_b, "fallback_rate": sum(done[(i, "batch")]["batch_size"] == 1 for i in ids) / max(1, len(ids))},
           "single": {"macro_f1": f_s},
           "tolerance": BATCH_F1_TOLERANCE,
           "decision": "batch" if f_b >= f_s - BATCH_F1_TOLERANCE else "per_sample",
           "meta": api.run_meta(str(work / "pool.jsonl"), args.seed)}
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"batch-check: F1 batched {f_b:.3f}, per sample {f_s:.3f}, label agreement {res['agreement']:.3f} "
          f"→ {res['decision']}")
    return 0


def cmd_predict(args, post=None, sleep=time.sleep) -> int:
    from mixlens.data.lock import TestLockError, verify_test
    from mixlens.routing.metrics import macro_f1
    path = pathlib.Path(args.data_dir) / f"{args.split}.jsonl"
    if args.domain and args.split != "dev":
        print("Stopped: --domain is for dev only (exploratory)")
        return 2
    if args.split == "test":
        try:
            verify_test(path, pathlib.Path(args.log), pathlib.Path(args.access_log), purpose="llm predict test")
        except TestLockError as e:
            print(f"Stopped: {e}")
            return 2
    rows = _read_jsonl(path)
    if args.domain:
        rows = [r for r in rows if r.get("domain") == args.domain]
        if not rows:
            print(f"Stopped: no dev sample belongs to domain {args.domain}")
            return 2
    lab = _setup(args, post, sleep)
    out = pathlib.Path(args.out or f"results/preds/llm_{args.split}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"]: r for r in _read_jsonl(out)}
    price = lab.cand["price_per_mtok"]
    usd = lambda r: ((r["input_tokens"] or 0) * price["input"] + (r["output_tokens"] or 0) * price["output"]) / 1e6
    spent = sum(usd(r) for r in done.values())
    with out.open("a", encoding="utf-8", newline="\n") as f:
        for r in rows:
            if r["id"] in done:
                continue
            if args.max_usd is not None and spent >= args.max_usd:
                print(f"Stop: spent {spent:.2f} USD, cap of {args.max_usd} USD reached; {len(done)}/{len(rows)} samples done")
                return 3
            rec = lab.single(r["id"], r["text"])
            pred = {"id": r["id"], "model": "llm", "seed": args.seed, "pred": rec["label"], "probs": None,
                    "mc_probs": None, "input_tokens": rec["input_tokens"], "output_tokens": rec["output_tokens"],
                    "latency_ms": rec["latency_ms"], "name": rec["name"], "served_provider": rec["served_provider"],
                    "service_tier": rec["service_tier"], "prompt_sha256": rec["prompt_sha256"]}
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            f.flush()
            done[r["id"]] = pred
            spent += usd(pred)
    n_none = sum(done[r["id"]]["pred"] is None for r in rows)
    msg = f"predict {args.split}: {len(rows)} samples → {out}, {n_none} unparseable outputs"
    if args.split == "dev":   # never print test metrics
        msg += f", macro-F1 dev {macro_f1([r['label'] for r in rows], [done[r['id']]['pred'] for r in rows]):.3f}"
    print(msg)
    return 0


def main(argv: list[str] | None = None, post: Callable | None = None, sleep: Callable = time.sleep) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("label", "batch-check", "predict"):
        s = sub.add_parser(name)
        s.add_argument("--model", required=True)
        s.add_argument("--work", default="data/interim/pipeline")
        s.add_argument("--candidates", default="configs/llm_candidates.json")
        s.add_argument("--prompt", default="configs/llm_prompt.txt")
        s.add_argument("--batch-suffix", default="configs/llm_batch_suffix.txt")
        s.add_argument("--batch-size", type=int, default=20)
        s.add_argument("--seed", type=int, default=2027)
    lp = sub.choices["label"]
    lp.add_argument("--split", required=True, choices=["train", "dev", "test"])
    lp.add_argument("--out", default="results/llm_labels/train.jsonl")
    lp.add_argument("--limit", type=int)
    lp.add_argument("--twice", action="store_true")
    bp = sub.choices["batch-check"]
    bp.add_argument("--n", type=int, default=200)
    bp.add_argument("--out", default="results/llm_labels/batch_check.json")
    bp.add_argument("--calls", default="results/llm_labels/batch_check_calls.jsonl")
    pp = sub.choices["predict"]
    pp.add_argument("--split", required=True, choices=["dev", "test"])
    pp.add_argument("--domain", help="predict only one domain of dev (exploratory)")
    pp.add_argument("--data-dir", default="data/processed")
    pp.add_argument("--log", default="knowledge/_meta/log.md")
    pp.add_argument("--access-log", default="results/test_access.log")
    pp.add_argument("--out")
    pp.add_argument("--max-usd", type=float, help="stop when the total cost of the output file reaches this amount")
    args = ap.parse_args(argv)
    return {"label": cmd_label, "batch-check": cmd_batch_check, "predict": cmd_predict}[args.cmd](args, post=post, sleep=sleep)


if __name__ == "__main__":
    raise SystemExit(main())
