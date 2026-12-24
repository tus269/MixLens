"""Synthetic data for the routing tests: dev/test splits, mixlid features, small-model and LLM predictions."""
from __future__ import annotations

import importlib.util
import json
import pathlib

import numpy as np

from mixlens.data.lock import canonical_hash
from mixlens.routing.preds import Pred, write_preds

LABS = ["negative", "neutral", "positive"]
ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_world(tmp: pathlib.Path, n_dev=200, n_test=120, models=("phobert", "xlmr"), seeds=(13, 42)) -> dict:
    rng = np.random.default_rng(7)
    proc, preds, routing = tmp / "processed", tmp / "preds", tmp / "routing"
    for d in (proc, preds, routing):
        d.mkdir(parents=True, exist_ok=True)
    rows = {}
    for split, n in (("dev", n_dev), ("test", n_test)):
        ids = [f"{split}-{i:04d}" for i in range(n)]
        gold = [LABS[i % 3] for i in range(n)]
        cmi = rng.uniform(0, 40, n)
        rows[split] = [{"id": i, "text": f"câu {i}", "label": g} for i, g in zip(ids, gold)]
        (proc / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[split]),
                                             encoding="utf-8")
        with (proc / f"{split}_mix.jsonl").open("w", encoding="utf-8") as f:
            for i, c in zip(ids, cmi):
                f.write(json.dumps({"id": i, "mix": {"cmi": float(c), "i_index": float(c / 50), "switch_points": int(c // 10),
                                                     "en_ratio": float(c / 100), "unk_ratio": 0.0, "no_diacritic_ratio": 0.3,
                                                     "log_len": 2.5, "n_tokens": 10 + int(c) % 9}}) + "\n")
        hard = cmi > 20
        for m in models:
            for s in seeds:
                out = []
                for j, (i, g) in enumerate(zip(ids, gold)):
                    ok = rng.random() < (0.55 if hard[j] else 0.85)
                    lab = g if ok else LABS[(LABS.index(g) + 1) % 3]
                    conf = rng.uniform(0.4, 0.95) if ok else rng.uniform(0.34, 0.7)
                    p = [(1 - conf) / 2] * 3
                    p[LABS.index(lab)] = conf
                    mc = [p] * 3 if m == "phobert" else None
                    out.append(Pred(i, m, s, lab, p, mc_probs=mc, latency_ms=float(rng.uniform(20, 40))))
                write_preds(preds / f"{m}_{s}_{split}.jsonl", out)
        llm = [Pred(i, "llm", 2027, g if rng.random() < 0.92 else None, None, input_tokens=120, output_tokens=4,
                    latency_ms=float(rng.uniform(300, 900))) for i, g in zip(ids, gold)]
        write_preds(preds / f"llm_{split}.jsonl", llm)
    with (routing / f"b6_scores_{models[0]}_{seeds[0]}.jsonl").open("w", encoding="utf-8") as f:
        for split in ("dev", "test"):
            for r in rows[split]:
                f.write(json.dumps({"id": r["id"], "split": split, "score": float(rng.random())}) + "\n")
    log = tmp / "log.md"
    log.write_text(f"# log\n- 2026-12-20 · lock · plan=vi-en-codemix-cmi · test_sha256={canonical_hash(rows['test'])} "
                   f"n={n_test}\n", encoding="utf-8")
    prices = tmp / "prices.yaml"
    prices.write_text("llm:\n  input_usd_per_mtok: 0.256\n  output_usd_per_mtok: 2.56\n"
                      "small:\n  c_cpu_usd_per_sample: 0.000001\n", encoding="utf-8")
    return {"proc": proc, "preds": preds, "routing": routing, "log": log, "prices": prices, "tmp": tmp,
            "seeds": [str(s) for s in seeds]}


def common_args(w: dict) -> list[str]:
    return ["--data-dir", str(w["proc"]), "--preds-dir", str(w["preds"]), "--out-dir", str(w["routing"]),
            "--seeds", *w["seeds"]]


def build_and_decide(w: dict) -> None:
    assert load_script("build_router_data").main(common_args(w)) == 0
    p = w["routing"] / "router_label_choice.json"
    c = json.loads(p.read_text(encoding="utf-8"))
    c["decided"] = True
    p.write_text(json.dumps(c), encoding="utf-8")
