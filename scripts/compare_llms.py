"""Compare 2 candidate LLMs on 100 fixed dev samples (SRS FR-LLM-3, plan Task 3).

The selection rule was recorded in `knowledge/_meta/log.md` (2026-12-03) before any API call:
macro-F1 of run 1, paired bootstrap with 1,000 resamples on ΔF1; if the 95% interval excludes 0,
take the better model, otherwise take the model in `tie_preference`.

Samples: the original dev splits of UIT-VSFC (validation) and UIT-ViSFD (Dev). Four cells, source × {code-mixed,
not code-mixed}, `--per-cell` samples each, seed 2027. "Code-mixed" uses the lower bound of
`scripts/pilot_cmi.py` (cmi_low > 0). ViSFD samples are eligible only when all aspects have the same polarity.

All models are called through OpenRouter (OpenAI-style API); the key is read from the environment variable
`OPENROUTER_API_KEY` and is never written to a file. Each call adds one line to
`--calls` (without the sample text); a rerun skips the calls already made.

The interval here serves only to choose the LLM. The tests of H1–H5 are in
`scripts/stats.py` (HUMAN-OWNED).

Example:
    python scripts/compare_llms.py --sample-only
    python scripts/compare_llms.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import http.client
import json
import os
import pathlib
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Callable, Sequence

import numpy as np
from sklearn.metrics import f1_score

_HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("pilot_cmi", _HERE / "pilot_cmi.py")
pilot_cmi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot_cmi)

LABELS = ("negative", "neutral", "positive")
VSFC_LABELS = {0: "negative", 1: "neutral", 2: "positive"}
_VISFD_POLARITY = {"Negative": "negative", "Neutral": "neutral", "Positive": "positive"}
_VISFD_ASPECT_RE = re.compile(r"\{[^#{}]+#(Positive|Negative|Neutral)\}")
_JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)
_WORD_RE = re.compile(r"\b(negative|neutral|positive)\b", re.IGNORECASE)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
API_KEY_ENV = "OPENROUTER_API_KEY"


class RetryableError(RuntimeError):
    """Temporary error (429, 5xx, lost connection): worth retrying."""


# ---------- data ----------

def visfd_sentence_label(aspects: str) -> str | None:
    """ViSFD sentence label when all aspects agree; None if polarities conflict or there is none."""
    polarities = set(_VISFD_ASPECT_RE.findall(aspects or ""))
    if len(polarities) != 1:
        return None
    return _VISFD_POLARITY[polarities.pop()]


def load_vsfc(path: pathlib.Path) -> list[dict]:
    rows = []
    with pathlib.Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows.append({"id": str(r["id"]), "source": "vsfc", "text": r["sentence"],
                             "gold": VSFC_LABELS[int(r["sentiment"])]})
    return rows


def load_visfd(path: pathlib.Path) -> list[dict]:
    path = pathlib.Path(path)
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            gold = visfd_sentence_label(r["label"])
            if gold is not None:
                rows.append({"id": f"visfd-{path.stem}-{i}", "source": "visfd", "text": r["comment"], "gold": gold})
    return rows


def code_mixed_flags(texts: Sequence[str], en_words: frozenset[str]) -> list[bool]:
    """True when the pilot's CMI lower bound (mixlid v0) is above 0."""
    ambiguous = pilot_cmi.DEFAULT_AMBIGUOUS | pilot_cmi.vi_stripped_forms(texts)
    return [pilot_cmi.cmi(pilot_cmi.tag_v0(t, en_words, ambiguous)) > 0 for t in texts]


def stratified_sample(pool: Sequence[dict], flags: Sequence[bool], per_cell: int, seed: int) -> list[dict]:
    cells: dict[tuple[str, bool], list[dict]] = {}
    for row, cm in zip(pool, flags):
        cells.setdefault((row["source"], bool(cm)), []).append({**row, "code_mixed": bool(cm)})
    rng = random.Random(seed)
    out = []
    for cell in sorted(cells):
        members = sorted(cells[cell], key=lambda r: r["id"])
        if len(members) < per_cell:
            raise ValueError(f"Cell {cell} has only {len(members)} samples, {per_cell} needed")
        out.extend(rng.sample(members, per_cell))
    return out


# ---------- LLM calls ----------

def parse_label(text: str) -> str | None:
    """Read the label from the output. Prefers JSON {"label": ...}; without JSON, exactly one label must appear."""
    text = text or ""
    m = _JSON_RE.search(text)
    if m:
        try:
            obj = json.loads(m.group())
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and "label" in obj:
            label = str(obj["label"]).strip().lower()
            return label if label in LABELS else None
    found = {w.lower() for w in _WORD_RE.findall(text)}
    return found.pop() if len(found) == 1 else None


def build_request(candidate: dict, system: str, user: str) -> dict:
    body = {
        "model": candidate["model"],
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": candidate.get("max_tokens", 256),
    }
    if candidate.get("temperature") is not None:
        body["temperature"] = candidate["temperature"]
    if candidate.get("seed") is not None:
        body["seed"] = candidate["seed"]
    if candidate.get("reasoning") is not None:
        body["reasoning"] = candidate["reasoning"]
    if candidate.get("service_tier"):
        body["service_tier"] = candidate["service_tier"]
    if candidate.get("provider"):
        body["provider"] = {"order": [candidate["provider"]], "allow_fallbacks": False}
    return body


def _post_json(url: str, headers: dict, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 429 or e.code >= 500:
            raise RetryableError(f"HTTP {e.code}") from None
        detail = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {e.code}: {detail}") from None
    except (OSError, http.client.HTTPException) as e:   # includes URLError, timeouts and connections dropped midway
        raise RetryableError(str(e)) from None


def call_openrouter(body: dict, api_key: str, post: Callable = _post_json,
                    sleep: Callable[[float], None] = time.sleep, retries: int = 3, timeout: float = 120) -> dict:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    for attempt in range(retries + 1):
        try:
            start = time.perf_counter()
            resp = post(OPENROUTER_URL, headers, body, timeout)
            latency = time.perf_counter() - start
            break
        except RetryableError:
            if attempt == retries:
                raise
            sleep(2 ** attempt)
    usage = resp.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return {
        "text": resp["choices"][0]["message"].get("content") or "",
        "input_tokens": int(usage.get("prompt_tokens", 0)),
        "output_tokens": int(usage.get("completion_tokens", 0)),
        "reasoning_tokens": int(details.get("reasoning_tokens") or 0),
        "latency_s": latency,
        "served_provider": resp.get("provider"),
        "service_tier": resp.get("service_tier") or usage.get("service_tier"),
    }


# ---------- metrics ----------

def macro_f1(gold: Sequence[str], pred: Sequence[str | None]) -> float:
    """Macro-F1 over the labels present in gold or pred. Unparseable output counts as wrong."""
    labels = [l for l in LABELS if l in set(gold) | set(pred)]
    pred = [p if p in LABELS else "_invalid" for p in pred]
    return float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0))


def paired_bootstrap_ci(gold, pred_a, pred_b, n_boot: int = 1000, seed: int = 2027) -> tuple[float, float]:
    """95% (percentile) interval of macro-F1(a) − macro-F1(b), paired resampling."""
    gold, pred_a, pred_b = list(gold), list(pred_a), list(pred_b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gold), size=(n_boot, len(gold)))
    diffs = []
    for row in idx:
        g = [gold[i] for i in row]
        diffs.append(macro_f1(g, [pred_a[i] for i in row]) - macro_f1(g, [pred_b[i] for i in row]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def agreement(a: Sequence, b: Sequence) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a)


def decide(name_a: str, name_b: str, ci: tuple[float, float], tie_preference: str) -> str:
    if ci[0] > 0:
        return name_a
    if ci[1] < 0:
        return name_b
    return tie_preference


# ---------- run ----------

def _load_calls(path: pathlib.Path) -> dict[tuple[str, int, str], dict]:
    done = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done[(r["name"], int(r["run"]), r["id"])] = r
    return done


def _params(candidate: dict) -> dict:
    return {k: candidate.get(k) for k in ("temperature", "seed", "reasoning", "provider", "service_tier", "max_tokens")}


def _summarize(cand: dict, sample: list[dict], calls: dict, runs: int) -> dict:
    name = cand["name"]
    gold = [s["gold"] for s in sample]
    preds = {r: [calls[(name, r, s["id"])]["label"] for s in sample] for r in range(1, runs + 1)}
    records = [calls[(name, r, s["id"])] for r in range(1, runs + 1) for s in sample]
    price = cand["price_per_mtok"]
    in_tok = sum(c["input_tokens"] for c in records)
    out_tok = sum(c["output_tokens"] for c in records)
    cost = (in_tok * price["input"] + out_tok * price["output"]) / 1e6
    cm = [i for i, s in enumerate(sample) if s["code_mixed"]]
    mono = [i for i, s in enumerate(sample) if not s["code_mixed"]]
    p1 = preds[1]
    failures = sum(c["label"] is None for c in records)
    return {
        "model": cand["model"],
        "open_weights": cand.get("open_weights"),
        "params": _params(cand),
        "price_per_mtok": price,
        "n_calls": len(records),
        "macro_f1": macro_f1(gold, p1),
        "accuracy": sum(g == p for g, p in zip(gold, p1)) / len(gold),
        "macro_f1_code_mixed": macro_f1([gold[i] for i in cm], [p1[i] for i in cm]) if cm else None,
        "macro_f1_monolingual": macro_f1([gold[i] for i in mono], [p1[i] for i in mono]) if mono else None,
        "macro_f1_run2": macro_f1(gold, preds[2]) if runs >= 2 else None,
        "agreement_run1_run2": agreement(preds[1], preds[2]) if runs >= 2 else None,
        "parse_failures": failures,
        "parse_failure_rate": failures / len(records),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "reasoning_tokens": sum(c.get("reasoning_tokens", 0) for c in records),
        "cost_usd": cost,
        "cost_per_1k_calls_usd": 1000 * cost / len(records),
        "latency_s_median": statistics.median(c["latency_s"] for c in records),
    }


def main(argv: Sequence[str] | None = None, post: Callable | None = None,
         sleep: Callable[[float], None] = time.sleep) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vsfc", default="data/raw/vsfc/validation.jsonl")
    ap.add_argument("--visfd", default="data/raw/visfd/Dev.csv")
    ap.add_argument("--en-words", default="data/raw/en_words_scowl50.txt")
    ap.add_argument("--prompt", default="configs/llm_prompt.txt")
    ap.add_argument("--candidates", default="configs/llm_candidates.json")
    ap.add_argument("--per-cell", type=int, default=25)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--ids-out", default="results/pilot/llm_pilot_ids.txt")
    ap.add_argument("--calls", default="results/pilot/llm_calls.jsonl")
    ap.add_argument("--out", default="results/pilot/llm_choice.json")
    ap.add_argument("--sample-only", action="store_true", help="Only select samples and write IDs, no API calls")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    pool = load_vsfc(pathlib.Path(args.vsfc)) + load_visfd(pathlib.Path(args.visfd))
    en_words = pilot_cmi._load_words(pathlib.Path(args.en_words))
    flags = code_mixed_flags([r["text"] for r in pool], en_words)
    sample = stratified_sample(pool, flags, per_cell=args.per_cell, seed=args.seed)
    ids_out = pathlib.Path(args.ids_out)
    ids_out.parent.mkdir(parents=True, exist_ok=True)
    ids_out.write_text("\n".join(s["id"] for s in sample) + "\n", encoding="utf-8", newline="\n")
    print(f"Selected {len(sample)} samples, IDs written to {ids_out}")
    if args.sample_only:
        return 0

    api_key = os.environ.get(API_KEY_ENV)
    if not api_key:
        raise SystemExit(f"Environment variable not set: {API_KEY_ENV}")
    config = json.loads(pathlib.Path(args.candidates).read_text(encoding="utf-8"))
    candidates = config["candidates"]
    if len(candidates) != 2:
        raise SystemExit("--candidates must hold exactly 2 candidates")
    prompt_bytes = pathlib.Path(args.prompt).read_bytes()
    system = prompt_bytes.decode("utf-8")

    calls_path = pathlib.Path(args.calls)
    calls_path.parent.mkdir(parents=True, exist_ok=True)
    calls = _load_calls(calls_path)
    post = post or _post_json
    with calls_path.open("a", encoding="utf-8", newline="\n") as f:
        for cand in candidates:
            for run in range(1, args.runs + 1):
                for s in sample:
                    key = (cand["name"], run, s["id"])
                    if key in calls:
                        continue
                    out = call_openrouter(build_request(cand, system, s["text"]), api_key, post=post, sleep=sleep)
                    rec = {"name": cand["name"], "model": cand["model"], "run": run, "id": s["id"],
                           "output": out["text"][:500], "label": parse_label(out["text"]),
                           "input_tokens": out["input_tokens"], "output_tokens": out["output_tokens"],
                           "reasoning_tokens": out["reasoning_tokens"], "latency_s": round(out["latency_s"], 4),
                           "served_provider": out.get("served_provider"),
                           "service_tier": out.get("service_tier"),
                           "params": _params(cand)}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    calls[key] = rec

    models = {c["name"]: _summarize(c, sample, calls, args.runs) for c in candidates}
    a, b = candidates[0]["name"], candidates[1]["name"]
    gold = [s["gold"] for s in sample]
    p_a = [calls[(a, 1, s["id"])]["label"] for s in sample]
    p_b = [calls[(b, 1, s["id"])]["label"] for s in sample]
    ci = paired_bootstrap_ci(gold, p_a, p_b, n_boot=args.n_boot, seed=args.seed)
    choice = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": args.seed,
        "n_samples": len(sample),
        "per_cell": args.per_cell,
        "runs": args.runs,
        "sample_ids_file": str(ids_out).replace("\\", "/"),
        "prompt_file": str(args.prompt).replace("\\", "/"),
        "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "models": models,
        "comparison": {"a": a, "b": b, "delta_macro_f1": models[a]["macro_f1"] - models[b]["macro_f1"],
                       "ci95": list(ci), "n_boot": args.n_boot},
        "rule": "if the 95% CI of ΔF1 (run 1) excludes 0, take the better model; otherwise take tie_preference",
        "tie_preference": config["tie_preference"],
        "recommended": decide(a, b, ci, config["tie_preference"]),
        "max_parse_failure_rate": 0.02,
    }
    out_path = pathlib.Path(args.out)
    out_path.write_text(json.dumps(choice, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, m in models.items():
        print(f"{name}: macro-F1 {m['macro_f1']:.3f} (code-mixed {m['macro_f1_code_mixed']}), "
              f"run agreement {m['agreement_run1_run2']}, parse failures {m['parse_failures']}, ${m['cost_usd']:.4f}")
    print(f"ΔF1 {a} − {b}: {choice['comparison']['delta_macro_f1']:+.3f}, CI95 [{ci[0]:+.3f}, {ci[1]:+.3f}]"
          f" → recommended {choice['recommended']}")
    if any(m["parse_failure_rate"] > 0.02 for m in models.values()):
        print("WARNING: more than 2% of outputs are unparseable. Fix the shared prompt and rerun both (rule in the log).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
