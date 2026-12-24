"""Join human and LLM labels to the splits and re-check every constraint (plan data-pipeline Task 8)."""
from __future__ import annotations

from collections import Counter

from mixlens.data.schema import LABELS, Record

_FIELDS = ("id", "text", "label", "domain", "source", "license", "redistributable", "commercial_ok")


def _check(label: str, rid: str) -> str:
    if label not in LABELS:
        raise ValueError(f"{rid}: invalid label {label!r}")
    return label


def finalize(pool: dict[str, dict], split: dict[str, str], human: dict[str, str], llm: dict[str, str],
             force_dev: set[str], not_test: set[str]) -> tuple[dict[str, list[Record]], dict]:
    out: dict[str, list[Record]] = {"train": [], "dev": [], "test": []}
    dropped: Counter = Counter()
    for rid in sorted(split):
        s = split[rid]
        if s == "unused":
            continue
        r = pool[rid]
        role = r["role"]
        if role == "eval_only" and s == "train":
            raise ValueError(f"{rid}: an eval_only source must not be in train")
        if role == "labelled":
            label, origin = _check(r["label"], rid), "dataset"
        elif s in ("dev", "test"):
            if rid not in human:
                dropped[s] += 1
                continue
            label, origin = _check(human[rid], rid), "human"
        else:
            if rid not in llm:
                dropped[s] += 1
                continue
            label, origin = _check(llm[rid], rid), "llm"
        rec = Record(**{k: r[k] for k in _FIELDS})
        rec.label, rec.label_origin, rec.split = label, origin, s
        out[s].append(rec)
    final = {r.id: r.split for recs in out.values() for r in recs}
    bad = [i for i in force_dev if i in final and final[i] != "dev"]
    if bad:
        raise ValueError(f"force_dev not in dev: {bad[:5]}")
    bad = [i for i in not_test if final.get(i) == "test"]
    if bad:
        raise ValueError(f"not_test found in test: {bad[:5]}")
    report = {"counts": {s: len(v) for s, v in out.items()}, "dropped_unlabelled": dict(dropped),
              "label_origin": {s: dict(Counter(r.label_origin for r in v)) for s, v in out.items()}}
    return out, report
