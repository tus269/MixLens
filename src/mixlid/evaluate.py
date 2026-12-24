"""Evaluate the tagger on the LID gold set (SRS FR-LID-9, §4.4)."""
from __future__ import annotations

import json
from collections import defaultdict

from sklearn.metrics import precision_recall_fscore_support

from mixlid.normalize import nfc

LANGS = ("vi", "en", "univ", "unk")
NONE = "_none"   # gold token that matches no predicted token


def _macro_f1(gold: list[str], pred: list[str]) -> float:
    labels = [l for l in LANGS if l in set(gold) | set(pred)]
    if not labels:
        return 0.0
    _, _, f1, _ = precision_recall_fscore_support(gold, pred, labels=labels, average="macro", zero_division=0)
    return float(f1)


def evaluate(gold_path: str, tagger) -> dict:
    gold_l, pred_l, rules = [], [], []
    with open(gold_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    tagged = tagger.tag_batch([nfc(r["text"]) for r in rows])
    for row, tags in zip(rows, tagged):
        by_span = {(t.start, t.end): t for t in tags}
        for g in row["tokens"]:
            t = by_span.get((g["start"], g["end"]))
            gold_l.append(g["lang"])
            pred_l.append(t.lang if t else NONE)
            rules.append(t.rule if t else NONE)

    labels = [l for l in LANGS if l in set(gold_l) | set(pred_l)]
    p, r, f1, s = precision_recall_fscore_support(gold_l, pred_l, labels=labels, zero_division=0)
    per_label = {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "support": int(s[i])}
                 for i, l in enumerate(labels)}
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for g, pr in zip(gold_l, pred_l):
        confusion[g][pr] += 1
    per_rule: dict[str, dict] = {}
    for rule in sorted(set(rules)):
        idx = [i for i, x in enumerate(rules) if x == rule]
        per_rule[rule] = {"f1": _macro_f1([gold_l[i] for i in idx], [pred_l[i] for i in idx]), "n": len(idx)}
    return {
        "n_sentences": len(rows),
        "n_tokens": len(gold_l),
        "n_unmatched": pred_l.count(NONE),
        "per_label": per_label,
        "macro_f1": _macro_f1(gold_l, pred_l),
        "accuracy": sum(g == x for g, x in zip(gold_l, pred_l)) / max(1, len(gold_l)),
        "confusion": {g: dict(v) for g, v in confusion.items()},
        "per_rule_f1": per_rule,
    }
