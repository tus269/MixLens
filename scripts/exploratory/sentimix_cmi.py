"""Exploratory L (rule: docs/sentimix-rule.md): does code-mixing help to detect errors on SentiMix Hinglish?

    PYTHONPATH=src python scripts/exploratory/sentimix_cmi.py prepare             # local machine
    python scripts/exploratory/sentimix_cmi.py train --seed 13 --data DIR --out DIR   # Kaggle, GPU
    PYTHONPATH=src python scripts/exploratory/sentimix_cmi.py analyse             # local machine

Uses the train and dev files only. There is no path to the test set.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

import sentimix_profile as P
from mixlens.data.schema import LABELS
from mixlens.routing.preds import Pred, read_preds, write_preds

DATA = pathlib.Path("data/interim/exploratory/sentimix")
PREDS = pathlib.Path("results/preds")
OUT = pathlib.Path("results/exploratory/sentimix_cmi_dev.json")
RUN, MODEL = "xlmr_hinglish", "FacebookAI/xlm-roberta-base"
SEEDS, SEED, FOLDS = (13, 42, 2027), 2027, 5
MIN_F1, MIN_DELTA, NO_GAIN, MAX_CONTROL = 0.55, 0.005, 0.01, 0.002


def _dump(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def _load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def prepare(train, dev, out, en_words) -> dict:
    """Write train/dev.jsonl (id, text, label) and dev_features.jsonl; drop repeated texts and train texts that occur in dev."""
    from mixlid.metrics import cmi, i_index

    out.mkdir(parents=True, exist_ok=True)
    seen, n = set(), {}
    for split, path in (("dev", dev), ("train", train)):     # dev first, so that its texts can be dropped from train
        rows, feats, drop = [], [], 0
        for r in P.read(path):
            text = " ".join(w for w, _ in P.clean(r["tok"], user="@user"))
            tok = P.clean(r["tok"])
            key = " ".join(w.lower() for w, _ in tok)
            if key in seen or not key:
                drop += 1
                continue
            seen.add(key)
            i = f"sentimix-hi-{split}-{r['id']}"
            words = [w.lower() for w, t in tok if t in P.MAP]
            langs = [P.MAP.get(t, "univ") for _, t in tok]
            long = [w in en_words for w in words if len(w) >= 3]
            rows.append({"id": i, "text": text, "label": r["label"]})
            feats.append({"id": i, "cmi": cmi(langs), "i_index": i_index(langs), "n_words": len(words),
                          "en_share": float(np.mean(long)) if long else 0.0})
        if len({r["id"] for r in rows}) != len(rows) or {r["label"] for r in rows} - set(LABELS):
            raise ValueError(f"{split}: duplicate id or unknown label")
        _dump(out / f"{split}.jsonl", rows)
        if split == "dev":
            _dump(out / "dev_features.jsonl", feats)
        n[split], n[f"{split}_dropped"] = len(rows), drop
    return n


def train(data, out, seed: int, fit, predict, epochs: int = 5) -> None:
    from mixlens.routing.hf import TrainConfig
    from mixlens.routing.metrics import macro_f1

    tr, dv = _load(data / "train.jsonl"), _load(data / "dev.jsonl")
    cfg = TrainConfig(MODEL, len(LABELS), seed, epochs=epochs)
    model, tok = fit(cfg, [r["text"] for r in tr], [LABELS.index(r["label"]) for r in tr])
    probs, _, lat = predict(model, tok, [r["text"] for r in dv], cfg.max_len)
    preds = [Pred(r["id"], RUN, seed, LABELS[int(np.argmax(p))], [float(x) for x in p], latency_ms=float(t))
             for r, p, t in zip(dv, probs, lat)]
    write_preds(out / f"{RUN}_{seed}_dev.jsonl", preds)
    print(f"{RUN} seed {seed}: macro-F1 dev {macro_f1([r['label'] for r in dv], [p.pred for p in preds]):.3f}", flush=True)


def features(probs, cmi, i_index, n_words) -> dict[str, np.ndarray]:
    from mixlens.routing.router_data import conf_features

    conf = conf_features(probs)
    y = np.asarray(probs).argmax(1)
    b = np.column_stack([conf, np.log1p(n_words), y == 1, y == 2])
    return {"A": conf, "B": b, "C": np.column_stack([b, cmi, i_index, np.asarray(cmi) * conf[:, 0]])}


def oof(X, e, folds) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    s = np.empty(len(e))
    for k in range(FOLDS):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[folds != k], e[folds != k])
        s[folds == k] = m.predict_proba(X[folds == k])[:, 1]
    return s


def verdict(d: float, lo: float, hi: float, control: float) -> str:
    if abs(control) > MAX_CONTROL:
        return "invalid"
    if lo > 0 and d >= MIN_DELTA:
        return "signal"
    return "no useful gain" if hi < NO_GAIN else "unclear"


def analyse(probs, errs, cmi, i_index, n_words, n_boot: int = 2000, n_shuffle: int = 20) -> dict:
    from sklearn.metrics import roc_auc_score as auc

    cmi, i_index, n = np.asarray(cmi, float), np.asarray(i_index, float), len(cmi)
    rng = np.random.default_rng(SEED)
    folds = rng.permutation(n) % FOLDS
    errs = [np.asarray(e, bool) for e in errs]
    F = [features(p, cmi, i_index, n_words) for p in probs]
    S = [{k: oof(X, e, folds) for k, X in f.items()} for f, e in zip(F, errs)]
    mean = lambda k, i: float(np.mean([auc(e[i], s[k][i]) for e, s in zip(errs, S)]))
    full = np.arange(n)
    a = {k: mean(k, full) for k in "ABC"}
    bs = np.array([mean("C", i) - mean("B", i) for i in rng.integers(0, n, (n_boot, n))])
    lo, hi = (float(x) for x in np.quantile(bs, [0.025, 0.975]))
    ctl = []
    for _ in range(n_shuffle):
        q = rng.permutation(n)
        ctl.append(np.mean([auc(e, oof(features(p, cmi[q], i_index[q], n_words)["C"], e, folds)) for p, e in zip(probs, errs)]) - a["B"])
    d, c = a["C"] - a["B"], float(np.mean(ctl))
    high = cmi > 20
    caught = {}
    for B in (0.1, 0.2, 0.3):
        m = round(B * n)
        caught[str(B)] = {k: float(np.mean([e[np.argsort(-s[k], kind="stable")[:m]].sum() / e.sum() for e, s in zip(errs, S)])) for k in "ABC"}
    pmax = lambda i: float(np.mean([auc(e[i], -np.asarray(p)[i].max(1)) for e, p in zip(errs, probs)]))
    return {"n": n, "error_rate": float(np.mean(errs)), "auc": a, "delta_auc": d, "ci95": [lo, hi], "control_mean": c,
            "verdict": verdict(d, lo, hi, c),
            "descriptive": {"b_minus_a": a["B"] - a["A"], "errors_caught": caught,
                            "auc_pmax": {"cmi_le20": pmax(np.flatnonzero(~high)), "cmi_gt20": pmax(np.flatnonzero(high))},
                            "error_rate": {"cmi_le20": float(np.mean([e[~high].mean() for e in errs])),
                                           "cmi_gt20": float(np.mean([e[high].mean() for e in errs]))}}}


def _analyse_cli() -> int:
    from mixlens.routing.metrics import macro_f1

    gold = {r["id"]: r["label"] for r in _load(DATA / "dev.jsonl")}
    ft = _load(DATA / "dev_features.jsonl")
    ids = [r["id"] for r in ft]
    preds = [read_preds(PREDS / f"{RUN}_{s}_dev.jsonl") for s in SEEDS]
    if set(ids) != set(gold) or any(set(p) != set(gold) for p in preds):
        raise SystemExit("Stop: ids in predictions, features and dev do not match")
    f1 = {s: macro_f1([gold[i] for i in ids], [p[i].pred for i in ids]) for s, p in zip(SEEDS, preds)}
    print("macro-F1 dev:", f1)
    if min(f1.values()) < MIN_F1:
        raise SystemExit(f"Stop: a seed is below {MIN_F1}; check the training first, before looking at CMI")
    probs = [np.array([p[i].probs for i in ids]) for p in preds]
    errs = [np.array([p[i].pred != gold[i] for i in ids]) for p in preds]
    col = {k: np.array([r[k] for r in ft], float) for k in ("cmi", "i_index", "n_words", "en_share")}
    run = lambda m: analyse([p[m] for p in probs], [e[m] for e in errs], col["cmi"][m], col["i_index"][m], col["n_words"][m])
    keep = col["en_share"] < 0.8
    res = {"status": "exploratory", "split": "dev", "seeds": SEEDS, "macro_f1": f1, "main": run(np.ones(len(ids), bool)),
           "descriptive_without_mostly_english": run(keep)}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "train", "analyse"])
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--out", type=pathlib.Path, default=PREDS)
    a = ap.parse_args()
    if a.cmd == "prepare":
        en = {w.strip().lower() for w in open("data/raw/en_words_scowl50.txt", encoding="utf-8")}
        print(prepare(*(P.ROOT / f for f in P.FILES["hinglish"]), DATA, en))
    elif a.cmd == "train":
        if a.seed is None:
            ap.error("train needs --seed")
        from mixlens.routing import hf
        train(a.data, a.out, a.seed, hf.fine_tune, hf.predict)
    else:
        return _analyse_cli()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
