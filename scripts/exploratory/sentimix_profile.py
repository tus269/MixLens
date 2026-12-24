"""Exploratory: mixing level, length and labels of SentiMix (train and dev only; test is not opened).

    PYTHONPATH=src python -P scripts/exploratory/sentimix_profile.py
"""
import collections
import json
import pathlib
import re

import numpy as np

from mixlid.metrics import cmi

ROOT = pathlib.Path("data/raw/sentimix/x/Semeval_2020_task9_data")
FILES = {"hinglish": ("Hinglish/Hinglish_train_14k_split_conll.txt", "Hinglish/Hinglish_dev_3k_split_conll.txt"),
         "spanglish": ("Spanglish/Spanglish_train.conll", "Spanglish/Spanglish_dev.conll")}
MAP = {"Hin": "vi", "Eng": "en", "lang2": "vi", "lang1": "en"}  # "vi" = the other language, to reuse mixlid.metrics


def read(path):
    out, cur = [], None
    for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
        p = line.rstrip("\r").split("\t")
        if p[0] == "meta" and len(p) == 3:
            cur = {"id": p[1], "label": p[2].strip(), "tok": []}
            out.append(cur)
        elif cur is not None and len(p) == 2 and p[0]:
            cur["tok"].append((p[0], p[1].strip()))
    return out


def clean(tok, user=None):
    """Remove account names (including pieces joined by _) and links: the source files give them language labels like ordinary words.

    `user`: if given, replace each account name by this token (label O) to build the text for the model.
    """
    out, i = [], 0
    while i < len(tok):
        w = tok[i][0]
        if w.startswith("@"):
            i += 2 if w == "@" else 1
            while i + 1 < len(tok) and tok[i][0] == "_":
                i += 1 if tok[i + 1][0].lower() in ("http", "https") else 2
            if user:
                out.append((user, "O"))
        elif w.lower() in ("http", "https"):           # https // t . co / code
            ends = [j for j in range(i + 1, min(i + 9, len(tok))) if tok[j][0] == "/"]
            i = ends[0] + 2 if ends else len(tok)     # unknown link format: drop the rest
        else:
            if "http" not in w.lower():
                out.append(tok[i])
            i += 1
    return out


def main():
    en = {w.strip().lower() for w in open("data/raw/en_words_scowl50.txt", encoding="utf-8")}
    res = {}
    for name, fs in FILES.items():
        texts = {}
        for split, f in zip(("train", "dev"), fs):
            rows = read(ROOT / f)
            raw = np.array([cmi([MAP.get(t, "univ") for _, t in r["tok"]]) for r in rows])
            tk = [clean(r["tok"]) for r in rows]
            c = np.array([cmi([MAP.get(t, "univ") for _, t in t_]) for t_ in tk])
            n = np.array([sum(t in MAP for _, t in t_) for t_ in tk])
            lab = np.array([r["label"] for r in rows])
            texts[split] = [" ".join(w.lower() for w, _ in t_) for t_ in tk]
            words = [(w.lower(), MAP[t]) for t_ in tk for w, t in t_ if t in MAP and re.fullmatch("[A-Za-z]{3,}", w)]
            hit = lambda g: float(np.mean([w in en for w, t in words if t == g]))
            hi = c > 20
            share = np.array([np.mean([w.lower() in en for w, t in t_ if t in MAP and len(w) >= 3] or [0]) for t_ in tk])
            res[f"{name}/{split}"] = {
                "n": len(rows), "cmi_mean_raw": raw.mean(), "cmi_mean_clean": c.mean(), "n_cmi_gt20": int(hi.sum()),
                "n_cmi_gt30": int((c > 30).sum()), "n_cmi_0": int((c == 0).sum()), "n_cmi_0_10": int(((c > 0) & (c <= 10)).sum()),
                "n_cmi_10_20": int(((c > 10) & (c <= 20)).sum()),
                "words_median_low": float(np.median(n[~hi])), "words_median_high": float(np.median(n[hi])),
                "high_le10_words": float((n[hi] <= 10).mean()), "corr_cmi_len": float(np.corrcoef(c, n)[0, 1]),
                "labels_low": {k: round(float((lab[~hi] == k).mean()), 3) for k in ("negative", "neutral", "positive")},
                "labels_high": {k: round(float((lab[hi] == k).mean()), 3) for k in ("negative", "neutral", "positive")},
                "labels_all": dict(collections.Counter(lab.tolist())),
                "high_mostly_english": float((share[hi] >= 0.8).mean()),
                "en_tag_in_en_list": hit("en"), "other_tag_in_en_list": hit("vi")}
        a, b = collections.Counter(texts["train"]), texts["dev"]
        res[f"{name}/dup"] = {"train_repeated": sum(v - 1 for v in a.values()), "dev_also_in_train": sum(t in a for t in b)}
    res = json.loads(json.dumps(res), parse_float=lambda x: round(float(x), 3))
    pathlib.Path("results/exploratory/sentimix_profile.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
