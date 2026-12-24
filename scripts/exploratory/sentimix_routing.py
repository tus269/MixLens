"""Exploratory P (rule: docs/sentimix-routing-rule.md): does code-mixing help routing on SentiMix Hinglish?

    export PYTHONPATH=src
    python scripts/exploratory/sentimix_routing.py prepare      # test text (labels not read), hash lock
    python scripts/exploratory/sentimix_routing.py prompt       # build configs/llm_prompt_hinglish.txt
    python scripts/exploratory/sentimix_routing.py train --seed 13 --data DIR --out DIR     # Kaggle, GPU
    python scripts/exploratory/sentimix_routing.py gate         # conditions of section 6, dev only
    python scripts/exploratory/sentimix_routing.py test         # read the test labels, score once

Only the `test` command reads the test labels, and only if the dev conditions hold, the code is committed and no result exists yet.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import subprocess
import sys
import zipfile

import numpy as np

import sentimix_cmi as S
import sentimix_profile as P
from mixlens.data.schema import LABELS

DATA = S.DATA
PREDS = pathlib.Path("results/preds/sentimix_p")
RES = pathlib.Path("results/exploratory")
GATE, OUT, LOCK = RES / "sentimix_routing_dev.json", RES / "sentimix_routing_test.json", RES / "sentimix_routing_lock.md"
ACCESS = RES / "sentimix_routing_access.log"
PROMPT = pathlib.Path("configs/llm_prompt_hinglish.txt")
TEST_TEXT = P.ROOT / "Hinglish/Hinglish_test_unalbelled_conll_updated.txt"
TEST_LABELS = ("data/raw/sentimix/Semeval_2020_task9_data.zip",       # stays in the zip until scoring
               "Semeval_2020_task9_data/Hinglish/Hinglish_test_labels.txt")
CODE = ("scripts/exploratory/sentimix_routing.py", "scripts/exploratory/sentimix_cmi.py",
        "scripts/exploratory/sentimix_profile.py", "src", "docs/sentimix-routing-rule.md", str(PROMPT.as_posix()))
RUN, SEEDS, SEED = "xlmr_hinglish_p", S.SEEDS, 2027
BUDGETS, ALPHA, NO_GAIN = (0.1, 0.2, 0.3), 0.05, 0.0075
MIN_F1, MAX_BAD, MOSTLY_EN, HIGH_CMI, PER_LABEL = 0.55, 0.01, 0.8, 20.0, 5
ARMS = {"A": ("log_len",), "B": ("log_len", "cmi", "i_index", "switch_points", "en_ratio")}

PROMPT_HEAD = """You label the sentiment of tweets that mix Hindi and English. The Hindi is written in Latin letters, with informal and variable spelling. User names are replaced by @user and links are removed.

Give each tweet exactly one label for the overall sentiment that its writer expresses:
- positive: the writer expresses a positive feeling or attitude, such as happiness, praise, support, thanks or good wishes.
- negative: the writer expresses a negative feeling or attitude, such as anger, sadness, criticism, complaint or insult.
- neutral: the tweet expresses no clear sentiment, or positive and negative are balanced.

Examples:
"""
PROMPT_TAIL = """
The next message is one tweet. Answer with one line of JSON only, without explanation:
{"label": "positive"} or {"label": "negative"} or {"label": "neutral"}
"""


# ---------------- data ----------------

def _key(tok) -> str:
    return " ".join(w.lower() for w, _ in P.clean(tok))


def read_unlabelled(path) -> list[dict]:
    out, cur = [], None
    for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
        p = line.rstrip("\r").split("\t")
        if p[0] == "meta" and len(p) == 2:
            cur = {"id": p[1].strip(), "tok": []}
            out.append(cur)
        elif cur is not None and len(p) == 2 and p[0]:
            cur["tok"].append((p[0], p[1].strip()))
    return out


def mix_row(tok, en_words) -> dict:
    """Features from the language labels of the corpus; columns named as in mixlid, "vi" stands for Hindi."""
    from mixlid.metrics import cmi, i_index, switch_points

    langs = [P.MAP.get(t, "univ") for _, t in tok]
    words = [w.lower() for w, t in tok if t in P.MAP]
    long = [w in en_words for w in words if len(w) >= 3]
    n = len(words)
    return {"cmi": float(cmi(langs)), "i_index": float(i_index(langs)), "switch_points": int(switch_points(langs)),
            "en_ratio": langs.count("en") / max(1, n), "unk_ratio": 0.0, "no_diacritic_ratio": 0.0,
            "log_len": float(np.log1p(n)), "n_tokens": n, "en_share": float(np.mean(long)) if long else 0.0}


def prepare_test(train, dev, test, out, lock, en_words) -> dict:
    from mixlens.data.lock import hash_file, record_lock

    if lock.exists():
        raise SystemExit(f"Stop: {lock} exists, the test set is already locked")
    seen = {_key(r["tok"]) for f in (train, dev) for r in P.read(f)} | {""}
    raw, rows, mix = read_unlabelled(test), [], []
    for r in raw:
        if (key := _key(r["tok"])) in seen:
            continue
        seen.add(key)
        i = f"sentimix-hi-test-{r['id']}"
        rows.append({"id": i, "text": " ".join(w for w, _ in P.clean(r["tok"], user="@user")), "label": None})
        mix.append({"id": i, "mix": mix_row(P.clean(r["tok"]), en_words)})
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("Stop: duplicate test ids")
    out.mkdir(parents=True, exist_ok=True)
    S._dump(out / "test.jsonl", rows)
    S._dump(out / "test_mix.jsonl", mix)
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("# SentiMix Hinglish test text (rule P); labels are not part of the hash\n", encoding="utf-8")
    record_lock(lock, hash_file(out / "test.jsonl"), len(rows))
    s = lock.read_text(encoding="utf-8").replace("plan=vi-en-codemix-cmi", "rule=P")
    lock.write_text(s, encoding="utf-8", newline="\n")
    return {"raw": len(raw), "kept": len(rows), "dropped": len(raw) - len(rows)}


def dev_mix(dev_raw, dev_rows, en_words) -> list[dict]:
    raw = {f"sentimix-hi-dev-{r['id']}": r for r in P.read(dev_raw)}
    return [{"id": r["id"], "mix": mix_row(P.clean(raw[r["id"]]["tok"]), en_words)} for r in dev_rows]


def build_prompt(train) -> str:
    rng = np.random.default_rng(SEED)
    pick = []
    for lab in LABELS:
        pool = sorted((r for r in train if r["label"] == lab), key=lambda r: r["id"])
        pick += [pool[i] for i in rng.choice(len(pool), PER_LABEL, replace=False)]
    lines = [f"{' '.join(pick[i]['text'].split())} -> {pick[i]['label']}" for i in rng.permutation(len(pick))]
    return PROMPT_HEAD + "\n".join(lines) + "\n" + PROMPT_TAIL


def read_labels(text: str, ids) -> dict[str, str]:
    lines = [x.strip().split(",") for x in text.lstrip("\ufeff").splitlines() if x.strip()]
    rows = [(a.strip(), b.strip().lower()) for a, b in (x for x in lines if len(x) == 2) if a.strip().isdigit()]
    got = dict(rows)
    if len(got) != len(rows) or not set(ids) <= set(got) or set(got.values()) - set(LABELS):
        raise SystemExit("Stop: the test label file is not in the expected form (missing or repeated ids, or unknown labels)")
    return got


# ---------------- small model ----------------

def train(data, out, seed: int, fit, predict) -> None:
    from mixlens.routing.hf import TrainConfig
    from mixlens.routing.metrics import macro_f1
    from mixlens.routing.preds import Pred, write_preds

    tr = S._load(data / "train.jsonl")
    cfg = TrainConfig(S.MODEL, len(LABELS), seed)
    model, tok = fit(cfg, [r["text"] for r in tr], [LABELS.index(r["label"]) for r in tr])
    for split in ("dev", "test"):
        rows = S._load(data / f"{split}.jsonl")
        probs, _, lat = predict(model, tok, [r["text"] for r in rows], cfg.max_len)
        preds = [Pred(r["id"], RUN, seed, LABELS[int(np.argmax(p))], [float(x) for x in p], latency_ms=float(t))
                 for r, p, t in zip(rows, probs, lat)]
        write_preds(out / f"{RUN}_{seed}_{split}.jsonl", preds)
        if split == "dev":
            print(f"{RUN} seed {seed}: macro-F1 dev {macro_f1([r['label'] for r in rows], [p.pred for p in preds]):.3f}", flush=True)


# ---------------- router ----------------

def _arm(name):
    from mixlens.routing import router_data as RD
    from mixlens.routing import routers as R

    cols = [RD.MIX_FEATURES.index(f) for f in ARMS[name]]

    class Arm(R._Logistic):
        def features(self, X):
            return np.column_stack([RD.conf_features(X.probs), np.asarray(X.mix, float)[:, cols]])
    return Arm


def fit(dev):
    """Fit the routers of the paper (R-conf, R-full) and routers A and B on dev, with the same 5 folds and target."""
    from mixlens.routing import evaluate as E
    from mixlens.routing import router_data as RD
    from mixlens.routing import routers as R

    rd = RD.build(dev.ids, dev.gold, dev.small, dev.llm, dev.mix)
    st = E.fit_dev(dev, RD.choose_label({k: int(v.sum()) for k, v in rd.label_b.items()}))
    for key in st.rd.keys:
        for arm in ARMS:
            st.oof[key][arm], st.fitted[key][arm] = R.crossfit(_arm(arm), st.batches[key], st.rd.label(st.label, key), st.rd.folds)
    return st


def _test_scores(st, te) -> dict:
    from mixlens.routing import evaluate as E
    from mixlens.routing import routers as R

    out = {}
    for key in st.rd.keys:
        X = E.make_batch(te, key, None)
        for name in ("A", "B", st.rconf[RUN], "R-full"):
            out[name, key] = R.score_test(st.fitted[key][name], X)
    return out


def sends(st, te, scores=None, keep=None) -> dict:
    """Send exactly the share B of the texts (of `keep` if given) by the scores of A and B; one array per seed."""
    from mixlens.routing import metrics as M

    scores = scores or _test_scores(st, te)
    idx = np.arange(len(te.ids)) if keep is None else np.flatnonzero(keep)
    ids = [te.ids[i] for i in idx]
    return {(arm, B): [M.rank_send(scores[arm, k][idx], ids, B) for k in st.rd.keys] for arm in ARMS for B in BUDGETS}


def _ix(preds) -> np.ndarray:
    return np.asarray([LABELS.index(p.pred) if p.pred in LABELS else -1 for p in preds])


def compare(g, px, py, n_boot: int) -> dict:
    """Difference in macro-F1 (seed mean), 95% interval and one-sided p from a bootstrap over texts."""
    from mixlens.routing.followup import _ci, f1_idx

    f = lambda i: float(np.mean([f1_idx(g[i], a[i]) - f1_idx(g[i], b[i]) for a, b in zip(px, py)]))
    boots = np.asarray([f(i) for i in np.random.default_rng(SEED).integers(0, len(g), (n_boot, len(g)))])
    return {"delta_f1": f(np.arange(len(g))), "ci95": _ci(boots), "p_one_sided": float((1 + np.sum(boots <= 0)) / (n_boot + 1))}


def verdict(rows) -> str:
    if any(r["delta_f1"] > 0 and r["p_holm"] < ALPHA for r in rows):
        return "mixing helps"
    return "no useful gain" if all(r["ci95"][1] < NO_GAIN for r in rows) else "unclear"


def gate(dev, n_boot: int = 1000) -> dict:
    """Conditions of section 6, dev only. B - A is not computed here."""
    from mixlens.routing import metrics as M
    from mixlens.routing.followup import f1_idx

    st, g, llm = fit(dev), np.asarray([LABELS.index(x) for x in dev.gold]), _ix(dev.llm)
    smalls = [_ix(dev.small[k]) for k in st.rd.keys]
    f1 = {k[1]: f1_idx(g, p) for k, p in zip(st.rd.keys, smalls)}
    bad = float(np.mean(llm < 0))
    conf = []
    for B in BUDGETS:
        routed = [np.where(M.rank_send(st.oof[k][st.rconf[RUN]], dev.ids, B), llm, p) for k, p in zip(st.rd.keys, smalls)]
        c = compare(g, routed, smalls, n_boot)
        conf.append({"budget": B, "delta_f1": c["delta_f1"], "ci95": c["ci95"]})
    checks = {"small_model_f1": min(f1.values()) >= MIN_F1, "unparseable_below_1pct": bad < MAX_BAD,
              "routing_by_confidence_helps": any(c["ci95"][0] > 0 for c in conf)}
    return {"status": "exploratory", "split": "dev", "n": len(g), "f1_small": f1, "f1_llm": f1_idx(g, llm), "unparseable": bad,
            "router_label": st.label, "positives": {k[1]: int(v.sum()) for k, v in st.rd.label_b.items()}, "rconf": st.rconf[RUN],
            "rconf_minus_small": conf, "checks": checks, "pass": all(checks.values())}


def score_test(dev, te, n_boot: int = 1000) -> dict:
    from mixlens.routing import metrics as M
    from mixlens.routing.followup import f1_idx, holm

    st = fit(dev)
    keys, rc = st.rd.keys, st.rconf[RUN]
    g, llm = np.asarray([LABELS.index(x) for x in te.gold]), _ix(te.llm)
    smalls = [_ix(te.small[k]) for k in keys]
    scores = _test_scores(st, te)
    route = lambda ss, m: [np.where(s, llm[m], p[m]) for s, p in zip(ss, smalls)]
    full = np.arange(len(g))
    ss = sends(st, te, scores)
    out = {(a, B): route(ss[a, B], full) for a in ARMS for B in BUDGETS}
    main = [{"budget": B} | compare(g, out["B", B], out["A", B], n_boot) for B in BUDGETS]
    for r, p in zip(main, holm([r["p_one_sided"] for r in main])):
        r["p_holm"] = p

    def by_threshold(name, B):                      # as in H2: thresholds from the out-of-fold dev scores
        return route([M.apply_threshold(scores[name, k], M.threshold_for_budget(st.oof[k][name], dev.ids, B)) for k in keys], full)

    cmi = np.asarray([te.mix[i]["cmi"] for i in te.ids])
    keep = np.asarray([te.mix[i]["en_share"] for i in te.ids]) < MOSTLY_EN
    desc = {"rfull_minus_rconf": [{"budget": B} | compare(g, by_threshold("R-full", B), by_threshold(rc, B), n_boot) for B in BUDGETS]}
    for name, m in (("cmi_le20", cmi <= HIGH_CMI), ("cmi_gt20", cmi > HIGH_CMI)):
        i = np.flatnonzero(m)
        desc[name] = {"n": len(i), "f1_small": float(np.mean([f1_idx(g[i], p[i]) for p in smalls])), "f1_llm": f1_idx(g[i], llm[i]),
                      "b_minus_a": [{"budget": B} | compare(g[i], [x[i] for x in out["B", B]], [x[i] for x in out["A", B]], n_boot)
                                    for B in BUDGETS]}
    i, sk = np.flatnonzero(keep), sends(st, te, scores, keep)
    desc["without_mostly_english"] = {"n": len(i), "b_minus_a": [
        {"budget": B} | compare(g[i], route(sk["B", B], i), route(sk["A", B], i), n_boot) for B in BUDGETS]}
    desc["switches"] = [{"budget": B, "router": a,
                         "rescued": float(np.mean([np.sum(s & (llm == g) & (p != g)) for s, p in zip(ss[a, B], smalls)])),
                         "harmed": float(np.mean([np.sum(s & (llm != g) & (p == g)) for s, p in zip(ss[a, B], smalls)]))}
                        for B in BUDGETS for a in ARMS]
    desc["f1"] = {"small": [f1_idx(g, p) for p in smalls], "llm": f1_idx(g, llm),
                  **{f"{a}@{B}": float(np.mean([f1_idx(g, p) for p in out[a, B]])) for a, B in out}}
    return {"status": "exploratory", "split": "test", "n": len(g), "n_boot": n_boot, "seed": SEED, "router_label": st.label,
            "rconf": rc, "main": main, "verdict": verdict(main), "unparseable": float(np.mean(llm < 0)), "descriptive": desc}


# ---------------- commands ----------------

def check_may_open(gate_path, out, dirty: str) -> None:
    if not gate_path.exists() or not json.loads(gate_path.read_text(encoding="utf-8"))["pass"]:
        raise SystemExit("Stop: the dev conditions do not hold, the test labels stay closed")
    if dirty.strip():
        raise SystemExit(f"Stop: commit the code before opening the test labels:\n{dirty}")
    if out.exists():
        raise SystemExit(f"Stop: {out} exists; test is scored only once")


def load(split, gold: dict[str, str]):
    from mixlens.data.features import read_mix
    from mixlens.routing.evaluate import SplitData
    from mixlens.routing.preds import align, read_preds

    ids = sorted(gold)
    small = {(RUN, s): align(ids, read_preds(PREDS / f"{RUN}_{s}_{split}.jsonl")) for s in SEEDS}
    llm = align(ids, read_preds(PREDS / f"llm_{split}.jsonl"))
    return SplitData(ids, [gold[i] for i in ids], small, llm, read_mix(DATA / f"{split}_mix.jsonl"))


def _load_dev():
    return load("dev", {r["id"]: r["label"] for r in S._load(DATA / "dev.jsonl")})


def _write(path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(obj, indent=1))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "prompt", "train", "gate", "test"])
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--out", type=pathlib.Path, default=PREDS)
    a = ap.parse_args()
    if a.cmd == "prepare":
        en = {w.strip().lower() for w in open("data/raw/en_words_scowl50.txt", encoding="utf-8")}
        tr, dv = (P.ROOT / f for f in P.FILES["hinglish"])
        print(prepare_test(tr, dv, TEST_TEXT, DATA, LOCK, en))
        S._dump(DATA / "dev_mix.jsonl", dev_mix(dv, S._load(DATA / "dev.jsonl"), en))
    elif a.cmd == "prompt":
        PROMPT.write_text(build_prompt(S._load(DATA / "train.jsonl")), encoding="utf-8", newline="\n")
        print(PROMPT.read_text(encoding="utf-8"))
    elif a.cmd == "train":
        if a.seed is None:
            ap.error("train needs --seed")
        from mixlens.routing import hf
        train(a.data, a.out, a.seed, hf.fine_tune, hf.predict)
    elif a.cmd == "gate":
        if OUT.exists():
            raise SystemExit("Stop: test is already scored, the dev conditions are not recomputed")
        _write(GATE, gate(_load_dev()))
    else:
        git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True, check=True).stdout
        check_may_open(GATE, OUT, git("status", "--porcelain", "--", *CODE))
        from mixlens.data.lock import verify_test
        verify_test(DATA / "test.jsonl", LOCK, ACCESS, purpose="rule P: read test labels, score once")
        dev, ids = _load_dev(), [r["id"] for r in S._load(DATA / "test.jsonl")]
        num = lambda i: i.rsplit("-", 1)[1]
        load("test", {i: LABELS[0] for i in ids})             # all predictions must be there before the labels are read
        lab = read_labels(zipfile.ZipFile(TEST_LABELS[0]).read(TEST_LABELS[1]).decode("utf-8"), {num(i) for i in ids})
        te = load("test", {i: lab[num(i)] for i in ids})
        _write(OUT, score_test(dev, te) | {"commit": git("rev-parse", "HEAD").strip(),
                                           "scored_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
