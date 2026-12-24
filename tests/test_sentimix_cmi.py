import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "scripts" / "exploratory"))
import sentimix_cmi as S  # noqa: E402
import sentimix_profile as P  # noqa: E402


def test_clean_masks_users_and_drops_links():
    tok = [("RT", "Eng"), ("@", "O"), ("JoRo", "Hin"), ("_", "O"), ("NFL", "Eng"), ("bahut", "Hin"), ("https", "Eng"),
           ("//", "O"), ("t", "Eng"), (".", "O"), ("co", "Eng"), ("/", "O"), ("Xy1", "Eng"), ("good", "Eng")]
    assert P.clean(tok) == [("RT", "Eng"), ("bahut", "Hin"), ("good", "Eng")]
    assert " ".join(w for w, _ in P.clean(tok, user="@user")) == "RT @user bahut good"


def test_link_without_known_shape_ends_the_text():
    assert P.clean([("a", "Eng"), ("https", "Eng"), ("…", "O")]) == [("a", "Eng")]


def test_user_ending_in_underscore_does_not_swallow_the_link():
    tok = [("@", "O"), ("foo", "Hin"), ("_", "O"), ("https", "Eng"), ("//", "O"), ("t", "Eng"), (".", "O"), ("co", "Eng"),
           ("/", "O"), ("X", "Eng")]
    assert P.clean(tok) == []


def _write(path, rows):
    path.write_text("\n\n".join("\n".join([f"meta\t{i}\t{lab}"] + [f"{w}\t{t}" for w, t in toks]) for i, lab, toks in rows)
                    + "\n", encoding="utf-8")


def test_prepare_removes_duplicates_and_dev_overlap(tmp_path):
    a, b, c = [("good", "Eng"), ("hai", "Hin")], [("bad", "Eng")], [("theek", "Hin")]
    _write(tmp_path / "tr.txt", [(1, "positive", a), (2, "negative", b), (3, "negative", b), (4, "neutral", c)])
    _write(tmp_path / "dv.txt", [(1, "positive", a), (9, "positive", a)])
    n = S.prepare(tmp_path / "tr.txt", tmp_path / "dv.txt", tmp_path / "out", {"good", "bad"})
    read = lambda f: [json.loads(x) for x in (tmp_path / "out" / f).open(encoding="utf-8")]
    assert [r["text"] for r in read("train.jsonl")] == ["bad", "theek"]
    assert [r["text"] for r in read("dev.jsonl")] == ["good hai"]
    assert set(read("train.jsonl")[0]) == {"id", "text", "label"}
    f = read("dev_features.jsonl")[0]
    assert f["cmi"] == 50.0 and f["i_index"] == 1.0 and f["n_words"] == 2 and f["en_share"] == 0.5
    assert n == {"train": 2, "dev": 1, "train_dropped": 2, "dev_dropped": 1}


@pytest.mark.parametrize("d,lo,hi,ctl,want", [
    (0.008, 0.002, 0.014, 0.0005, "signal"), (0.004, 0.001, 0.007, 0.0, "no useful gain"),
    (0.001, -0.002, 0.005, 0.0, "no useful gain"), (0.004, -0.004, 0.012, 0.0, "unclear"),
    (0.02, 0.01, 0.03, 0.003, "invalid"), (0.02, 0.01, 0.03, -0.003, "invalid")])
def test_verdict(d, lo, hi, ctl, want):
    assert S.verdict(d, lo, hi, ctl) == want


def _fake(beta, n=2500, seed=0):
    r = np.random.default_rng(seed)
    cmi, ii, words = r.uniform(0, 50, n), r.uniform(0, 1, n), r.integers(4, 30, n)
    probs, errs = [], []
    for _ in range(3):
        p = r.dirichlet([1.2, 1, 1], n)
        z = 1.0 - 3.0 * p.max(1) + beta * (cmi - 25) / 14
        probs.append(p)
        errs.append(r.random(n) < 1 / (1 + np.exp(-z)))
    return probs, errs, cmi, ii, words


def test_analysis_finds_a_planted_effect_and_no_effect_when_absent():
    hit = S.analyse(*_fake(0.7), n_boot=100, n_shuffle=3)
    none = S.analyse(*_fake(0.0), n_boot=100, n_shuffle=3)
    assert hit["verdict"] == "signal" and hit["delta_auc"] > 0.02
    assert none["verdict"] != "signal" and abs(none["delta_auc"]) < 0.005
    assert abs(hit["control_mean"]) <= 0.002


def test_train_writes_dev_only(tmp_path):
    for s in ("train", "dev"):
        (tmp_path / f"{s}.jsonl").write_text(json.dumps({"id": s, "text": "x", "label": "neutral"}) + "\n", encoding="utf-8")
    seen = []

    def fit(cfg, texts, labels):
        seen.append((cfg.model_name, cfg.lr, cfg.epochs, cfg.batch_size, cfg.max_len, cfg.seed, labels))
        return None, None
    S.train(tmp_path, tmp_path / "p", 13, fit, lambda m, t, x, n: (np.array([[.1, .8, .1]]), None, np.array([1.])))
    assert seen == [("FacebookAI/xlm-roberta-base", 2e-5, 5, 32, 256, 13, [1])]
    assert [p.name for p in (tmp_path / "p").iterdir()] == ["xlmr_hinglish_13_dev.jsonl"]
