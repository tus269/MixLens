import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "scripts" / "exploratory"))
import sentimix_routing as Q  # noqa: E402
from mixlens.data.lock import hash_file, latest_lock  # noqa: E402
from mixlens.data.schema import LABELS  # noqa: E402
from mixlens.routing.evaluate import SplitData  # noqa: E402
from mixlens.routing.preds import Pred  # noqa: E402

GOOD, BAD, OK = [("good", "Eng"), ("hai", "Hin")], [("bad", "Eng")], [("theek", "Hin"), ("hai", "Hin")]
NEW = [("nice", "Eng"), ("yaar", "Hin"), ("movie", "Eng"), ("!", "O")]


def _conll(path, rows):
    path.write_text("\n\n".join("\n".join(["\t".join(["meta", *map(str, m)])] + [f"{w}\t{t}" for w, t in toks])
                                for m, toks in rows) + "\n", encoding="utf-8")


def _raw(tmp_path):
    _conll(tmp_path / "tr.txt", [((1, "positive"), GOOD), ((2, "negative"), BAD)])
    _conll(tmp_path / "dv.txt", [((7, "neutral"), OK)])
    _conll(tmp_path / "te.txt", [((10,), GOOD), ((11,), OK), ((12,), NEW), ((13,), NEW), ((14,), [("yaar", "Hin")])])
    return [tmp_path / f for f in ("tr.txt", "dv.txt", "te.txt")]


def _read(p):
    return [json.loads(x) for x in p.open(encoding="utf-8")]


def test_prepare_test_drops_overlap_has_no_label_and_is_locked(tmp_path):
    out, lock = tmp_path / "out", tmp_path / "lock.md"
    n = Q.prepare_test(*_raw(tmp_path), out, lock, {"nice", "movie"})
    rows = _read(out / "test.jsonl")
    assert [r["id"] for r in rows] == ["sentimix-hi-test-12", "sentimix-hi-test-14"]
    assert all(r["label"] is None for r in rows) and n == {"raw": 5, "kept": 2, "dropped": 3}
    assert latest_lock(lock) == hash_file(out / "test.jsonl")
    with pytest.raises(SystemExit):                       # a locked set is not rebuilt
        Q.prepare_test(*_raw(tmp_path), out, lock, set())


def test_mix_features_come_from_corpus_tags():
    f = Q.mix_row(NEW, {"nice", "movie"})
    assert f["switch_points"] == 2 and f["en_ratio"] == pytest.approx(2 / 3) and f["n_tokens"] == 3
    assert f["cmi"] == pytest.approx(100 / 3) and f["log_len"] == pytest.approx(np.log(4)) and f["en_share"] == pytest.approx(2 / 3)
    assert f["unk_ratio"] == f["no_diacritic_ratio"] == 0.0


def test_prompt_examples_are_balanced_fixed_and_from_train():
    train = [{"id": str(i), "text": f"post {i}\nline", "label": LABELS[i % 3]} for i in range(60)]
    p = Q.build_prompt(train)
    ex = [x for x in p.splitlines() if x.startswith("post ")]
    assert len(ex) == 15 and all(sum(x.endswith("-> " + lab) for x in ex) == 5 for lab in LABELS)
    assert p == Q.build_prompt(train) and '{"label": "positive"}' in p


def test_read_labels_is_strict():
    assert Q.read_labels("\ufeffUid,Sentiment\n1,positive\r\n2,negative\n", {"1", "2"}) == {"1": "positive", "2": "negative"}
    for bad, ids in (("Uid,Sentiment\n1,positive\n", {"1", "2"}), ("Uid,Sentiment\n1,happy\n", {"1"}),
                     ("Uid,Sentiment\n1,positive\n1,negative\n", {"1"})):
        with pytest.raises(SystemExit):
            Q.read_labels(bad, ids)


@pytest.mark.parametrize("d,p,hi,want", [
    ((0.01, 0.001, 0.0), (0.01, 0.4, 0.5), (0.02, 0.01, 0.01), "mixing helps"),
    ((0.001, 0.0, 0.0), (0.4, 0.5, 0.5), (0.005, 0.004, 0.0074), "no useful gain"),
    ((0.001, 0.0, 0.0), (0.4, 0.5, 0.5), (0.005, 0.004, 0.0075), "unclear"),
    ((-0.01, 0.0, 0.0), (0.01, 0.5, 0.5), (0.02, 0.01, 0.01), "unclear")])
def test_verdict(d, p, hi, want):
    rows = [{"delta_f1": a, "p_holm": b, "ci95": [-0.1, c]} for a, b, c in zip(d, p, hi)]
    assert Q.verdict(rows) == want


def _fake(beta, n=1500, seed=0, acc=0.7):
    """The LLM is right more often on mixed texts when beta > 0; the small model does not change with mixing."""
    r = np.random.default_rng(seed)
    g = r.integers(0, 3, n)
    ids = [f"s{seed}-{i:05d}" for i in range(n)]
    cmi = r.uniform(0, 50, n)
    mix = {i: {"cmi": c, "i_index": float(r.random()), "switch_points": int(r.integers(0, 9)), "en_ratio": float(r.random()),
               "unk_ratio": 0.0, "no_diacritic_ratio": 0.0, "n_tokens": 10, "log_len": float(np.log(11)), "en_share": 0.3}
           for i, c in zip(ids, cmi)}
    ok = r.random(n) < 1 / (1 + np.exp(-(np.log(acc / (1 - acc)) + beta * (cmi - 25) / 14)))
    lp = np.where(ok, g, (g + r.integers(1, 3, n)) % 3)
    llm = [Pred(i, "llm", 2027, LABELS[k], input_tokens=100, output_tokens=8, latency_ms=1.0) for i, k in zip(ids, lp)]
    small = {}
    for s in Q.SEEDS:
        logit = r.normal(0, 1, (n, 3)) + 1.3 * np.eye(3)[g]
        pr = np.exp(logit) / np.exp(logit).sum(1, keepdims=True)
        small[(Q.RUN, s)] = [Pred(i, Q.RUN, s, LABELS[int(q.argmax())], q.tolist(), latency_ms=1.0) for i, q in zip(ids, pr)]
    return SplitData(ids, [LABELS[k] for k in g], small, llm, mix)


def test_main_contrast_finds_planted_effect_and_not_an_absent_one():
    hit = Q.score_test(_fake(2.0), _fake(2.0, seed=1), n_boot=100)
    assert hit["verdict"] == "mixing helps" and [r["budget"] for r in hit["main"]] == [0.1, 0.2, 0.3]
    miss = Q.score_test(_fake(0.0, seed=2), _fake(0.0, seed=3), n_boot=100)
    assert miss["verdict"] != "mixing helps"
    assert {"rfull_minus_rconf", "cmi_le20", "cmi_gt20", "without_mostly_english", "switches", "f1"} <= set(hit["descriptive"])


def test_both_routers_send_exactly_the_budget():
    dev, te = _fake(0.5), _fake(0.5, seed=1, n=1001)
    sends = Q.sends(Q.fit(dev), te)
    for B in Q.BUDGETS:
        for arm in "AB":
            assert all(s.sum() == round(B * 1001) for s in sends[arm, B])


def test_gate_passes_and_each_condition_can_fail():
    d = _fake(0.0)
    assert Q.gate(d, n_boot=100)["pass"]
    assert not Q.gate(_fake(0.0, acc=0.34), n_boot=100)["checks"]["routing_by_confidence_helps"]
    for p in d.llm[:20]:
        p.pred = None
    assert not Q.gate(d, n_boot=100)["checks"]["unparseable_below_1pct"]
    weak = _fake(0.0)
    weak.small = {k: [Pred(p.id, p.model, p.seed, LABELS[0], [1.0, 0.0, 0.0]) for p in v] for k, v in weak.small.items()}
    assert not Q.gate(weak, n_boot=20)["checks"]["small_model_f1"]


def test_test_labels_are_read_only_after_gate_with_committed_code_and_once(tmp_path):
    gate, out = tmp_path / "gate.json", tmp_path / "test.json"
    with pytest.raises(SystemExit, match="dev"):
        Q.check_may_open(gate, out, dirty="")
    gate.write_text(json.dumps({"pass": False}), encoding="utf-8")
    with pytest.raises(SystemExit, match="dev"):
        Q.check_may_open(gate, out, dirty="")
    gate.write_text(json.dumps({"pass": True}), encoding="utf-8")
    with pytest.raises(SystemExit, match="commit"):
        Q.check_may_open(gate, out, dirty=" M scripts/exploratory/sentimix_routing.py")
    Q.check_may_open(gate, out, dirty="")
    out.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="only once"):
        Q.check_may_open(gate, out, dirty="")


def test_train_predicts_dev_and_test_from_the_same_model(tmp_path):
    for s in ("train", "dev", "test"):
        rows = [{"id": f"{s}{i}", "text": f"{s} {i}", "label": None if s == "test" else LABELS[i % 3]} for i in range(6)]
        (tmp_path / f"{s}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    fits = []

    def fit(cfg, texts, labels):
        fits.append((cfg.seed, len(texts), len(labels)))
        return "m", "t"

    def predict(model, tok, texts, max_len):
        return np.tile([0.2, 0.3, 0.5], (len(texts), 1)), None, np.ones(len(texts))
    Q.train(tmp_path, tmp_path, 13, fit, predict)
    assert fits == [(13, 6, 6)]
    for s in ("dev", "test"):
        assert [r["id"] for r in _read(tmp_path / f"{Q.RUN}_13_{s}.jsonl")] == [f"{s}{i}" for i in range(6)]
