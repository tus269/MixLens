import importlib.util
import json

import numpy as np
import pytest

from mixlens.data.lock import canonical_hash
from mixlens.routing.preds import read_preds
from routing_fixtures import load_script

ts = load_script("train_small")
LABS = ["negative", "neutral", "positive"]


class FakeTrainer:
    def __init__(self):
        self.seen = []

    def fit(self, texts, labels):
        self.seen.append(("fit", len(texts)))

    def predict(self, texts, mc):
        self.seen.append(("predict", len(texts)))
        n = len(texts)
        probs = np.tile([0.1, 0.2, 0.7], (n, 1))
        probs[::2] = [0.7, 0.2, 0.1]
        mcs = np.repeat(probs[:, None, :], mc, axis=1) if mc else None
        return probs, mcs, np.full(n, 5.0)


def _data(tmp_path, ok=True):
    d = tmp_path / "processed"
    d.mkdir()
    rows = {}
    for s, n in (("train", 8), ("dev", 6), ("test", 4)):
        rows[s] = [{"id": f"{s}{i}", "text": f"câu {i}", "label": LABS[0] if i % 2 == 0 else LABS[2]} for i in range(n)]
        (d / f"{s}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[s]),
                                      encoding="utf-8")
    log = tmp_path / "log.md"
    sha = canonical_hash(rows["test"]) if ok else "f" * 64
    log.write_text(f"- 2026-12-20 · lock · plan=vi-en-codemix-cmi · test_sha256={sha} n=4\n", encoding="utf-8")
    return d, log


def _args(tmp_path, d, log, *extra):
    return ["--model", "xlmr", "--seed", "13", "--data-dir", str(d), "--out", str(tmp_path / "preds"),
            "--log", str(log), "--access-log", str(tmp_path / "access.log"), *extra]


def test_writes_schema_and_prints_dev_only(tmp_path, capsys):
    d, log = _data(tmp_path)
    t = FakeTrainer()
    assert ts.main(_args(tmp_path, d, log, "--mc-dropout", "3"), trainer=t) == 0
    assert t.seen == [("fit", 8), ("predict", 6), ("predict", 4)]
    dev = read_preds(tmp_path / "preds" / "xlmr_13_dev.jsonl")
    test = read_preds(tmp_path / "preds" / "xlmr_13_test.jsonl")
    assert len(dev) == 6 and len(test) == 4
    p = dev["dev0"]
    assert p.pred == "negative" and p.model == "xlmr" and p.seed == 13 and len(p.mc_probs) == 3 and p.latency_ms == 5.0
    out = capsys.readouterr().out
    assert "macro-F1 dev 0.667" in out and out.count("F1") == 1      # 3 fixed classes, neutral absent → 2/3
    assert "train_small xlmr 13" in (tmp_path / "access.log").read_text(encoding="utf-8")


def test_refuses_before_training_when_hash_mismatch(tmp_path):
    d, log = _data(tmp_path, ok=False)
    t = FakeTrainer()
    assert ts.main(_args(tmp_path, d, log), trainer=t) == 2
    assert t.seen == []


def test_segmenter_none_and_unknown():
    assert ts.make_segmenter("none")(["a b"]) == ["a b"]
    with pytest.raises(SystemExit):
        ts.make_segmenter("x")


@pytest.mark.skipif(importlib.util.find_spec("transformers") is None, reason="needs transformers (runs on GPU)")
def test_hf_tiny_model_runs():
    from mixlens.routing import hf
    cfg = hf.TrainConfig("hf-internal-testing/tiny-xlm-roberta", 3, 13, epochs=1,
                         batch_size=2, max_len=16, fp16=False)
    model, tok = hf.fine_tune(cfg, ["a", "b", "c", "d"], [0, 1, 2, 0])
    probs, mc, lat = hf.predict(model, tok, ["a", "b"], 16, mc_passes=2)
    assert probs.shape == (2, 3) and mc.shape == (2, 2, 3) and len(lat) == 2


def test_run_name_and_extra_inputs(tmp_path):
    d, log = _data(tmp_path)
    extra = tmp_path / "attack_dev.jsonl"
    extra.write_text("".join(json.dumps({"id": f"dev{i}#k1", "orig": f"dev{i}", "text": f"câu {i} with"},
                                        ensure_ascii=False) + "\n" for i in range(3)), encoding="utf-8")
    t = FakeTrainer()
    assert ts.main(_args(tmp_path, d, log, "--run-name", "xlmr_alt", "--extra", f"attack_dev={extra}"), trainer=t) == 0
    assert t.seen[-1] == ("predict", 3)
    out = tmp_path / "preds"
    assert (out / "xlmr_alt_13_dev.jsonl").exists() and not (out / "xlmr_13_dev.jsonl").exists()
    ex = read_preds(out / "xlmr_alt_13_attack_dev.jsonl")
    assert set(ex) == {"dev0#k1", "dev1#k1", "dev2#k1"} and ex["dev0#k1"].model == "xlmr_alt"


def test_extra_name_must_not_clash_with_splits(tmp_path):
    d, log = _data(tmp_path)
    assert ts.main(_args(tmp_path, d, log, "--extra", f"dev={tmp_path / 'x.jsonl'}"), trainer=FakeTrainer()) == 2


def test_underthesea_is_lazy(monkeypatch):
    import sys
    import types
    fake = types.ModuleType("underthesea")
    fake.word_tokenize = lambda t, format=None: t.replace("học sinh", "học_sinh")
    monkeypatch.setitem(sys.modules, "underthesea", fake)
    assert ts.make_segmenter("underthesea")(["học sinh giỏi"]) == ["học_sinh giỏi"]
