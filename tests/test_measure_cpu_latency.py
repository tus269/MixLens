"""Tests for scripts/measure_cpu_latency.py (decision R3: PhoBERT CPU latency on 200 dev samples)."""
import json

import pytest

from routing_fixtures import load_script

mcl = load_script("measure_cpu_latency")


class Clock:
    """Fake clock (seconds): advances only when seg/infer 'spend' time."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def spend(self, ms):
        self.t += ms / 1000


def test_measure_counts_segment_and_forward_and_skips_warmup():
    clock = Clock()
    calls = []

    def seg_one(text):
        calls.append(("seg", text))
        clock.spend(2.0)
        return text.upper()

    def infer_one(text):
        calls.append(("infer", text))
        clock.spend(8.0)

    texts = [f"câu {i}" for i in range(5)]
    out = mcl.measure(texts, seg_one, infer_one, warmup=2, clock=clock)
    assert out["n"] == 5 and out["warmup"] == 2
    assert out["mean_latency_ms"] == pytest.approx(10.0)
    assert out["median_latency_ms"] == pytest.approx(10.0)
    assert len(out["latencies_ms"]) == 5
    # 2 warm-up + 5 timed comments, each segmented and then run forward on the segmented text
    assert len(calls) == 2 * (2 + 5)
    assert calls[1] == ("infer", "CÂU 0")


def test_measure_rejects_bad_sizes():
    with pytest.raises(ValueError):
        mcl.measure([], lambda t: t, lambda t: None, warmup=0)
    with pytest.raises(ValueError):
        mcl.measure(["a"], lambda t: t, lambda t: None, warmup=2)


def test_first_n_dev_in_file_order(tmp_path):
    d = tmp_path / "processed"
    d.mkdir()
    rows = [{"id": f"d{i}", "text": f"t{i}", "label": "neutral"} for i in range(10)]
    (d / "dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert mcl.first_n_dev(d, 3) == ["t0", "t1", "t2"]
    with pytest.raises(ValueError):
        mcl.first_n_dev(d, 11)


def test_main_writes_json_with_fake_backend(tmp_path):
    d = tmp_path / "processed"
    d.mkdir()
    rows = [{"id": f"d{i}", "text": f"t{i}", "label": "neutral"} for i in range(30)]
    (d / "dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "routing" / "cpu_latency.json"
    backend = lambda args: (lambda t: t, lambda t: None, {"torch": "fake", "threads": 1})
    rc = mcl.main(["--data-dir", str(d), "--out", str(out), "--n", "25", "--warmup", "5"], backend=backend)
    assert rc == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["n"] == 25 and res["warmup"] == 5
    assert res["model_id"] == "vinai/phobert-base"
    assert res["segmenter"] == "rdrsegmenter"
    assert res["head"] == "untrained"
    assert res["batch_size"] == 1
    assert res["env"]["torch"] == "fake"
    assert "measured_at" in res and "mean_latency_ms" in res
    assert "latencies_ms" not in res   # only a summary is written, no per-sample rows


def test_main_never_touches_test_split(tmp_path):
    d = tmp_path / "processed"
    d.mkdir()
    (d / "dev.jsonl").write_text("".join(json.dumps({"id": i, "text": "x"}) + "\n" for i in range(3)),
                                 encoding="utf-8")
    seen = []
    backend = lambda args: (lambda t: t, lambda t: seen.append(t), {})
    mcl.main(["--data-dir", str(d), "--out", str(tmp_path / "o.json"), "--n", "2", "--warmup", "1"],
             backend=backend)
    assert not (d / "test.jsonl").exists()
    assert len(seen) == 3
