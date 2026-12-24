import json

import numpy as np
import pytest

from mixlens.routing import preds as P


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _row(i, pred="positive", probs=(0.1, 0.2, 0.7), **kw):
    return {"id": i, "model": "phobert", "seed": 13, "pred": pred, "probs": list(probs) if probs else None, **kw}


def test_read_preds_and_validation(tmp_path):
    p = tmp_path / "a.jsonl"
    _write(p, [_row("x"), _row("y", pred="negative", probs=(0.8, 0.1, 0.1), mc_probs=[[0.7, 0.2, 0.1]] * 2)])
    got = P.read_preds(p)
    assert set(got) == {"x", "y"} and got["y"].mc_probs == [[0.7, 0.2, 0.1]] * 2
    assert got["x"].latency_ms is None
    _write(p, [_row("x", probs=(0.5, 0.5))])
    with pytest.raises(ValueError):
        P.read_preds(p)                                   # one class missing
    _write(p, [_row("x", pred="good")])
    with pytest.raises(ValueError):
        P.read_preds(p)                                   # unknown label
    _write(p, [_row("x"), _row("x")])
    with pytest.raises(ValueError):
        P.read_preds(p)                                   # duplicate id


def test_llm_pred_none_kept(tmp_path):
    p = tmp_path / "llm.jsonl"
    _write(p, [{"id": "x", "model": "llm", "seed": 2027, "pred": None, "probs": None}])
    assert P.read_preds(p)["x"].pred is None


def test_write_roundtrip(tmp_path):
    p = tmp_path / "o.jsonl"
    rows = [P.Pred("b", "xlmr", 42, "neutral", [0.2, 0.5, 0.3]), P.Pred("a", "xlmr", 42, "negative", [0.6, 0.3, 0.1])]
    P.write_preds(p, rows)
    back = P.read_preds(p)
    assert list(back) == ["a", "b"] and back["b"].probs == [0.2, 0.5, 0.3]
    assert "text" not in p.read_text(encoding="utf-8")


def test_align_and_arrays():
    gold = {"a": "negative", "b": "positive"}
    preds = {"b": P.Pred("b", "m", 1, "positive", [0.1, 0.1, 0.8]), "a": P.Pred("a", "m", 1, None, None)}
    ids = sorted(gold)
    rows = P.align(ids, preds)
    assert [r.id for r in rows] == ids
    assert P.correct(rows, [gold[i] for i in ids]).tolist() == [False, True]    # None counts as wrong
    with pytest.raises(KeyError):
        P.align(["a", "b", "c"], preds)
    m = P.probs_matrix([preds["b"]])
    assert m.shape == (1, 3) and np.isclose(m.sum(), 1.0)


def test_read_gold(tmp_path):
    p = tmp_path / "dev.jsonl"
    _write(p, [{"id": "a", "text": "t", "label": "neutral"}, {"id": "b", "text": "u", "label": "positive"}])
    assert P.read_gold(p) == {"a": "neutral", "b": "positive"}
