import importlib.util
import json
import pathlib

import pytest

from mixlens.routing.preds import Pred
from mixlens.routing.sanity import problems

_p = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "sanity_check_preds.py"
_s = importlib.util.spec_from_file_location("sanity_check_preds", _p)
sc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(sc)

LABS = ["negative", "neutral", "positive"]
ONEHOT = {"negative": [0.8, 0.1, 0.1], "neutral": [0.1, 0.8, 0.1], "positive": [0.1, 0.1, 0.8]}


def _good(n=30):
    gold = [LABS[i % 3] for i in range(n)]
    preds = [Pred(f"s{i}", "phobert", 13, g, ONEHOT[g]) for i, g in enumerate(gold)]
    return preds, gold


def test_clean_file_has_no_problems():
    preds, gold = _good()
    assert problems(preds, gold) == []
    assert problems(preds, None) == []


def test_nan_and_sum():
    preds, gold = _good()
    preds[0].probs = [float("nan"), 0.5, 0.5]
    preds[1].probs = [0.5, 0.5, 0.5]
    msg = " ".join(problems(preds, gold))
    assert "NaN" in msg and "sum differs" in msg


def test_collapse_to_one_class():
    preds, gold = _good()
    for p in preds[:28]:
        p.pred, p.probs = "positive", ONEHOT["positive"]
    assert any("90%" in m for m in problems(preds, None))


def test_low_dev_f1_only_with_gold():
    preds, gold = _good()
    shifted = [LABS[(LABS.index(g) + 1) % 3] for g in gold]
    for p, s in zip(preds, shifted):
        p.pred, p.probs = s, ONEHOT[s]
    assert any("F1" in m for m in problems(preds, gold))
    assert problems(preds, None) == []                # test: no F1 computed


def test_script_exit_codes(tmp_path):
    preds, gold = _good()
    d = tmp_path / "data"
    d.mkdir()
    (d / "dev.jsonl").write_text("".join(json.dumps({"id": p.id, "text": "x", "label": g}) + "\n"
                                         for p, g in zip(preds, gold)), encoding="utf-8")
    pf = tmp_path / "phobert_13_dev.jsonl"
    pf.write_text("".join(json.dumps(p.__dict__) + "\n" for p in preds), encoding="utf-8")
    assert sc.main([str(pf), "--data-dir", str(d)]) == 0
    bad = tmp_path / "phobert_13_test.jsonl"
    preds[0].probs = [float("nan"), 0, 1]
    bad.write_text("".join(json.dumps(p.__dict__) + "\n" for p in preds), encoding="utf-8")
    assert sc.main([str(bad), "--data-dir", str(d)]) == 1   # test file: test.jsonl is not read


def test_split_from_name():
    assert sc.split_of(pathlib.Path("results/preds/xlmr_42_test.jsonl")) == "test"
    with pytest.raises(SystemExit):
        sc.split_of(pathlib.Path("x.jsonl"))
