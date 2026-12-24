import importlib.util
import json
import pathlib

import numpy as np
import pytest

from mixlens.routing import router_data as RD
from mixlens.routing.preds import Pred, write_preds

LABS = ["negative", "neutral", "positive"]


def test_conf_features():
    f = RD.conf_features(np.array([[0.7, 0.2, 0.1], [1 / 3, 1 / 3, 1 / 3]]))
    assert np.allclose(f[0, :2], [0.7, 0.5])
    assert np.isclose(f[1, 2], np.log(3)) and np.isclose(f[1, 1], 0.0)


def test_router_labels_by_hand():
    small_ok = np.array([True, False, False, True])
    llm_ok = np.array([True, True, False, False])
    a, b = RD.router_labels(small_ok, llm_ok)
    assert a.tolist() == [0, 1, 1, 0]
    assert b.tolist() == [0, 1, 0, 0]


def test_folds_deterministic_and_stratified():
    y = np.array([1] * 20 + [0] * 80)
    f1, f2 = RD.make_folds(y), RD.make_folds(y)
    assert (f1 == f2).all() and set(f1.tolist()) == set(range(5))
    for k in range(5):
        assert (y[f1 == k] == 1).sum() == 4 and (f1 == k).sum() == 20


def test_choose_label_rule():
    assert RD.choose_label({"phobert_13": 200, "xlmr_13": 150}) == "b"
    assert RD.choose_label({"phobert_13": 200, "xlmr_13": 149}) == "a"


def _synthetic(n=60):
    ids = [f"d{i:03d}" for i in range(n)]
    rng = np.random.default_rng(0)
    gold = {i: LABS[k % 3] for k, i in enumerate(ids)}
    small = {}
    for m in ("phobert", "xlmr"):
        for s in (13, 42):
            rows = []
            for i in ids:
                p = rng.dirichlet([1, 1, 1])
                rows.append(Pred(i, m, s, LABS[int(p.argmax())], p.tolist()))
            small[(m, s)] = rows
    llm = [Pred(i, "llm", 2027, gold[i] if k % 4 else None) for k, i in enumerate(ids)]
    mix = {i: {"cmi": float(k % 30), "i_index": 0.1, "switch_points": k % 3, "en_ratio": 0.2, "unk_ratio": 0.0,
               "no_diacritic_ratio": 0.5, "log_len": 2.0, "n_tokens": 5 + k % 7} for k, i in enumerate(ids)}
    return ids, gold, small, llm, mix


def test_build_and_rows_have_no_text():
    ids, gold, small, llm, mix = _synthetic()
    rd = RD.build(ids, [gold[i] for i in ids], small, llm, mix)
    assert rd.mix.shape == (60, 7) and rd.n_tokens.tolist()[:3] == [5, 6, 7]
    assert set(rd.keys) == {("phobert", 13), ("phobert", 42), ("xlmr", 13), ("xlmr", 42)}
    k = ("phobert", 13)
    small_ok = np.array([p.pred == gold[i] for p, i in zip(small[k], ids)])
    assert (rd.label_a[k] == (~small_ok).astype(int)).all()
    rows = RD.to_rows(rd)
    assert len(rows) == 60 and "fold" in rows[0] and "phobert_13.label_b" in rows[0]
    assert "text" not in json.dumps(rows)
    with pytest.raises(KeyError):
        RD.build(ids + ["zzz"], [gold[i] for i in ids] + ["neutral"], small, llm, mix)


def test_script(tmp_path):
    ids, gold, small, llm, mix = _synthetic()
    proc = tmp_path / "processed"
    proc.mkdir()
    (proc / "dev.jsonl").write_text("".join(json.dumps({"id": i, "text": "x", "label": gold[i]}) + "\n" for i in ids),
                                    encoding="utf-8")
    (proc / "dev_mix.jsonl").write_text("".join(json.dumps({"id": i, "mix": mix[i]}) + "\n" for i in ids),
                                        encoding="utf-8")
    pd = tmp_path / "preds"
    for (m, s), rows in small.items():
        write_preds(pd / f"{m}_{s}_dev.jsonl", rows)
    write_preds(pd / "llm_dev.jsonl", llm)
    out = tmp_path / "routing"
    p = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "build_router_data.py"
    spec = importlib.util.spec_from_file_location("brd", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--data-dir", str(proc), "--preds-dir", str(pd), "--out-dir", str(out),
                     "--seeds", "13", "42"]) == 0
    choice = json.loads((out / "router_label_choice.json").read_text(encoding="utf-8"))
    assert choice["label"] == "a" and choice["counts_b"]["phobert_13"] < 150 and "meta" in choice
    assert choice["decided"] is False
    lines = (out / "router_data_dev.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 60
