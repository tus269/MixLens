import csv
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name):
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


sc = _load("sample_for_check")
kp = _load("kappa")


def _work(tmp_path, n=1000, n_high=150):
    w = tmp_path / "work"
    w.mkdir()
    pool, mix, rows, llm = [], [], [], []
    for i in range(n):
        sid = f"soc-{i}"
        cmi = 30.0 if i < n_high else 0.0
        pool.append({"id": sid, "text": f"câu {i}", "role": "self_collected"})
        mix.append({"id": sid, "mix": {"cmi": cmi}})
        rows.append({"id": sid, "source": "soc", "domain": "social", "cmi_bin": "x", "split": "train"})
        llm.append({"id": sid, "run": 1, "label": "positive"})
    for name, data in (("pool.jsonl", pool), ("pool_mix.jsonl", mix)):
        (w / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf-8")
    with open(w / "assignment.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    lp = tmp_path / "llm.jsonl"
    lp.write_text("".join(json.dumps(r) + "\n" for r in llm), encoding="utf-8")
    return w, lp


def test_draw_groups_disjoint_and_sized():
    ids = [f"a-{i}" for i in range(1000)]
    high = set(ids[:150])
    g = sc.draw(ids, high, n_random=200, n_high=100, n_a2_random=25, n_a2_high=25, seed=2027)
    rnd = [i for i, v in g.items() if v["group"] == "random"]
    hi = [i for i, v in g.items() if v["group"] == "high"]
    assert len(rnd) == 200 and len(hi) == 100 and not set(rnd) & set(hi)
    assert set(hi) <= high
    assert sum(v["a2"] for v in g.values() if v["group"] == "random") == 25
    assert sum(v["a2"] for v in g.values() if v["group"] == "high") == 25
    assert g == sc.draw(ids, high, 200, 100, 25, 25, seed=2027)


def test_cli_hides_llm_label_and_writes_ids(tmp_path):
    w, lp = _work(tmp_path)
    out = tmp_path / "ann"
    ids_out = tmp_path / "check_ids.txt"
    assert sc.main(["--work", str(w), "--llm", str(lp), "--out-dir", str(out), "--ids-out", str(ids_out)]) == 0
    a1 = list(csv.DictReader(open(out / "check_A1.csv", encoding="utf-8-sig")))
    a2 = list(csv.DictReader(open(out / "check_A2.csv", encoding="utf-8-sig")))
    assert len(a1) == 300 and len(a2) == 50
    assert set(a1[0]) == {"id", "text", "label", "note"} and all(r["label"] == "" for r in a1)
    lines = [l for l in ids_out.read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]
    assert lines[0] == "id\tgroup\ta2" and len(lines) == 301
    assert "câu" not in ids_out.read_text(encoding="utf-8")


def test_kappa_values_and_ci():
    a = ["positive", "negative", "neutral", "positive"] * 25
    assert kp.kappa_ci(a, a, n_boot=200, seed=1)["kappa"] == pytest.approx(1.0)
    b = a[:]
    b[0] = "negative"
    r = kp.kappa_ci(a, b, n_boot=200, seed=1)
    assert 0.9 < r["kappa"] < 1.0 and r["ci95"][0] <= r["kappa"] <= r["ci95"][1] and r["n"] == 100
    assert kp.kappa_ci(a, b, n_boot=200, seed=1) == r


def test_kappa_cli(tmp_path):
    ids = tmp_path / "check_ids.txt"
    rows = ["id\tgroup\ta2"] + [f"r{i}\trandom\t{int(i < 5)}" for i in range(20)] + \
           [f"h{i}\thigh\t{int(i < 5)}" for i in range(10)]
    ids.write_text("# x\n" + "\n".join(rows) + "\n", encoding="utf-8")
    labs = ["positive", "negative", "neutral"]
    llm = [{"id": f"r{i}", "run": 1, "label": labs[i % 3]} for i in range(20)] + \
          [{"id": f"h{i}", "run": 1, "label": labs[i % 3]} for i in range(10)]
    human = [{"id": f"r{i}", "label": labs[i % 3], "annotator": "A1"} for i in range(20)] + \
            [{"id": f"h{i}", "label": labs[(i + 1) % 3], "annotator": "A1"} for i in range(10)] + \
            [{"id": f"r{i}", "label": labs[i % 3], "annotator": "A2"} for i in range(5)]
    (tmp_path / "llm.jsonl").write_text("".join(json.dumps(r) + "\n" for r in llm), encoding="utf-8")
    (tmp_path / "h.jsonl").write_text("".join(json.dumps(r) + "\n" for r in human), encoding="utf-8")
    out = tmp_path / "kappa.json"
    assert kp.main(["--task", "sentiment", "--ids", str(ids), "--llm", str(tmp_path / "llm.jsonl"),
                    "--human", str(tmp_path / "h.jsonl"), "--out", str(out), "--n-boot", "100"]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["llm_vs_human"]["random"]["kappa"] == pytest.approx(1.0)
    assert res["llm_vs_human"]["high"]["kappa"] < 0
    assert res["human_vs_human"]["n"] == 5 and "meta" in res
    assert "h0" not in json.dumps(res["llm_vs_human"])        # no list of IDs and no text is written
