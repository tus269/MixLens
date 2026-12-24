import json

import pytest

from routing_fixtures import build_and_decide, common_args, load_script, make_world

er = load_script("evaluate_routing")


def _args(w, split, *extra):
    return ["--split", split, *common_args(w), "--prices", str(w["prices"]), "--log", str(w["log"]),
            "--access-log", str(w["tmp"] / "access.log"), "--figure", str(w["tmp"] / "fig.pdf"), *extra]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    w = make_world(tmp_path_factory.mktemp("eval"))
    build_and_decide(w)
    assert er.main(_args(w, "dev")) == 0
    return w


def test_dev_outputs(world):
    r = world["routing"]
    dev = json.loads((r / "dev_results.json").read_text(encoding="utf-8"))
    rc = json.loads((r / "rconf_choice.json").read_text(encoding="utf-8"))
    thr = json.loads((r / "thresholds.json").read_text(encoding="utf-8"))
    assert set(rc["rconf"]) == {"phobert", "xlmr"} and rc["rconf"]["phobert"] in ("B3a", "B3b", "B3c", "B4")
    for m, tab in rc["mean_f1_dev"].items():                  # deviation 2026-12-20: chosen by mean F1
        assert rc["rconf"][m] == max(("B3a", "B3b", "B3c", "B4"), key=lambda n: (tab[n], -"B3a B3b B3c B4".split().index(n)))
    assert "F1" in rc["rule"]
    res = dev["results"]["phobert_13"]
    assert {"B2", "B3a", "B4", "B5a", "B5b", "B6", "B7", "B8", "Oracle", "R-full"} <= set(res)
    assert "B5b" in dev["skipped"]["xlmr_13"] and "B6" in dev["skipped"]["xlmr_42"]
    assert res["Oracle"]["apgr"] >= res["B2"]["apgr"]
    assert [p["budget"] for p in res["B3a"]["at_budget"]] == [0.1, 0.2, 0.3, 0.5]
    assert len(thr["thresholds"]["phobert_13"]["R-full"]) == 101 and thr["thresholds"]["phobert_13"]["B3a"][0] is None
    assert "meta" in dev


def test_test_refuses_uncommitted_then_runs_once(world):
    assert er.main(_args(world, "test")) == 2                              # choice files not committed
    assert er.main(_args(world, "test", "--allow-uncommitted")) == 0
    r = world["routing"]
    res = json.loads((r / "test_results.json").read_text(encoding="utf-8"))
    one = res["results"]["phobert_13"]
    assert one["_reference"]["B0"]["rate"] == 0 and one["_reference"]["B1"]["rate"] == 1
    assert len(one["R-full"]["at_budget"]) == 4 and "cost_per_1000" in one["R-full"]["at_budget"][0]
    assert set(res["seed_mean"]["xlmr"]) >= {"R-full", "B7", "Oracle"} and "B5b" not in res["seed_mean"]["xlmr"]
    assert res["latency"]["llm"]["p50"] > 0
    lines = (r / "per_sample_test.jsonl").read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    assert len(lines) == 120 and "text" not in row and "phobert_13|R-full|0.1" in row["routes"]
    sent, ok, pred = row["routes"]["phobert_13|R-full|0.1"]
    assert row["gold"] in ("negative", "neutral", "positive") and ok == (pred == row["gold"])
    assert row["small_pred"]["phobert_13"] in ("negative", "neutral", "positive")
    assert (world["tmp"] / "fig.pdf").stat().st_size > 0
    assert "final routing evaluation" in (world["tmp"] / "access.log").read_text(encoding="utf-8")
    assert er.main(_args(world, "test", "--allow-uncommitted")) == 2       # a second run is refused


def test_test_refuses_bad_hash_and_undecided(tmp_path):
    w = make_world(tmp_path)
    build_and_decide(w)
    assert er.main(_args(w, "dev")) == 0
    w["log"].write_text("# log\n- 2026-12-20 · lock · plan=vi-en-codemix-cmi · test_sha256=" + "0" * 64 + " n=1\n",
                        encoding="utf-8")
    assert er.main(_args(w, "test", "--allow-uncommitted")) == 2
    assert not (w["routing"] / "test_results.json").exists()
    p = w["routing"] / "router_label_choice.json"
    c = json.loads(p.read_text(encoding="utf-8"))
    c["decided"] = False
    p.write_text(json.dumps(c), encoding="utf-8")
    assert er.main(_args(w, "test", "--allow-uncommitted")) == 2


def test_threshold_drift_is_caught(tmp_path):
    w = make_world(tmp_path)
    build_and_decide(w)
    assert er.main(_args(w, "dev")) == 0
    p = w["routing"] / "thresholds.json"
    t = json.loads(p.read_text(encoding="utf-8"))
    t["thresholds"]["phobert_13"]["B3a"][10] = 123.0
    p.write_text(json.dumps(t), encoding="utf-8")
    with pytest.raises(RuntimeError):
        er.main(_args(w, "test", "--allow-uncommitted"))
