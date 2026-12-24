import csv
import json

from routing_fixtures import build_and_decide, common_args, load_script, make_world

er = load_script("evaluate_routing")
ex = load_script("export_stats_inputs")


def _read(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _assignment(tmp_path, ids, drop=0):
    p = tmp_path / "assignment.csv"
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "source", "domain", "cmi_bin", "split"])
        for k, i in enumerate(ids[drop:]):
            w.writerow([i, "vietmix" if k % 2 else "uit-vsfc", "social" if k % 2 else "education", "0", "test"])
    return p


def test_export(tmp_path):
    w = make_world(tmp_path, n_dev=150, n_test=60)
    build_and_decide(w)
    base = [*common_args(w), "--prices", str(w["prices"]), "--log", str(w["log"]),
            "--access-log", str(tmp_path / "a.log"), "--figure", str(tmp_path / "f.pdf")]
    assert er.main(["--split", "dev", *base]) == 0
    assert er.main(["--split", "test", *base, "--allow-uncommitted"]) == 0
    kappa = tmp_path / "kappa.json"
    kappa.write_text(json.dumps({"kappa": 0.7}), encoding="utf-8")
    out = tmp_path / "stats"
    test_ids = sorted({r["id"] for r in _read_jsonl(w["proc"] / "test_mix.jsonl")})
    assign = _assignment(tmp_path, test_ids)
    assert ex.main(["--routing-dir", str(w["routing"]), "--data-dir", str(w["proc"]), "--kappa", str(kappa),
                    "--assignment", str(assign), "--out-dir", str(out)]) == 0
    h1 = _read(out / "h1.csv")
    assert len(h1) == 60 * 4 and set(h1[0]) == {"id", "model", "seed", "correct", "cmi", "log_len", "unk_ratio",
                                                "domain", "source"}
    assert {r["domain"] for r in h1} == {"social", "education"}
    assert all(r["source"] == ("vietmix" if r["domain"] == "social" else "uit-vsfc") for r in h1)
    h2 = _read(out / "h2.csv")
    assert {r["router"] for r in h2} == {"R-full", "R-conf"} and {r["budget"] for r in h2} == {"0.1", "0.2", "0.3", "0.5"}
    assert len(h2) == 60 * 4 * 2 * 4
    assert set(h2[0]) == {"id", "model", "seed", "budget", "router", "sent", "correct", "pred", "gold"}
    assert all(int(r["correct"]) == (r["pred"] == r["gold"]) for r in h2)
    h3 = _read(out / "h3.csv")
    assert {"B0", "B1", "R-full"} <= {r["router"] for r in h3} and any(r["seed"] == "mean" for r in h3)
    assert json.loads((out / "h5_kappa.json").read_text(encoding="utf-8"))["kappa"] == 0.7
    assert (out / "README.md").exists()
    for f in ("h1.csv", "h2.csv", "h3.csv"):
        assert "câu" not in (out / f).read_text(encoding="utf-8")


def test_refuses_without_test_results(tmp_path):
    assert ex.main(["--routing-dir", str(tmp_path), "--data-dir", str(tmp_path), "--out-dir", str(tmp_path / "o")]) == 2


def test_refuses_when_assignment_misses_test_ids(tmp_path):
    w = make_world(tmp_path, n_dev=150, n_test=60)
    build_and_decide(w)
    base = [*common_args(w), "--prices", str(w["prices"]), "--log", str(w["log"]),
            "--access-log", str(tmp_path / "a.log"), "--figure", str(tmp_path / "f.pdf")]
    assert er.main(["--split", "dev", *base]) == 0
    assert er.main(["--split", "test", *base, "--allow-uncommitted"]) == 0
    test_ids = sorted({r["id"] for r in _read_jsonl(w["proc"] / "test_mix.jsonl")})
    assign = _assignment(tmp_path, test_ids, drop=1)
    assert ex.main(["--routing-dir", str(w["routing"]), "--data-dir", str(w["proc"]), "--assignment", str(assign),
                    "--out-dir", str(tmp_path / "o")]) == 2
