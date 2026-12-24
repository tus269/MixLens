"""CLI tests for scripts/exploratory/*.py on synthetic data (SRS FR-EX-1)."""
import csv
import importlib.util
import json

import pytest

from mixlens.routing.preds import Pred, read_preds, write_preds
from mixlid.types import MixFeatures, TokenTag
from routing_fixtures import ROOT, build_and_decide, common_args, load_script, make_world

er = load_script("evaluate_routing")
LABS = ["negative", "neutral", "positive"]


def load_expl(name):
    spec = importlib.util.spec_from_file_location(f"expl_{name}", ROOT / "scripts" / "exploratory" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("expl_cli")
    w = make_world(tmp, n_dev=200, n_test=90)
    # some samples have CMI = 0 (attack) and some texts have English tokens (H4)
    for split in ("dev", "test"):
        mp = w["proc"] / f"{split}_mix.jsonl"
        rows = [json.loads(x) for x in mp.read_text(encoding="utf-8").splitlines()]
        for k, r in enumerate(rows):
            if k % 4 == 0:
                r["mix"].update(cmi=0.0, i_index=0.0, switch_points=0, en_ratio=0.0)
        mp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        tp = w["proc"] / f"{split}.jsonl"
        recs = [json.loads(x) for x in tp.read_text(encoding="utf-8").splitlines()]
        for k, r in enumerate(recs):
            r["text"] = f"hôm nay deadline {k} gấp quá" if k % 2 else f"câu số {k} bình thường"
        tp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    build_and_decide(w)
    assert er.main(["--split", "dev", *common_args(w)]) == 0
    w["base"] = ["--data-dir", str(w["proc"]), "--preds-dir", str(w["preds"]), "--routing-dir", str(w["routing"]),
                 "--seeds", "13", "42", "--log", str(w["log"]), "--access-log", str(tmp / "a.log")]
    w["out"] = tmp / "out"
    w["interim"] = tmp / "interim"
    return w


def _json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def fake_features(text):
    n_en = sum(t in ("the", "with", "about", "deadline") for t in text.split())
    n = len(text.split())
    cmi = 100.0 * min(n_en, n - n_en) / n if n else 0.0
    return MixFeatures(n, n - n_en, n_en, 0, 0, cmi, 0.1 * n_en, n_en, n_en / max(n, 1), 0.0, 0.2, 2.5)


def fake_tag(text):
    out, pos = [], 0
    for wd in text.split(" "):
        out.append(TokenTag(wd, pos, pos + len(wd), "en" if wd.lower() in ("deadline",) else "vi", "test"))
        pos += len(wd) + 1
    return out


def test_router_variants_cli(world):
    m = load_expl("router_variants")
    assert m.main([*world["base"], "--out-dir", str(world["out"]), "--only", "R-full", "minus_cmi"]) == 0
    r = _json(world["out"] / "router_variants_dev.json")
    assert r["status"] == "exploratory" and set(r["results"]["phobert_13"]) == {"R-full", "minus_cmi"}
    assert "meta" in r


def test_test_split_refused_before_final_eval(world):
    m = load_expl("router_variants")
    assert m.main([*world["base"], "--split", "test", "--out-dir", str(world["out"])]) == 2


def test_cross_domain_cli(world, tmp_path):
    ids = [json.loads(x)["id"] for s in ("dev", "test")
           for x in (world["proc"] / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()]
    a = tmp_path / "assignment.csv"
    with open(a, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "domain", "cmi_bin", "split"])
        for k, i in enumerate(ids):
            w.writerow([i, "x", ("education", "ecommerce", "social")[(k // 3) % 3], "0", "dev"])
    m = load_expl("cross_domain")
    assert m.main([*world["base"], "--out-dir", str(world["out"]), "--assignment", str(a)]) == 0
    r = _json(world["out"] / "cross_domain_dev.json")
    assert r["pairs"] == ["education->ecommerce", "ecommerce->education"]


def test_attack_inputs_and_report(world, tmp_path):
    words = tmp_path / "w.txt"
    words.write_text("# nháp\nthe\nwith\nabout\n", encoding="utf-8")
    m = load_expl("attack")
    assert m.main(["inputs", *world["base"], "--words", str(words), "--interim-dir", str(world["interim"]),
                   "--out-dir", str(world["out"])],
                  features_fn=fake_features) == 0
    rows = [json.loads(x) for x in (world["interim"] / "attack_dev.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["k"] for r in rows} == {1, 2, 3} and all(r["id"] == f"{r['orig']}#k{r['k']}" for r in rows)
    assert len(rows) == 3 * 50
    # new predictions for one (model, seed) → "full" mode is available
    old = read_preds(world["preds"] / "phobert_13_dev.jsonl")
    write_preds(world["preds"] / "phobert_13_attack_dev.jsonl",
                [Pred(r["id"], "phobert", 13, old[r["orig"]].pred, old[r["orig"]].probs) for r in rows])
    assert m.main(["report", *world["base"], "--interim-dir", str(world["interim"]), "--out-dir", str(world["out"])]) == 0
    r = _json(world["out"] / "attack_dev.json")
    assert "full" in r["results"]["phobert_13"]["R-full"] and "full" not in r["results"]["xlmr_42"]["R-full"]
    assert r["n"] == 50 and r["status"] == "exploratory"


def test_h4_vocab_inputs_report(world, tmp_path):
    m = load_expl("h4")
    assert m.main(["vocab", *world["base"], "--interim-dir", str(world["interim"]), "--min-cmi", "20"],
                  tag_fn=fake_tag) == 0
    voc = (world["interim"] / "h4_en_vocab_dev.tsv").read_text(encoding="utf-8").splitlines()
    assert voc[0] == "word\tcount\tvi" and voc[1].startswith("deadline\t")
    mp = tmp_path / "map.tsv"
    mp.write_text("word\tcount\tvi\ndeadline\t5\thạn chót\n", encoding="utf-8")
    assert m.main(["inputs", *world["base"], "--interim-dir", str(world["interim"]), "--map", str(mp),
                   "--normalizer", "N1=builtins:str", "--out-dir", str(world["out"])], tag_fn=fake_tag) == 0
    rows = [json.loads(x) for x in (world["interim"] / "h4_dev.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["cond"] for r in rows} == {"N0", "N1", "N3"}
    n3 = [r for r in rows if r["cond"] == "N3" and "hạn chót" in r["text"]]
    assert n3 and all("deadline" not in r["text"] for r in n3)
    gold = {json.loads(x)["id"]: json.loads(x)["label"]
            for x in (world["proc"] / "dev.jsonl").read_text(encoding="utf-8").splitlines()}
    for s in (13, 42):
        for mdl in ("phobert", "xlmr"):
            write_preds(world["preds"] / f"{mdl}_{s}_h4_dev.jsonl",
                        [Pred(r["id"], mdl, s, gold[r["orig"]] if r["cond"] == "N3" else LABS[0], [1 / 3] * 3)
                         for r in rows])
    assert m.main(["report", *world["base"], "--interim-dir", str(world["interim"]), "--out-dir", str(world["out"])]) == 0
    r = _json(world["out"] / "h4_dev.json")
    assert r["results"]["xlmr_42"]["conditions"]["N3"]["f1_high"] == 1.0 and r["conditions"] == ["N0", "N1", "N3"]


def test_segmenter_report(world):
    for s in (13, 42):
        old = read_preds(world["preds"] / f"phobert_{s}_dev.jsonl")
        write_preds(world["preds"] / f"phobert_uts_{s}_dev.jsonl",
                    [Pred(p.id, "phobert_uts", s, p.pred, p.probs) for p in old.values()])
    m = load_expl("segmenter_report")
    assert m.main([*world["base"], "--alt", "phobert_uts", "--out-dir", str(world["out"])]) == 0
    r = _json(world["out"] / "segmenter_dev.json")
    assert r["delta_mean"]["all"] == pytest.approx(0.0) and r["status"] == "exploratory"


def fake_tag_batch(texts):
    out = []
    for t in texts:
        tags, pos = [], 0
        for wd in t.split(" "):
            lang, rule = ("vi", "context") if wd == "deadline" else ("unk", "charngram") if wd == "gấp" else \
                ("univ", "univ") if wd.isdigit() else ("vi", "diacritic")
            tags.append(TokenTag(wd, pos, pos + len(wd), lang, rule))
            pos += len(wd) + 1
        out.append(tags)
    return out


def test_lid_sensitivity_features_and_dev(world):
    m = load_expl("lid_sensitivity")
    for split in ("dev", "test"):
        args = ["features", *world["base"], "--policy", "tier3_en", "--split", split,
                "--interim-dir", str(world["interim"]), "--out-dir", str(world["out"])]
        rc = m.main(args, tag_batch_fn=fake_tag_batch)
        assert rc == (0 if split == "dev" else 2)          # test is blocked before the final evaluation
    mix = [json.loads(x) for x in (world["interim"] / "lid_tier3_en" / "dev_mix.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(mix) == 200 and any(r["mix"]["n_en"] > 0 for r in mix)
    assert _json(world["out"] / "lid_tier3_en" / "features_dev.json")["policy"] == "tier3_en"
    assert m.main(["run", *world["base"], "--policy", "tier3_en", "--interim-dir", str(world["interim"]),
                   "--out-dir", str(world["out"])]) == 0
    r = _json(world["out"] / "lid_tier3_en" / "dev_summary.json")
    assert r["status"] == "exploratory" and {"R-full", "B7"} <= set(r["apgr"]["phobert_13"])


def test_lid_sensitivity_test_after_final_eval(tmp_path):
    w = make_world(tmp_path, n_dev=150, n_test=60)
    build_and_decide(w)
    base = [*common_args(w), "--prices", str(w["prices"]), "--log", str(w["log"]),
            "--access-log", str(tmp_path / "a.log"), "--figure", str(tmp_path / "f.pdf")]
    assert er.main(["--split", "dev", *base]) == 0
    assert er.main(["--split", "test", *base, "--allow-uncommitted"]) == 0
    ids = [json.loads(x)["id"] for s in ("dev", "test")
           for x in (w["proc"] / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()]
    a = tmp_path / "assignment.csv"
    a.write_text("id,source,domain,cmi_bin,split\n" + "".join(f"{i},x,social,0,dev\n" for i in ids), encoding="utf-8")
    m = load_expl("lid_sensitivity")
    eb = ["--data-dir", str(w["proc"]), "--preds-dir", str(w["preds"]), "--routing-dir", str(w["routing"]),
          "--seeds", "13", "42", "--log", str(w["log"]), "--access-log", str(tmp_path / "a.log"),
          "--interim-dir", str(tmp_path / "interim"), "--out-dir", str(tmp_path / "out"), "--policy", "unk_vi"]
    for split in ("dev", "test"):
        assert m.main(["features", *eb, "--split", split], tag_batch_fn=fake_tag_batch) == 0
    assert m.main(["run", *eb, "--split", "test", "--prices", str(w["prices"]), "--assignment", str(a)]) == 0
    alt = tmp_path / "out" / "lid_unk_vi"
    assert _json(alt / "test_results.json")["status"] == "exploratory"
    h1 = (alt / "stats_inputs" / "h1.csv").read_text(encoding="utf-8").splitlines()
    assert h1[0].startswith("id,model,seed,correct,cmi") and len(h1) == 1 + 60 * 4
    assert (alt / "stats_inputs" / "h2.csv").exists()
    assert "lid_sensitivity" in (tmp_path / "a.log").read_text(encoding="utf-8")
    alt_mix = {json.loads(x)["id"]: json.loads(x)["mix"]["cmi"]
               for x in (tmp_path / "interim" / "lid_unk_vi" / "test_mix.jsonl").read_text(encoding="utf-8").splitlines()}
    rows = list(csv.DictReader(open(alt / "stats_inputs" / "h1.csv", encoding="utf-8")))
    assert all(float(r["cmi"]) == pytest.approx(alt_mix[r["id"]]) for r in rows)


def test_h4_vocab_from_train_and_dev(tmp_path):
    """B3 (2026-12-18): the N3 vocabulary is counted on train + dev, never on test."""
    m = load_expl("h4")
    proc = tmp_path / "proc"
    proc.mkdir()
    for split, texts in (("train", ["deadline gấp", "deadline nữa", "câu thường"]), ("dev", ["deadline đây", "ok"])):
        (proc / f"{split}.jsonl").write_text(
            "".join(json.dumps({"id": f"{split}-{k}", "text": t, "label": "neutral"}, ensure_ascii=False) + "\n"
                    for k, t in enumerate(texts)), encoding="utf-8")
        (proc / f"{split}_mix.jsonl").write_text(
            "".join(json.dumps({"id": f"{split}-{k}", "mix": {"cmi": 50.0 if "deadline" in t else 0.0}}) + "\n"
                    for k, t in enumerate(texts)), encoding="utf-8")
    args = ["vocab", "--data-dir", str(proc), "--interim-dir", str(tmp_path / "i"), "--vocab-splits", "train", "dev"]
    assert m.main(args, tag_fn=fake_tag) == 0
    rows = (tmp_path / "i" / "h4_en_vocab_train+dev.tsv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "word\tcount\tvi" and rows[1] == "deadline\t3\t"
    with pytest.raises(SystemExit):
        m.main(["vocab", "--data-dir", str(proc), "--vocab-splits", "test"], tag_fn=fake_tag)
