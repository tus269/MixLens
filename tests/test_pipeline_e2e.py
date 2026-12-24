"""Run the whole pipeline from predictions to the paper's numbers, on synthetic data.

build_router_data -> evaluate_routing (dev, test) -> export_stats_inputs -> kappa.py -> stats.py -> export_paper.py.
Each step has its own test; this one catches errors where scripts CONNECT (file names, JSON keys, folders).
"""
import csv
import json
import re

from routing_fixtures import LABS, build_and_decide, common_args, load_script, make_world


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _h5_inputs(tmp):
    """60 synthetic check samples: 40 random, 20 high CMI; the LLM agrees with the human more often in the random group."""
    ids = [f"train-{i:04d}" for i in range(60)]
    group = {i: ("random" if k < 40 else "high") for k, i in enumerate(ids)}
    check = tmp / "check_ids.txt"
    check.write_text("id\tgroup\ta2\n" + "".join(f"{i}\t{group[i]}\t{int(k % 6 == 0)}\n" for k, i in enumerate(ids)),
                     encoding="utf-8")
    human = [{"id": i, "label": LABS[k % 3], "annotator": "A1"} for k, i in enumerate(ids)]
    human += [{"id": i, "label": LABS[k % 3], "annotator": "A2"} for k, i in enumerate(ids) if k % 6 == 0]
    llm = [{"id": i, "label": LABS[k % 3] if (group[i] == "random" or k % 3) else LABS[(k + 1) % 3], "run": 1}
           for k, i in enumerate(ids)]
    _jsonl(tmp / "human.jsonl", human)
    _jsonl(tmp / "llm.jsonl", llm)
    return check, tmp / "human.jsonl", tmp / "llm.jsonl"


def _assignment(tmp, test_ids):
    p = tmp / "assignment.csv"
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "source", "domain", "cmi_bin", "split"])
        for k, i in enumerate(test_ids):
            w.writerow([i, "vietmix" if k % 2 else "uit-vsfc", "social" if k % 2 else "education", "0", "test"])
    return p


def test_pipeline_from_predictions_to_paper(tmp_path):
    w = make_world(tmp_path, n_dev=200, n_test=120)
    results = tmp_path / "results"

    # 1. Router: data, label choice, dev, then test (once).
    build_and_decide(w)
    er = load_script("evaluate_routing")
    base = [*common_args(w), "--prices", str(w["prices"]), "--log", str(w["log"]),
            "--access-log", str(tmp_path / "access.log"), "--figure", str(results / "figures/deferral_curves.pdf")]
    assert er.main(["--split", "dev", *base]) == 0
    assert er.main(["--split", "test", *base, "--allow-uncommitted"]) == 0
    assert (results / "figures/deferral_curves.pdf").exists()

    # 2. LLM–human kappa (H5) at the path that export_stats_inputs and export_paper read.
    check, human, llm = _h5_inputs(tmp_path)
    kappa = results / "labels/kappa.json"
    assert load_script("kappa").main(["--task", "sentiment", "--ids", str(check), "--llm", str(llm),
                                      "--human", str(human), "--out", str(kappa), "--n-boot", "50"]) == 0

    # 3. Statistics inputs, then stats.py (HUMAN-OWNED; called, not edited).
    test_ids = sorted({json.loads(x)["id"] for x in (w["proc"] / "test_mix.jsonl").read_text(encoding="utf-8").splitlines()})
    inputs = results / "stats/inputs"
    assert load_script("export_stats_inputs").main([
        "--routing-dir", str(w["routing"]), "--data-dir", str(w["proc"]), "--kappa", str(kappa),
        "--assignment", str(_assignment(tmp_path, test_ids)), "--out-dir", str(inputs)]) == 0
    assert load_script("stats").main([
        "--inputs", str(inputs), "--out-dir", str(results / "stats"), "--check-ids", str(check),
        "--llm-labels", str(llm), "--human-labels", str(human), "--n-boot", "50"]) == 0
    for h in ("h1", "h2", "h3", "h5"):
        d = json.loads((results / f"stats/{h}.json").read_text(encoding="utf-8"))
        assert d.get("decision") != "inconclusive", (h, d.get("reason"))

    # 4. LID (two small files with the keys that mixlid and lid_annotation write).
    (results / "lid").mkdir(parents=True)
    (results / "lid/eval.json").write_text(json.dumps({"macro_f1": 0.9, "n_tokens": 100,
                                                                 "per_label": {"en": {"f1": 0.8}, "unk": {"f1": 0.3}}}), encoding="utf-8")
    (results / "lid/kappa_lid.json").write_text(json.dumps({"n_sentences": 100, "word_tokens": {"n": 900, "kappa": 0.85}}),
                                                encoding="utf-8")

    # 5. Paper: with all results present no \TBD is left.
    gen = tmp_path / "generated"
    assert load_script("export_paper").main(["--results", str(results), "--routing-dir", str(w["routing"]),
                                             "--out-dir", str(gen)]) == 0
    numbers = (gen / "numbers.tex").read_text(encoding="utf-8")
    still_tbd = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{\\TBD", numbers)
    # Exploratory macros (Section 6) come from scripts/exploratory/*, not from this confirmatory pipeline.
    xp = load_script("export_paper")
    exploratory = {e.name for e in xp.collect_exploratory(xp.Results(tmp_path / "none", tmp_path / "none"))}
    still_tbd = [m for m in still_tbd if m not in exploratory]
    assert still_tbd == [], still_tbd
    for t in ("tab_routing.tex", "tab_hypotheses.tex"):
        assert "\\TBD" not in (gen / t).read_text(encoding="utf-8"), t
