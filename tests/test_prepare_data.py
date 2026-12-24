import csv
import json
import random

import pytest
import yaml

from mixlid.lexicon import EnglishLexicon
from mixlid.orthography import strip_diacritics
from mixlid.tagger import Tagger
from scripts_prepare_data import mod as pd

VI = ["nhanh", "qua", "dep", "giao", "hang", "tot", "lam", "minh", "thay", "on"]
EN = ["ship", "deadline", "review", "sale", "good", "nice", "team", "check"]


class FakeM:
    cmi = staticmethod(lambda l: 100.0 * l.count("en") / max(1, l.count("en") + l.count("vi")))
    switch_points = staticmethod(lambda l: 0)
    i_index = staticmethod(lambda l: 0.0)


def fake_tagger():
    return Tagger(lambda s: strip_diacritics(s.lower()) in set(VI), EnglishLexicon.from_words(set(EN)), frozenset())


def _sent(rng, i):
    n_en = rng.choice([0, 0, 1, 2, 3, 5])
    words = [rng.choice(VI) for _ in range(8 - min(n_en, 7))] + [rng.choice(EN) for _ in range(n_en)]
    rng.shuffle(words)
    return " ".join(words) + f" {i}"


@pytest.fixture
def proj(tmp_path):
    rng = random.Random(0)
    (tmp_path / "raw").mkdir()
    with (tmp_path / "raw" / "train.jsonl").open("w", encoding="utf-8") as f:
        for i in range(300):
            f.write(json.dumps({"sentence": _sent(rng, i), "sentiment": i % 3}) + "\n")
    with (tmp_path / "raw" / "social.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["free_text", "label_id"])
        for i in range(300):
            w.writerow([_sent(rng, 1000 + i) + (" gọi 0912345678" if i == 0 else ""), 0])
        w.writerow([_sent(random.Random(7), 5), 0])   # near-duplicate of another line? not required
    with (tmp_path / "raw" / "vm.jsonl").open("w", encoding="utf-8") as f:
        for i in range(80):
            f.write(json.dumps({"vi": _sent(rng, 5000 + i)}) + "\n")
    common = {"license": "x", "redistributable": False, "commercial_ok": False}
    (tmp_path / "sources.yaml").write_text(yaml.safe_dump({
        "edu": {**common, "loader": "vsfc", "role": "labelled", "text_field": "sentence", "domain": "education",
                "inputs": [{"path": "raw/train.jsonl", "id_prefix": "edu"}]},
        "soc": {**common, "loader": "unlabelled", "role": "self_collected", "text_field": "free_text",
                "domain": "social", "inputs": [{"path": "raw/social.csv", "id_prefix": "soc"}]},
        "vm": {**common, "loader": "unlabelled", "role": "eval_only", "text_field": "vi", "domain": "social",
               "inputs": [{"path": "raw/vm.jsonl", "id_prefix": "vm"}]},
    }), encoding="utf-8")
    (tmp_path / "force_dev.txt").write_text("edu-train-1\nedu-train-2\n", encoding="utf-8")
    (tmp_path / "not_test.txt").write_text("# c\nid\tsource\ncm\nsoc-social-3\tsoc\n", encoding="utf-8")
    (tmp_path / "gold.jsonl").write_text(json.dumps({"id": "vm-vm-4", "label": "neutral"}) + "\n", encoding="utf-8")
    (tmp_path / "block.txt").write_text("# none\n", encoding="utf-8")
    cfg = {"seed": 2027, "test_size": 40, "dev_size": 50,
           "bin_shares": {"0": .25, "0-10": .25, "10-20": .2, "20-30": .15, ">30": .15},
           "self_collected_train_cmi0_ratio": 1.0, "min_high_test": 5,
           "force_dev": "force_dev.txt", "not_test": "not_test.txt", "prefer_eval": "gold.jsonl",
           "protect_in_dedup": True, "decided": True}
    (tmp_path / "split.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (tmp_path / "log.md").write_text("# log\n\n## Deviations\n\n## Results\n", encoding="utf-8")
    return tmp_path


def run(proj, *args):
    base = ["--root", str(proj), "--sources", str(proj / "sources.yaml"), "--work", str(proj / "work"),
            "--split-config", str(proj / "split.yaml"), "--blocklist", str(proj / "block.txt"),
            "--log", str(proj / "log.md")]
    return pd.main([args[0], *base, *args[1:]], tagger=fake_tagger(), metrics=FakeM)


def test_full_chain(proj, capsys):
    assert run(proj, "pool") == 0
    pool = [json.loads(x) for x in (proj / "work/pool.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any("<PHONE>" in r["text"] for r in pool if r["source"] == "soc")
    assert all("role" in r for r in pool)
    assert json.loads((proj / "work/pool_meta.json").read_text(encoding="utf-8"))["meta"]["seed"] == 2027

    assert run(proj, "charngram-data", "--train-prefixes", "edu-train-") == 0
    cg = [json.loads(x) for x in (proj / "work/charngram_input.jsonl").read_text(encoding="utf-8").splitlines()]
    assert cg and all(r["split"] == "train" and r["id"].startswith("edu-train-") for r in cg)

    assert run(proj, "features") == 0
    assert (proj / "work/pool_mix.jsonl").exists()

    assert run(proj, "split", "--dry-run") == 0
    out = capsys.readouterr().out
    assert "need human" in out and not (proj / "work/assignment.csv").exists()

    assert run(proj, "split") == 0
    with open(proj / "work/assignment.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert set(rows[0]) == {"id", "source", "domain", "cmi_bin", "split"}
    s = {r["id"]: r["split"] for r in rows}
    assert s["edu-train-1"] == "dev" and s.get("soc-social-3") != "test"
    assert not [i for i, v in s.items() if i.startswith("vm-") and v == "train"]

    assert run(proj, "export-sentiment", "--gold", str(proj / "gold.jsonl")) == 0
    with open(proj / "work/sentiment_devtest.csv", encoding="utf-8-sig") as f:
        sheet = list(csv.DictReader(f))
    ids = [r["id"] for r in sheet]
    assert "vm-vm-4" not in ids
    assert set(ids) == {i for i, v in s.items() if v in ("dev", "test") and i.startswith(("soc-", "vm-"))} - {"vm-vm-4"}
    assert set(sheet[0]) == {"id", "text", "label", "note"}


def test_split_refuses_when_not_decided(proj):
    cfg = yaml.safe_load((proj / "split.yaml").read_text(encoding="utf-8"))
    cfg["decided"] = False
    (proj / "split.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run(proj, "pool")
    run(proj, "features")
    assert run(proj, "split", "--dry-run") == 0
    assert run(proj, "split") == 2


def test_merge_writes_deviation(proj):
    cfg = yaml.safe_load((proj / "split.yaml").read_text(encoding="utf-8"))
    cfg["min_high_test"] = 10_000
    (proj / "split.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run(proj, "pool")
    run(proj, "features")
    assert run(proj, "split") == 0
    log = (proj / "log.md").read_text(encoding="utf-8")
    dev_part = log.split("## Deviations")[1].split("## Results")[0]
    assert "FR-DATA-4" in dev_part and "merged" in dev_part


def test_collect_finalize_lock(proj):
    for step in (["pool"], ["features"], ["split"], ["export-sentiment", "--gold", str(proj / "gold.jsonl")]):
        assert run(proj, *step) == 0
    sheet = proj / "work/sentiment_devtest.csv"
    with open(sheet, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for k, r in enumerate(rows[:-3]):                    # last 3 comments left empty: unfinished annotation
        r["label"] = ["pos", "neg", "neutral"][k % 3]
    with open(sheet, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "label", "note"])
        w.writeheader()
        w.writerows(rows)
    assert run(proj, "collect-sentiment", "--sheet", str(sheet), "--annotator", "A1",
               "--gold", str(proj / "gold.jsonl")) == 0
    gold = [json.loads(x) for x in (proj / "gold.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(gold) == 1 + len(rows) - 3 and all("text" not in g for g in gold)
    assert {g["label"] for g in gold} <= {"positive", "negative", "neutral"}

    with open(proj / "work/assignment.csv", encoding="utf-8") as f:
        train_soc = [r["id"] for r in csv.DictReader(f) if r["split"] == "train" and r["id"].startswith("soc-")]
    llm = proj / "llm.jsonl"
    llm.write_text("".join(json.dumps({"id": i, "run": 1, "label": "neutral"}) + "\n" for i in train_soc[:-2]),
                   encoding="utf-8")
    out = proj / "processed"
    assert run(proj, "finalize", "--gold", str(proj / "gold.jsonl"), "--llm", str(llm),
               "--out-dir", str(out), "--manifest", str(proj / "manifest.csv")) == 0
    rep = json.loads((proj / "work/finalize_report.json").read_text(encoding="utf-8"))
    assert rep["dropped_unlabelled"].get("train") == 2
    assert sum(rep["dropped_unlabelled"].get(s, 0) for s in ("dev", "test")) == 3
    for s in ("train", "dev", "test"):
        assert (out / f"{s}.jsonl").exists() and (out / f"{s}_mix.jsonl").exists()
    header = (proj / "manifest.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert "text" not in header and "label" not in header

    assert run(proj, "lock", "--test", str(out / "test.jsonl")) == 0
    assert "test_sha256=" in (proj / "log.md").read_text(encoding="utf-8")
    assert run(proj, "lock", "--test", str(out / "test.jsonl")) == 2      # refused once locked


def test_collect_rejects_conflicting_label(proj):
    sheet = proj / "s.csv"
    sheet.write_text("id,text,label,note\nvm-vm-4,x,positive,\n", encoding="utf-8-sig")
    assert run(proj, "collect-sentiment", "--sheet", str(sheet), "--annotator", "A1",
               "--gold", str(proj / "gold.jsonl")) == 1
