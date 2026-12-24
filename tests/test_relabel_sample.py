"""Relabelling sample of 200 social-media dev comments (log 2026-12-24, rule O)."""
import csv
import importlib.util
import json
import pathlib

import pytest

SPEC = importlib.util.spec_from_file_location("relabel_sample", pathlib.Path(__file__).parents[1] / "scripts/relabel_sample.py")
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)


@pytest.fixture
def w(tmp_path):
    labs = ("negative", "neutral", "positive")
    rows = [{"id": f"s{k}", "text": f"câu, số {k}", "label": labs[k % 3], "domain": "social" if k < 30 else "education", "split": "dev"}
            for k in range(40)]
    (tmp_path / "dev.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (tmp_path / "dev_mix.jsonl").write_text("".join(json.dumps({"id": r["id"], "mix": {"cmi": 30.0 if k % 2 else 5.0}}) + "\n"
                                                    for k, r in enumerate(rows)), encoding="utf-8")
    a = ["--dev", str(tmp_path / "dev.jsonl"), "--mix", str(tmp_path / "dev_mix.jsonl"), "--ids", str(tmp_path / "ids.txt"),
         "--out-dir", str(tmp_path / "sheets")]
    return tmp_path, a, {r["id"]: r["label"] for r in rows}


def rd(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fill(p, lab, n=None):
    rows = rd(p)
    for r in rows[:n]:
        r["label"] = lab(r["id"])
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        x = csv.DictWriter(f, fieldnames=["id", "text", "label", "note"])
        x.writeheader()
        x.writerows(rows)


def test_make_is_blind_and_social_only(w):
    tmp, a, _ = w
    assert R.main(["make", *a, "--n", "20"]) == 0
    s1, s2 = rd(tmp / "sheets/relabel_A1.csv"), rd(tmp / "sheets/relabel_A2.csv")
    assert s1 == s2 and len({r["id"] for r in s1}) == 20
    assert list(s1[0]) == ["id", "text", "label", "note"] and all(r["label"] == r["note"] == "" for r in s1)
    assert all(int(r["id"][1:]) < 30 for r in s1)
    assert "câu" not in (tmp / "ids.txt").read_text(encoding="utf-8")
    assert R.main(["make", *a, "--n", "20"]) == 2                       # existing sheets are not overwritten


def test_score_uses_labelled_prefix(w):
    tmp, a, gold = w
    R.main(["make", *a, "--n", "20"])
    s = tmp / "sheets/relabel_A2.csv"
    out = ["--sheet", str(s), "--out", str(tmp / "k.json"), "--n-boot", "20"]
    assert R.main(["score", *a, *out]) == 2                             # no label yet
    fill(s, gold.get, 12)
    assert R.main(["score", *a, *out]) == 0
    r = json.loads((tmp / "k.json").read_text(encoding="utf-8"))["relabel_A2"]
    assert (r["all"]["n"], r["all"]["kappa"], r["n_sample"], r["enough"]) == (12, 1.0, 20, False)
    assert r["cmi_low"]["n"] + r["cmi_high"]["n"] == 12
    fill(s, lambda i: "good")
    with pytest.raises(SystemExit):
        R.main(["score", *a, *out])
