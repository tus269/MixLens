import json

import pytest

from mixlid.charngram import CharNgramClassifier

EN = ["deadline", "meeting", "review", "quality", "feedback"] * 20
VI = ["nhanh", "nguoi", "thuong", "duoc", "khong"] * 20


@pytest.fixture(scope="module")
def clf():
    return CharNgramClassifier().fit(EN, VI)


def test_separates_toy_data(clf):
    assert clf.p_en("feedbackk") > 0.5 and clf.p_en("nguoii") < 0.5


def test_strips_diacritics_and_case(clf):
    assert clf.p_en("NGƯỜI") == pytest.approx(clf.p_en("nguoi"), abs=1e-12)


def test_roundtrip(clf, tmp_path):
    p = tmp_path / "m.joblib"
    clf.save(str(p))
    other = CharNgramClassifier.load(str(p))
    for t in ["deadline", "khong", "xyz"]:
        assert other.p_en(t) == pytest.approx(clf.p_en(t), abs=1e-9)


def test_deterministic():
    a = CharNgramClassifier().fit(EN, VI, seed=2027)
    b = CharNgramClassifier().fit(EN, VI, seed=2027)
    assert a.p_en("revieww") == b.p_en("revieww")


def test_batch_matches_single(clf):
    xs = ["deadline", "nguoi", "deadline", "abc", ""]
    assert clf.p_en_batch(xs) == pytest.approx([clf.p_en(x) for x in xs], abs=1e-9)
    assert clf.p_en_batch([]) == []


def test_unfitted_raises():
    with pytest.raises(RuntimeError):
        CharNgramClassifier().p_en("x")


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def test_rejects_non_train(tmp_path):
    from scripts_train_charngram import main
    corpus = tmp_path / "c.jsonl"
    _write(corpus, [{"text": "đẹp quá", "split": "train"}, {"text": "hay", "split": "dev"}])
    with pytest.raises(SystemExit) as e:
        main(["--corpus", str(corpus), "--out", str(tmp_path / "m.joblib")])
    assert e.value.code != 0


def test_train_script_writes_model_and_meta(tmp_path):
    from scripts_train_charngram import main
    corpus = tmp_path / "c.jsonl"
    _write(corpus, [{"text": "người Việt đẹp quá, được không", "split": "train"}] * 5)
    out = tmp_path / "m.joblib"
    assert main(["--corpus", str(corpus), "--out", str(out), "--seed", "2027", "--max-en", "500"]) == 0
    meta = json.loads((tmp_path / "m.meta.json").read_text(encoding="utf-8"))
    assert {"mixlid_version", "git_commit", "input_sha256", "seed", "created_at", "model_sha256"} <= set(meta)
    assert CharNgramClassifier.load(str(out)).p_en("nguoi") < 0.5
