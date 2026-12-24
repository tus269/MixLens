import json
import pathlib
import unicodedata

import pytest
import yaml

from mixlens.data.loaders import load_all, load_source, visfd_sentence_label

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _cfg(tmp_path):
    (tmp_path / "vsfc").mkdir()
    with (tmp_path / "vsfc" / "train.jsonl").open("w", encoding="utf-8") as f:
        for s, y in [("slide đầy đủ", 2), ("thầy dạy chán", 0), ("bình thường", 1)]:
            f.write(json.dumps({"id": "x", "sentence": s, "sentiment": y}, ensure_ascii=False) + "\n")
    (tmp_path / "visfd").mkdir()
    (tmp_path / "visfd" / "Train.csv").write_text(
        "index,comment,n_star,date_time,label\n"
        '0,pin trâu,5,x,{BATTERY#Positive};{OTHERS};\n'
        '1,pin trâu nhưng camera tệ,3,x,{BATTERY#Positive};{CAMERA#Negative};\n'
        '2,ok,4,x,{OTHERS};\n', encoding="utf-8-sig")
    (tmp_path / "vm").mkdir()
    nfd = unicodedata.normalize("NFD", "mình thấy deadline gắt")
    (tmp_path / "vm" / "vietmix_test_set.jsonl").write_text(
        json.dumps({"vi": nfd, "en": "x"}, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "uit-vsfc": {"loader": "vsfc", "role": "labelled", "text_field": "sentence", "domain": "education",
                     "license": "unknown", "redistributable": False, "commercial_ok": False,
                     "inputs": [{"path": "vsfc/train.jsonl", "id_prefix": "vsfc"}]},
        "uit-visfd": {"loader": "visfd", "role": "labelled", "text_field": "comment", "domain": "ecommerce",
                      "license": "research-only", "redistributable": False, "commercial_ok": False,
                      "inputs": [{"path": "visfd/Train.csv", "id_prefix": "visfd"}]},
        "vietmix": {"loader": "unlabelled", "role": "eval_only", "text_field": "vi", "domain": "social",
                    "license": "dua", "redistributable": False, "commercial_ok": False,
                    "inputs": [{"path": "vm/vietmix_test_set.jsonl", "id_prefix": "vietmix"}]},
        "scowl-50": {"license": "x"},  # sources without a loader are skipped
    }


def test_vsfc_ids_labels(tmp_path):
    cfg = _cfg(tmp_path)
    recs, meta = load_source("uit-vsfc", cfg["uit-vsfc"], tmp_path)
    assert [r.id for r in recs] == ["vsfc-train-0", "vsfc-train-1", "vsfc-train-2"]
    assert [r.label for r in recs] == ["positive", "negative", "neutral"]
    assert all(r.label_origin == "dataset" and r.domain == "education" and r.source == "uit-vsfc" for r in recs)


def test_visfd_keeps_only_agreeing_polarity(tmp_path):
    cfg = _cfg(tmp_path)
    recs, meta = load_source("uit-visfd", cfg["uit-visfd"], tmp_path)
    assert [(r.id, r.label) for r in recs] == [("visfd-Train-0", "positive")]
    assert meta["dropped_no_label"] == 2 and meta["n_read"] == 3


@pytest.mark.parametrize("raw,lab", [("{A#Positive};{OTHERS};", "positive"), ("{A#Negative};{B#Negative}", "negative"),
                                     ("{A#Positive};{B#Negative}", None), ("{OTHERS};", None), ("", None)])
def test_visfd_sentence_label(raw, lab):
    assert visfd_sentence_label(raw) == lab


def test_unlabelled_nfc_and_license_fields(tmp_path):
    cfg = _cfg(tmp_path)
    (r,), _ = load_source("vietmix", cfg["vietmix"], tmp_path)
    assert r.id == "vietmix-vietmix_test_set-0" and r.label is None and r.label_origin is None
    assert r.text == unicodedata.normalize("NFC", r.text) and r.license == "dua" and r.redistributable is False


def test_load_all_skips_sources_without_loader(tmp_path):
    cfg = _cfg(tmp_path)
    p = tmp_path / "sources.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    recs, meta = load_all(p, tmp_path)
    assert {r.source for r in recs} == {"uit-vsfc", "uit-visfd", "vietmix"}
    assert set(meta) == {"uit-vsfc", "uit-visfd", "vietmix"}
    recs2, _ = load_all(p, tmp_path, include=["vietmix"])
    assert {r.source for r in recs2} == {"vietmix"}


def test_load_all_rejects_duplicate_ids(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["dup"] = dict(cfg["vietmix"])
    p = tmp_path / "sources.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate ID"):
        load_all(p, tmp_path)


@pytest.mark.skipif(not (ROOT / "data/raw/vietmix").exists(), reason="needs data/raw")
def test_real_sources_match_pilot_ids():
    import csv
    recs, meta = load_all(ROOT / "configs/sources.yaml", ROOT)
    ids = {r.id for r in recs}
    assert meta["vietmix"]["n_read"] == 1002 and meta["uit-vihsd"]["n_read"] == 33400
    pilot = set()
    for p in ("results/pilot/cmi_distribution.csv", "results/pilot/cmi_distribution_selfcollect.csv"):
        with open(ROOT / p, encoding="utf-8") as f:
            pilot |= {r["id"] for r in csv.DictReader(f)}
    # every ID from the loader is in the pilot (a subset for ViSFD, where sentences with conflicting polarity are dropped)
    assert ids <= pilot
