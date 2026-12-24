import csv
import importlib.util
import json
import pathlib

import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "lid_annotation.py"
_spec = importlib.util.spec_from_file_location("lid_annotation", _path)
la = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(la)


# ---------- CMI bins and quota allocation ----------

@pytest.mark.parametrize("x,b", [(0.0, "0"), (0.01, "0-10"), (10.0, "0-10"), (10.5, "10-20"),
                                 (20.0, "10-20"), (20.01, ">20"), (80.0, ">20")])
def test_cmi_bin(x, b):
    assert la.cmi_bin(x) == b


def test_allocate_exact_when_enough():
    avail = {"0": 999, "0-10": 999, "10-20": 999, ">20": 999}
    q = la.allocate(avail, 125)
    assert q == {">20": 25, "10-20": 40, "0-10": 45, "0": 15}


def test_allocate_carries_shortfall_down():
    avail = {"0": 999, "0-10": 999, "10-20": 999, ">20": 6}
    q = la.allocate(avail, 125)
    assert q[">20"] == 6 and q["10-20"] == 59 and sum(q.values()) == 125


def test_allocate_never_exceeds_available():
    avail = {"0": 3, "0-10": 2, "10-20": 1, ">20": 0}
    q = la.allocate(avail, 125)
    assert all(q[b] <= avail[b] for b in avail) and sum(q.values()) == 6


# ---------- sampling ----------

def _pool():
    pool = []
    for src in ("s1", "s2"):
        for i in range(200):
            c = [0.0, 5.0, 15.0, 30.0][i % 4]
            pool.append({"id": f"{src}-{i}", "source": src, "text": f"câu số {i} của {src} ship", "cmi_low": c})
    pool.append({"id": "s1-dup", "source": "s1", "text": "câu số 0 của s1 ship", "cmi_low": 0.0})
    pool.append({"id": "s1-long", "source": "s1", "text": " ".join(["ship"] * 80), "cmi_low": 30.0})
    pool.append({"id": "s1-emoji", "source": "s1", "text": "😍 😍 !!", "cmi_low": 0.0})
    return pool


def test_sample_deterministic_and_sized():
    a = la.select(_pool(), per_source=20, seed=2027, max_tokens=60)
    b = la.select(_pool(), per_source=20, seed=2027, max_tokens=60)
    assert [x["id"] for x in a] == [x["id"] for x in b]
    assert sum(x["source"] == "s1" for x in a) == 20 and sum(x["source"] == "s2" for x in a) == 20


def test_sample_filters_long_wordless_and_duplicates():
    ids = {x["id"] for x in la.select(_pool(), per_source=50, seed=1, max_tokens=60)}
    assert "s1-long" not in ids and "s1-emoji" not in ids and "s1-dup" not in ids
    texts = [x["text"] for x in la.select(_pool(), per_source=50, seed=1, max_tokens=60)]
    assert len(texts) == len(set(texts))


def test_sample_texts_are_nfc_and_binned():
    import unicodedata
    pool = [{"id": "a", "source": "s", "text": unicodedata.normalize("NFD", "người ship"), "cmi_low": 50.0}]
    (x,) = la.select(pool, per_source=1, seed=1, max_tokens=60)
    assert x["text"] == unicodedata.normalize("NFC", x["text"]) and x["cmi_bin"] == ">20"


def test_overlap_balanced_by_source():
    sel = la.select(_pool(), per_source=40, seed=2027, max_tokens=60)
    ov = la.pick_overlap(sel, per_source=10, seed=2027)
    assert len(ov) == 20
    assert sum(i.startswith("s1") for i in ov) == 10
    assert ov == la.pick_overlap(sel, per_source=10, seed=2027)


# ---------- annotation sheet ----------

def _item(text="Ship nhanh 😍 @minh!", sid="x-1"):
    return {"id": sid, "source": "s", "text": text, "cmi_bin": "0-10", "overlap": False}


def test_sheet_rows_prefill_only_non_words():
    rows = la.sheet_rows(_item())
    by_tok = {r["token"].lstrip("'"): r for r in rows}
    assert by_tok["Ship"]["lang"] == "" and by_tok["nhanh"]["lang"] == ""
    assert by_tok["😍"]["lang"] == "univ" and by_tok["@minh"]["lang"] == "univ" and by_tok["!"]["lang"] == "univ"
    assert rows[0]["sentence"] and all(r["sentence"] == "" for r in rows[1:])


def test_sheet_escapes_formula_like_tokens():
    rows = la.sheet_rows(_item("=]]] @minh"))
    assert all(not r["token"].startswith(("=", "@", "+", "-")) for r in rows)


def test_write_read_roundtrip(tmp_path):
    p = tmp_path / "s.csv"
    la.write_sheet(p, [_item(), _item("ok ko", "x-2")])
    raw = p.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # BOM so that Excel reads UTF-8 correctly
    rows = la.read_sheet(p)
    assert {r["sid"] for r in rows} == {"x-1", "x-2"}


@pytest.mark.parametrize("raw,lab", [("v", "vi"), ("VI", "vi"), (" e ", "en"), ("u", "univ"),
                                     ("univ", "univ"), ("k", "unk"), ("unk", "unk")])
def test_normalize_label(raw, lab):
    assert la.normalize_label(raw) == lab


@pytest.mark.parametrize("raw", ["", "x", "eng", "vn"])
def test_normalize_label_rejects(raw):
    with pytest.raises(ValueError):
        la.normalize_label(raw)


def _filled(tmp_path, labels):
    p = tmp_path / "s.csv"
    la.write_sheet(p, [_item("ok ko 😍", "x-1"), _item("ship nhanh", "x-2")])
    rows = la.read_sheet(p)
    for r in rows:
        if labels.get(r["sid"]) and r["lang"] == "":
            r["lang"] = labels[r["sid"]].pop(0)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=la.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return p


def test_collect_builds_gold_and_label_only_records(tmp_path):
    sample = [_item("ok ko 😍", "x-1"), _item("ship nhanh", "x-2")]
    p = _filled(tmp_path, {"x-1": ["e", "k"], "x-2": ["en", "v"]})
    gold, errors = la.collect(sample, la.read_sheet(p), annotator="A1")
    assert errors == []
    g1 = next(g for g in gold if g["id"] == "x-1")
    assert [t["lang"] for t in g1["tokens"]] == ["en", "unk", "univ"]
    assert g1["tokens"][0] == {"text": "ok", "start": 0, "end": 2, "lang": "en"}
    assert g1["annotator"] == "A1" and g1["text"] == "ok ko 😍"
    lab = la.labels_only(g1)
    assert "text" not in lab and all(set(t) == {"start", "end", "lang"} for t in lab["tokens"])


def test_collect_reports_missing_and_bad_labels(tmp_path):
    sample = [_item("ok ko 😍", "x-1"), _item("ship nhanh", "x-2")]
    p = _filled(tmp_path, {"x-1": ["e"], "x-2": ["zz", "v"]})
    gold, errors = la.collect(sample, la.read_sheet(p), annotator="A1")
    assert gold == []
    assert any("x-1" in e for e in errors) and any("x-2" in e and "zz" in e for e in errors)


def test_collect_partial_keeps_complete_sentences(tmp_path):
    sample = [_item("ok ko 😍", "x-1"), _item("ship nhanh", "x-2")]
    p = _filled(tmp_path, {"x-2": ["e", "v"]})
    gold, errors = la.collect(sample, la.read_sheet(p), annotator="A1", allow_partial=True)
    assert [g["id"] for g in gold] == ["x-2"] and errors


def test_collect_detects_offset_mismatch(tmp_path):
    sample = [_item("ship nhanh", "x-2")]
    p = _filled(tmp_path, {"x-2": ["e", "v"]})
    rows = [r for r in la.read_sheet(p) if r["sid"] == "x-2"]
    rows[0]["end"] = "99"
    gold, errors = la.collect(sample, rows, annotator="A1")
    assert gold == [] and any("offset" in e for e in errors)


# ---------- kappa ----------

def _g(sid, langs, kinds=None):
    toks = [{"text": "t", "start": i, "end": i + 1, "lang": l} for i, l in enumerate(langs)]
    return {"id": sid, "text": "t" * len(langs), "tokens": toks}


def test_kappa_perfect_and_counts():
    a = [_g("1", ["vi", "en", "univ"]), _g("2", ["vi", "unk"])]
    k = la.kappa(a, a, word_mask=lambda g, t: t["lang"] != "univ")
    assert k["n_sentences"] == 2 and k["all_tokens"]["n"] == 5 and k["word_tokens"]["n"] == 4
    assert k["all_tokens"]["kappa"] == pytest.approx(1.0) and k["word_tokens"]["kappa"] == pytest.approx(1.0)


def test_kappa_only_on_shared_sentences():
    a = [_g("1", ["vi", "en"]), _g("2", ["vi", "vi"])]
    b = [_g("1", ["vi", "vi"])]
    k = la.kappa(a, b, word_mask=lambda g, t: True)
    assert k["n_sentences"] == 1 and k["all_tokens"]["n"] == 2
    assert k["all_tokens"]["agreement"] == pytest.approx(0.5)
    assert k["confusion"]["en"]["vi"] == 1
