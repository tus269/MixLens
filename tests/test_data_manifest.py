import csv
import hashlib

from mixlens.data.manifest import COLUMNS, write_manifest
from mixlens.data.schema import Record


def test_manifest_rows_no_text_or_label(tmp_path):
    recs = {"train": [Record("a", "đẹp", "positive", "d", "s", "x", False, False, "dataset", "train")],
            "test": [Record("b", "ship", "negative", "d", "s", "x", False, False, "human", "test")]}
    mix = {"a": {"cmi": 0.0, "n_tokens": 1}, "b": {"cmi": 25.0, "n_tokens": 1}}
    p = tmp_path / "manifest.csv"
    write_manifest(p, recs, mix)
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    assert [r["id"] for r in rows] == ["a", "b"]
    assert "text" not in COLUMNS and "label" not in COLUMNS
    assert rows[1]["cmi_bin"] == "20-30" and rows[1]["split"] == "test"
    assert rows[0]["text_sha256"] == hashlib.sha256("đẹp".encode("utf-8")).hexdigest()
