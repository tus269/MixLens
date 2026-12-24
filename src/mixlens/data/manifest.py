"""Manifest with one row per sample, without text or labels (SRS FR-DATA-6)."""
from __future__ import annotations

import csv
import hashlib
import pathlib

from mixlid.normalize import nfc
from mixlens.data.schema import Record, cmi_bin

COLUMNS = ["id", "source", "domain", "split", "label_origin", "license", "redistributable", "commercial_ok",
           "cmi_bin", "n_tokens", "text_sha256"]


def write_manifest(path: pathlib.Path, records: dict[str, list[Record]], mix: dict[str, dict]) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted((r for recs in records.values() for r in recs), key=lambda r: r.id)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            m = mix.get(r.id, {})
            w.writerow({"id": r.id, "source": r.source, "domain": r.domain, "split": r.split,
                        "label_origin": r.label_origin, "license": r.license,
                        "redistributable": r.redistributable, "commercial_ok": r.commercial_ok,
                        "cmi_bin": cmi_bin(float(m["cmi"])) if "cmi" in m else "",
                        "n_tokens": m.get("n_tokens", ""),
                        "text_sha256": hashlib.sha256(nfc(r.text).encode("utf-8")).hexdigest()})
