"""Loaders for each data source (SRS FR-DATA-1), configured in `configs/sources.yaml`.

IDs follow the pilot scheme `{id_prefix}-{file stem}-{line number}`, to match the ID files that already exist
(`results/pilot/llm_pilot_ids.txt`, `annotation/lid_gold_ids.txt`, `annotation/sentiment_gold.jsonl`).
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
from typing import Iterable, Iterator

import yaml

from mixlid.normalize import nfc
from mixlens.data.schema import Record

VSFC_LABELS = {0: "negative", 1: "neutral", 2: "positive"}
_VISFD_POLARITY = {"Negative": "negative", "Neutral": "neutral", "Positive": "positive"}
_VISFD_ASPECT_RE = re.compile(r"\{[^#{}]+#(Positive|Negative|Neutral)\}")


def visfd_sentence_label(aspects: str) -> str | None:
    """ViSFD sentence label when every polar aspect has the same polarity ({OTHERS} is ignored); otherwise None."""
    pol = set(_VISFD_ASPECT_RE.findall(aspects or ""))
    return _VISFD_POLARITY[pol.pop()] if len(pol) == 1 else None


def _rows(path: pathlib.Path) -> Iterator[dict]:
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as f:
            yield from (json.loads(line) for line in f if line.strip())
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)
    else:
        raise ValueError(f"Unsupported format: {path}")


def _label(loader: str, row: dict) -> str | None:
    if loader == "vsfc":
        return VSFC_LABELS[int(row["sentiment"])]
    if loader == "visfd":
        return visfd_sentence_label(row.get("label", ""))
    if loader == "unlabelled":
        return None
    raise ValueError(f"unknown loader: {loader}")


def load_source(name: str, cfg: dict, root: pathlib.Path) -> tuple[list[Record], dict]:
    loader, field = cfg["loader"], cfg["text_field"]
    recs: list[Record] = []
    n_read = dropped = 0
    for inp in cfg["inputs"]:
        path = pathlib.Path(root) / inp["path"]
        for i, row in enumerate(_rows(path)):
            n_read += 1
            label = _label(loader, row)
            if loader != "unlabelled" and label is None:
                dropped += 1
                continue
            recs.append(Record(
                id=f"{inp['id_prefix']}-{path.stem}-{i}", text=nfc(str(row[field])), label=label,
                domain=cfg["domain"], source=name, license=str(cfg["license"]),
                redistributable=bool(cfg["redistributable"]), commercial_ok=bool(cfg["commercial_ok"]),
                label_origin="dataset" if label is not None else None))
    return recs, {"n_read": n_read, "dropped_no_label": dropped, "n_kept": len(recs), "role": cfg["role"]}


def load_all(sources_yaml: pathlib.Path, root: pathlib.Path,
             include: Iterable[str] | None = None) -> tuple[list[Record], dict]:
    with open(sources_yaml, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    wanted = set(include) if include is not None else None
    recs: list[Record] = []
    meta: dict[str, dict] = {}
    for name, c in cfg.items():
        if not isinstance(c, dict) or "loader" not in c or (wanted is not None and name not in wanted):
            continue
        r, m = load_source(name, c, root)
        recs.extend(r)
        meta[name] = m
    seen: set[str] = set()
    for r in recs:
        if r.id in seen:
            raise ValueError(f"duplicate ID across sources: {r.id}")
        seen.add(r.id)
    return recs, meta


def source_roles(sources_yaml: pathlib.Path) -> dict[str, str]:
    with open(sources_yaml, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return {k: v["role"] for k, v in cfg.items() if isinstance(v, dict) and "role" in v}
