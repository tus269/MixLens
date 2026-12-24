"""`mixlid` code-mixing features for the whole pool, written to a separate `*_mix.jsonl` file (FR-DATA-5)."""
from __future__ import annotations

import json
import pathlib
from typing import Iterable, Sequence

from mixlid.features import compute
from mixlens.data.schema import Record


def mix_features(records: Sequence[Record], tagger, metrics, batch: int = 1000) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i in range(0, len(records), batch):
        chunk = records[i:i + batch]
        for r, tags in zip(chunk, tagger.tag_batch([r.text for r in chunk])):
            out[r.id] = compute(tags, metrics=metrics).to_dict()
    return out


def write_mix(path: pathlib.Path, feats: dict[str, dict], ids: Iterable[str]) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for i in ids:
            f.write(json.dumps({"id": i, "mix": feats[i]}, ensure_ascii=False) + "\n")


def read_mix(path: pathlib.Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r["mix"] for r in (json.loads(x) for x in f if x.strip())}
