"""Pilot: CMI distribution on existing data (research plan Task 3).

This is `mixlid` v0, a rough heuristic used only to check the assumption "≥ 15% of samples have CMI > 0"
before `mixlid` v1 was ready. Do not use its output for the main experiments.

Heuristic v0:
- Non-word tokens (numbers, emoji, punctuation, URLs, @mentions, #hashtags, placeholders) → `univ`.
- Words with Vietnamese diacritics → `vi`.
- Words in the "ambiguous" set → `vi`.
- Words in the English lexicon → `en`.
- All other words → `vi`.

The script computes two numbers per sample, because without a syllable automaton one cannot tell whether a word
without diacritics such as "la", "so" or "ban" is Vietnamese or English:
- `cmi_low` (lower bound): ambiguous set = the list in guideline A.4 plus every undiacritised word that ever
  appears with diacritics in the corpus ("la" because of "là"). Shared words count as `vi`.
- `cmi_high` (upper bound): empty ambiguous set, the English lexicon always wins.

Known biases: there is no `unk` label, so teencode counts as `vi`; English words outside the
lexicon also count as `vi`. Both lower the CMI.

Example:
    python scripts/pilot_cmi.py --input vsfc=data/raw/vsfc/train.jsonl --text-field sentence \
        --input visfd=data/raw/visfd/Train.csv --text-field comment \
        --en-words data/raw/en_words.txt
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import statistics
import sys
import unicodedata
from collections import Counter
from typing import Iterable, Iterator, Sequence

_TOKEN_RE = re.compile(
    r"(?P<other><(?:USER|PHONE|EMAIL|URL)>|https?://\S+|[@#]\w+|\d[\w.,%]*)"
    r"|(?P<word>[^\W\d_]+)"
    r"|(?P<other2>[^\w\s]+)"
)

DEFAULT_AMBIGUOUS = frozenset(
    "an am ban bang cam can chat con cut do hat hen hit hot in it map mat me men nap net "
    "no on pin sang son tan tap ten tin to ton top up".split()
)


def tokenize_v0(text: str) -> list[tuple[str, str]]:
    text = unicodedata.normalize("NFC", text)
    out = []
    for m in _TOKEN_RE.finditer(text):
        kind = "word" if m.lastgroup == "word" else "other"
        out.append((m.group(), kind))
    return out


def has_vietnamese_marks(token: str) -> bool:
    if "đ" in token or "Đ" in token:
        return True
    return any(unicodedata.category(c) == "Mn" for c in unicodedata.normalize("NFD", token))


def tag_v0(text: str, en_words: frozenset[str], ambiguous: frozenset[str] = DEFAULT_AMBIGUOUS) -> list[str]:
    langs = []
    for tok, kind in tokenize_v0(text):
        low = tok.lower()
        if kind != "word":
            langs.append("univ")
        elif has_vietnamese_marks(tok) or low in ambiguous:
            langs.append("vi")
        elif low in en_words:
            langs.append("en")
        else:
            langs.append("vi")
    return langs


def strip_diacritics(token: str) -> str:
    token = token.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", token) if unicodedata.category(c) != "Mn")


def vi_stripped_forms(texts: Iterable[str]) -> frozenset[str]:
    """Undiacritised, lower-case form of every word with Vietnamese diacritics that appears in `texts`."""
    out = set()
    for text in texts:
        for tok, kind in tokenize_v0(text):
            if kind == "word" and has_vietnamese_marks(tok):
                out.add(strip_diacritics(tok).lower())
    return frozenset(out)


def cmi(langs: Sequence[str]) -> float:
    """Das & Gambäck 2014 (Gambäck & Das 2016, Eq. 1 × 100), u = univ + unk."""
    counts = Counter(l for l in langs if l in ("vi", "en"))
    n_lang = sum(counts.values())
    if n_lang == 0:
        return 0.0
    return 100.0 * (1.0 - max(counts.values()) / n_lang)


def _read_rows(path: pathlib.Path, text_field: str, id_field: str | None, source: str) -> Iterator[tuple[str, str]]:
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as f:
            rows = (json.loads(line) for line in f if line.strip())
            for i, row in enumerate(rows):
                yield (str(row[id_field]) if id_field else f"{source}-{path.stem}-{i}"), str(row[text_field])
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            for i, row in enumerate(csv.DictReader(f)):
                yield (str(row[id_field]) if id_field else f"{source}-{path.stem}-{i}"), str(row[text_field])
    else:
        raise SystemExit(f"Unsupported format: {path}")


def _load_words(path: pathlib.Path) -> frozenset[str]:
    with path.open(encoding="utf-8") as f:
        return frozenset(w.strip().lower() for w in f if w.strip())


def _summary(rows: Sequence[dict]) -> str:
    by_source: dict[str, list[dict]] = {}
    for r in rows:
        by_source.setdefault(r["source"], []).append(r)
    by_source["(all)"] = list(rows)
    lines = [
        "# Pilot: CMI distribution (mixlid v0)",
        "",
        "Rough heuristic, only to check the assumption that ≥ 15% of samples have CMI > 0. The lower bound counts undiacritised words "
        "shared with Vietnamese as `vi`; the upper bound lets the English lexicon win. See the docstring of `scripts/pilot_cmi.py`.",
        "",
        "| Source | Samples | % CMI > 0 (low / high) | % CMI > 20 (low / high) | Mean CMI (low / high) |",
        "|---|---|---|---|---|",
    ]
    for src, rs in by_source.items():
        n = len(rs)
        if n == 0:
            continue
        def pct(key, thr):
            return 100 * sum(r[key] > thr for r in rs) / n
        lines.append(
            f"| {src} | {n} | {pct('cmi_low', 0):.1f} / {pct('cmi_high', 0):.1f} "
            f"| {pct('cmi_low', 20):.1f} / {pct('cmi_high', 20):.1f} "
            f"| {statistics.fmean(r['cmi_low'] for r in rs):.2f} / {statistics.fmean(r['cmi_high'] for r in rs):.2f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", action="append", required=True, metavar="SOURCE=PATH",
                    help="Source name and .jsonl/.csv path; repeat for several sources")
    ap.add_argument("--text-field", action="append", required=True,
                    help="Name of the text column; one shared value or one value per --input")
    ap.add_argument("--id-field", default=None)
    ap.add_argument("--en-words", required=True, help="English word file, one word per line")
    ap.add_argument("--out", default="results/pilot/cmi_distribution.csv")
    ap.add_argument("--summary", default="results/pilot/cmi_summary.md")
    args = ap.parse_args(argv)

    fields = args.text_field * len(args.input) if len(args.text_field) == 1 else args.text_field
    if len(fields) != len(args.input):
        raise SystemExit("The number of --text-field values must be 1 or equal the number of --input")

    en_words = _load_words(pathlib.Path(args.en_words))
    samples = []
    for spec, field in zip(args.input, fields):
        source, _, path = spec.partition("=")
        for sid, text in _read_rows(pathlib.Path(path), field, args.id_field, source):
            samples.append((sid, source, text))
    low_amb = DEFAULT_AMBIGUOUS | vi_stripped_forms(t for _, _, t in samples)
    high_amb: frozenset[str] = frozenset()

    rows = []
    for sid, source, text in samples:
        low = tag_v0(text, en_words, low_amb)
        high = tag_v0(text, en_words, high_amb)
        c_low, c_high = Counter(low), Counter(high)
        rows.append({"id": sid, "source": source, "n_tokens": len(low),
                     "n_en_low": c_low["en"], "n_en_high": c_high["en"],
                     "cmi_low": cmi(low), "cmi_high": cmi(high)})

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["id", "source", "n_tokens", "n_en_low", "n_en_high",
                                          "cmi_low", "cmi_high"], lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "cmi_low": f"{r['cmi_low']:.4f}", "cmi_high": f"{r['cmi_high']:.4f}"})
    summary = pathlib.Path(args.summary)
    summary.parent.mkdir(parents=True, exist_ok=True)
    text = _summary(rows)
    summary.write_text(text, encoding="utf-8", newline="\n")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
