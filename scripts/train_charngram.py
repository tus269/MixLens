"""Train mixlid's character n-gram classifier (SRS FR-LID-6c).

Uses the train split only: stops if the input file has a sample whose `split` is not "train".
- Class `vi`: word tokens with Vietnamese diacritics in the corpus (diacritics removed, lower case, each form once).
- Class `en`: mixlid's English lexicon.
- The two classes are balanced by seeded subsampling.
Writes the model (joblib) and <out>.meta.json as in NFR-2, plus model_sha256.

Example:
    python scripts/train_charngram.py --corpus data/processed/train.jsonl --out models/charngram.joblib --seed 2027
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import random
import subprocess
import sys

import mixlid
from mixlid.charngram import CharNgramClassifier
from mixlid.lexicon import EnglishLexicon
from mixlid.normalize import nfc
from mixlid.orthography import has_vietnamese_marks, strip_diacritics
from mixlid.tokenize import tokenize


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--max-en", type=int, default=None, help="Limit on the number of English words before balancing")
    args = ap.parse_args(argv)

    corpus = pathlib.Path(args.corpus)
    vi: set[str] = set()
    with corpus.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                print(f"Line {n}: split={row.get('split')!r}, training is allowed on the train split only", file=sys.stderr)
                raise SystemExit(2)
            for tok in tokenize(nfc(row[args.text_field])):
                if tok.kind == "word" and has_vietnamese_marks(tok.text):
                    vi.add(strip_diacritics(tok.text).lower())
    rng = random.Random(args.seed)
    en = sorted(EnglishLexicon.load().words())
    if args.max_en is not None and len(en) > args.max_en:
        en = rng.sample(en, args.max_en)
    vi_list = sorted(vi)
    k = min(len(en), len(vi_list))
    if k == 0:
        raise SystemExit("Not enough data for one of the two classes")
    en_s, vi_s = sorted(rng.sample(sorted(en), k)), sorted(rng.sample(vi_list, k))

    clf = CharNgramClassifier().fit(en_s, vi_s, seed=args.seed)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    clf.save(str(out))
    meta = {
        "mixlid_version": mixlid.__version__,
        "git_commit": _git_commit(),
        "input_sha256": _sha256(corpus),
        "seed": args.seed,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "model_sha256": _sha256(out),
        "n_per_class": k,
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
