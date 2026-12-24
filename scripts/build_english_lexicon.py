"""Build src/mixlid/resources/english_words.txt from SCOWL 2020.12.07 (sizes ≤ 50, en_US).

Source: a copy downloaded to data/raw/scowl/ (SCOWL licence, see src/mixlid/resources/LICENSES.md).
Takes english-words, american-words and english-abbreviations of sizes 10–50, lower-cases them, then:
- keeps only words made of a–z with at least 2 characters;
- drops tokens without a vowel (a e i o u y), which are almost always abbreviations or teencode ("vs", "mn");
- drops the Vietnamese teencode listed in annotation/guidelines.md A.1 and A.3.9 (list TEENCODE).

Example:
    python scripts/build_english_lexicon.py --scowl data/raw/scowl/scowl-2020.12.07/final
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

SIZES = ("10", "20", "35", "40", "50")
KINDS = ("english-words", "american-words", "english-abbreviations")
# Teencode from guideline A.1/A.3.9 that may coincide with English words or abbreviations in SCOWL.
TEENCODE = frozenset("ko k dc j vs mk ny khum hok vl okela".split())
_WORD = re.compile(r"[a-z]{2,}")
_VOWEL = re.compile(r"[aeiouy]")


def build(final_dir: pathlib.Path) -> list[str]:
    words: set[str] = set()
    found = 0
    for kind in KINDS:
        for size in SIZES:
            path = final_dir / f"{kind}.{size}"
            if not path.exists():
                continue
            found += 1
            for line in path.read_text(encoding="latin-1").splitlines():
                w = line.strip().lower()
                if _WORD.fullmatch(w) and _VOWEL.search(w) and w not in TEENCODE:
                    words.add(w)
    if found == 0:
        raise SystemExit(f"No SCOWL file found in {final_dir}")
    return sorted(words)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scowl", default="data/raw/scowl/scowl-2020.12.07/final")
    ap.add_argument("--out", default="src/mixlid/resources/english_words.txt")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    words = build(pathlib.Path(args.scowl))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(words) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(words)} words → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
