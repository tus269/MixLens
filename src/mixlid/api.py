"""Public API of mixlid (SRS FR-LID-7) and model information for the `meta` key (NFR-2)."""
from __future__ import annotations

import datetime as dt
import hashlib
import os
import pathlib
import subprocess
from typing import Iterable

import mixlid.metrics
from mixlid.features import compute as compute_features
from mixlid.types import MixFeatures, TokenTag

ENV_CHARNGRAM = "MIXLID_CHARNGRAM"
_DEFAULT = None          # default tagger, created on first call
_METRICS = mixlid.metrics


def _charngram_path() -> pathlib.Path | None:
    value = os.environ.get(ENV_CHARNGRAM)
    return pathlib.Path(value) if value else None


def default_tagger(require_charngram: bool = False):
    """Tagger with the real syllable automaton, the lexicon and the lists shipped with the package.

    The character n-gram model is read from the environment variable MIXLID_CHARNGRAM. With require_charngram=True and
    no model, it raises RuntimeError (the data pipeline always calls it this way, SRS FR-LID-6c).
    """
    from mixlid.charngram import CharNgramClassifier
    from mixlid.lexicon import EnglishLexicon, load_ambiguous, load_entities
    from mixlid.syllable_fsa import is_vietnamese_syllable
    from mixlid.tagger import Tagger

    path = _charngram_path()
    charngram = None
    if path is not None and path.exists():
        charngram = CharNgramClassifier.load(str(path))
    elif require_charngram:
        raise RuntimeError(f"A character n-gram model is required: set {ENV_CHARNGRAM} to a .joblib file (now: {path})")
    return Tagger(is_vietnamese_syllable, EnglishLexicon.load(), load_ambiguous(),
                  charngram=charngram, entities=load_entities())


def get_tagger():
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = default_tagger()
    return _DEFAULT


def tag(text: str) -> list[TokenTag]:
    return get_tagger().tag(text)


def tag_batch(texts: Iterable[str]) -> list[list[TokenTag]]:
    return get_tagger().tag_batch(list(texts))


def features(text: str) -> MixFeatures:
    return compute_features(tag(text), metrics=_METRICS)


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_info() -> dict:
    from mixlid import __version__
    path = _charngram_path()
    return {"mixlid_version": __version__,
            "charngram_sha256": _sha256(path) if path is not None and path.exists() else None}


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_meta(input_path: str, seed: int) -> dict:
    """The `meta` key for JSON result files (NFR-2)."""
    info = model_info()
    return {"mixlid_version": info["mixlid_version"], "git_commit": git_commit(),
            "input_sha256": _sha256(pathlib.Path(input_path)), "seed": seed,
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "charngram_sha256": info["charngram_sha256"]}
