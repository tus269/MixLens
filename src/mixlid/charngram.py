"""Character n-gram classifier for P(en) at tier 6 (SRS FR-LID-3, FR-LID-6c)."""
from __future__ import annotations

from typing import Iterable, Sequence

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from mixlid.orthography import strip_diacritics


def _norm(token: str) -> str:
    return strip_diacritics(token).lower()


class CharNgramClassifier:
    """Character n-gram TF-IDF (1–4, char_wb) + logistic regression. Class 1 is `en`."""

    def __init__(self) -> None:
        self._pipe: Pipeline | None = None
        self._cache: dict[str, float] = {}

    def fit(self, en_words: Iterable[str], vi_words: Iterable[str], seed: int = 2027) -> "CharNgramClassifier":
        en = [_norm(w) for w in en_words]
        vi = [_norm(w) for w in vi_words]
        self._pipe = Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4))),
            ("lr", LogisticRegression(max_iter=1000, random_state=seed)),
        ])
        self._pipe.fit(en + vi, [1] * len(en) + [0] * len(vi))
        self._cache = {}
        return self

    def _require(self) -> Pipeline:
        if self._pipe is None:
            raise RuntimeError("CharNgramClassifier has not been fitted or loaded")
        return self._pipe

    def p_en(self, token: str) -> float:
        return self.p_en_batch([token])[0]

    def p_en_batch(self, tokens: Sequence[str]) -> list[float]:
        pipe = self._require()
        keys = [_norm(t) for t in tokens]
        missing = sorted({k for k in keys if k not in self._cache})
        if missing:
            probs = pipe.predict_proba(missing)[:, list(pipe.classes_).index(1)]
            self._cache.update(zip(missing, (float(p) for p in probs)))
        return [self._cache[k] for k in keys]

    def save(self, path: str) -> None:
        joblib.dump(self._require(), path)

    @classmethod
    def load(cls, path: str) -> "CharNgramClassifier":
        obj = cls()
        obj._pipe = joblib.load(path)
        return obj
