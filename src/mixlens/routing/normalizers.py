"""Normalisers N1/N2 for H4, exploratory (decision B5, log 2026-12-18).

Used as `h4.py inputs --normalizer N1=mixlens.routing.normalizers:n1 --normalizer N2=mixlens.routing.normalizers:n2`.
Both packages are imported lazily and are not dependencies of this repo (install them separately to build H4 inputs):
- N1: VietNormalizer 0.2.3 (MIT). Only its dictionary replacement (phonetic respelling of English words, abbreviations);
  preprocessing (which by default deletes emoji and spells out numbers) and rule-based transliteration are off.
- N2: nom-vn 0.2.33 (Apache-2.0), diacritic restoration with `nrl-ai/vn-diacritic-vit5-base` (Apache-2.0, fine-tuned from
  VietAI/vit5-base, MIT). Needs a GPU: run on Kaggle.
"""
from __future__ import annotations

N2_MODEL_ID = "nrl-ai/vn-diacritic-vit5-base"
_N1 = None
_N2 = None


def n1(text: str) -> str:
    global _N1
    if _N1 is None:
        from vietnormalizer import VietnameseNormalizer
        _N1 = VietnameseNormalizer(enable_transliteration=False)
    return _N1.normalize(text, enable_preprocessing=False) if text else text


def n2(text: str) -> str:
    global _N2
    if not text:
        return text
    from nom.text.normalize import fix_diacritics
    if _N2 is None:
        from nom.text.diacritic_models import HFDiacriticModel
        _N2 = HFDiacriticModel(model_id=N2_MODEL_ID)
    return fix_diacritics(text, model=_N2)
