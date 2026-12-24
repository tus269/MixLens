import dataclasses
import math

import pytest

from mixlid.types import MixFeatures, TokenTag


def test_tokentag_is_frozen():
    t = TokenTag("ship", 0, 4, "en", "en_lexicon")
    with pytest.raises(dataclasses.FrozenInstanceError):
        t.lang = "vi"


def test_mixfeatures_to_dict_has_all_fields():
    f = MixFeatures(4, 2, 2, 0, 0, 50.0, 1 / 3, 1, 0.5, 0.0, 0.0, math.log(5))
    d = f.to_dict()
    assert set(d) == {"n_tokens", "n_vi", "n_en", "n_univ", "n_unk", "cmi", "i_index",
                      "switch_points", "en_ratio", "unk_ratio", "no_diacritic_ratio", "log_len"}
    assert d["cmi"] == 50.0 and d["n_tokens"] == 4
