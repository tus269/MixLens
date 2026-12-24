"""Exploratory I4: comment-level CMI error on the LID gold set."""
import json

import pytest

from mixlid.types import TokenTag
from test_exploratory_scripts import load_expl


class FakeTagger:
    def tag_batch(self, texts):
        out = []
        for t in texts:
            pos, tags = 0, []
            for w in t.split(" "):
                tags.append(TokenTag(w, pos, pos + len(w), "en" if w.startswith("e") else "vi", "context"))
                pos += len(w) + 1
            out.append(tags)
        return out


def _row(i, text, langs):
    pos, toks = 0, []
    for w, l in zip(text.split(" "), langs):
        toks.append({"start": pos, "end": pos + len(w), "lang": l, "text": w})
        pos += len(w) + 1
    return {"id": i, "text": text, "tokens": toks}


def test_audit_compares_comment_level_cmi():
    m = load_expl("lid_cmi_audit")
    rows = [_row("vsfc-train-1", "a b e1 e2", ["vi", "vi", "en", "en"]),      # 50 / 50
            _row("vsfc-train-2", "a b c e1", ["vi", "vi", "vi", "vi"]),       # gold 0, predicted 25
            _row("vietmix-x-3", "a b c d", ["vi", "vi", "vi", "vi"])]          # 0 / 0
    r = m.audit(rows, FakeTagger(), seen={"vsfc-train-1", "vsfc-train-2"})
    a = r["all"]
    assert a["n"] == 3 and a["mae"] == pytest.approx(25 / 3) and a["agree_gt20"] == pytest.approx(2 / 3)
    assert r["by_source"]["vietmix"]["mae"] == 0 and a["precision_gt20"] == 0.5 and a["recall_gt20"] == 1.0
    assert r["n_unseen"] == 1 and r["macro_f1_unseen"] == pytest.approx(1.0)
    assert "a b" not in json.dumps(r)
