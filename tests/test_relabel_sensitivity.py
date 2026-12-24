import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "scripts" / "exploratory"))
import relabel_sensitivity as Q  # noqa: E402
from mixlens.routing.evaluate import SplitData  # noqa: E402
from mixlens.routing.preds import Pred  # noqa: E402

P = lambda i, x, m="m", s=1: Pred(i, m, s, x, [0.2, 0.3, 0.5])


def _d():
    small = {("m", 1): [P("a", "neutral"), P("b", "neutral"), P("c", "positive")]}
    return SplitData(["a", "b", "c"], ["neutral"] * 3, small, [P("a", "negative"), P("b", None), P("c", "neutral")], {})


def test_new_labels_replace_only_the_relabelled_and_keep_the_original_object():
    d = _d()
    n = Q.with_labels(d, {"a": "negative"})
    assert n.gold == ["negative", "neutral", "neutral"] and d.gold == ["neutral"] * 3
    with pytest.raises(SystemExit):
        Q.with_labels(d, {"zz": "neutral"})


def test_accuracy_gap_on_the_relabelled_comments():
    d = _d()
    old = Q.accuracy(d, ["a", "b"], n_boot=20)
    new = Q.accuracy(Q.with_labels(d, {"a": "negative"}), ["a", "b"], n_boot=20)
    assert (old["llm"], old["small"]["m"], old["llm_minus_small"]["m"]["diff"]) == (0.0, 1.0, -1.0)
    assert (new["llm"], new["small"]["m"], new["llm_minus_small"]["m"]["diff"]) == (0.5, 0.5, 0.0)
