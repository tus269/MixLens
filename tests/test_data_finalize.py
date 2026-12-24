import pytest

from mixlens.data.finalize import finalize


def P(i, role, label=None, source="s"):
    return {"id": i, "text": f"t {i}", "label": label, "domain": "d", "source": source, "license": "x",
            "redistributable": False, "commercial_ok": False, "label_origin": "dataset" if label else None,
            "role": role}


POOL = {r["id"]: r for r in [
    P("e1", "labelled", "positive"), P("e2", "labelled", "negative"), P("e3", "labelled", "neutral"),
    P("s1", "self_collected"), P("s2", "self_collected"), P("s3", "self_collected"), P("s4", "self_collected"),
    P("v1", "eval_only"), P("v2", "eval_only"), P("v3", "eval_only"),
]}
SPLIT = {"e1": "train", "e2": "dev", "e3": "test", "s1": "train", "s2": "dev", "s3": "test", "s4": "unused",
         "v1": "dev", "v2": "test", "v3": "unused"}
HUMAN = {"s2": "neutral", "v1": "positive"}     # s3, v2 not labelled
LLM = {"s1": "negative"}


def test_finalize_labels_and_origins():
    out, rep = finalize(POOL, SPLIT, HUMAN, LLM, force_dev=set(), not_test=set())
    by = {r.id: r for s in out.values() for r in s}
    assert set(by) == {"e1", "e2", "e3", "s1", "s2", "v1"}
    assert by["s1"].label == "negative" and by["s1"].label_origin == "llm" and by["s1"].split == "train"
    assert by["s2"].label_origin == "human" and by["v1"].label == "positive"
    assert by["e3"].label_origin == "dataset" and by["e3"].split == "test"


def test_finalize_drops_unlabelled_social_in_test():
    _, rep = finalize(POOL, SPLIT, HUMAN, LLM, force_dev=set(), not_test=set())
    assert rep["dropped_unlabelled"] == {"test": 2}


def test_finalize_reasserts_constraints():
    with pytest.raises(ValueError, match="not_test"):
        finalize(POOL, SPLIT, HUMAN, LLM, force_dev=set(), not_test={"e3"})
    with pytest.raises(ValueError, match="force_dev"):
        finalize(POOL, SPLIT, HUMAN, LLM, force_dev={"e1"}, not_test=set())
    with pytest.raises(ValueError, match="eval_only"):
        finalize(POOL, {**SPLIT, "v3": "train"}, HUMAN, LLM, force_dev=set(), not_test=set())


def test_finalize_rejects_bad_label():
    with pytest.raises(ValueError, match="label"):
        finalize(POOL, SPLIT, {**HUMAN, "s3": "pos"}, LLM, force_dev=set(), not_test=set())
