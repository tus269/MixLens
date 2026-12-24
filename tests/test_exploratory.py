"""Test cho src/mixlens/routing/exploratory.py (SRS FR-EX-1; plan 2026-12-09-exploratory)."""
import json

import numpy as np
import pytest

from mixlens.routing import evaluate as E
from mixlens.routing import exploratory as X
from mixlens.routing import router_data as RD
from mixlens.routing import routers as R
from mixlid.types import TokenTag
from routing_fixtures import build_and_decide, common_args, load_script, make_world

er = load_script("evaluate_routing")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("expl")
    w = make_world(tmp, n_dev=240, n_test=90)
    build_and_decide(w)
    assert er.main(["--split", "dev", *common_args(w)]) == 0
    w["dev"] = E.load_split(w["proc"], w["preds"], "dev", ["phobert", "xlmr"], [13, 42], w["routing"])
    w["test"] = E.load_split(w["proc"], w["preds"], "test", ["phobert", "xlmr"], [13, 42], w["routing"])
    w["rconf"] = json.loads((w["routing"] / "rconf_choice.json").read_text(encoding="utf-8"))["rconf"]
    w["label"] = json.loads((w["routing"] / "router_label_choice.json").read_text(encoding="utf-8"))["label"]
    w["thr"] = json.loads((w["routing"] / "thresholds.json").read_text(encoding="utf-8"))
    return w


# ---------- (a) + (e) ----------

def test_ablated_drops_one_column(world):
    Xb = E.make_batch(world["dev"], ("phobert", 13), None)
    full, minus = X.RFullAblated("B3a"), X.RFullAblated("B3a", drop=("cmi",))
    assert minus.features(Xb).shape[1] == full.features(Xb).shape[1] - 1
    with pytest.raises(ValueError):
        X.RFullAblated("B3a", drop=("nope",))


def test_gbm_scores_are_probabilities(world):
    d = world["dev"]
    rd = RD.build(d.ids, d.gold, d.small, d.llm, d.mix)
    Xb = E.make_batch(d, ("xlmr", 42), None)
    s = X.RFullGBM("B3a").fit(Xb, rd.label("a", ("xlmr", 42))).score(Xb)
    assert s.shape == (len(d.ids),) and np.all((s >= 0) & (s <= 1))


def test_variants_full_matches_main_pipeline(world):
    res = X.router_variants(world["dev"], world["label"], world["rconf"])
    dev_main = json.loads((world["routing"] / "dev_results.json").read_text(encoding="utf-8"))["results"]
    for kn, v in res["results"].items():
        assert v["R-full"]["dev"]["apgr"] == pytest.approx(dev_main[kn]["R-full"]["apgr"])
        assert set(v) == {"R-full", "gbm", *(f"minus_{f}" for f in RD.MIX_FEATURES)}
        assert v["R-full"]["delta_apgr_dev"] == 0
    assert res["status"] == "exploratory" and set(res["seed_mean"]) == {"phobert", "xlmr"}


def test_variants_on_test_use_dev_thresholds(world):
    res = X.router_variants(world["dev"], world["label"], world["rconf"], test=world["test"], names=["R-full"])
    pts = res["results"]["phobert_13"]["R-full"]["test"]["at_budget"]
    assert [p["budget"] for p in pts] == [0.1, 0.2, 0.3, 0.5] and all(0 <= p["rate"] <= 1 for p in pts)


# ---------- (b) ----------

def _domains(ids):
    return {i: ("education", "ecommerce", "social")[(k // 3) % 3] for k, i in enumerate(ids)}


def test_cross_domain(world):
    d, t = world["dev"], world["test"]
    doms = _domains(d.ids) | _domains(t.ids)
    pairs = [("education", "ecommerce"), ("ecommerce", "education")]
    res = X.cross_domain(d, world["label"], world["rconf"], doms, pairs)
    r = res["results"]["xlmr_42"]["education->ecommerce"]
    assert r["n_source"] == sum(v == "education" for k, v in doms.items() if k in set(d.ids))
    assert {"cross", "in_domain", "delta_apgr"} <= set(r)
    assert res["target_split"] == "dev"
    res_t = X.cross_domain(d, world["label"], world["rconf"], doms, pairs, test=t)
    assert res_t["target_split"] == "test"
    assert res_t["results"]["phobert_13"]["ecommerce->education"]["n_target"] == sum(
        doms[i] == "education" for i in t.ids)


# ---------- (c) ----------

def test_attack_plan_and_insert_are_nested_and_deterministic():
    words = ["the", "and", "with"]
    p1 = X.attack_plan("id-1", "một hai ba bốn", words, seed=2027)
    assert p1 == X.attack_plan("id-1", "một hai ba bốn", words, seed=2027) and len(p1) == 3
    t1, t2, t3 = (X.insert_words("một hai ba bốn", p1, k) for k in (1, 2, 3))
    for k, t in enumerate((t1, t2, t3), start=1):
        toks = t.split()
        assert len(toks) == 4 + k
        assert [x for x in toks if x not in words] == ["một", "hai", "ba", "bốn"]
    assert X.insert_words("một hai", p1, 0) == "một hai"


def test_attack_features_only_without_change_keeps_send_rate(world):
    d = world["dev"]
    zero = [i for i in d.ids][:60]
    pert_mix = {f"{i}#k{k}": d.mix[i] for i in zero for k in (1, 2, 3)}      # features unchanged
    st = E.fit_dev(d, world["label"])
    res = X.attack_report(st, d, "dev", world["thr"], zero, pert_mix)
    r = res["results"]["phobert_13"]["R-full"]["features_only"]
    for B in ("0.1", "0.3"):
        assert r["k0"][B] == pytest.approx(r["k1"][B]) == pytest.approx(r["k3"][B])
    assert "full" not in res["results"]["phobert_13"]["R-full"]


def test_attack_more_english_means_more_sent(world):
    d = world["dev"]
    zero = list(d.ids)[:80]
    pert_mix = {}
    for i in zero:
        for k in (1, 2, 3):
            m = dict(d.mix[i])
            m.update(cmi=m["cmi"] + 30 * k, en_ratio=m["en_ratio"] + 0.3 * k, switch_points=m["switch_points"] + 2 * k,
                     i_index=m["i_index"] + 0.3 * k)
            pert_mix[f"{i}#k{k}"] = m
    st = E.fit_dev(d, world["label"])
    res = X.attack_report(st, d, "dev", world["thr"], zero, pert_mix)
    r = res["results"]["xlmr_13"]["B7"]["features_only"]
    assert r["k3"]["0.3"] >= r["k0"]["0.3"]


# ---------- (d) ----------

def _tags(text):
    out, pos = [], 0
    for w in text.split(" "):
        out.append(TokenTag(w, pos, pos + len(w), "en" if w.lower() in ("deadline", "meeting") else "vi", "test"))
        pos += len(w) + 1
    return out


def test_replace_en_keeps_other_text():
    text = "hôm nay deadline gấp quá, Meeting xong"
    new, n_en, n_rep = X.replace_en(text, _tags(text), {"deadline": "hạn chót", "meeting": "cuộc họp"})
    assert new == "hôm nay hạn chót gấp quá, cuộc họp xong" and (n_en, n_rep) == (2, 2)
    new2, n_en2, n_rep2 = X.replace_en(text, _tags(text), {})
    assert new2 == text and n_rep2 == 0


def test_en_vocab_counts_lowercase():
    c = X.en_vocab(["Deadline deadline gấp", "meeting"], _tags)
    assert c == {"deadline": 2, "meeting": 1}


def test_load_callable():
    f = X.load_callable("os.path:basename")
    assert f("a/b.txt") == "b.txt"
    with pytest.raises(ValueError):
        X.load_callable("no-colon")


def test_h4_report():
    ids_high, ids_low = ["h1", "h2", "h3", "h4"], ["l1", "l2", "l3"]
    gold = {"h1": "positive", "h2": "negative", "h3": "neutral", "h4": "positive",
            "l1": "positive", "l2": "negative", "l3": "neutral"}
    base = {i: gold[i] for i in ids_low} | {"h1": "negative", "h2": "negative", "h3": "positive", "h4": "positive"}
    cond = {f"{i}#N0": base[i] for i in ids_high} | {f"{i}#N3": gold[i] for i in ids_high}
    llm = dict(gold)
    r = X.h4_report(gold, ids_high, ids_low, {"phobert_13": base}, {"phobert_13": cond}, llm, ["N0", "N3"])
    k = r["results"]["phobert_13"]
    assert k["f1_low"] == 1.0 and k["conditions"]["N3"]["f1_high"] == 1.0
    assert k["conditions"]["N0"]["gap"] > 0 and k["conditions"]["N3"]["gap_closed"] == pytest.approx(
        k["conditions"]["N0"]["gap"])
    assert r["f1_llm_high"] == 1.0 and r["status"] == "exploratory"


# ---------- (f) ----------

def test_f1_by_bin():
    gold = {"a": "positive", "b": "negative", "c": "neutral", "d": "positive"}
    cmi = {"a": 0.0, "b": 5.0, "c": 25.0, "d": 40.0}
    r = X.f1_by_bin(gold, cmi, {"a": "positive", "b": "negative", "c": "neutral", "d": "negative"})
    assert r["n"]["0"] == 1 and r["f1"]["0-10"] == pytest.approx(1 / 3) and set(r["f1"]) >= {"all", ">30"}


# ---------- (g) LID sensitivity ----------

def _t(text, lang, rule, pos=0):
    return TokenTag(text, pos, pos + len(text), lang, rule)


def test_apply_policy():
    tags = [_t("pin", "vi", "context"), _t("ban", "en", "ambiguous"), _t("ko", "unk", "charngram"),
            _t("đẹp", "vi", "diacritic"), _t(":)", "univ", "univ")]
    assert [t.lang for t in X.apply_policy(tags, "tier3_en")] == ["en", "en", "unk", "vi", "univ"]
    assert [t.lang for t in X.apply_policy(tags, "unk_vi")] == ["vi", "en", "vi", "vi", "univ"]
    assert X.apply_policy(tags, "none") == tags
    with pytest.raises(ValueError):
        X.apply_policy(tags, "x")


def test_policy_features_change_cmi():
    def tag_batch(texts):
        return [[_t("pin", "vi", "context"), _t("tốt", "vi", "diacritic"), _t("đẹp", "vi", "diacritic"),
                 _t("ko", "unk", "charngram"), _t("good", "en", "en_lexicon")] for _ in texts]
    base = X.policy_features({"a": "x"}, tag_batch, "none")["a"]
    t3 = X.policy_features({"a": "x"}, tag_batch, "tier3_en")["a"]
    uv = X.policy_features({"a": "x"}, tag_batch, "unk_vi")["a"]
    assert base["n_unk"] == 1 and uv["n_unk"] == 0 and uv["n_vi"] == 4
    assert t3["n_en"] == 2 and base["cmi"] == pytest.approx(25.0) and t3["cmi"] == pytest.approx(50.0)
    assert set(base) >= set(RD.MIX_FEATURES) | {"n_tokens"}


def test_bin_migration():
    old = {"a": {"cmi": 0.0}, "b": {"cmi": 25.0}, "c": {"cmi": 5.0}}
    new = {"a": {"cmi": 0.0}, "b": {"cmi": 35.0}, "c": {"cmi": 5.0}}
    m = X.bin_migration(old, new)
    assert m["n_changed_bin"] == 1 and m["matrix"]["20-30"][">30"] == 1 and m["n_changed_cmi"] == 1
