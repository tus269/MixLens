import json

import numpy as np

from routing_fixtures import build_and_decide, common_args, load_script, make_world

tr = load_script("train_text_router")


class FakeRouterTrainer:
    def __init__(self):
        self.fits = []

    def fit(self, texts, labels):
        self.fits.append(set(texts))
        self.k = len(self.fits)

    def predict(self, texts):
        return np.full(len(texts), float(self.k))


def test_fold_plan_and_scores(tmp_path):
    w = make_world(tmp_path, n_dev=100, n_test=40)
    build_and_decide(w)
    fake = FakeRouterTrainer()
    assert tr.main(["--key", "phobert_13", "--data-dir", str(w["proc"]), "--routing-dir", str(w["routing"]),
                    "--log", str(w["log"]), "--access-log", str(tmp_path / "a.log")], trainer=fake) == 0
    rows = [json.loads(x) for x in (w["routing"] / "b6_scores_phobert_13.jsonl").read_text(encoding="utf-8").splitlines()]
    dev = {r["id"]: r["score"] for r in rows if r["split"] == "dev"}
    test = [r["score"] for r in rows if r["split"] == "test"]
    assert len(dev) == 100 and len(test) == 40
    assert set(dev.values()) == {1.0, 2.0, 3.0, 4.0, 5.0}                 # OOF: each dev sample is scored by exactly 1 fold
    assert np.allclose(test, 3.0)                                          # test: mean over 5 folds
    folds = {json.loads(x)["id"]: json.loads(x)["fold"]
             for x in (w["routing"] / "router_data_dev.jsonl").read_text(encoding="utf-8").splitlines()}
    for k, seen in enumerate(fake.fits):
        held = {i for i, f in folds.items() if f == k}
        assert all(dev[i] == k + 1 for i in held)
        assert len(seen) == 80
    assert "text" not in (w["routing"] / "b6_scores_phobert_13.jsonl").read_text(encoding="utf-8")


def test_refuses_undecided_label(tmp_path):
    w = make_world(tmp_path, n_dev=60, n_test=20)
    assert load_script("build_router_data").main(common_args(w)) == 0       # decided: false
    assert tr.main(["--key", "phobert_13", "--data-dir", str(w["proc"]), "--routing-dir", str(w["routing"]),
                    "--log", str(w["log"]), "--access-log", str(tmp_path / "a.log")],
                   trainer=FakeRouterTrainer()) == 2
