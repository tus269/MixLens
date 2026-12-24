import csv
import importlib.util
import json
import pathlib

import pytest

_p = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "run_llm.py"
_s = importlib.util.spec_from_file_location("run_llm", _p)
rl = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rl)


def test_parse_batch_ok_and_bad():
    assert rl.parse_batch('[{"i":1,"label":"positive"},{"i":2,"label":"neutral"}]', 2) == ["positive", "neutral"]
    assert rl.parse_batch('xx [{"i":1,"label":"positive"}] yy', 2) is None          # missing element
    assert rl.parse_batch('[{"i":2,"label":"positive"},{"i":1,"label":"neutral"}]', 2) is None  # wrong order
    assert rl.parse_batch('[{"i":1,"label":"good"},{"i":2,"label":"neutral"}]', 2) is None
    assert rl.parse_batch("không phải json", 1) is None


def test_batch_user_message_one_line_each():
    msg = rl.batch_message(["a\nb", "c"])
    assert msg == "1. a b\n2. c"


class FakePost:
    """Answer as a batch if the message has several numbered lines; a batch containing 'hỏng' gets the wrong number of elements."""
    def __init__(self):
        self.calls = []

    def __call__(self, url, headers, body, timeout):
        user = body["messages"][1]["content"]
        self.calls.append(user)
        lines = user.split("\n")
        if len(lines) > 1 or user.startswith("1. "):
            if "hỏng" in user:
                content = "[]"
            else:
                content = json.dumps([{"i": k + 1, "label": "positive"} for k in range(len(lines))])
        else:
            content = '{"label": "negative"}'
        return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 10, "completion_tokens": 3},
                "provider": "DeepInfra", "service_tier": "flex"}


def _work(tmp_path, n_train=7):
    w = tmp_path / "work"
    w.mkdir()
    pool, rows = [], []
    for i in range(n_train):
        pool.append({"id": f"soc-{i}", "text": "câu hỏng" if i == 2 else f"câu {i}", "role": "self_collected"})
        rows.append({"id": f"soc-{i}", "source": "soc", "domain": "social", "cmi_bin": "0", "split": "train"})
    pool.append({"id": "soc-x", "text": "dev", "role": "self_collected"})
    rows.append({"id": "soc-x", "source": "soc", "domain": "social", "cmi_bin": "0", "split": "dev"})
    pool.append({"id": "edu-1", "text": "edu", "role": "labelled"})
    rows.append({"id": "edu-1", "source": "edu", "domain": "education", "cmi_bin": "0", "split": "train"})
    (w / "pool.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pool), encoding="utf-8")
    with open(w / "assignment.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    return w


def _args(tmp_path, w, *extra):
    return ["label", "--split", "train", "--model", "qwen3.6-27b", "--work", str(w),
            "--out", str(tmp_path / "train.jsonl"), *extra]


def test_label_train_batches_fallback_and_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    w = _work(tmp_path)
    post = FakePost()
    assert rl.main(_args(tmp_path, w, "--batch-size", "3"), post=post, sleep=lambda s: None) == 0
    rows = [json.loads(x) for x in (tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    by = {r["id"]: r for r in rows}
    assert set(by) == {f"soc-{i}" for i in range(7)}                  # only self_collected samples in train
    assert by["soc-3"]["label"] == "positive" and by["soc-3"]["batch_size"] == 3 and by["soc-3"]["batch_id"]
    # the batch with soc-2 breaks → all 3 samples are called one by one
    assert {by[f"soc-{i}"]["batch_size"] for i in (0, 1, 2)} == {1}
    assert by["soc-2"]["label"] == "negative"
    assert all("text" not in r and r["service_tier"] == "flex" for r in rows)
    n = len(post.calls)
    assert rl.main(_args(tmp_path, w, "--batch-size", "3"), post=post, sleep=lambda s: None) == 0
    assert len(post.calls) == n                                         # resume: no new calls


def test_twice_and_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    w = _work(tmp_path)
    assert rl.main(_args(tmp_path, w, "--batch-size", "1", "--limit", "2", "--twice"),
                   post=FakePost(), sleep=lambda s: None) == 0
    rows = [json.loads(x) for x in (tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    ids = {r["id"] for r in rows}
    assert len(ids) == 2 and sorted((r["id"], r["run"]) for r in rows) == sorted((i, k) for i in ids for k in (1, 2))


def test_refuses_dev_test(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    w = _work(tmp_path)
    args = _args(tmp_path, w)
    args[2] = "test"
    assert rl.main(args, post=FakePost(), sleep=lambda s: None) == 2


def test_missing_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        rl.main(_args(tmp_path, _work(tmp_path)), post=FakePost(), sleep=lambda s: None)


def test_batch_check_excludes_test_and_decides(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    w = tmp_path / "work"
    w.mkdir()
    pool, rows = [], []
    for i in range(30):
        sid = f"vsfc-validation-{i}"
        pool.append({"id": sid, "text": f"c {i}", "role": "labelled", "label": "negative"})
        rows.append({"id": sid, "source": "uit-vsfc", "domain": "education", "cmi_bin": "0",
                     "split": "test" if i < 10 else "dev"})
    (w / "pool.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool), encoding="utf-8")
    with open(w / "assignment.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    post = FakePost()
    out = tmp_path / "check.json"
    assert rl.main(["batch-check", "--model", "qwen3.6-27b", "--work", str(w), "--n", "15", "--batch-size", "5",
                    "--out", str(out), "--calls", str(tmp_path / "calls.jsonl")], post=post, sleep=lambda s: None) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    called = {json.loads(x)["id"] for x in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()}
    assert res["n"] == 15 and len(called) == 15
    assert not called & {f"vsfc-validation-{i}" for i in range(10)}     # no test samples used
    assert res["single"]["macro_f1"] > res["batch"]["macro_f1"]       # fake: per sample right, batched wrong
    assert res["decision"] == "per_sample" and "meta" in res


# ---------- predict dev/test (plan routing-eval Task 4) ----------

from mixlens.data.lock import canonical_hash


def _data(tmp_path, lock_ok=True):
    d = tmp_path / "processed"
    d.mkdir()
    rows = {s: [{"id": f"{s}-{i}", "text": f"câu {s} {i}", "label": "negative" if i % 2 else "positive"}
                for i in range(4)] for s in ("dev", "test")}
    for s, rs in rows.items():
        (d / f"{s}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8")
    sha = canonical_hash(rows["test"]) if lock_ok else "0" * 64
    log = tmp_path / "log.md"
    log.write_text(f"# log\n- 2026-12-20 · lock · plan=vi-en-codemix-cmi · test_sha256={sha} n=4\n", encoding="utf-8")
    return d, log


def _pargs(tmp_path, d, log, split):
    return ["predict", "--split", split, "--model", "qwen3.6-27b", "--data-dir", str(d), "--log", str(log),
            "--access-log", str(tmp_path / "access.log"), "--out", str(tmp_path / f"llm_{split}.jsonl")]


def test_predict_dev_per_sample_and_resume(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    d, log = _data(tmp_path)
    post = FakePost()
    assert rl.main(_pargs(tmp_path, d, log, "dev"), post=post, sleep=lambda s: None) == 0
    assert len(post.calls) == 4 and all("\n" not in c for c in post.calls)     # one sample per call
    rows = [json.loads(x) for x in (tmp_path / "llm_dev.jsonl").read_text(encoding="utf-8").splitlines()]
    r = rows[0]
    assert r["model"] == "llm" and r["probs"] is None and r["pred"] == "negative" and r["seed"] == 2027
    assert r["latency_ms"] >= 0 and r["input_tokens"] == 10 and "text" not in r
    assert "F1" in capsys.readouterr().out
    assert rl.main(_pargs(tmp_path, d, log, "dev"), post=post, sleep=lambda s: None) == 0
    assert len(post.calls) == 4                                                  # resume


def test_predict_test_checks_lock_and_hides_metrics(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    d, log = _data(tmp_path)
    post = FakePost()
    assert rl.main(_pargs(tmp_path, d, log, "test"), post=post, sleep=lambda s: None) == 0
    out = capsys.readouterr().out
    assert "F1" not in out and len(post.calls) == 4
    assert "llm predict test" in (tmp_path / "access.log").read_text(encoding="utf-8")


def test_predict_test_refuses_on_hash_mismatch(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    d, log = _data(tmp_path, lock_ok=False)
    post = FakePost()
    assert rl.main(_pargs(tmp_path, d, log, "test"), post=post, sleep=lambda s: None) == 2
    assert post.calls == [] and not (tmp_path / "llm_test.jsonl").exists()


def test_predict_unparseable_is_none(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    d, log = _data(tmp_path)

    def bad_post(url, headers, body, timeout):
        return {"choices": [{"message": {"content": "không biết"}}], "usage": {}}
    assert rl.main(_pargs(tmp_path, d, log, "dev"), post=bad_post, sleep=lambda s: None) == 0
    rows = [json.loads(x) for x in (tmp_path / "llm_dev.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["pred"] is None for r in rows)


def test_predict_stops_at_the_cost_cap_and_can_resume(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    d, log = _data(tmp_path)

    def post(url, headers, body, timeout):
        return {"choices": [{"message": {"content": '{"label": "positive"}'}}],
                "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0}}      # 0.256 USD per call
    args = _pargs(tmp_path, d, log, "dev")
    assert rl.main(args + ["--max-usd", "0.5"], post=post, sleep=lambda s: None) == 3
    assert len((tmp_path / "llm_dev.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert "0.5" in capsys.readouterr().out
    assert rl.main(args + ["--max-usd", "3"], post=post, sleep=lambda s: None) == 0


def test_predict_domain_filter_dev_only(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    d, log = _data(tmp_path)
    p = d / "dev.jsonl"
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    for k, r in enumerate(rows):
        r["domain"] = "education" if k < 2 else "social"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    post = FakePost()
    assert rl.main([*_pargs(tmp_path, d, log, "dev"), "--domain", "education"], post=post, sleep=lambda s: None) == 0
    got = [json.loads(x)["id"] for x in (tmp_path / "llm_dev.jsonl").read_text(encoding="utf-8").splitlines()]
    assert got == [r["id"] for r in rows[:2]] and len(post.calls) == 2
    assert rl.main([*_pargs(tmp_path, d, log, "dev"), "--domain", "khong-co"], post=post, sleep=lambda s: None) == 2
    assert rl.main([*_pargs(tmp_path, d, log, "test"), "--domain", "education"], post=post, sleep=lambda s: None) == 2
    assert len(post.calls) == 2 and not (tmp_path / "access.log").exists()


def test_education_prompt_extends_base_prompt():
    root = pathlib.Path(__file__).resolve().parents[1] / "configs"
    base, edu = ((root / f).read_text(encoding="utf-8") for f in ("llm_prompt.txt", "llm_prompt_education.txt"))
    head, tail = base.split("Tin nhắn tiếp theo")
    assert edu.startswith(head) and edu.endswith("Tin nhắn tiếp theo" + tail) and len(edu) > len(base)
