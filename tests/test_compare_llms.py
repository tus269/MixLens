"""Tests cho scripts/compare_llms.py (SRS FR-LLM-3, Task 3).

No test uses the network: every API call goes through a fake `post` function.
"""
import csv
import importlib.util
import http.client
import json
import pathlib

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("compare_llms", _ROOT / "scripts" / "compare_llms.py")
cl = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cl)


# ---------- loading data and labels ----------

def test_visfd_sentence_label_unanimous_and_mixed():
    assert cl.visfd_sentence_label("{GENERAL#Positive};{SER&ACC#Positive};") == "positive"
    assert cl.visfd_sentence_label("{BATTERY#Negative};") == "negative"
    assert cl.visfd_sentence_label("{CAMERA#Neutral};") == "neutral"
    assert cl.visfd_sentence_label("{CAMERA#Positive};{BATTERY#Negative};") is None
    assert cl.visfd_sentence_label("{OTHERS};") is None
    assert cl.visfd_sentence_label("") is None


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _write_visfd(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["index", "comment", "n_star", "date_time", "label"])
        w.writeheader()
        for i, (text, label) in enumerate(rows):
            w.writerow({"index": i, "comment": text, "n_star": 5, "date_time": "1/1/2020", "label": label})


def test_load_vsfc_maps_labels(tmp_path):
    p = tmp_path / "validation.jsonl"
    _write_jsonl(p, [
        {"id": "vsfc-validation-0", "sentence": "thầy dạy hay", "sentiment": 2, "topic": 0},
        {"id": "vsfc-validation-1", "sentence": "phòng nóng", "sentiment": 0, "topic": 3},
        {"id": "vsfc-validation-2", "sentence": "học thứ mấy", "sentiment": 1, "topic": 0},
    ])
    rows = cl.load_vsfc(p)
    assert [r["gold"] for r in rows] == ["positive", "negative", "neutral"]
    assert rows[0] == {"id": "vsfc-validation-0", "source": "vsfc", "text": "thầy dạy hay", "gold": "positive"}


def test_load_visfd_keeps_only_unanimous(tmp_path):
    p = tmp_path / "Dev.csv"
    _write_visfd(p, [
        ("máy ok", "{GENERAL#Positive};"),
        ("cam đẹp pin tệ", "{CAMERA#Positive};{BATTERY#Negative};"),
        ("pin tệ", "{BATTERY#Negative};"),
    ])
    rows = cl.load_visfd(p)
    assert [r["id"] for r in rows] == ["visfd-Dev-0", "visfd-Dev-2"]
    assert [r["gold"] for r in rows] == ["positive", "negative"]
    assert all(r["source"] == "visfd" for r in rows)


def test_code_mixed_flags_use_lower_bound():
    en = frozenset({"ship", "la", "deadline"})
    # "la" has the form "là" in the pool, so the lower bound counts it as Vietnamese.
    flags = cl.code_mixed_flags(["ship nhanh", "là bạn", "la ban", "hàng đẹp"], en)
    assert flags == [True, False, False, False]


# ---------- sample selection ----------

def _pool(n_per_cell):
    pool, flags = [], []
    for src in ("vsfc", "visfd"):
        for cm in (True, False):
            for i in range(n_per_cell):
                pool.append({"id": f"{src}-{int(cm)}-{i:03d}", "source": src, "text": "x", "gold": "neutral"})
                flags.append(cm)
    return pool, flags


def test_stratified_sample_is_balanced_and_deterministic():
    pool, flags = _pool(10)
    a = cl.stratified_sample(pool, flags, per_cell=3, seed=2027)
    b = cl.stratified_sample(list(reversed(pool)), list(reversed(flags)), per_cell=3, seed=2027)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert len(a) == 12
    cells = {(r["source"], r["code_mixed"]) for r in a}
    assert cells == {("vsfc", True), ("vsfc", False), ("visfd", True), ("visfd", False)}
    for cell in cells:
        assert sum((r["source"], r["code_mixed"]) == cell for r in a) == 3


def test_stratified_sample_changes_with_seed():
    pool, flags = _pool(30)
    a = cl.stratified_sample(pool, flags, per_cell=3, seed=2027)
    b = cl.stratified_sample(pool, flags, per_cell=3, seed=1)
    assert [r["id"] for r in a] != [r["id"] for r in b]


def test_stratified_sample_fails_when_cell_too_small():
    pool, flags = _pool(2)
    with pytest.raises(ValueError, match="visfd"):
        cl.stratified_sample(pool, flags, per_cell=3, seed=2027)


# ---------- parsing LLM output ----------

@pytest.mark.parametrize("text, expected", [
    ('{"label": "positive"}', "positive"),
    ('```json\n{"label": "Negative"}\n```', "negative"),
    ("neutral", "neutral"),
    ("Nhãn: positive.", "positive"),
    ("positive or negative", None),
    ("tích cực", None),
    ("", None),
    ('{"label": "happy"}', None),
])
def test_parse_label(text, expected):
    assert cl.parse_label(text) == expected


# ---------- requests to OpenRouter ----------

HAIKU = {"name": "haiku", "model": "anthropic/claude-haiku-5.5", "provider": "Anthropic",
         "temperature": None, "reasoning": {"effort": "low"}, "max_tokens": 1024,
         "price_per_mtok": {"input": 0.10, "output": 0.50}}
QWEN = {"name": "qwen", "model": "qwen/qwen3.6-27b", "provider": "DeepInfra",
        "temperature": 0, "seed": 2027, "reasoning": {"enabled": False}, "max_tokens": 256,
        "price_per_mtok": {"input": 0.32, "output": 3.20}}


def test_build_request_omits_temperature_when_none():
    body = cl.build_request(HAIKU, "SYS", "USER")
    assert "temperature" not in body and "seed" not in body
    assert body["model"] == "anthropic/claude-haiku-5.5"
    assert body["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]
    assert body["reasoning"] == {"effort": "low"}
    assert body["provider"] == {"order": ["Anthropic"], "allow_fallbacks": False}
    assert body["max_tokens"] == 1024


def test_build_request_keeps_temperature_zero_and_seed():
    body = cl.build_request(QWEN, "SYS", "USER")
    assert body["temperature"] == 0 and body["seed"] == 2027
    assert body["reasoning"] == {"enabled": False}



def test_build_request_adds_service_tier_only_when_set():
    assert "service_tier" not in cl.build_request(HAIKU, "SYS", "USER")
    flex = {**QWEN, "provider": "deepinfra/fp8/flex", "service_tier": "flex"}
    body = cl.build_request(flex, "SYS", "USER")
    assert body["service_tier"] == "flex"
    assert body["provider"] == {"order": ["deepinfra/fp8/flex"], "allow_fallbacks": False}


def test_params_record_service_tier():
    assert cl._params({**QWEN, "service_tier": "flex"})["service_tier"] == "flex"
    assert cl._params(HAIKU)["service_tier"] is None


def test_call_openrouter_reports_served_provider_and_tier():
    def post(url, headers, body, timeout):
        return {**_response('{"label": "neutral"}'), "provider": "DeepInfra", "service_tier": "flex"}

    out = cl.call_openrouter({"model": "m"}, api_key="K", post=post, sleep=lambda s: None)
    assert (out["served_provider"], out["service_tier"]) == ("DeepInfra", "flex")


def test_call_openrouter_served_fields_default_to_none():
    out = cl.call_openrouter({"model": "m"}, api_key="K", post=lambda *a: _response("x"), sleep=lambda s: None)
    assert out["served_provider"] is None and out["service_tier"] is None

def _response(content, prompt_tokens=100, completion_tokens=5, reasoning_tokens=None):
    usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
    if reasoning_tokens is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    return {"choices": [{"message": {"content": content}}], "usage": usage}


def test_call_openrouter_reads_text_and_usage():
    seen = {}

    def post(url, headers, body, timeout):
        seen.update(url=url, headers=headers, body=body)
        return _response('{"label": "positive"}', 120, 30, reasoning_tokens=20)

    out = cl.call_openrouter({"model": "m"}, api_key="KEY", post=post, sleep=lambda s: None)
    assert out["text"] == '{"label": "positive"}'
    assert (out["input_tokens"], out["output_tokens"], out["reasoning_tokens"]) == (120, 30, 20)
    assert out["latency_s"] >= 0
    assert seen["url"].endswith("/chat/completions")
    assert seen["headers"]["Authorization"] == "Bearer KEY"


def test_call_openrouter_retries_then_succeeds():
    calls = []

    def post(url, headers, body, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise cl.RetryableError("429")
        return _response("neutral")

    out = cl.call_openrouter({"model": "m"}, api_key="K", post=post, sleep=lambda s: None)
    assert out["text"] == "neutral" and len(calls) == 3


def test_call_openrouter_gives_up_after_retries():
    def post(url, headers, body, timeout):
        raise cl.RetryableError("503")

    with pytest.raises(cl.RetryableError):
        cl.call_openrouter({"model": "m"}, api_key="K", post=post, sleep=lambda s: None, retries=2)


# ---------- metrics and selection rule ----------

def test_macro_f1_counts_unparsed_as_wrong():
    gold = ["positive", "negative", "neutral", "positive"]
    assert cl.macro_f1(gold, gold) == pytest.approx(1.0)
    assert cl.macro_f1(gold, ["positive", "negative", "neutral", None]) < 1.0


def test_paired_bootstrap_ci_zero_for_identical_predictions():
    gold = ["positive", "negative", "neutral"] * 10
    pred = ["positive", "negative", "positive"] * 10
    assert cl.paired_bootstrap_ci(gold, pred, pred, n_boot=200, seed=2027) == (0.0, 0.0)


def test_paired_bootstrap_ci_positive_when_a_clearly_better():
    gold = ["positive", "negative", "neutral"] * 20
    a = list(gold)
    b = ["positive"] * 60
    lo, hi = cl.paired_bootstrap_ci(gold, a, b, n_boot=200, seed=2027)
    assert 0 < lo <= hi


def test_agreement():
    assert cl.agreement(["a", "b", None, "c"], ["a", "c", None, "c"]) == pytest.approx(0.75)


@pytest.mark.parametrize("ci, expected", [((0.01, 0.2), "haiku"), ((-0.3, -0.02), "qwen"), ((-0.05, 0.1), "qwen")])
def test_decide(ci, expected):
    assert cl.decide("haiku", "qwen", ci, tie_preference="qwen") == expected


# ---------- running the whole script ----------

def _setup(tmp_path, n_per_cell=3):
    vsfc = tmp_path / "validation.jsonl"
    rows = []
    for i in range(n_per_cell + 2):
        rows.append({"id": f"vsfc-validation-{i}", "sentence": f"deadline gấp quá {i}", "sentiment": 0})
        rows.append({"id": f"vsfc-validation-m{i}", "sentence": f"thầy dạy hay {i}", "sentiment": 2})
    _write_jsonl(vsfc, rows)
    visfd = tmp_path / "Dev.csv"
    _write_visfd(visfd, [(f"ship nhanh {i}", "{GENERAL#Positive};") for i in range(n_per_cell + 2)]
                 + [(f"máy tốt {i}", "{GENERAL#Positive};") for i in range(n_per_cell + 2)]
                 + [("cam đẹp pin tệ", "{CAMERA#Positive};{BATTERY#Negative};")])
    en = tmp_path / "en.txt"
    en.write_text("ship\ndeadline\n", encoding="utf-8")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Phân loại cảm xúc. Trả về JSON.", encoding="utf-8")
    cands = tmp_path / "cands.json"
    cands.write_text(json.dumps({"tie_preference": "qwen", "candidates": [HAIKU, QWEN]}), encoding="utf-8")
    return [
        "--vsfc", str(vsfc), "--visfd", str(visfd), "--en-words", str(en),
        "--prompt", str(prompt), "--candidates", str(cands), "--per-cell", str(n_per_cell),
        "--ids-out", str(tmp_path / "ids.txt"), "--calls", str(tmp_path / "calls.jsonl"),
        "--out", str(tmp_path / "choice.json"),
    ]


def test_main_sample_only_writes_ids_without_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    args = _setup(tmp_path)
    assert cl.main(args + ["--sample-only"]) == 0
    ids = (tmp_path / "ids.txt").read_text(encoding="utf-8").split()
    assert len(ids) == 12 and len(set(ids)) == 12
    assert not (tmp_path / "choice.json").exists()


def test_main_requires_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        cl.main(_setup(tmp_path))


def _fake_post(counter):
    def post(url, headers, body, timeout):
        counter.append(body["model"])
        user = body["messages"][-1]["content"]
        label = "negative" if "deadline" in user else "positive"
        if body["model"].startswith("qwen") and "ship" in user:
            label = "neutral"
        return _response(json.dumps({"label": label}), 200, 4)
    return post


def test_main_full_run_writes_choice_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key")
    args = _setup(tmp_path)
    counter = []
    assert cl.main(args, post=_fake_post(counter), sleep=lambda s: None) == 0
    assert len(counter) == 12 * 2 * 2  # 12 samples × 2 models × 2 runs

    choice = json.loads((tmp_path / "choice.json").read_text(encoding="utf-8"))
    assert choice["n_samples"] == 12 and choice["seed"] == 2027
    haiku, qwen = choice["models"]["haiku"], choice["models"]["qwen"]
    assert haiku["macro_f1"] == pytest.approx(1.0)
    assert qwen["macro_f1"] < 1.0
    assert haiku["agreement_run1_run2"] == pytest.approx(1.0)
    assert haiku["parse_failures"] == 0
    assert haiku["input_tokens"] == 12 * 2 * 200
    assert haiku["cost_usd"] == pytest.approx(12 * 2 * (200 * 0.10 + 4 * 0.50) / 1e6)
    assert {"macro_f1_code_mixed", "macro_f1_monolingual", "latency_s_median", "params"} <= haiku.keys()
    assert choice["comparison"]["a"] == "haiku" and choice["comparison"]["b"] == "qwen"
    assert choice["recommended"] in ("haiku", "qwen")
    assert len(choice["prompt_sha256"]) == 64

    calls_text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert "secret-key" not in calls_text and "secret-key" not in json.dumps(choice)
    assert "deadline gấp" not in calls_text  # sample text is not stored

    # Rerun: every call is already in calls.jsonl, so nothing is called again.
    counter2 = []
    assert cl.main(args, post=_fake_post(counter2), sleep=lambda s: None) == 0
    assert counter2 == []


@pytest.mark.parametrize("err", [ConnectionResetError(10054, "reset"), http.client.IncompleteRead(b""),
                                 http.client.RemoteDisconnected("closed"), TimeoutError("slow")])
def test_post_json_makes_dropped_connections_retryable(monkeypatch, err):
    """A connection lost while reading the response is not wrapped as URLError; it must be retried like other network errors."""
    def boom(*a, **k):
        raise err
    monkeypatch.setattr(cl.urllib.request, "urlopen", boom)
    with pytest.raises(cl.RetryableError):
        cl._post_json("https://example.invalid", {}, {}, 1)
