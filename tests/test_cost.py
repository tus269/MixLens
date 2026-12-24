import numpy as np
import pytest

from mixlens import cost as C


def _prices(c_cpu=1e-5):
    return C.Prices(llm_in_usd_per_mtok=0.256, llm_out_usd_per_mtok=2.56, c_cpu_usd_per_sample=c_cpu)


def test_cost_by_hand():
    sent = np.array([True, False, True, False])
    tin, tout = np.array([100, 999, 200, 999]), np.array([3, 999, 5, 999])
    # 4 samples through the small model: 4e-5; LLM: (300 * 0.256 + 8 * 2.56) / 1e6 = 9.728e-5
    total = 4e-5 + 9.728e-5
    assert C.routing_cost_per_1000(sent, tin, tout, _prices()) == pytest.approx(total / 4 * 1000)
    llm_only = (np.sum(tin) * 0.256 + np.sum(tout) * 2.56) / 1e6
    assert C.routing_cost_per_1000(np.ones(4, bool), tin, tout, _prices(), small_used=False) == \
        pytest.approx(llm_only / 4 * 1000)


def test_missing_cpu_price_raises():
    with pytest.raises(ValueError):
        C.routing_cost_per_1000(np.zeros(2, bool), np.zeros(2), np.zeros(2), _prices(None))


def test_cpu_price_from_latency_and_percentiles():
    assert C.c_cpu_from_latency(36.0, 0.10) == pytest.approx(0.10 * 0.036 / 3600)
    p = C.latency_percentiles([1, 2, 3, 4, 100])
    assert p["p50"] == 3 and p["p95"] > 4


def test_load_prices(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("llm:\n  input_usd_per_mtok: 0.256\n  output_usd_per_mtok: 2.56\n"
                 "small:\n  c_cpu_usd_per_sample: null\n", encoding="utf-8")
    p = C.load_prices(f)
    assert p.llm_in_usd_per_mtok == 0.256 and p.c_cpu_usd_per_sample is None


def test_repo_prices_file_parses():
    p = C.load_prices("configs/prices.yaml")
    assert p.llm_in_usd_per_mtok == 0.256 and p.llm_out_usd_per_mtok == 2.56
