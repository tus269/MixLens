"""Cost and latency model (SRS FR-COST-1).

Cost = n_small × c_cpu + Σ (input_tokens × p_in + output_tokens × p_out), reported in USD per 1,000 samples.
When routing, every sample goes through the small model first (the router needs its confidence); only "LLM only" does not.
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import yaml


@dataclass
class Prices:
    llm_in_usd_per_mtok: float
    llm_out_usd_per_mtok: float
    c_cpu_usd_per_sample: float | None


def load_prices(path) -> Prices:
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
    return Prices(float(raw["llm"]["input_usd_per_mtok"]), float(raw["llm"]["output_usd_per_mtok"]),
                  raw.get("small", {}).get("c_cpu_usd_per_sample"))


def c_cpu_from_latency(mean_latency_ms: float, vm_usd_per_hour: float) -> float:
    """Cost of one small-model run = CPU time × VM price (decision R3)."""
    return vm_usd_per_hour * (mean_latency_ms / 1000) / 3600


def routing_cost_per_1000(sent: np.ndarray, input_tokens: Sequence[float], output_tokens: Sequence[float],
                          prices: Prices, small_used: bool = True) -> float:
    sent = np.asarray(sent, dtype=bool)
    n = len(sent)
    usd = 0.0
    if small_used:
        if prices.c_cpu_usd_per_sample is None:
            raise ValueError("c_cpu_usd_per_sample is missing from configs/prices.yaml (measure it first, see R3)")
        usd += n * float(prices.c_cpu_usd_per_sample)
    tin = np.asarray(input_tokens, dtype=float)[sent].sum()
    tout = np.asarray(output_tokens, dtype=float)[sent].sum()
    usd += (tin * prices.llm_in_usd_per_mtok + tout * prices.llm_out_usd_per_mtok) / 1e6
    return usd / n * 1000


def latency_percentiles(ms: Sequence[float]) -> dict:
    a = np.asarray([x for x in ms if x is not None], dtype=float)
    if a.size == 0:
        return {"p50": None, "p95": None}
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95))}
