"""
evaluation.py
=============
Metric computation and results aggregation for all methods.

Methodology (IEEE-style):
    Evaluation follows the standard C-RAN performance benchmarking framework:
    cost (CAPEX proxy), latency (P50 and P99), energy consumption, wall-clock
    runtime, and resilience score (fraction of RRHs surviving worst-case
    single-splitter failure).  All metrics are written to a CSV for
    reproducible comparison and reported as a formatted table.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .graph_builder import FronthaulGraph
from .constants import (
    FIBER_COST_PER_KM,
    SPEED_OF_LIGHT_FIBER,
    SPLITTER_POWER_W,
    BBU_POWER_W,
)


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lng2 - lng1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def compute_p99_latency(
    rrh_df: pd.DataFrame,
    splitter_df: pd.DataFrame,
    splitter_indices: List[int],
) -> float:
    """Compute P99 per-RRH latency (µs) for a given splitter placement."""
    if not splitter_indices:
        return float("inf")

    cand_coords = splitter_df[["lat", "lng"]].values[splitter_indices]
    lats_rrh = rrh_df[["lat", "lng"]].values
    latencies = []
    for row in lats_rrh:
        dists = np.array([
            _haversine_km(row[0], row[1], c[0], c[1])
            for c in cand_coords
        ])
        d_min = dists.min()
        latencies.append((d_min / SPEED_OF_LIGHT_FIBER) * 1e6)
    return float(np.percentile(latencies, 99))


def compute_resilience(
    rrh_df: pd.DataFrame,
    splitter_df: pd.DataFrame,
    splitter_indices: List[int],
) -> float:
    """
    Resilience: fraction of RRHs reachable after worst-case single-splitter
    failure.  Uses greedy nearest-splitter assignment on the remaining set.
    """
    n_spl = len(splitter_indices)
    if n_spl <= 1:
        return 0.0

    cand_coords = splitter_df[["lat", "lng"]].values
    rrh_coords = rrh_df[["lat", "lng"]].values

    # Determine which splitter is most loaded
    ac = cand_coords[splitter_indices]
    load = np.zeros(n_spl, dtype=int)
    for r in rrh_coords:
        dists = np.array([_haversine_km(r[0], r[1], ac[j, 0], ac[j, 1])
                          for j in range(n_spl)])
        load[np.argmin(dists)] += 1
    fail_j = int(np.argmax(load))

    survivors = [idx for k, idx in enumerate(splitter_indices) if k != fail_j]
    if not survivors:
        return 0.0

    ac_sur = cand_coords[survivors]
    reachable = 0
    for r in rrh_coords:
        dists = np.array([_haversine_km(r[0], r[1], ac_sur[j, 0], ac_sur[j, 1])
                          for j in range(len(survivors))])
        if dists.min() < 20.0:
            reachable += 1
    return reachable / len(rrh_coords)


def build_results_table(
    method_results: Dict[str, dict],
    rrh_df: pd.DataFrame,
    candidates: pd.DataFrame,
    n_rrhs: int,
) -> pd.DataFrame:
    """
    Compute full metrics for each method and return a summary DataFrame.

    Parameters
    ----------
    method_results : {name: dict from baseline/rl_agent functions}
    rrh_df         : RRH DataFrame
    candidates     : candidate splitter DataFrame
    n_rrhs         : number of RRHs (for the CSV)

    Returns
    -------
    pd.DataFrame with columns:
        method, cost, latency_avg, latency_p99, energy_w,
        runtime_s, resilience_score, n_rrhs
    """
    rows = []
    for method, res in method_results.items():
        indices = res.get("splitter_indices", [])
        p99 = compute_p99_latency(rrh_df, candidates, indices)
        resilience = compute_resilience(rrh_df, candidates, indices)

        rows.append({
            "method":           method,
            "cost":             round(res.get("cost", 0), 2),
            "latency_avg":      round(res.get("latency_us", 0), 3),
            "latency_p99":      round(p99, 3),
            "energy_w":         round(res.get("energy_w", 0), 2),
            "runtime_s":        round(res.get("runtime_s", 0), 4),
            "resilience_score": round(resilience, 4),
            "n_rrhs":           n_rrhs,
        })
    return pd.DataFrame(rows)


def save_results(df: pd.DataFrame, results_dir: str | Path = "results") -> Path:
    """Write results CSV and print a formatted comparison table."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "results_summary.csv"
    df.to_csv(csv_path, index=False)

    print("\n" + "=" * 70)
    print("  METHOD COMPARISON — DELHI NCR 5G FRONTHAUL")
    print("=" * 70)
    print(df.to_string(index=False))
    print("=" * 70 + "\n")

    return csv_path
