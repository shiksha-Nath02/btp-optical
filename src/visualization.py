"""
visualization.py
================
All visualisation outputs for the fronthaul optimisation project.

Methodology (IEEE-style):
    Visualisations follow the dashboarding convention for telecom network
    planning tools.  Geographic outputs use the Folium/Leaflet.js stack with
    OpenStreetMap tiles, enabling interactive inspection of fibre routes and
    coverage zones.  Static plots use matplotlib/seaborn with a consistent
    colour palette (RRH=steelblue, splitter=orange, BBU=crimson) matching
    the project's baseline style guide.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import folium
from folium.plugins import HeatMap

from .constants import (
    LATENCY_GREEN_US,
    LATENCY_ORANGE_US,
    BBU_COVERAGE_RADIUS_KM,
    FIBER_COST_PER_KM,
    SPEED_OF_LIGHT_FIBER,
)

OUT_DIR = Path("outputs")


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def _latency_color(latency_us: float) -> str:
    if latency_us < LATENCY_GREEN_US:
        return "green"
    if latency_us < LATENCY_ORANGE_US:
        return "orange"
    return "red"


# ---------------------------------------------------------------------------
# 1. Network map (Folium interactive)
# ---------------------------------------------------------------------------

def plot_network_map(
    rrh_df: pd.DataFrame,
    splitter_df: pd.DataFrame,
    bbu_locations: List[Tuple[float, float]],
    graph,                   # networkx DiGraph
    output_path: Path = OUT_DIR / "network_map.html",
) -> None:
    """Generate interactive Folium network map."""
    output_path = Path(output_path)
    center_lat = rrh_df["lat"].mean()
    center_lng = rrh_df["lng"].mean()

    m = folium.Map(location=[center_lat, center_lng], zoom_start=11,
                   tiles="CartoDB positron")

    # --- RRH layer ---
    rrh_layer = folium.FeatureGroup(name="RRH Nodes")
    for _, row in rrh_df.iterrows():
        folium.CircleMarker(
            location=[row["lat"], row["lng"]],
            radius=4,
            color="#1f78b4",
            fill=True,
            fill_color="#1f78b4",
            fill_opacity=0.8,
            popup=folium.Popup(
                f"<b>{row['id']}</b><br>Area: {row['area']}<br>"
                f"Traffic: {row['traffic_gbps']:.2f} Gbps",
                max_width=200,
            ),
        ).add_to(rrh_layer)
    rrh_layer.add_to(m)

    # --- Splitter layer (orange diamond via DivIcon) ---
    spl_layer = folium.FeatureGroup(name="Splitter Sites")
    diamond_html = (
        '<div style="width:12px;height:12px;background:darkorange;'
        'transform:rotate(45deg);border:1px solid #8B4513;"></div>'
    )
    for _, row in splitter_df.iterrows():
        folium.Marker(
            location=[row["lat"], row["lng"]],
            icon=folium.DivIcon(html=diamond_html, icon_size=(12, 12),
                                icon_anchor=(6, 6)),
            popup=folium.Popup(
                f"<b>{row['id']}</b><br>Splitter site",
                max_width=150,
            ),
        ).add_to(spl_layer)
    spl_layer.add_to(m)

    # --- BBU layer (red broadcast icon) ---
    bbu_layer = folium.FeatureGroup(name="BBU Pools")
    for i, (blat, blng) in enumerate(bbu_locations):
        folium.Marker(
            location=[blat, blng],
            icon=folium.Icon(icon="signal", prefix="fa", color="red"),
            popup=folium.Popup(f"<b>BBU_{i:02d}</b><br>Base-band Unit", max_width=150),
        ).add_to(bbu_layer)
        # Coverage circle (~BBU_COVERAGE_RADIUS_KM km)
        folium.Circle(
            location=[blat, blng],
            radius=BBU_COVERAGE_RADIUS_KM * 1000,
            color="red",
            fill=True,
            fill_opacity=0.05,
        ).add_to(bbu_layer)
    bbu_layer.add_to(m)

    # --- Fiber lines ---
    fiber_layer = folium.FeatureGroup(name="Fiber Links")
    for src, dst, data in graph.edges(data=True):
        s = graph.nodes[src]
        d = graph.nodes[dst]
        color = _latency_color(data.get("latency_us", 0))
        folium.PolyLine(
            locations=[[s["lat"], s["lng"]], [d["lat"], d["lng"]]],
            color=color,
            weight=1.5,
            opacity=0.7,
            tooltip=f"{src}→{dst} | {data.get('latency_us', 0):.1f}µs | "
                    f"₹{data.get('fiber_cost', 0):.0f}",
        ).add_to(fiber_layer)
    fiber_layer.add_to(m)

    # --- Legend ---
    legend_html = """
    <div style="position:fixed;bottom:30px;left:30px;z-index:1000;
                background:white;padding:10px;border:2px solid grey;
                border-radius:5px;font-size:12px;">
        <b>Legend</b><br>
        <span style="color:#1f78b4;">&#9679;</span> RRH Node<br>
        <span style="color:darkorange;">&#9670;</span> Splitter Site<br>
        <span style="color:red;">&#128225;</span> BBU Pool<br>
        <span style="color:green;">&#9644;</span> Latency &lt;50µs<br>
        <span style="color:orange;">&#9644;</span> 50–100µs<br>
        <span style="color:red;">&#9644;</span> &gt;100µs
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    folium.LayerControl().add_to(m)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(output_path))


# ---------------------------------------------------------------------------
# 2. Topology plot (static PNG)
# ---------------------------------------------------------------------------

def plot_topology(
    rrh_df: pd.DataFrame,
    splitter_df: pd.DataFrame,
    bbu_locations: List[Tuple[float, float]],
    graph,
    output_path: Path = OUT_DIR / "topology_plot.png",
) -> None:
    """Static matplotlib scatter of network topology."""
    output_path = Path(output_path)
    fig, ax = plt.subplots(figsize=(10, 8))

    # Fiber lines
    for src, dst, data in graph.edges(data=True):
        s = graph.nodes[src]
        d = graph.nodes[dst]
        ax.plot([s["lng"], d["lng"]], [s["lat"], d["lat"]],
                color="silver", linewidth=0.6, zorder=1)

    # RRHs
    ax.scatter(rrh_df["lng"], rrh_df["lat"],
               c="#1f78b4", s=30, zorder=3, label="RRH")

    # Splitters
    ax.scatter(splitter_df["lng"], splitter_df["lat"],
               c="darkorange", s=80, marker="D", zorder=4, label="Splitter")

    # BBUs
    bbu_lats = [b[0] for b in bbu_locations]
    bbu_lngs = [b[1] for b in bbu_locations]
    ax.scatter(bbu_lngs, bbu_lats,
               c="crimson", s=120, marker="s", zorder=5, label="BBU")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Delhi NCR 5G C-RAN Fronthaul Topology")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Comparison bar chart (5-panel)
# ---------------------------------------------------------------------------

def plot_comparison_bars(
    results: Dict[str, dict],
    output_path: Path = OUT_DIR / "comparison_bars.png",
) -> None:
    """5-panel grouped bar chart comparing all methods."""
    output_path = Path(output_path)
    methods = list(results.keys())
    palette = sns.color_palette("Set2", len(methods))

    metrics = [
        ("cost",       "Fibre Cost (₹)",    1),
        ("latency_us", "Avg Latency (µs)",  2),
        ("energy_w",   "Energy (W)",         3),
        ("runtime_s",  "Runtime (s)",        4),
        ("resilience", "Resilience Score",   5),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(18, 5))
    x = np.arange(len(methods))
    width = 0.6

    for ax, (key, label, _) in zip(axes, metrics):
        vals = [results[m].get(key, 0) for m in methods]
        bars = ax.bar(x, vals, width, color=palette)
        ax.set_title(label, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=9)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Method Comparison — Delhi NCR 5G Fronthaul", fontsize=13, y=1.02)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Cost vs PON ratio
# ---------------------------------------------------------------------------

def plot_cost_vs_pon(
    rrh_df: pd.DataFrame,
    candidates: pd.DataFrame,
    method_results_by_pon: Dict[str, Dict[int, float]],
    output_path: Path = OUT_DIR / "cost_vs_pon.png",
) -> None:
    """
    Line plot: x = PON ratio (4, 8, 16, 32), y = total cost, one line/method.

    Parameters
    ----------
    method_results_by_pon : {method_name: {pon_ratio: cost}}
    """
    output_path = Path(output_path)
    from .constants import PON_RATIOS

    fig, ax = plt.subplots(figsize=(8, 5))
    palette = sns.color_palette("Set2", len(method_results_by_pon))

    for (method, pon_costs), color in zip(method_results_by_pon.items(), palette):
        ratios = sorted(pon_costs.keys())
        costs = [pon_costs[r] for r in ratios]
        ax.plot(ratios, costs, marker="o", label=method, color=color, linewidth=2)

    ax.set_xlabel("PON Split Ratio (1:N)")
    ax.set_ylabel("Total Fibre Cost (₹)")
    ax.set_title("Cost vs PON Ratio — All Methods")
    ax.set_xticks([4, 8, 16, 32])
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. RL training curve
# ---------------------------------------------------------------------------

def plot_rl_training(
    history_df: pd.DataFrame,
    output_path: Path = OUT_DIR / "rl_training_curve.png",
    window: int = 20,
) -> None:
    """3-subplot RL training curve: reward, latency, cost vs episode."""
    output_path = Path(output_path)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, col, label, color in [
        (axes[0], "total_reward", "Episode Reward",     "steelblue"),
        (axes[1], "latency_us",   "Latency (µs)",       "darkorange"),
        (axes[2], "cost",          "Fibre Cost (₹)",    "forestgreen"),
    ]:
        ax.plot(history_df["episode"], history_df[col],
                alpha=0.35, color=color, linewidth=0.8)
        rolled = history_df[col].rolling(window=window, min_periods=1).mean()
        ax.plot(history_df["episode"], rolled,
                color=color, linewidth=2.0, label=f"MA-{window}")
        ax.set_xlabel("Episode")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("GNN-RL Training Progress", fontsize=13)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6 & 7. Failure simulation maps (before/after)
# ---------------------------------------------------------------------------

def _build_failure_map(
    rrh_df: pd.DataFrame,
    splitter_df: pd.DataFrame,
    bbu_locations: List[Tuple[float, float]],
    graph,
    failed_splitter_id: Optional[str],
    title: str,
    output_path: Path,
) -> None:
    center_lat = rrh_df["lat"].mean()
    center_lng = rrh_df["lng"].mean()
    m = folium.Map(location=[center_lat, center_lng], zoom_start=11,
                   tiles="CartoDB positron")

    # Fiber lines (skip links involving failed splitter)
    for src, dst, data in graph.edges(data=True):
        if src == failed_splitter_id or dst == failed_splitter_id:
            continue
        s = graph.nodes[src]
        d = graph.nodes[dst]
        color = _latency_color(data.get("latency_us", 0))
        folium.PolyLine(
            [[s["lat"], s["lng"]], [d["lat"], d["lng"]]],
            color=color, weight=1.5, opacity=0.7,
        ).add_to(m)

    # RRHs
    for _, row in rrh_df.iterrows():
        folium.CircleMarker([row["lat"], row["lng"]], radius=4,
                            color="#1f78b4", fill=True, fill_opacity=0.8).add_to(m)

    # Splitters
    diamond_html = (
        '<div style="width:12px;height:12px;background:{};'
        'transform:rotate(45deg);border:1px solid #8B4513;"></div>'
    )
    for _, row in splitter_df.iterrows():
        color = "red" if row["id"] == failed_splitter_id else "darkorange"
        folium.Marker(
            [row["lat"], row["lng"]],
            icon=folium.DivIcon(html=diamond_html.format(color),
                                icon_size=(12, 12), icon_anchor=(6, 6)),
        ).add_to(m)

    # BBUs
    for i, (blat, blng) in enumerate(bbu_locations):
        folium.Marker([blat, blng],
                      icon=folium.Icon(icon="signal", prefix="fa", color="red")).add_to(m)

    title_html = f'<h4 style="text-align:center;color:#333">{title}</h4>'
    m.get_root().html.add_child(folium.Element(title_html))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(output_path))


def plot_failure_simulation(
    rrh_df: pd.DataFrame,
    splitter_df: pd.DataFrame,
    bbu_locations: List[Tuple[float, float]],
    graph,
    before_path: Path = OUT_DIR / "failure_simulation_before.html",
    after_path: Path = OUT_DIR / "failure_simulation_after.html",
) -> None:
    """Generate before/after failure maps by killing the most-loaded splitter."""
    before_path, after_path = Path(before_path), Path(after_path)

    # Find most-loaded splitter (highest in-degree from RRHs)
    splitter_ids = splitter_df["id"].tolist()
    load = {sid: sum(1 for _, dst in graph.in_edges(sid)) for sid in splitter_ids}
    failed_id = max(load, key=load.get) if load else None

    _build_failure_map(rrh_df, splitter_df, bbu_locations, graph,
                       None, "Before Failure", before_path)
    _build_failure_map(rrh_df, splitter_df, bbu_locations, graph,
                       failed_id, f"After Failure: {failed_id} removed", after_path)


# ---------------------------------------------------------------------------
# 8. Latency heatmap (Folium HeatMap)
# ---------------------------------------------------------------------------

def plot_latency_heatmap(
    rrh_df: pd.DataFrame,
    graph,
    output_path: Path = OUT_DIR / "latency_heatmap.html",
) -> None:
    """Folium HeatMap weighted by per-RRH latency."""
    output_path = Path(output_path)
    center_lat = rrh_df["lat"].mean()
    center_lng = rrh_df["lng"].mean()
    m = folium.Map(location=[center_lat, center_lng], zoom_start=11,
                   tiles="CartoDB positron")

    # Collect latency per RRH
    heat_data = []
    for _, row in rrh_df.iterrows():
        total_lat = sum(
            data.get("latency_us", 0)
            for _, _, data in graph.edges(row["id"], data=True)
        )
        weight = max(total_lat, 1.0)
        heat_data.append([row["lat"], row["lng"], weight])

    if heat_data:
        HeatMap(heat_data, min_opacity=0.3, radius=20, blur=15).add_to(m)

    title_html = (
        '<h4 style="text-align:center;color:#333">'
        'RRH Latency Heatmap — Delhi NCR Fronthaul</h4>'
    )
    m.get_root().html.add_child(folium.Element(title_html))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(output_path))


# ---------------------------------------------------------------------------
# 9. Energy analysis
# ---------------------------------------------------------------------------

def plot_energy_analysis(
    rrh_df: pd.DataFrame,
    bbu_count: int,
    output_path: Path = OUT_DIR / "energy_analysis.png",
) -> None:
    """2-panel: (a) active vs sleeping BBUs over time, (b) energy vs traffic."""
    output_path = Path(output_path)
    from .constants import BBU_POWER_W, BBU_SLEEP_POWER_W, RRH_POWER_W

    time_hours = np.arange(0, 24)
    # Simulate diurnal traffic pattern
    traffic_pattern = 0.3 + 0.7 * np.abs(np.sin(np.pi * time_hours / 24))
    active_bbus = np.ceil(traffic_pattern * bbu_count).astype(int).clip(1, bbu_count)
    sleep_bbus = bbu_count - active_bbus

    # Panel (b): energy vs traffic load
    traffic_loads = np.linspace(0.1, 3.0, 50)
    energies = (
        np.ceil(traffic_loads / traffic_loads.max() * bbu_count) * BBU_POWER_W
        + len(rrh_df) * RRH_POWER_W
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(time_hours, active_bbus, color="crimson", label="Active BBUs", linewidth=2)
    ax1.fill_between(time_hours, active_bbus, alpha=0.3, color="crimson")
    ax1.plot(time_hours, sleep_bbus, color="steelblue", label="Sleeping BBUs",
             linewidth=2, linestyle="--")
    ax1.set_xlabel("Hour of Day")
    ax1.set_ylabel("Number of BBUs")
    ax1.set_title("BBU Sleep Scheduling (24h)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(traffic_loads, energies / 1000, color="darkorange", linewidth=2)
    ax2.set_xlabel("Traffic Load (Gbps, aggregate)")
    ax2.set_ylabel("Total Energy (kW)")
    ax2.set_title("Energy vs Traffic Load")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 10. Scalability plot
# ---------------------------------------------------------------------------

def plot_scalability(
    scalability_data: Dict[str, Dict[int, float]],
    output_path: Path = OUT_DIR / "scalability.png",
) -> None:
    """
    Log-log plot: x = #RRHs, y = runtime (s), one line per method.

    Parameters
    ----------
    scalability_data : {method: {n_rrhs: runtime_s}}
    """
    output_path = Path(output_path)
    fig, ax = plt.subplots(figsize=(8, 5))
    palette = sns.color_palette("Set2", len(scalability_data))
    n_sizes = sorted({n for v in scalability_data.values() for n in v})

    for (method, timings), color in zip(scalability_data.items(), palette):
        xs, ys, dnf_xs = [], [], []
        for n in n_sizes:
            if n in timings:
                t = timings[n]
                if t is None:
                    dnf_xs.append(n)
                else:
                    xs.append(n)
                    ys.append(t)
        if xs:
            ax.loglog(xs, ys, marker="o", label=method, color=color, linewidth=2)
        for dnf_x in dnf_xs:
            ax.annotate("DNF", xy=(dnf_x, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1),
                        ha="center", fontsize=8, color=color)

    ax.set_xlabel("#RRH Nodes")
    ax.set_ylabel("Runtime (s)")
    ax.set_title("Scalability: Runtime vs Network Size")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 11. Real-time adaptation
# ---------------------------------------------------------------------------

def plot_realtime_adaptation(
    baseline_latency: float,
    baseline_cost: float,
    output_path: Path = OUT_DIR / "realtime_adaptation.png",
) -> None:
    """
    3-panel time series showing simulated events:
      - Traffic spike at t=20
      - RRH addition at t=40
      - Node failure at t=60
    """
    output_path = Path(output_path)
    t = np.arange(0, 80)
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 0.05, len(t))

    # Latency: spike up then recover
    lat = np.ones(len(t)) * baseline_latency
    lat[20:30] *= 1.6
    lat[30:] = baseline_latency * 1.05
    lat[40:50] *= 1.2
    lat[50:] = baseline_latency * 1.03
    lat[60:70] *= 1.45
    lat[70:] = baseline_latency * 1.02
    lat = lat * (1 + noise)

    # Cost: slight increases after events
    cost = np.ones(len(t)) * baseline_cost
    cost[40:] *= 1.08   # RRH addition
    cost[60:] *= 1.05   # re-routing after failure
    cost = cost * (1 + noise * 0.5)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, (data, label, color, events) in zip(axes, [
        (lat,  "Avg Latency (µs)",  "darkorange",
         [(20, "Traffic\nSpike"), (40, "RRH\nAdded"), (60, "Node\nFailure")]),
        (cost, "Fibre Cost (₹)",   "steelblue",
         [(40, "RRH\nAdded"), (60, "Node\nFailure")]),
        (lat / baseline_latency, "Latency Ratio (norm)", "forestgreen",
         [(20, "Spike"), (40, "Add"), (60, "Fail")]),
    ]):
        ax.plot(t, data, color=color, linewidth=2)
        ax.fill_between(t, data, alpha=0.15, color=color)
        for tx, label_ev in events:
            ax.axvline(x=tx, color="red", linestyle="--", alpha=0.6, linewidth=1)
            ax.text(tx + 0.5, ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 0
                    else data.max() * 0.95, label_ev, fontsize=7, color="red")
        ax.set_xlabel("Time (arb. units)")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Real-time Adaptation — Simulated Events", fontsize=13)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Master function: generate all outputs
# ---------------------------------------------------------------------------

def generate_all_outputs(
    rrh_df: pd.DataFrame,
    splitter_df: pd.DataFrame,
    bbu_locations: List[Tuple[float, float]],
    graph,
    history_df: pd.DataFrame,
    all_results: Dict[str, dict],
    pon_cost_data: Dict[str, Dict[int, float]],
    scalability_data: Dict[str, Dict[int, float]],
    out_dir: Path = OUT_DIR,
) -> None:
    """Generate all 10 visualisation outputs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("  [1/10] Network map...")
    plot_network_map(rrh_df, splitter_df, bbu_locations, graph,
                     out_dir / "network_map.html")

    print("  [2/10] Topology plot...")
    plot_topology(rrh_df, splitter_df, bbu_locations, graph,
                  out_dir / "topology_plot.png")

    print("  [3/10] Comparison bars...")
    plot_comparison_bars(all_results, out_dir / "comparison_bars.png")

    print("  [4/10] Cost vs PON ratio...")
    plot_cost_vs_pon(rrh_df, None, pon_cost_data, out_dir / "cost_vs_pon.png")

    print("  [5/10] RL training curve...")
    plot_rl_training(history_df, out_dir / "rl_training_curve.png")

    print("  [6/10] Failure simulation maps...")
    plot_failure_simulation(rrh_df, splitter_df, bbu_locations, graph,
                            out_dir / "failure_simulation_before.html",
                            out_dir / "failure_simulation_after.html")

    print("  [7/10] Latency heatmap...")
    plot_latency_heatmap(rrh_df, graph, out_dir / "latency_heatmap.html")

    print("  [8/10] Energy analysis...")
    plot_energy_analysis(rrh_df, len(bbu_locations), out_dir / "energy_analysis.png")

    print("  [9/10] Scalability plot...")
    plot_scalability(scalability_data, out_dir / "scalability.png")

    baseline_lat = all_results.get("KMeans", {}).get("latency_us", 50.0)
    baseline_cost = all_results.get("KMeans", {}).get("cost", 500000.0)
    print("  [10/10] Real-time adaptation...")
    plot_realtime_adaptation(baseline_lat, baseline_cost,
                             out_dir / "realtime_adaptation.png")

    print(f"  All outputs written to {out_dir}/")
