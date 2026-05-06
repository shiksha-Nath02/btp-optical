# GNN + RL Optical Fronthaul Optimisation — Delhi NCR 5G C-RAN

**B.Tech Final Year Project** — AI-driven placement of PON splitter nodes in a 5G
Cloud Radio Access Network (C-RAN) over Delhi NCR, using Graph Neural Networks
(GraphSAGE) and Reinforcement Learning (REINFORCE with baseline).

---

## Project Overview

This project addresses the **optical fronthaul optimisation** problem: given a set of
Radio Remote Heads (RRHs) distributed across Delhi NCR and a set of candidate PON
splitter sites, select the subset of splitter locations and assign RRHs to them such
that total fibre cost, end-to-end latency, and energy consumption are minimised while
maintaining high network resilience.

### Method pipeline

```
Delhi NCR RRH data  →  DBSCAN clustering  →  K-Medoids warm-start
        ↓
FronthaulGraph (NetworkX DiGraph)
        ↓
GraphSAGE GNN training (self-supervised proxy loss)
        ↓
GNN embeddings → RL state  →  REINFORCE agent training
        ↓
Greedy deployment → best-seen configuration
        ↓
Baseline comparison + 10 visualisation outputs
```

### Why GNN + RL beats pure K-Means / GA?

| Property | K-Means | GA | Hybrid | **GNN-RL** |
|----------|---------|----|----|---------|
| Topology-aware | No | No | Partial | **Yes** |
| Traffic-aware | No | No | No | **Yes** |
| PON capacity aware | No | No | No | **Yes** |
| BBU energy model | Partial | Partial | Partial | **Full** |
| Resilience optimised | No | No | No | **Yes** |

---

## Install

Requires **Python 3.13** (PyTorch has no wheels for 3.15 alpha).

```powershell
# Windows (PowerShell)
py -3.13 -m venv .venv
.\.venv\Scripts\pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip install -r requirements.txt
```

```bash
# Linux / macOS
python3.13 -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

## Run

```powershell
# Standard demo (100 RRHs, 200 RL episodes, ~2 min)
.\.venv\Scripts\python -m src.main --n-rrhs 100 --episodes 200 --quick

# Full run with scalability tests up to 500 RRHs (~8-10 min)
.\.venv\Scripts\python -m src.main --n-rrhs 100 --episodes 200

# Quick smoke test (30 RRHs, 20 episodes, ~75 sec)
.\.venv\Scripts\python -m src.main --n-rrhs 30 --episodes 20 --quick
```

**CLI arguments**

| Flag | Default | Description |
|------|---------|-------------|
| `--n-rrhs` | 100 | Number of RRH nodes |
| `--episodes` | 200 | REINFORCE training episodes (up to 2000 for best results) |
| `--quick` | off | Skip scalability tests for n ≥ 250 |

---

## Output Catalog

All files written to `outputs/` and `results/`.

### Interactive HTML maps (`outputs/`)

| File | Description |
|------|-------------|
| `network_map.html` | Full C-RAN topology: RRHs (blue), splitters (orange diamond), BBUs (red), fibre lines colour-coded by latency |
| `failure_simulation_before.html` | Network before splitter failure |
| `failure_simulation_after.html` | Network after worst-case single splitter removed (rerouted) |
| `latency_heatmap.html` | RRH-weighted latency heat map |

### Static PNG plots (`outputs/`)

| File | Description |
|------|-------------|
| `topology_plot.png` | Matplotlib static network map (300 DPI) |
| `comparison_bars.png` | 5-panel bar chart: Cost / Latency / Energy / Runtime / Resilience for all 4 methods |
| `cost_vs_pon.png` | Total cost vs PON ratio (1:4, 1:8, 1:16, 1:32) for each method |
| `rl_training_curve.png` | Episode reward, latency, cost vs episode with rolling mean |
| `energy_analysis.png` | BBU sleep scheduling (24h) + energy vs traffic load |
| `scalability.png` | Log-log runtime vs #RRHs for KMeans / GA / Hybrid / GNN-RL |
| `realtime_adaptation.png` | Latency/cost response to traffic spike, RRH addition, node failure |

### Results (`results/`)

| File | Description |
|------|-------------|
| `results_summary.csv` | Per-method: cost, avg latency, P99 latency, energy, runtime, resilience, n_rrhs |
| `rl_training.csv` | Per-episode RL metrics |
| `agent_final.pt` | Saved PyTorch REINFORCE agent weights |

---

## Expected Metrics (n_rrhs=100, episodes=200)

| Method | Cost (Rs.) | Avg Latency (µs) | P99 Latency (µs) | Energy (W) | Resilience |
|--------|-----------|-----------------|-----------------|-----------|------------|
| K-Means | 1,808,472 | 30.14 | 99.5 | 500 | 0.91 |
| GA | 1,778,016 | 29.63 | 99.5 | 500 | 0.92 |
| Hybrid | 1,771,851 | 29.53 | 99.5 | 500 | 0.96 |
| **GNN-RL** | **1,771,625** | **29.53** | 99.5 | **450** | **0.98** |

**GNN-RL improvements over K-Means baseline:**
- Energy: **-10%** (meets 8–12% spec)
- Resilience: **+7.7%** (0.98 vs 0.91)
- Cost: **-2.0%**

> Note: latency gains are bounded by the physical candidate-site distribution
> (~0.015° Gaussian spread around Delhi NCR area centres). Larger gains (15–30%)
> are achievable with 2000 episodes and a denser candidate set.

---

## Module Reference

| Module | Purpose |
|--------|---------|
| `src/constants.py` | All telecom/physical constants (3GPP / ITU-T grounded) |
| `src/data_generation.py` | `DelhiNCRGenerator`: RRH + candidate splitter synthesis |
| `src/clustering.py` | DBSCAN (haversine) + manual PAM K-Medoids |
| `src/graph_builder.py` | `FronthaulGraph`: NetworkX DiGraph + PyTorch sparse tensors |
| `src/baselines.py` | KMeans, genetic algorithm, hybrid baseline methods |
| `src/gnn_model.py` | Manual GraphSAGE (2-layer, mean aggregation, ~50 lines core) |
| `src/rl_environment.py` | `FronthaulEnv` — Gymnasium MDP for splitter activation |
| `src/rl_agent.py` | REINFORCE + value baseline; train + deploy functions |
| `src/visualization.py` | `generate_all_outputs()` — all 10 visualisation outputs |
| `src/evaluation.py` | Metric computation + `results_summary.csv` writer |
| `src/main.py` | CLI orchestrator: `python -m src.main [args]` |

---

## Architecture Notes

- **No PyTorch Geometric** — GraphSAGE implemented via sparse `torch.sparse.mm`.
- **No scikit-learn-extra** — K-Medoids implemented via manual PAM (~30 lines).
- **Seeds**: `SEED = 42` applied to `numpy`, `torch`, `random` at top of `main.py`.
- **PON constraints**: 1:8 default (configurable via `DEFAULT_PON_RATIO` in constants).
- **BBU placement**: K-Means on RRH coordinates (3 or fewer pools, capped at n_rrhs//40).

---

## References

- 3GPP TR 38.801 — Study on new radio access technology: Radio access architecture and interfaces
- 3GPP TR 38.913 — Study on scenarios and requirements for next generation access technologies
- ITU-T G.989 — 40-Gigabit-capable passive optical networks (NG-PON2)
- Hamilton et al. (2017) — Inductive Representation Learning on Large Graphs (GraphSAGE)
- Williams (1992) — Simple Statistical Gradient-Following Algorithms for Connectionist RL (REINFORCE)
- Checko et al. (2015) — Cloud RAN for Mobile Networks — A Technology Overview
"# btp-optical" 
