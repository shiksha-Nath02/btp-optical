"""
constants.py
============
Telecom domain constants for 5G optical fronthaul simulation.

Methodology (IEEE-style):
    All physical and cost constants are grounded in 3GPP TS 38.801 fronthaul
    specifications and ITU-T G.989 NG-PON2 standards. Fiber latency is
    computed as propagation delay through single-mode fiber with effective
    refractive index ~1.5, yielding ~2×10^5 km/s effective speed.
"""

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
SPEED_OF_LIGHT_FIBER: float = 2.0e5          # km/s  (c / n, n≈1.5)
LATENCY_US_PER_KM: float = 1e6 / SPEED_OF_LIGHT_FIBER  # µs/km ≈ 5.0

# ---------------------------------------------------------------------------
# Cost model (INR)
# ---------------------------------------------------------------------------
FIBER_COST_PER_KM: float = 3000.0            # ₹/km  (civil + fiber CAPEX)

# ---------------------------------------------------------------------------
# Power model (Watts)
# ---------------------------------------------------------------------------
BBU_POWER_W: float = 150.0                   # per active BBU pool
BBU_SLEEP_POWER_W: float = 15.0              # idle/sleep mode
SPLITTER_POWER_W: float = 5.0                # passive optical splitter (per hop)
RRH_POWER_W: float = 40.0                    # per active RRH

# ---------------------------------------------------------------------------
# PON capacity constraints (splitter ratios)
# ---------------------------------------------------------------------------
PON_RATIOS: list = [4, 8, 16, 32]            # 1:N split ratios supported
DEFAULT_PON_RATIO: int = 8                   # default 1:8 split

# ---------------------------------------------------------------------------
# Network topology
# ---------------------------------------------------------------------------
BBU_COVERAGE_RADIUS_KM: float = 1.0          # Folium circle radius
MAX_FRONTHAUL_LATENCY_US: float = 100.0      # 3GPP eCPRI budget

# ---------------------------------------------------------------------------
# Latency thresholds for fiber-line colorization
# ---------------------------------------------------------------------------
LATENCY_GREEN_US: float = 50.0               # < 50 µs → green
LATENCY_ORANGE_US: float = 100.0             # 50–100 µs → orange
# > 100 µs → red

# ---------------------------------------------------------------------------
# Traffic model
# ---------------------------------------------------------------------------
TRAFFIC_LOGNORMAL_MEAN: float = 2.0          # Gbps
TRAFFIC_LOGNORMAL_SIGMA: float = 0.5         # log-space σ

# ---------------------------------------------------------------------------
# Geographic perturbation
# ---------------------------------------------------------------------------
RRH_GAUSSIAN_SIGMA_DEG: float = 0.015        # ≈1.67 km at Delhi latitude

# ---------------------------------------------------------------------------
# GNN hyperparameters
# ---------------------------------------------------------------------------
GNN_HIDDEN_DIM: int = 64
GNN_EPOCHS: int = 40
GNN_LR: float = 1e-3
GNN_DROPOUT: float = 0.2
GNN_NODE_FEAT_DIM: int = 7                   # [lat, lng, traffic, degree, type×3]

# ---------------------------------------------------------------------------
# RL hyperparameters
# ---------------------------------------------------------------------------
RL_MAX_STEPS: int = 30
RL_STATE_DIM: int = 256
RL_REWARD_ALPHA: float = 0.40                # cost weight
RL_REWARD_BETA: float = 0.30                 # latency weight
RL_REWARD_GAMMA: float = 0.15               # energy weight
RL_REWARD_DELTA: float = 0.15               # resilience weight
RL_PENALTY_OVERLOAD: float = -1.0
RL_PENALTY_DISCONNECT: float = -2.0
