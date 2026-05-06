"""
rl_environment.py
=================
Custom Gymnasium environment for fronthaul splitter placement optimisation.

Methodology (IEEE-style):
    The Markov Decision Process (MDP) is defined over the space of candidate
    PON splitter activations.  At each step, the agent selects one candidate
    site to activate (or issues a STOP action).  After each activation,
    RRHs are reassigned via greedy nearest-available-splitter routing and
    network metrics (cost, latency, energy, resilience) are recomputed.
    The shaped reward combines normalised cost, latency, and energy terms
    with a resilience bonus, encouraging both efficiency and fault tolerance.
    State representation concatenates GNN node embeddings (mean-pooled to a
    fixed 256-dim vector) with scalar network statistics, following the
    graph-to-vector paradigm of [Almasan et al., 2022].
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces

from .constants import (
    RL_MAX_STEPS,
    RL_STATE_DIM,
    RL_REWARD_ALPHA,
    RL_REWARD_BETA,
    RL_REWARD_GAMMA,
    RL_REWARD_DELTA,
    RL_PENALTY_OVERLOAD,
    RL_PENALTY_DISCONNECT,
    DEFAULT_PON_RATIO,
    FIBER_COST_PER_KM,
    SPEED_OF_LIGHT_FIBER,
    SPLITTER_POWER_W,
    BBU_POWER_W,
)
from .graph_builder import FronthaulGraph
from .gnn_model import GraphSAGE, get_embeddings, pool_embeddings


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lng2 - lng1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


class FronthaulEnv(gym.Env):
    """
    Gymnasium environment for fronthaul splitter selection.

    Observation space : Box(RL_STATE_DIM + N_CANDIDATES + 3,)
        [GNN mean-pool embedding | active_mask | norm_cost | norm_latency | norm_energy]

    Action space : Discrete(N_CANDIDATES + 1)
        0 … N_CANDIDATES-1 : activate candidate site i as splitter
        N_CANDIDATES        : STOP

    Parameters
    ----------
    rrh_df       : RRH DataFrame
    candidates   : Candidate splitter DataFrame
    bbu_locations: list of (lat, lng) tuples for BBU pools
    gnn_model    : pre-trained GraphSAGE (may be None for random policy tests)
    node_features: torch.Tensor (N, 7) for the full graph
    adj_sparse   : torch.sparse (N, N) adjacency
    pon_ratio    : PON split ratio
    max_steps    : episode step limit
    seed         : RNG seed
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        rrh_df,
        candidates,
        bbu_locations: List[Tuple[float, float]],
        gnn_model: Optional[GraphSAGE],
        node_features: torch.Tensor,
        adj_sparse: torch.Tensor,
        pon_ratio: int = DEFAULT_PON_RATIO,
        max_steps: int = RL_MAX_STEPS,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.rrh_df = rrh_df.reset_index(drop=True)
        self.candidates = candidates.reset_index(drop=True)
        self.bbu_locations = bbu_locations
        self.gnn_model = gnn_model
        self.node_features = node_features
        self.adj_sparse = adj_sparse
        self.pon_ratio = pon_ratio
        self.max_steps = max_steps
        self._seed = seed

        self.n_candidates = len(candidates)
        self.n_rrhs = len(rrh_df)
        self._cand_coords = candidates[["lat", "lng"]].values
        self._rrh_coords = rrh_df[["lat", "lng"]].values

        # Pre-compute reference metrics for normalisation (all candidates active)
        _all_cost, _all_lat, _all_energy = self._compute_metrics(
            list(range(self.n_candidates))
        )
        self._ref_cost = max(_all_cost, 1.0)
        self._ref_lat = max(_all_lat, 1.0)
        self._ref_energy = max(_all_energy, 1.0)

        # Action / observation spaces
        obs_dim = RL_STATE_DIM + self.n_candidates + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.n_candidates + 1)

        # Episode state (initialised in reset)
        self._active: List[bool] = []
        self._step_count = 0
        self._prev_cost = self._ref_cost

    # ------------------------------------------------------------------
    # Metric computation
    # ------------------------------------------------------------------

    def _compute_metrics(self, active_indices: List[int]) -> Tuple[float, float, float]:
        """
        Compute (total_cost, avg_latency_us, total_energy_w) for a given
        set of active splitter indices.  Uses greedy nearest-splitter routing.
        """
        if not active_indices:
            return self._ref_cost * 2, self._ref_lat * 2, self._ref_energy * 2

        ac = self._cand_coords[active_indices]
        total_cost = 0.0
        total_lat = 0.0
        splitter_load = np.zeros(len(active_indices), dtype=int)

        for i in range(self.n_rrhs):
            dists = np.array([
                _haversine_km(self._rrh_coords[i, 0], self._rrh_coords[i, 1],
                              ac[j, 0], ac[j, 1])
                for j in range(len(active_indices))
            ])
            order = np.argsort(dists)
            assigned = False
            for j in order:
                if splitter_load[j] < self.pon_ratio:
                    splitter_load[j] += 1
                    total_cost += dists[j] * FIBER_COST_PER_KM
                    total_lat += (dists[j] / SPEED_OF_LIGHT_FIBER) * 1e6
                    assigned = True
                    break
            if not assigned:
                # Overload fallback — still pay cost to nearest
                j = order[0]
                total_cost += dists[j] * FIBER_COST_PER_KM
                total_lat += (dists[j] / SPEED_OF_LIGHT_FIBER) * 1e6

        n_active_spl = len(active_indices)
        total_energy = n_active_spl * SPLITTER_POWER_W + BBU_POWER_W * len(self.bbu_locations)
        avg_lat = total_lat / max(self.n_rrhs, 1)
        return total_cost, avg_lat, total_energy

    def _overload_count(self, active_indices: List[int]) -> int:
        """Number of splitters exceeding PON capacity."""
        if not active_indices:
            return self.n_rrhs  # all disconnected

        ac = self._cand_coords[active_indices]
        load = np.zeros(len(active_indices), dtype=int)
        for i in range(self.n_rrhs):
            dists = np.array([
                _haversine_km(self._rrh_coords[i, 0], self._rrh_coords[i, 1],
                              ac[j, 0], ac[j, 1])
                for j in range(len(active_indices))
            ])
            load[np.argmin(dists)] += 1
        return int(np.sum(load > self.pon_ratio))

    def _disconnected_count(self, active_indices: List[int]) -> int:
        """RRHs that cannot be assigned (no active splitters)."""
        return self.n_rrhs if not active_indices else 0

    def _resilience(self, active_indices: List[int]) -> float:
        """Fraction of RRHs still reachable under single worst-case failure."""
        n_spl = len(active_indices)
        if n_spl == 0:
            return 0.0
        if n_spl == 1:
            return 0.0  # removing the only splitter disconnects everyone

        ac = self._cand_coords[active_indices]
        # Worst-case removal: the most-loaded splitter
        load = np.zeros(n_spl, dtype=int)
        for i in range(self.n_rrhs):
            dists = np.array([
                _haversine_km(self._rrh_coords[i, 0], self._rrh_coords[i, 1],
                              ac[j, 0], ac[j, 1])
                for j in range(n_spl)
            ])
            load[np.argmin(dists)] += 1

        fail_idx = int(np.argmax(load))
        survivors = [j for j in range(n_spl) if j != fail_idx]
        if not survivors:
            return 0.0

        ac_sur = ac[survivors]
        reachable = 0
        for i in range(self.n_rrhs):
            dists = np.array([
                _haversine_km(self._rrh_coords[i, 0], self._rrh_coords[i, 1],
                              ac_sur[j, 0], ac_sur[j, 1])
                for j in range(len(survivors))
            ])
            if dists.min() < 20.0:  # reachable within 20 km
                reachable += 1
        return reachable / self.n_rrhs

    # ------------------------------------------------------------------
    # Observation builder
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        active_indices = [i for i, a in enumerate(self._active) if a]
        cost, lat, energy = self._compute_metrics(active_indices)

        # GNN embedding
        if self.gnn_model is not None:
            with torch.no_grad():
                emb = get_embeddings(self.gnn_model, self.node_features, self.adj_sparse)
            state_emb = pool_embeddings(emb, target_dim=RL_STATE_DIM).numpy()
        else:
            state_emb = np.zeros(RL_STATE_DIM, dtype=np.float32)

        active_mask = np.array(self._active, dtype=np.float32)
        scalars = np.array([
            cost / self._ref_cost,
            lat / self._ref_lat,
            energy / self._ref_energy,
        ], dtype=np.float32)

        return np.concatenate([state_emb, active_mask, scalars]).astype(np.float32)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        self._active = [False] * self.n_candidates
        self._step_count = 0
        self._prev_cost = self._ref_cost
        return self._get_obs(), {}

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        stop_action = self.n_candidates
        terminated = False
        truncated = False

        if action == stop_action:
            terminated = True
        else:
            action = int(action) % self.n_candidates
            self._active[action] = True

        self._step_count += 1
        active_indices = [i for i, a in enumerate(self._active) if a]

        cost, lat, energy = self._compute_metrics(active_indices)
        resilience = self._resilience(active_indices)
        overloads = self._overload_count(active_indices)
        disconnected = self._disconnected_count(active_indices)

        # Shaped reward
        r_cost = -(RL_REWARD_ALPHA * cost / self._ref_cost)
        r_lat = -(RL_REWARD_BETA * lat / self._ref_lat)
        r_energy = -(RL_REWARD_GAMMA * energy / self._ref_energy)
        r_resilience = RL_REWARD_DELTA * resilience
        penalty = RL_PENALTY_OVERLOAD * overloads + RL_PENALTY_DISCONNECT * disconnected

        reward = float(r_cost + r_lat + r_energy + r_resilience + penalty)

        if self._step_count >= self.max_steps:
            truncated = True

        info = {
            "cost": cost,
            "latency_us": lat,
            "energy_w": energy,
            "resilience": resilience,
            "n_active": len(active_indices),
        }
        obs = self._get_obs()
        return obs, reward, terminated, truncated, info

    def get_active_splitter_indices(self) -> List[int]:
        """Return list of currently active candidate indices."""
        return [i for i, a in enumerate(self._active) if a]
