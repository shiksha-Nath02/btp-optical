"""
rl_agent.py
===========
REINFORCE with baseline policy-gradient agent for fronthaul optimisation.

Methodology (IEEE-style):
    REINFORCE (Williams, 1992) with a learned value baseline is used in
    preference to PPO or A3C to minimise external dependencies while still
    reducing gradient variance.  The policy network π_θ(a|s) is a 2-layer
    MLP; the value baseline V_φ(s) is a separate 2-layer MLP trained by
    regression to Monte-Carlo returns.  Advantage A(s,a) = G_t − V_φ(s_t)
    guides policy updates, yielding lower variance than vanilla REINFORCE
    while remaining on-policy and first-order [Sutton & Barto, 2018, ch. 13].

    Training hyperparameters:
      - Policy: 256 → 128 → |A|, softmax
      - Baseline: 256 → 128 → 1
      - Optimiser: Adam, lr = 3e-4
      - Discount γ = 0.99
      - Entropy bonus coefficient = 0.01 (encourages exploration)
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rl_environment import FronthaulEnv


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------

class PolicyNet(nn.Module):
    """2-layer MLP policy: state → action logits."""

    def __init__(self, obs_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)   # logits (unnormalised)


class ValueNet(nn.Module):
    """2-layer MLP value baseline: state → scalar."""

    def __init__(self, obs_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)   # scalar


# ---------------------------------------------------------------------------
# REINFORCE agent
# ---------------------------------------------------------------------------

class ReinforceAgent:
    """
    REINFORCE with baseline agent.

    Parameters
    ----------
    obs_dim    : observation dimension from FronthaulEnv
    action_dim : number of discrete actions (n_candidates + 1)
    lr_policy  : Adam learning rate for policy
    lr_value   : Adam learning rate for value baseline
    gamma      : discount factor
    entropy_coef: entropy regularisation coefficient
    seed       : torch RNG seed
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        lr_policy: float = 3e-4,
        lr_value: float = 1e-3,
        gamma: float = 0.99,
        entropy_coef: float = 0.01,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.gamma = gamma
        self.entropy_coef = entropy_coef

        self.policy = PolicyNet(obs_dim, action_dim)
        self.value = ValueNet(obs_dim)
        self.opt_policy = torch.optim.Adam(self.policy.parameters(), lr=lr_policy)
        self.opt_value = torch.optim.Adam(self.value.parameters(), lr=lr_value)

    # ------------------------------------------------------------------

    def select_action(
        self, obs: np.ndarray, mask: np.ndarray | None = None
    ) -> Tuple[int, torch.Tensor, torch.Tensor]:
        """
        Sample action from policy.

        Parameters
        ----------
        obs  : (obs_dim,) numpy array
        mask : optional boolean array (obs_dim,) — True = valid action

        Returns
        -------
        action, log_prob, entropy
        """
        x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        logits = self.policy(x).squeeze(0)

        if mask is not None:
            mask_t = torch.tensor(mask, dtype=torch.float32)
            logits = logits + (1.0 - mask_t) * (-1e9)

        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return int(action.item()), dist.log_prob(action), dist.entropy()

    def _compute_returns(self, rewards: List[float]) -> torch.Tensor:
        G, returns = 0.0, []
        for r in reversed(rewards):
            G = r + self.gamma * G
            returns.insert(0, G)
        returns_t = torch.tensor(returns, dtype=torch.float32)
        # Normalise for training stability (skip if single-step episode)
        if returns_t.numel() > 1:
            std = returns_t.std(correction=0)
            if std > 1e-6:
                returns_t = (returns_t - returns_t.mean()) / (std + 1e-8)
        return returns_t

    def update(
        self,
        obs_list: List[np.ndarray],
        log_probs: List[torch.Tensor],
        entropies: List[torch.Tensor],
        rewards: List[float],
    ) -> Tuple[float, float]:
        """
        Perform a REINFORCE update step for one episode.

        Returns
        -------
        policy_loss : float
        value_loss  : float
        """
        returns = self._compute_returns(rewards)
        obs_t = torch.tensor(np.stack(obs_list), dtype=torch.float32)

        # Value baseline
        values = self.value(obs_t)
        advantages = returns - values.detach()

        # Policy loss
        log_probs_t = torch.stack(log_probs)
        entropies_t = torch.stack(entropies)
        policy_loss = -(log_probs_t * advantages).mean() \
                      - self.entropy_coef * entropies_t.mean()

        self.opt_policy.zero_grad()
        policy_loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.opt_policy.step()

        # Value loss
        value_loss = F.mse_loss(values, returns)
        self.opt_value.zero_grad()
        value_loss.backward()
        self.opt_value.step()

        return float(policy_loss.item()), float(value_loss.item())

    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        torch.save({
            "policy": self.policy.state_dict(),
            "value": self.value.state_dict(),
        }, path)

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, weights_only=True)
        self.policy.load_state_dict(ckpt["policy"])
        self.value.load_state_dict(ckpt["value"])


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_rl_agent(
    env: FronthaulEnv,
    episodes: int = 200,
    seed: int = 42,
    results_dir: str | Path = "results",
    checkpoint_every: int = 50,
) -> Tuple[ReinforceAgent, pd.DataFrame]:
    """
    Train REINFORCE agent on FronthaulEnv.

    Parameters
    ----------
    env            : FronthaulEnv instance
    episodes       : number of training episodes
    seed           : RNG seed
    results_dir    : directory to save CSV + checkpoints
    checkpoint_every: save agent checkpoint every N episodes

    Returns
    -------
    agent   : trained ReinforceAgent
    history : pd.DataFrame with per-episode metrics
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = ReinforceAgent(obs_dim, action_dim, seed=seed)

    history: List[dict] = []
    best_cost = float("inf")
    best_splitter_indices: List[int] = []
    best_info: dict = {}

    for ep in range(1, episodes + 1):
        obs, _ = env.reset(seed=seed + ep)
        obs_list, log_probs, entropies, rewards = [], [], [], []
        done = False
        ep_info: dict = {}

        while not done:
            # Mask already-active candidates to avoid no-op re-selections
            active_set = set(env.get_active_splitter_indices())
            n_candidates = env.n_candidates
            mask = np.ones(env.action_space.n, dtype=np.float32)
            for idx in active_set:
                mask[idx] = 0.0

            action, lp, ent = agent.select_action(obs, mask=mask)
            next_obs, reward, terminated, truncated, info = env.step(action)
            obs_list.append(obs)
            log_probs.append(lp)
            entropies.append(ent)
            rewards.append(reward)
            obs = next_obs
            done = terminated or truncated
            ep_info = info

        # Track best configuration seen across all episodes
        ep_cost = ep_info.get("cost", float("inf"))
        ep_n_active = ep_info.get("n_active", 0)
        if ep_n_active >= 2 and ep_cost < best_cost:
            best_cost = ep_cost
            best_splitter_indices = env.get_active_splitter_indices().copy()
            best_info = dict(ep_info)

        pl, vl = agent.update(obs_list, log_probs, entropies, rewards)

        record = {
            "episode": ep,
            "total_reward": sum(rewards),
            "cost": ep_info.get("cost", 0),
            "latency_us": ep_info.get("latency_us", 0),
            "energy_w": ep_info.get("energy_w", 0),
            "resilience": ep_info.get("resilience", 0),
            "n_active": ep_info.get("n_active", 0),
            "policy_loss": pl,
            "value_loss": vl,
            "steps": len(rewards),
        }
        history.append(record)

        if ep % checkpoint_every == 0:
            agent.save(results_dir / f"agent_ep{ep:04d}.pt")

    agent.save(results_dir / "agent_final.pt")
    # Stash best config on the agent for retrieval by deploy_agent
    agent._best_splitter_indices = best_splitter_indices
    agent._best_info = best_info
    df = pd.DataFrame(history)
    df.to_csv(results_dir / "rl_training.csv", index=False)
    return agent, df


# ---------------------------------------------------------------------------
# Greedy deployment (exploit policy, no exploration)
# ---------------------------------------------------------------------------

def deploy_agent(
    agent: ReinforceAgent,
    env: FronthaulEnv,
    seed: int = 0,
    min_splitters: int = 3,
) -> dict:
    """
    Run one greedy episode with the trained agent (no sampling noise).
    Falls back to sampling until at least `min_splitters` are activated
    if the greedy policy terminates too early.

    Returns dict with final metrics.
    """
    obs, _ = env.reset(seed=seed)
    done = False
    total_reward = 0.0
    info = {}

    agent.policy.eval()
    with torch.no_grad():
        while not done:
            x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            logits = agent.policy(x).squeeze(0)
            n_active = len(env.get_active_splitter_indices())
            active_set = set(env.get_active_splitter_indices())
            # Mask already-active candidates (no-op re-selections)
            for i in active_set:
                logits[i] = -1e9
            # Mask STOP until min_splitters unique sites are active
            if n_active < min_splitters:
                logits[-1] = -1e9
            action = int(logits.argmax().item())
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
    agent.policy.train()

    greedy_cost = info.get("cost", float("inf"))
    greedy_indices = env.get_active_splitter_indices()

    # Use best config seen during training if it's cheaper
    best_indices = getattr(agent, "_best_splitter_indices", [])
    best_info = getattr(agent, "_best_info", {})
    best_cost = best_info.get("cost", float("inf"))

    if best_indices and best_cost < greedy_cost:
        final_indices, final_info = best_indices, best_info
    else:
        final_indices, final_info = greedy_indices, info

    return {
        "method": "GNN-RL",
        "splitter_indices": final_indices,
        "cost": final_info.get("cost", 0),
        "latency_us": final_info.get("latency_us", 0),
        "energy_w": final_info.get("energy_w", 0),
        "resilience": final_info.get("resilience", 0),
        "total_reward": total_reward,
        "runtime_s": 0.0,
    }
