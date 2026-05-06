"""
gnn_model.py
============
Manual GraphSAGE implementation for fronthaul node embedding.

Methodology (IEEE-style):
    GraphSAGE (Hamilton et al., 2017) with mean aggregation learns node
    embeddings by recursively aggregating neighbour feature vectors.  Two
    message-passing layers are used, each followed by ReLU activation and
    dropout regularisation.  Unlike transductive spectral GNNs, GraphSAGE
    is inductive — embeddings generalise to unseen nodes, critical for
    dynamic fronthaul topologies with RRH additions/failures.

    Self-supervised training uses a proxy loss: candidate splitter nodes
    near low-cost K-Medoids medoids are treated as positives; distant
    candidates are negatives.  This avoids labelled data requirements while
    learning topology-aware embeddings.

    Implementation uses plain PyTorch sparse matrix operations (no external
    GNN library), performing sparse adjacency × dense feature matrix products
    for efficient CPU execution.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import GNN_HIDDEN_DIM, GNN_EPOCHS, GNN_LR, GNN_DROPOUT, GNN_NODE_FEAT_DIM


# ---------------------------------------------------------------------------
# GraphSAGE: manual sparse implementation (~50 lines of core logic)
# ---------------------------------------------------------------------------

class GraphSAGELayer(nn.Module):
    """
    Single GraphSAGE layer: h_v^{(l)} = ReLU(W · CONCAT(h_v, MEAN_{u∈N(v)} h_u))
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim * 2, out_dim, bias=True)

    def forward(
        self,
        x: torch.Tensor,            # (N, in_dim)
        adj: torch.Tensor,          # sparse (N, N)  — row-normalised
    ) -> torch.Tensor:
        # Mean aggregation via sparse matmul
        agg = torch.sparse.mm(adj, x)              # (N, in_dim)
        h = torch.cat([x, agg], dim=-1)            # (N, 2*in_dim)
        return self.linear(h)                       # (N, out_dim)


class GraphSAGE(nn.Module):
    """
    2-layer GraphSAGE with:
      - Input dim  : GNN_NODE_FEAT_DIM (7)
      - Hidden dim : GNN_HIDDEN_DIM (64)
      - Output head (a): splitter probability per node (sigmoid)
      - Output head (b): congestion estimate per node (sigmoid → [0,1])

    Parameters
    ----------
    feat_dim : int  input feature dimension
    hidden   : int  hidden dimension
    dropout  : float dropout probability
    """

    def __init__(
        self,
        feat_dim: int = GNN_NODE_FEAT_DIM,
        hidden: int = GNN_HIDDEN_DIM,
        dropout: float = GNN_DROPOUT,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.sage1 = GraphSAGELayer(feat_dim, hidden)
        self.sage2 = GraphSAGELayer(hidden, hidden)
        self.head_splitter = nn.Linear(hidden, 1)   # (a) good-splitter prob
        self.head_congestion = nn.Linear(hidden, 1) # (b) congestion estimate

    def _row_normalise(self, adj: torch.Tensor, n: int) -> torch.Tensor:
        """Row-normalise sparse adjacency (add self-loops first)."""
        # Add self-loops
        idx = torch.arange(n, dtype=torch.long, device=adj.device)
        self_loops = torch.sparse_coo_tensor(
            torch.stack([idx, idx]),
            torch.ones(n, device=adj.device),
            (n, n),
        )
        adj_sl = (adj + self_loops).coalesce()

        # Compute row sums
        row_sum = torch.sparse.sum(adj_sl, dim=1).to_dense().clamp(min=1.0)
        # Divide each value by its row sum
        indices = adj_sl.indices()
        values  = adj_sl.values() / row_sum[indices[0]]
        return torch.sparse_coo_tensor(indices, values, (n, n)).coalesce()

    def forward(
        self,
        x: torch.Tensor,        # (N, feat_dim)
        adj: torch.Tensor,      # sparse (N, N)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        embeddings   : (N, hidden)  — GNN node embeddings
        prob_splitter: (N, 1)       — sigmoid probability, good splitter
        prob_congestion: (N, 1)     — sigmoid congestion estimate
        """
        n = x.size(0)
        adj_norm = self._row_normalise(adj, n)

        h = F.relu(self.sage1(x, adj_norm))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.sage2(h, adj_norm))
        h = F.dropout(h, p=self.dropout, training=self.training)

        return h, torch.sigmoid(self.head_splitter(h)), torch.sigmoid(self.head_congestion(h))


# ---------------------------------------------------------------------------
# Self-supervised proxy loss
# ---------------------------------------------------------------------------

def _proxy_labels(
    node_features: torch.Tensor,
    medoid_indices: list[int],
    splitter_type_col: int = 5,   # column index for one-hot "splitter" in feat
    threshold_norm: float = 0.15,
) -> torch.Tensor:
    """
    Positive = splitter-type nodes within `threshold_norm` (normalised coords)
    of any K-Medoids medoid.  Returns binary label tensor (N,).
    """
    n = node_features.size(0)
    labels = torch.zeros(n)
    if not medoid_indices:
        return labels

    medoid_coords = node_features[medoid_indices, :2]  # (k, 2) lat/lng norm
    for i in range(n):
        if node_features[i, splitter_type_col] > 0.5:  # it's a splitter node
            coords_i = node_features[i, :2].unsqueeze(0)  # (1, 2)
            dists = torch.cdist(coords_i, medoid_coords).squeeze(0)  # (k,)
            if dists.min().item() < threshold_norm:
                labels[i] = 1.0
    return labels


def train_gnn(
    node_features: torch.Tensor,
    adj_sparse: torch.Tensor,
    medoid_indices: list[int],
    epochs: int = GNN_EPOCHS,
    lr: float = GNN_LR,
    seed: int = 42,
) -> Tuple[GraphSAGE, list[float]]:
    """
    Train GraphSAGE with self-supervised proxy BCE loss.

    Parameters
    ----------
    node_features  : (N, 7) float tensor
    adj_sparse     : sparse (N, N) adjacency
    medoid_indices : indices of K-Medoids selected nodes (positives)
    epochs         : training epochs
    lr             : Adam learning rate
    seed           : for reproducibility

    Returns
    -------
    model  : trained GraphSAGE
    losses : list of per-epoch loss values
    """
    torch.manual_seed(seed)
    model = GraphSAGE()
    model.train()
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)

    labels = _proxy_labels(node_features, medoid_indices)  # (N,)
    # Class weights to handle imbalance
    n_pos = labels.sum().item() + 1e-6
    n_neg = len(labels) - n_pos + 1e-6
    pos_weight = torch.tensor([n_neg / n_pos])

    losses: list[float] = []
    for _ in range(epochs):
        optimiser.zero_grad()
        _, prob_spl, _ = model(node_features, adj_sparse)
        loss = F.binary_cross_entropy_with_logits(
            model.head_splitter(
                model.sage2(
                    F.relu(model.sage1(node_features, model._row_normalise(adj_sparse, node_features.size(0)))),
                    model._row_normalise(adj_sparse, node_features.size(0)),
                )
            ),
            labels.unsqueeze(1),
            pos_weight=pos_weight,
        )
        loss.backward()
        optimiser.step()
        losses.append(loss.item())

    model.eval()
    return model, losses


def get_embeddings(
    model: GraphSAGE,
    node_features: torch.Tensor,
    adj_sparse: torch.Tensor,
) -> torch.Tensor:
    """Return (N, hidden) node embeddings from trained model."""
    model.eval()
    with torch.no_grad():
        emb, _, _ = model(node_features, adj_sparse)
    return emb


def pool_embeddings(embeddings: torch.Tensor, target_dim: int = 256) -> torch.Tensor:
    """
    Mean-pool node embeddings to a fixed-size state vector for the RL agent.
    If hidden_dim < target_dim, pad with zeros; if >, slice.
    """
    mean_emb = embeddings.mean(dim=0)  # (hidden,)
    if mean_emb.size(0) >= target_dim:
        return mean_emb[:target_dim]
    pad = torch.zeros(target_dim - mean_emb.size(0))
    return torch.cat([mean_emb, pad])
