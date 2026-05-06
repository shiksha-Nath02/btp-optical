"""
graph_builder.py
================
Constructs the fronthaul network graph from RRH, splitter, and BBU nodes.

Methodology (IEEE-style):
    The fronthaul topology is modelled as a directed graph G = (V, E) with
    three node classes — RRH (leaf), PON splitter (aggregation), and BBU
    (sink) — consistent with the C-RAN reference architecture in
    3GPP TR 38.801.  Edge weights encode fibre distance (haversine),
    one-way propagation latency (ITU-T G.989), civil CAPEX cost, and
    per-hop power consumption.  The graph is converted to PyTorch sparse
    COO tensors for efficient GNN message passing.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import networkx as nx
import torch

from .constants import (
    SPEED_OF_LIGHT_FIBER,
    FIBER_COST_PER_KM,
    SPLITTER_POWER_W,
    BBU_POWER_W,
    DEFAULT_PON_RATIO,
)


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance in kilometres."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lng2 - lng1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


class FronthaulGraph:
    """
    Builds and stores the fronthaul network graph.

    Parameters
    ----------
    rrh_df : pd.DataFrame
        Columns: id, lat, lng, traffic_gbps, area
    splitter_df : pd.DataFrame
        Columns: id, lat, lng  (selected candidate sites)
    bbu_locations : list of (lat, lng) tuples
        One BBU per geographic region.
    pon_ratio : int
        PON split ratio (e.g. 8 → 1:8).
    """

    def __init__(
        self,
        rrh_df: pd.DataFrame,
        splitter_df: pd.DataFrame,
        bbu_locations: List[Tuple[float, float]],
        pon_ratio: int = DEFAULT_PON_RATIO,
    ) -> None:
        self.rrh_df = rrh_df.reset_index(drop=True)
        self.splitter_df = splitter_df.reset_index(drop=True)
        self.bbu_locations = bbu_locations
        self.pon_ratio = pon_ratio
        self.graph: nx.DiGraph = nx.DiGraph()
        self._node_index: Dict[str, int] = {}
        self._build()

    # ------------------------------------------------------------------
    # Internal builders
    # ------------------------------------------------------------------

    def _add_node(self, node_id: str, node_type: str, lat: float, lng: float,
                  **attrs: Any) -> None:
        idx = len(self._node_index)
        self._node_index[node_id] = idx
        self.graph.add_node(
            node_id,
            node_type=node_type,
            lat=lat,
            lng=lng,
            idx=idx,
            **attrs,
        )

    def _add_edge(self, src: str, dst: str) -> None:
        s = self.graph.nodes[src]
        d = self.graph.nodes[dst]
        dist = _haversine_km(s["lat"], s["lng"], d["lat"], d["lng"])
        latency = (dist / SPEED_OF_LIGHT_FIBER) * 1e6   # µs
        cost    = dist * FIBER_COST_PER_KM
        # energy per hop depends on destination type
        energy  = SPLITTER_POWER_W if d["node_type"] == "splitter" else BBU_POWER_W
        self.graph.add_edge(
            src, dst,
            distance_km=dist,
            latency_us=latency,
            fiber_cost=cost,
            energy_w=energy,
        )

    def _build(self) -> None:
        """Populate graph nodes and edges."""
        # --- RRH nodes ---
        for _, row in self.rrh_df.iterrows():
            self._add_node(
                row["id"], "rrh", row["lat"], row["lng"],
                traffic_gbps=row["traffic_gbps"],
                area=row["area"],
            )

        # --- Splitter nodes ---
        for _, row in self.splitter_df.iterrows():
            self._add_node(
                row["id"], "splitter", row["lat"], row["lng"],
                capacity=self.pon_ratio,
            )

        # --- BBU nodes ---
        for i, (blat, blng) in enumerate(self.bbu_locations):
            self._add_node(
                f"BBU_{i:02d}", "bbu", blat, blng,
                power_w=BBU_POWER_W,
            )

        # --- Edges: RRH → nearest splitter (within pon_ratio limit) ---
        splitter_ids = self.splitter_df["id"].tolist()
        splitter_load: Dict[str, int] = {sid: 0 for sid in splitter_ids}

        for _, rrh in self.rrh_df.iterrows():
            # Sort splitters by distance, pick first with capacity
            distances = [
                (_haversine_km(rrh["lat"], rrh["lng"],
                               self.graph.nodes[sid]["lat"],
                               self.graph.nodes[sid]["lng"]), sid)
                for sid in splitter_ids
            ]
            distances.sort()
            for _, sid in distances:
                if splitter_load[sid] < self.pon_ratio:
                    self._add_edge(rrh["id"], sid)
                    splitter_load[sid] += 1
                    break
            else:
                # Fallback: connect to nearest regardless of capacity
                self._add_edge(rrh["id"], distances[0][1])

        # --- Edges: Splitter → nearest BBU ---
        bbu_ids = [f"BBU_{i:02d}" for i in range(len(self.bbu_locations))]
        for sid in splitter_ids:
            snode = self.graph.nodes[sid]
            distances = [
                (_haversine_km(snode["lat"], snode["lng"],
                               self.graph.nodes[bid]["lat"],
                               self.graph.nodes[bid]["lng"]), bid)
                for bid in bbu_ids
            ]
            distances.sort()
            self._add_edge(sid, distances[0][1])

    # ------------------------------------------------------------------
    # PyTorch tensor export
    # ------------------------------------------------------------------

    def to_torch(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convert graph to PyTorch sparse COO tensors.

        Returns
        -------
        node_features : torch.Tensor, shape (N, 7)
            [lat_norm, lng_norm, traffic_norm, degree_norm, type_rrh,
             type_splitter, type_bbu]
        adj_sparse : torch.sparse_coo_tensor, shape (N, N)
            Adjacency matrix (unweighted, symmetric for message passing).
        edge_weights : torch.Tensor, shape (E,)
            Edge latency weights for the sparse edges.
        """
        nodes = list(self.graph.nodes(data=True))
        N = len(nodes)

        # Collect raw features
        lats      = np.array([d["lat"]            for _, d in nodes])
        lngs      = np.array([d["lng"]            for _, d in nodes])
        traffic   = np.array([d.get("traffic_gbps", 0.0) for _, d in nodes])
        degrees   = np.array([self.graph.degree(n) for n, _ in nodes], dtype=float)

        # Normalise to [0, 1]
        def norm(x: np.ndarray) -> np.ndarray:
            span = x.max() - x.min() + 1e-9
            return (x - x.min()) / span

        type_map = {"rrh": 0, "splitter": 1, "bbu": 2}
        type_ids = np.array([type_map[d["node_type"]] for _, d in nodes])

        one_hot = np.eye(3)[type_ids]   # (N, 3)
        feats   = np.column_stack([
            norm(lats), norm(lngs), norm(traffic), norm(degrees), one_hot
        ])  # (N, 7)

        node_features = torch.tensor(feats, dtype=torch.float32)

        # Build symmetric adjacency for undirected message passing
        node_list = [n for n, _ in nodes]
        nidx = {n: i for i, n in enumerate(node_list)}
        rows, cols, vals = [], [], []
        for src, dst, data in self.graph.edges(data=True):
            i, j = nidx[src], nidx[dst]
            rows += [i, j]
            cols += [j, i]
            vals += [data["latency_us"], data["latency_us"]]

        if rows:
            indices = torch.tensor([rows, cols], dtype=torch.long)
            values  = torch.tensor(vals, dtype=torch.float32)
            adj_sparse = torch.sparse_coo_tensor(indices, values, (N, N))
            adj_sparse = adj_sparse.coalesce()
        else:
            adj_sparse = torch.sparse_coo_tensor(
                torch.zeros(2, 0, dtype=torch.long),
                torch.zeros(0),
                (N, N),
            )

        edge_weights = torch.tensor(vals[::2], dtype=torch.float32) if vals else torch.zeros(0)
        return node_features, adj_sparse, edge_weights

    # ------------------------------------------------------------------
    # Metrics helpers
    # ------------------------------------------------------------------

    def total_cost(self) -> float:
        return sum(d["fiber_cost"] for _, _, d in self.graph.edges(data=True))

    def avg_latency_us(self) -> float:
        lats = [d["latency_us"] for _, _, d in self.graph.edges(data=True)]
        return float(np.mean(lats)) if lats else 0.0

    def p99_latency_us(self) -> float:
        lats = [d["latency_us"] for _, _, d in self.graph.edges(data=True)]
        return float(np.percentile(lats, 99)) if lats else 0.0

    def total_energy_w(self) -> float:
        return sum(d["energy_w"] for _, _, d in self.graph.edges(data=True))

    def resilience_score(self) -> float:
        """
        Fraction of RRHs reachable from at least one BBU under random
        single-splitter failure (average over all splitters).
        """
        splitter_ids = [n for n, d in self.graph.nodes(data=True)
                        if d["node_type"] == "splitter"]
        rrh_ids      = {n for n, d in self.graph.nodes(data=True)
                        if d["node_type"] == "rrh"}
        if not splitter_ids:
            return 0.0

        scores = []
        undirected = self.graph.to_undirected()
        for sid in splitter_ids:
            sub = undirected.copy()
            sub.remove_node(sid)
            bbu_ids = {n for n, d in self.graph.nodes(data=True)
                       if d["node_type"] == "bbu"}
            reachable = set()
            for bbu in bbu_ids:
                if bbu in sub:
                    reachable |= nx.descendants(sub, bbu) & rrh_ids
            scores.append(len(reachable) / max(len(rrh_ids), 1))
        return float(np.mean(scores))

    def node_list(self) -> List[Dict]:
        return [{"id": n, **d} for n, d in self.graph.nodes(data=True)]
