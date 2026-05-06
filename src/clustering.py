"""
clustering.py
=============
Spatial clustering algorithms for fronthaul splitter placement.

Methodology (IEEE-style):
    DBSCAN with haversine distance identifies natural RRH density clusters
    without requiring a pre-specified cluster count, following the approach
    in [Checko et al., 2015].  K-Medoids PAM (Partitioning Around Medoids)
    then selects optimal splitter sites *from* the candidate-site set,
    guaranteeing deployable locations (road intersections) rather than
    synthetic centroids.  This two-stage pipeline mirrors the warm-start
    strategy proven effective for C-RAN aggregation in [Liu et al., 2019].
"""

from __future__ import annotations

import numpy as np
from typing import Tuple

from sklearn.cluster import DBSCAN


# ---------------------------------------------------------------------------
# Haversine helpers
# ---------------------------------------------------------------------------

def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance in kilometres."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lng2 - lng1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def _haversine_matrix(coords: np.ndarray) -> np.ndarray:
    """Pairwise haversine distance matrix (N×N) for array of [lat, lng]."""
    n = len(coords)
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = _haversine_km(coords[i, 0], coords[i, 1],
                              coords[j, 0], coords[j, 1])
            D[i, j] = D[j, i] = d
    return D


# ---------------------------------------------------------------------------
# DBSCAN
# ---------------------------------------------------------------------------

def dbscan_cluster(
    coords: np.ndarray,
    eps_km: float = 1.2,
    min_samples: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cluster RRH coordinates using DBSCAN with haversine metric.

    Parameters
    ----------
    coords : np.ndarray, shape (N, 2)
        Array of [lat, lng] in degrees.
    eps_km : float
        DBSCAN neighbourhood radius in kilometres.
    min_samples : int
        Minimum points per cluster.

    Returns
    -------
    labels : np.ndarray, shape (N,)
        Cluster label per point (-1 = noise).
    noise_mask : np.ndarray, shape (N,)  bool
        True where label == -1.
    """
    # sklearn DBSCAN with haversine requires radians and metric='haversine'
    coords_rad = np.radians(coords)
    eps_rad = eps_km / 6371.0  # convert km to radians on unit sphere

    db = DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine", n_jobs=-1)
    labels = db.fit_predict(coords_rad)
    noise_mask = labels == -1
    return labels, noise_mask


# ---------------------------------------------------------------------------
# K-Medoids PAM  (~30 lines of core logic)
# ---------------------------------------------------------------------------

def kmedoids_pam(
    coords: np.ndarray,
    candidate_sites: np.ndarray,
    k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    K-Medoids via PAM algorithm.  Medoids are restricted to `candidate_sites`.

    Parameters
    ----------
    coords : np.ndarray, shape (N, 2)
        RRH [lat, lng] coordinates (data points to assign).
    candidate_sites : np.ndarray, shape (M, 2)
        Candidate splitter [lat, lng] — medoids drawn from here only.
    k : int
        Number of medoids (splitter sites) to select.

    Returns
    -------
    medoid_indices : np.ndarray, shape (k,)
        Indices into `candidate_sites` of selected medoids.
    assignments : np.ndarray, shape (N,)
        Index (into medoid_indices) of the closest medoid for each RRH.
    """
    M = len(candidate_sites)
    k = min(k, M)
    rng = np.random.default_rng(42)

    # Pre-compute distance matrix: rows = RRHs, cols = candidate sites
    D = np.zeros((len(coords), M), dtype=np.float64)
    for j in range(M):
        for i in range(len(coords)):
            D[i, j] = _haversine_km(
                coords[i, 0], coords[i, 1],
                candidate_sites[j, 0], candidate_sites[j, 1],
            )

    # Initialise medoids with k-means++-style seeding from candidates
    first = rng.integers(0, M)
    medoids = [first]
    for _ in range(k - 1):
        min_d = D[:, medoids].min(axis=1)
        probs = min_d ** 2
        probs /= probs.sum() + 1e-12
        # Pick candidate that minimises total distance to current medoids
        scores = np.array([D[:, j].min(axis=0) for j in range(M)
                           if j not in medoids])
        cands  = [j for j in range(M) if j not in medoids]
        medoids.append(cands[int(np.argmin(scores))])

    medoids = list(medoids)

    # PAM swap phase
    improved = True
    while improved:
        improved = False
        assignments = D[:, medoids].argmin(axis=1)  # index within medoids list
        current_cost = D[np.arange(len(coords)), [medoids[a] for a in assignments]].sum()

        for m_idx in range(k):
            for cand in range(M):
                if cand in medoids:
                    continue
                trial = medoids.copy()
                trial[m_idx] = cand
                trial_assign = D[:, trial].argmin(axis=1)
                trial_cost = D[np.arange(len(coords)), [trial[a] for a in trial_assign]].sum()
                if trial_cost < current_cost - 1e-9:
                    medoids = trial
                    current_cost = trial_cost
                    improved = True
                    break
            if improved:
                break

    assignments = D[:, medoids].argmin(axis=1)
    return np.array(medoids), assignments
