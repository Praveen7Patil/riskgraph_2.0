"""
╔══════════════════════════════════════════════════════════════════════╗
║  RiskGraph 2.0 — Graph Module                                      ║
║  Correlation Network Construction & Centrality Analysis             ║
║                                                                     ║
║  Mathematical Foundation:                                           ║
║  • Weighted undirected graph from correlation matrix                ║
║  • Eigenvector centrality: Ax = λx (dominant eigenvector)          ║
║  • Betweenness centrality: fraction of shortest paths              ║
║  • GSVI: Graph-Weighted Systemic Vulnerability Index               ║
║  • Spectral Risk Ratio: λ_max / Σλ_i                              ║
║                                                                     ║
║  Author: RiskGraph Research Team                                    ║
║  License: MIT                                                       ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import networkx as nx
import warnings
from typing import Dict, Tuple


# ─────────────────────────────────────────────────────────────────────
# Graph Construction
# ─────────────────────────────────────────────────────────────────────

def build_correlation_graph(
    correlation_matrix: pd.DataFrame,
    threshold: float = 0.0,
) -> nx.Graph:
    """
    Construct a weighted undirected graph from a correlation matrix.

    ┌─────────────────────────────────────────────────────────────────┐
    │  Graph Construction:                                            │
    │                                                                 │
    │  G = (V, E, w)  where:                                         │
    │    V = {asset₁, asset₂, ..., assetₙ}                          │
    │    E = {(i,j) : |ρᵢⱼ| > threshold, i ≠ j}                    │
    │    w(i,j) = |ρᵢⱼ|  (absolute correlation as weight)           │
    │                                                                 │
    │  Rationale for |ρ|:                                             │
    │  Both positive and negative correlations indicate dependency.   │
    │  A strong negative correlation is as "risky" from a systemic    │
    │  contagion perspective as a strong positive one.                │
    │                                                                 │
    │  Threshold filtering induces sparsity, revealing only the       │
    │  most significant inter-asset dependencies.                     │
    └─────────────────────────────────────────────────────────────────┘

    Parameters
    ----------
    correlation_matrix : pd.DataFrame
        n×n Pearson correlation matrix with asset names as index/columns.
    threshold : float
        Minimum |ρ| to include an edge (default: 0.0 = keep all).

    Returns
    -------
    nx.Graph
        Weighted undirected graph.
    """
    n = len(correlation_matrix)
    asset_names = correlation_matrix.columns.tolist()

    G = nx.Graph()
    G.add_nodes_from(asset_names)

    for i in range(n):
        for j in range(i + 1, n):
            weight = abs(correlation_matrix.iloc[i, j])
            if weight > threshold:
                G.add_edge(
                    asset_names[i],
                    asset_names[j],
                    weight=weight,
                )

    return G


# ─────────────────────────────────────────────────────────────────────
# Centrality Measures
# ─────────────────────────────────────────────────────────────────────

def compute_eigenvector_centrality(
    G: nx.Graph,
    max_iter: int = 1000,
    tol: float = 1e-06,
) -> Dict[str, float]:
    """
    Compute eigenvector centrality of the correlation graph.

    ┌─────────────────────────────────────────────────────────────────┐
    │  Eigenvector Centrality:                                        │
    │                                                                 │
    │  Solve: A·x = λ_max · x                                       │
    │                                                                 │
    │  where A = weighted adjacency matrix, x = centrality vector.   │
    │                                                                 │
    │  Interpretation:                                                │
    │  A node is important if it is connected to other important      │
    │  nodes. High eigenvector centrality → asset is a systemic       │
    │  hub whose risk propagates through highly-connected neighbors. │
    │                                                                 │
    │  This is the same principle behind Google's PageRank.           │
    └─────────────────────────────────────────────────────────────────┘
    """
    try:
        return nx.eigenvector_centrality(
            G, max_iter=max_iter, tol=tol, weight="weight"
        )
    except nx.PowerIterationFailedConvergence:
        warnings.warn(f"Eigenvector centrality failed to converge after {max_iter} iterations. Returning degree centrality fallback.")
        return nx.degree_centrality(G)


def compute_betweenness_centrality(G: nx.Graph) -> Dict[str, float]:
    """
    Compute betweenness centrality of the correlation graph.

    ┌─────────────────────────────────────────────────────────────────┐
    │  Betweenness Centrality:                                        │
    │                                                                 │
    │  c_B(v) = Σ_{s≠v≠t}  σ_st(v) / σ_st                          │
    │                                                                 │
    │  where:                                                         │
    │    σ_st    = total shortest paths from s to t                   │
    │    σ_st(v) = shortest paths from s to t passing through v      │
    │                                                                 │
    │  Interpretation:                                                │
    │  A node with high betweenness acts as a "bridge" for risk      │
    │  transmission. Removing it would disrupt contagion pathways.   │
    │  These are the critical intermediary assets.                    │
    └─────────────────────────────────────────────────────────────────┘
    """
    # Warn if the graph is disconnected
    if not nx.is_connected(G):
        warnings.warn("Warning: Graph is disconnected. Betweenness centrality may be zero for isolated nodes.")
        
    return nx.betweenness_centrality(G, weight="weight")


def centrality_to_array(
    centrality_dict: Dict[str, float],
    asset_names: list,
) -> np.ndarray:
    """Convert centrality dict to ordered numpy array matching asset order."""
    return np.array([centrality_dict[name] for name in asset_names])


# ─────────────────────────────────────────────────────────────────────
# Graph-Weighted Systemic Vulnerability Index (GSVI)
# ─────────────────────────────────────────────────────────────────────

def compute_gsvi(
    weights: np.ndarray,
    eigenvector_centrality: np.ndarray,
    betweenness_centrality: np.ndarray,
    lambda_eig: float = 0.6,
    lambda_bet: float = 0.4,
) -> float:
    """
    Compute the Graph-Weighted Systemic Vulnerability Index (GSVI).

    ┌─────────────────────────────────────────────────────────────────┐
    │  GSVI Definition:                                               │
    │                                                                 │
    │  GSVI = Σᵢ wᵢ · cᵢ                                           │
    │                                                                 │
    │  where:                                                         │
    │    wᵢ = portfolio weight of asset i                            │
    │    cᵢ = blended centrality:                                    │
    │         cᵢ = λ_eig · c_eig(i) + λ_bet · c_bet(i)             │
    │                                                                 │
    │  Interpretation:                                                │
    │  GSVI quantifies how much systemic risk the portfolio is       │
    │  exposed to, weighted by both allocation and network position. │
    │  A portfolio concentrated in high-centrality assets has high   │
    │  GSVI → vulnerable to systemic shocks.                         │
    │                                                                 │
    │  GSVI ∈ [0, 1] when centralities are normalized.               │
    └─────────────────────────────────────────────────────────────────┘

    Parameters
    ----------
    weights : np.ndarray
        Portfolio weights summing to 1.
    eigenvector_centrality : np.ndarray
        Eigenvector centrality per asset.
    betweenness_centrality : np.ndarray
        Betweenness centrality per asset.
    lambda_eig : float
        Weight for eigenvector centrality in blend (default: 0.6).
    lambda_bet : float
        Weight for betweenness centrality in blend (default: 0.4).

    Returns
    -------
    float
        GSVI value.
    """
    # Blend centrality measures
    blended_centrality = lambda_eig * eigenvector_centrality + lambda_bet * betweenness_centrality

    # Normalize blended_centrality to sum to 1 before weighting
    norm_sum = np.sum(blended_centrality)
    if norm_sum > 1e-10:
        blended_centrality = blended_centrality / norm_sum
    else:
        blended_centrality = np.ones_like(blended_centrality) / len(blended_centrality)

    # Weighted sum: GSVI = wᵀ c
    gsvi = np.dot(weights, blended_centrality)

    return float(gsvi)


# ─────────────────────────────────────────────────────────────────────
# Spectral Risk Analysis
# ─────────────────────────────────────────────────────────────────────

def compute_spectral_risk_ratio(correlation_matrix: pd.DataFrame) -> Tuple[float, float, np.ndarray]:
    """
    Compute the Spectral Risk Ratio from the correlation matrix.

    ┌─────────────────────────────────────────────────────────────────┐
    │  Spectral Risk Ratio:                                           │
    │                                                                 │
    │  SRR = λ_max / Σᵢ λᵢ                                          │
    │                                                                 │
    │  where λ₁ ≥ λ₂ ≥ ... ≥ λₙ are eigenvalues of the              │
    │  correlation matrix C.                                          │
    │                                                                 │
    │  Since C is a correlation matrix: Σλᵢ = n (trace = n)          │
    │  So: SRR = λ_max / n                                           │
    │                                                                 │
    │  Interpretation:                                                │
    │  • SRR → 1/n : assets are uncorrelated (diversified)           │
    │  • SRR → 1   : single dominant factor drives all assets        │
    │                 (systemic risk, market behaves as one cluster)  │
    │                                                                 │
    │  This ratio is inspired by Random Matrix Theory (RMT).          │
    │  Under RMT, eigenvalues beyond the Marchenko-Pastur bound      │
    │  indicate true market structure vs. noise.                      │
    │                                                                 │
    │  Publishable-level insight: monitors transition from            │
    │  diversified regime to correlated-crisis regime.                │
    └─────────────────────────────────────────────────────────────────┘

    Returns
    -------
    tuple of (spectral_risk_ratio, lambda_max, all_eigenvalues)
    """
    eigenvalues = np.linalg.eigvalsh(correlation_matrix.values)
    eigenvalues = np.sort(eigenvalues)[::-1]  # Descending order

    lambda_max = eigenvalues[0]
    
    # Assert SRR formula conditions
    sum_eigenvalues = np.sum(eigenvalues)
    
    if abs(sum_eigenvalues) < 1e-10:
        spectral_risk_ratio = 1.0 / len(correlation_matrix)
    else:
        spectral_risk_ratio = lambda_max / sum_eigenvalues

    return float(spectral_risk_ratio), float(lambda_max), eigenvalues


# ─────────────────────────────────────────────────────────────────────
# Diversification Ratio
# ─────────────────────────────────────────────────────────────────────

def compute_diversification_ratio(
    weights: np.ndarray,
    std_devs: np.ndarray,
    portfolio_std: float,
) -> float:
    """
    Compute the Diversification Ratio (DR).

    ┌─────────────────────────────────────────────────────────────────┐
    │  Diversification Ratio:                                         │
    │                                                                 │
    │  DR = Σᵢ wᵢ · σᵢ  /  σ_p                                     │
    │                                                                 │
    │  where:                                                         │
    │    wᵢ  = portfolio weight of asset i                           │
    │    σᵢ  = standalone volatility of asset i                      │
    │    σ_p = portfolio volatility (accounts for correlations)      │
    │                                                                 │
    │  Interpretation:                                                │
    │  • DR = 1   : no diversification benefit (perfect correlation) │
    │  • DR > 1   : diversification reduces portfolio risk           │
    │  • DR ↓     : diversification benefit is collapsing            │
    │               (stress scenario indicator)                       │
    │                                                                 │
    │  Under stress (α ↑), correlations → 1, so σ_p → Σ wᵢσᵢ       │
    │  and DR → 1. This metric captures diversification breakdown.   │
    └─────────────────────────────────────────────────────────────────┘
    """
    weighted_avg_vol = np.dot(weights, std_devs)

    return float(weighted_avg_vol / max(portfolio_std, 1e-10))


def get_graph_layout(G: nx.Graph, seed: int = 42) -> dict:
    """
    Compute force-directed layout for graph visualization.

    Uses the Fruchterman-Reingold algorithm with deterministic seed.
    """
    return nx.spring_layout(G, seed=seed, weight="weight")
