# RiskGraph 2.0 — Graph-Based Capital Flow Simulation for Portfolio Risk

> **A mathematically rigorous, modular framework integrating Graph Theory, Probability, Linear Algebra, Quantitative Finance, and Simulation Modeling.**

*University Mathematics Innovation Exhibition 2026*

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [New Features (v2.0 MVP)](#new-features-v20-mvp)
4. [Mathematical Derivations](#mathematical-derivations)
5. [Running Locally](#running-locally)
6. [Ethical AI Usage Statement](#ethical-ai-usage-statement)
7. [Cross-Domain Generalization](#cross-domain-generalization)

---

## Overview

RiskGraph 2.0 models financial portfolio risk as a **graph-theoretic problem**. Assets are nodes, correlations are edges. Systemic risk propagates through the network like contagion.

### Key Features

| Feature | Mathematical Foundation |
|---------|------------------------|
| Asset simulation | Geometric Brownian Motion (GBM) |
| Log returns | r(t) = ln(P(t)/P(t-1)) |
| Correlation graph | Weighted undirected G = (V, E, w) |
| Eigenvector centrality | Ax = λx (dominant eigenvector) |
| Betweenness centrality | Shortest-path intermediation |
| GSVI | Σ wᵢ · cᵢ (graph-weighted vulnerability) |
| Spectral Risk Ratio | λ_max / Σλᵢ (systemic mode detection) |
| Diversification Ratio | Σ wᵢσᵢ / σ_p |
| PSD-safe stress | Σ_s = (1−α)Σ + αΣ_max |
| Monte Carlo | MVN sampling via Cholesky |
| Capital contagion | w(t+1) = normalize(w(t) + βAw(t)) |
| Risk explosion curve | σ_p(α) for α ∈ [0, 1] |

---

## Architecture

```
RiskGraph/
├── data_module.py      # Live data fetcher (YF), multi-asset pricing (Gold/RE)
├── graph_module.py     # Graph construction, centrality, GSVI, spectral risk
├── risk_engine.py      # Stress engine, Monte Carlo, contagion, VaR/CVaR
├── networth_module.py  # Personal physical asset + equity aggregation
├── tax_module.py       # Indian Tax Engine (FY25-26 rules)
├── dashboard.py        # Streamlit interactive dashboard
├── requirements.txt    # Python dependencies (pinned)
├── Dockerfile          # Production deployment spec
└── README.md           # This file
```

### Data Flow

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  data_module  │────▶│ graph_module  │────▶│  risk_engine  │
│              │     │              │     │              │
│ • Live Prices│     │ • Graph G    │     │ • Stress Σ_s │
│ • Multi-Asset│     │ • Centrality │     │ • Monte Carlo│
│ • Corr / Cov │     │ • GSVI       │     │ • Contagion  │
└──────────────┘     │ • Spectral   │     │ • VaR / CVaR │
       │             └──────────────┘     └──────────────┘
       ▼                    │                    │
┌──────────────┐            ▼                    ▼
│ networth_mod │     ┌─────────────────────────────────┐
│              │     │         dashboard.py             │
│ • Gold/Silver│────▶│                                 │
│ • Cash/Debt  │     │  🕸️ Network  📊 MC  🔥 Stress   │
└──────────────┘     │  🌊 Contagion  💎 Net Worth     │
       │             │  🧾 Tax Calculator              │
       ▼             └─────────────────────────────────┘
┌──────────────┐
│  tax_module  │
│              │
│ • Slabs 25-26│
│ • Capital Gns│
└──────────────┘
```

---

## New Features (v2.0 MVP)

- **Live Market Feeds:** Switched from synthetic Geometric Brownian Motion to dynamic real-time data pulling natively via Yahoo Finance (`yfinance`).
- **Multi-Asset Framework:** Automatically integrates external asset classes (Physical Gold, Silver, Real Estate metrics) alongside standard equity correlations seamlessly into the matrix.
- **Indian Net Worth & Tax Tools:** Incorporates personal finance modules targeted to the Indian tax demographic (FY 2025-26 Slabs), linking standard capital gains rates (20% STCG, 12.5% LTCG) directly into the holistic portfolio dashboard.
- **Robustness:** Added PSD-safe Cholesky Fallbacks (via SVD), strict PageRank convergence handles, graph centrality sum-to-one bounds, and interactive Streamlit caching for maximal UI performance.

---

## Mathematical Derivations

### 1. Geometric Brownian Motion

Asset prices follow the stochastic differential equation:

```
dS = μS dt + σS dW
```

Discrete-time solution (Euler-Maruyama):

```
S(t+1) = S(t) · exp[(μ − σ²/2)Δt + σ√Δt · Z]
```

where Z ~ N(0,1), Δt = 1/252 (one trading day).

The **Itô correction** term `−σ²/2` ensures that E[S(t)] = S(0)·e^{μt}, not S(0)·e^{(μ + σ²/2)t}.

### 2. Portfolio Variance (Markowitz, 1952)

For a portfolio with weight vector **w** and covariance matrix **Σ**:

```
σ²_p = wᵀ Σ w = Σᵢ Σⱼ wᵢ wⱼ σᵢⱼ
```

Expanding:

```
σ²_p = Σᵢ wᵢ²σᵢ² + 2·Σᵢ<ⱼ wᵢwⱼσᵢⱼ
```

The cross-terms (covariances) enable **diversification**: when ρᵢⱼ < 1, portfolio risk is less than the weighted sum of individual risks.

### 3. PSD-Safe Stress Operator

**Problem**: The naive stress `Σ + α(J − I)` can violate positive semi-definiteness.

**Solution**: Convex combination with max-correlation covariance:

```
Σ_stress = (1 − α)Σ + αΣ_max
```

where `Σ_max = σσᵀ` (outer product of standard deviations; all correlations = 1).

**Proof of PSD Preservation**:

For any **x** ≠ 0:
```
xᵀΣ_stress x = (1−α)·xᵀΣx + α·xᵀΣ_max x
```

Since Σ is PSD: `xᵀΣx ≥ 0`  
Since Σ_max = σσᵀ is PSD (rank-1): `xᵀΣ_max x = (σᵀx)² ≥ 0`  
And (1−α) ≥ 0, α ≥ 0:

∴ `xᵀΣ_stress x ≥ 0` for all α ∈ [0,1]. ∎

This guarantees valid Cholesky decomposition for Monte Carlo sampling.

### 4. Monte Carlo via Cholesky Decomposition

To sample from MVN(μ, Σ):

```
Σ = LLᵀ         (Cholesky factorization)
R = μ + LZ       where Z ~ N(0, I)
```

**Convergence rate** (Central Limit Theorem): The standard error of the sample mean decreases as O(1/√N). For N = 10,000 simulations, the error ≈ σ/100.

### 5. Spectral Risk Ratio

The eigenvalues of the correlation matrix reveal the factor structure:

```
SRR = λ_max / Σᵢ λᵢ = λ_max / n
```

**Interpretation via Random Matrix Theory (RMT)**:
- Under the Marchenko-Pastur law, eigenvalues of a random correlation matrix fall within `[(1−√(n/T))², (1+√(n/T))²]`
- Eigenvalues **above** this bound represent true market factors
- When λ_max dominates, a single systemic mode drives all returns → crisis regime

### 6. Capital Flow Contagion — Stability Analysis

The update rule:

```
w(t+1) = (I + βA) · w(t) / ‖(I + βA) · w(t)‖₁
```

Without normalization, the system matrix is `M = I + βA`. The spectral radius:

```
ρ(M) = 1 + β · λ_max(A)
```

**Stability condition**: For bounded dynamics (before normalization):

```
β < 1 / λ_max(A)
```

When β exceeds this bound, the dominant eigenvector of A concentrates all weight → **herding collapse**.

The L1 normalization prevents numerical explosion but the conceptual instability remains: weights collapse to the most central assets.

### 7. GSVI — Graph-Weighted Systemic Vulnerability Index

```
GSVI = Σᵢ wᵢ · cᵢ
```

where the blended centrality combines structural importance:

```
cᵢ = λ_eig · c_eig(i) + λ_bet · c_bet(i)
```

- **Eigenvector centrality**: connectivity-weighted importance (like PageRank)
- **Betweenness centrality**: bridge/intermediary role in risk transmission

A portfolio with high GSVI is concentrated in **systemically important** assets — maximum vulnerability to correlated shocks.

### 8. Diversification Ratio

```
DR = Σᵢ wᵢσᵢ / σ_p
```

- DR = 1: zero diversification (perfect correlation)
- DR > 1: diversification reduces portfolio risk below the weighted sum
- Under stress (α → 1): all correlations → 1, so σ_p → Σwᵢσᵢ and DR → 1

This metric provides **intuitive visualization** of diversification breakdown.

---

## Running Locally

### Prerequisites

- Python 3.9+ (tested with 3.10)
- pip (Python package manager)

### Setup

```bash
# 1. Navigate to project directory
cd RiskGraph

# 2. Create virtual environment (optional but recommended)
python -m venv .venv

# 3. Activate virtual environment
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Launch the dashboard
streamlit run dashboard.py
```

The dashboard will open at `http://localhost:8501`.

### Quick Test (Module Imports)

```bash
python -c "from data_module import *; from graph_module import *; from risk_engine import *; print('All modules OK')"
```

---

## Ethical AI Usage Statement

This project was developed for **educational and research purposes**. The following principles guide its design:

1. **Transparency**: All mathematical models, assumptions, and limitations are explicitly documented. No black-box algorithms.
2. **Reproducibility**: All random processes use configurable seeds. Given identical parameters, the system produces identical results.
3. **No Investment Advice**: This is a research prototype. Outputs should **not** be used for real trading decisions.
4. **Data Ethics**: Only synthetic data is generated and used. No proprietary market data or personal information is processed.
5. **Model Limitations**: The multivariate normal assumption underestimates tail risk (fat tails, skewness). Real markets exhibit non-Gaussian behavior, regime switching, and liquidity effects not captured here.
6. **AI Assistance**: Development tools were used responsibly with full human oversight and mathematical verification.

---

## Cross-Domain Generalization

This framework generalizes beyond finance:

| Domain | Nodes | Edges | Contagion |
|--------|-------|-------|-----------|
| **Finance** | Assets | Correlation | Capital flow herding |
| **Epidemiology** | Populations | Contact rate | Disease spread (SIR) |
| **Infrastructure** | Grid nodes | Physical links | Cascade failure |
| **Social Networks** | Users | Influence | Information contagion |

The mathematical machinery — spectral analysis, centrality, contagion dynamics — applies identically. Only the domain-specific interpretation of nodes, edges, and flow semantics changes.

---

*RiskGraph 2.0 — Where Graph Theory Meets Quantitative Finance*  
*University Mathematics Innovation Exhibition 2026*
