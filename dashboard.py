"""
╔══════════════════════════════════════════════════════════════════════╗
║  RiskGraph 2.0 — Interactive Streamlit Dashboard                    ║
║  Real-Time Portfolio Risk Analysis Using Live Market Data           ║
║                                                                     ║
║  Features:                                                          ║
║  • Live market data via yfinance (user-supplied tickers)            ║
║  • Dynamic correlation graph visualization                          ║
║  • Monte Carlo distribution analysis                                ║
║  • Risk explosion curve                                             ║
║  • Capital flow contagion animation                                 ║
║  • GSVI, Spectral Risk Ratio, Diversification Ratio               ║
║                                                                     ║
║  Run: streamlit run dashboard.py                                    ║
║                                                                     ║
║  Author: RiskGraph Research Team                                    ║
║  License: MIT                                                       ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx

# ── Local Modules ──
from data_module import (
    generate_full_dataset, 
    get_asset_info,
    fetch_real_assets,
    compute_log_returns,
    estimate_correlation_matrix,
    estimate_covariance_matrix,
    get_asset_std_devs
)
from graph_module import (
    build_correlation_graph,
    compute_eigenvector_centrality,
    compute_betweenness_centrality,
    centrality_to_array,
    compute_gsvi,
    compute_spectral_risk_ratio,
    compute_diversification_ratio,
    get_graph_layout,
)
from risk_engine import (
    apply_stress,
    stressed_correlation_matrix,
    portfolio_std,
    portfolio_variance,
    monte_carlo_simulate,
    compute_var,
    compute_cvar,
    capital_flow_contagion,
    get_max_stable_beta,
    compute_risk_explosion_curve,
)
from networth_module import compute_physical_gold_value, compute_physical_silver_value, compute_net_worth
from tax_module import compute_tax


# ─────────────────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RiskGraph 2.0 — Live",
    page_icon="🔴",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for premium look ──
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0a0a1a 0%, #1a1a2e 50%, #16213e 100%);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
        border-right: 1px solid #30363d;
    }

    /* Metric containers */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(26, 26, 46, 0.8), rgba(22, 33, 62, 0.8));
        border: 1px solid rgba(99, 179, 237, 0.3);
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 20px rgba(99, 179, 237, 0.1);
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.85rem !important;
        color: #8b949e !important;
        font-weight: 500 !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.6rem !important;
        font-weight: 700 !important;
        color: #58a6ff !important;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: rgba(13, 17, 23, 0.6);
        border-radius: 10px;
        padding: 4px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
        color: #8b949e;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #1f6feb, #388bfd) !important;
        color: white !important;
    }

    /* Headers */
    h1 {
        background: linear-gradient(135deg, #f85149, #ff6e6e, #ffa198);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
    }

    h2, h3 {
        color: #c9d1d9 !important;
    }

    /* Slider */
    .stSlider label {
        color: #c9d1d9 !important;
        font-weight: 600 !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        color: #58a6ff !important;
        font-weight: 600;
    }

    /* LaTeX */
    .katex {
        color: #e6edf3 !important;
    }

    /* Footer */
    .footer-text {
        color: #484f58;
        font-size: 0.75rem;
        text-align: center;
        padding: 20px 0;
        border-top: 1px solid #21262d;
        margin-top: 40px;
    }

    /* Live badge */
    .live-badge {
        display: inline-block;
        background: linear-gradient(135deg, #f85149, #da3633);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 1px;
        animation: pulse 2s ease-in-out infinite;
    }

    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.6; }
    }

    /* Asset info cards */
    .asset-card {
        background: rgba(22, 33, 62, 0.6);
        border: 1px solid rgba(99, 179, 237, 0.2);
        border-radius: 8px;
        padding: 10px 14px;
        margin: 4px 0;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# Sidebar Controls
# ─────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🔴 RiskGraph 2.0")
    st.markdown("**Real-Time Portfolio Risk Analyzer**")
    st.markdown("---")

    st.markdown("### 📈 Portfolio Input")

    ticker_input = st.text_input(
        "Stock Tickers (comma-separated)",
        value=st.session_state.get("ticker_input_val", "AAPL, MSFT, GOOGL, AMZN, TSLA, NVDA, META, JPM"),
        key="ticker_input_val",
        help="Enter stock/ETF ticker symbols from Yahoo Finance. Examples: AAPL, MSFT, TSLA, SPY, QQQ",
    )

    period_options = ["1mo", "3mo", "6mo", "1y", "2y", "5y"]
    period = st.selectbox(
        "Data Period",
        options=period_options,
        index=period_options.index(st.session_state.get("period_val", "1y")),
        key="period_val",
        help="Historical data lookback period for analysis.",
    )

    analyze_clicked = st.button("🚀 Analyze Live Data", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown("### 🔥 Stress Parameters")

    alpha = st.slider(
        "Stress Intensity (α)",
        min_value=0.0,
        max_value=1.0,
        value=st.session_state.get("alpha_val", 0.0),
        step=0.01,
        key="alpha_val",
        help="α = 0: baseline. α = 1: all correlations → 1 (max stress).",
    )

    st.latex(r"\Sigma_{\text{stress}} = (1-\alpha)\Sigma + \alpha\Sigma_{\max}")

    st.markdown("---")
    st.markdown("### 🌊 Contagion Parameters")

    beta = st.slider(
        "Contagion Coefficient (β)",
        min_value=0.0,
        max_value=0.5,
        value=st.session_state.get("beta_val", 0.05),
        step=0.01,
        key="beta_val",
        help="Controls speed of capital flow through the network.",
    )

    n_contagion_steps = st.slider(
        "Contagion Steps",
        min_value=5,
        max_value=50,
        value=st.session_state.get("n_contagion_steps_val", 20),
        step=5,
        key="n_contagion_steps_val",
    )

    st.latex(r"w(t\!+\!1) = \frac{w(t) + \beta A w(t)}{\|w(t) + \beta A w(t)\|_1}")

    st.markdown("---")
    st.markdown("### 🧮 Monte Carlo")

    n_simulations = st.slider(
        "MC Simulations",
        min_value=1000,
        max_value=5000,
        value=st.session_state.get("n_simulations_val", 5000),
        step=500,
        key="n_simulations_val",
        help="Number of Monte Carlo draws. Capped at 5000 for web performance.",
    )

    st.markdown("---")
    st.markdown("### 🧬 Cross-Domain Insight")
    st.info(
        "This framework generalizes beyond finance to **epidemic modeling** "
        "(SIR on networks), **infrastructure risk** (power grid cascades), "
        "and **social contagion** (information spread)."
    )


# ─────────────────────────────────────────────────────────────────────
# Session State for Data Persistence
# ─────────────────────────────────────────────────────────────────────

# Initialize session state
if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False
    st.session_state.tickers = []
    st.session_state.period = "1y"

# Parse tickers
tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]
if not tickers:
    st.warning("No tickers found. Using default portfolio.")
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "JPM"]


# ─────────────────────────────────────────────────────────────────────
# Data Loading (with caching)
# ─────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=300, show_spinner=False)  # Cache for 5 minutes
def load_live_data(tickers_tuple, period):
    """Fetch and process live market data. Cached for 5 minutes."""
    tickers_list = list(tickers_tuple)
    return generate_full_dataset(tickers_list, period)


@st.cache_data(ttl=3600, show_spinner=False)  # Cache for 1 hour
def load_asset_info(tickers_tuple):
    """Fetch company metadata. Cached for 1 hour."""
    return get_asset_info(list(tickers_tuple))


@st.cache_data(ttl=300, show_spinner=False)
def load_real_assets(period):
    """Fetch real-time physical assets (Gold, Silver, RE)."""
    return fetch_real_assets(period)


# ─────────────────────────────────────────────────────────────────────
# Main Content
# ─────────────────────────────────────────────────────────────────────

# Header
st.markdown("# 🔴 RiskGraph 2.0 — Live")
st.markdown(
    '<span class="live-badge">● LIVE DATA</span> '
    "&nbsp; *Real-Time Portfolio Risk Analysis Using Live Market Data — "
    "Integrating Graph Theory, Probability, Linear Algebra & Quantitative Finance*",
    unsafe_allow_html=True,
)

# Auto-load on first visit or when Analyze is clicked
should_load = analyze_clicked or not st.session_state.data_loaded

if should_load and tickers:
    try:
        with st.spinner("📡 Fetching live market data from Yahoo Finance..."):
            tickers_tuple = tuple(tickers)
            prices_eq, _, _, _, _, invalid_tickers = load_live_data(
                tickers_tuple, period
            )
            
            # Fetch real assets and merge
            prices_real, _ = load_real_assets(period)
            
            # Concatenate equity and real assets along columns, drop missing
            prices = pd.concat([prices_eq, prices_real], axis=1).dropna()
            
            # Compute log returns and covariance matrices for the combined portfolio
            log_returns = compute_log_returns(prices)
            corr_matrix = estimate_correlation_matrix(log_returns)
            cov_matrix = estimate_covariance_matrix(log_returns)
            std_devs = get_asset_std_devs(log_returns)
            
            # Compute annualization factor based on data length
            trading_days = len(prices)
            years = 1.0
            if period == "1mo": years = 1/12
            elif period == "3mo": years = 0.25
            elif period == "6mo": years = 0.5
            elif period == "1y": years = 1.0
            elif period == "2y": years = 2.0
            elif period == "5y": years = 5.0
            
            # Ensure at least 252 for short periods to avoid huge numbers
            ann_factor = max(252, trading_days / years) if years > 0 else 252
            st.session_state.ann_factor = ann_factor

        st.session_state.data_loaded = True
        st.session_state.tickers = tickers
        st.session_state.period = period
        st.session_state.prices = prices
        st.session_state.log_returns = log_returns
        st.session_state.corr_matrix = corr_matrix
        st.session_state.cov_matrix = cov_matrix
        st.session_state.std_devs = std_devs
        st.session_state.invalid_tickers = invalid_tickers

        # Show warnings for invalid tickers
        if invalid_tickers:
            st.warning(f"⚠️ Could not fetch data for: **{', '.join(invalid_tickers)}**. These tickers were skipped.")

    except ValueError as e:
        st.error(f"❌ {str(e)}")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error fetching data: {str(e)}. Please check your internet connection and ticker symbols.")
        st.stop()


if not st.session_state.data_loaded:
    st.info("👈 Enter your stock tickers in the sidebar and click **🚀 Analyze Live Data** to begin.")
    st.stop()


# ─────────────────────────────────────────────────────────────────────
# Retrieve data from session state
# ─────────────────────────────────────────────────────────────────────

prices = st.session_state.prices
log_returns = st.session_state.log_returns
corr_matrix = st.session_state.corr_matrix
cov_matrix = st.session_state.cov_matrix
std_devs = st.session_state.std_devs

asset_names = corr_matrix.columns.tolist()
n_assets = len(asset_names)
cov_values = cov_matrix.values
mean_returns = log_returns.mean().values

# Equal-weight portfolio
weights = np.ones(n_assets) / n_assets
ann_factor = st.session_state.get("ann_factor", 252)


# ─────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────

# Cache graph components
@st.cache_data(show_spinner=False)
def cached_graph_computations(stressed_corr_values, asset_names_tuple, threshold):
    df = pd.DataFrame(stressed_corr_values, index=asset_names_tuple, columns=asset_names_tuple)
    G = build_correlation_graph(df, threshold=threshold)
    pos = get_graph_layout(G, seed=42)
    eig_centrality = compute_eigenvector_centrality(G)
    bet_centrality = compute_betweenness_centrality(G)
    eig_array = centrality_to_array(eig_centrality, asset_names_tuple)
    bet_array = centrality_to_array(bet_centrality, asset_names_tuple)
    srr, lambda_max, eigenvalues = compute_spectral_risk_ratio(df)
    adj_matrix = nx.to_numpy_array(G, nodelist=asset_names_tuple)
    max_beta = get_max_stable_beta(adj_matrix)
    
    return G, pos, eig_centrality, bet_centrality, eig_array, bet_array, srr, lambda_max, eigenvalues, adj_matrix, max_beta

# Stressed covariance
stressed_cov = apply_stress(cov_values, alpha)
stressed_corr = stressed_correlation_matrix(cov_values, alpha)

# Graph construction (stressed)
stressed_corr_df = pd.DataFrame(stressed_corr, index=asset_names, columns=asset_names)

G, pos, eig_centrality, bet_centrality, eig_array, bet_array, srr, lambda_max, eigenvalues, adj_matrix, max_beta = cached_graph_computations(
    stressed_corr, tuple(asset_names), 0.02
)

# GSVI
gsvi = compute_gsvi(weights, eig_array, bet_array)

# Portfolio risk
baseline_std = portfolio_std(weights, cov_values)
stressed_std_val = portfolio_std(weights, stressed_cov)

# Diversification Ratio
div_ratio_baseline = compute_diversification_ratio(weights, std_devs, baseline_std)
div_ratio_stressed = compute_diversification_ratio(
    weights, np.sqrt(np.diag(stressed_cov)), stressed_std_val
)

# Monte Carlo
with st.spinner("Running Monte Carlo simulations..."):
    # Annualize inputs for correct dt scaling (dt=1/252 yields daily metric if inputs are annualized, matching GBM assumptions)
    mc_mean_returns = mean_returns * ann_factor
    mc_cov_values = cov_values * ann_factor
    stressed_cov_ann = stressed_cov * ann_factor
    
    mc_baseline, _ = monte_carlo_simulate(mc_mean_returns, mc_cov_values, weights, n_simulations, seed=42)
    mc_progress = st.progress(0.5, text="Stressed Monte Carlo Running...")
    mc_stressed, _ = monte_carlo_simulate(mc_mean_returns, stressed_cov_ann, weights, n_simulations, seed=42)
    mc_progress.empty()

# VaR & CVaR
var_baseline = compute_var(mc_baseline)
var_stressed = compute_var(mc_stressed)
cvar_baseline = compute_cvar(mc_baseline)
cvar_stressed = compute_cvar(mc_stressed)

# Contagion simulation
contagion_trajectory = capital_flow_contagion(weights, adj_matrix, beta, n_contagion_steps)

# Risk explosion curve
alpha_range, risk_curve = compute_risk_explosion_curve(weights, cov_values)


# ─────────────────────────────────────────────────────────────────────
# Portfolio Summary Bar
# ─────────────────────────────────────────────────────────────────────

st.markdown(
    f"📊 Analyzing **{n_assets} assets**: `{'  ·  '.join(asset_names)}` "
    f"&nbsp;|&nbsp; Period: **{st.session_state.period}** "
    f"&nbsp;|&nbsp; Data points: **{len(log_returns):,}** trading days"
)

# ── Key Metrics Row ──
col1, col2, col3, col4, col5, col6 = st.columns(6)

with col1:
    st.metric("GSVI", f"{gsvi:.4f}")
with col2:
    st.metric("Spectral Risk Ratio", f"{srr:.4f}")
with col3:
    st.metric("Baseline σ_p", f"{baseline_std:.6f}")
with col4:
    delta_std = stressed_std_val - baseline_std
    st.metric("Stressed σ_p", f"{stressed_std_val:.6f}", delta=f"+{delta_std:.6f}" if delta_std > 0 else None)
with col5:
    st.metric("Diversification Ratio", f"{div_ratio_stressed:.3f}", delta=f"{div_ratio_stressed - div_ratio_baseline:.3f}")
with col6:
    st.metric("VaR (95%)", f"{var_stressed:.6f}")


# ─────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5, tab6, tab_nw, tab_tax = st.tabs([
    "🕸️ Network Graph",
    "📊 Monte Carlo",
    "🔥 Risk Explosion",
    "🌊 Contagion",
    "📈 Price History",
    "📐 Mathematics",
    "💎 Net Worth",
    "🧾 Tax Calculator",
])


# ── Tab 1: Network Graph ──────────────────────────────────────────
with tab1:
    st.markdown("### Correlation Network Topology")
    st.markdown(
        f"Stress intensity **α = {alpha:.2f}** — edges represent |ρ| between assets. "
        f"Node size ∝ eigenvector centrality. Color ∝ betweenness centrality."
    )

    col_graph, col_table = st.columns([3, 1])

    with col_graph:
        # Create Plotly network visualization
        edge_x, edge_y = [], []
        edge_weights = []
        for u, v, d in G.edges(data=True):
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            edge_weights.append(d["weight"])

        # Edge trace
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=1.5, color="rgba(99, 179, 237, 0.3)"),
            hoverinfo="none",
            mode="lines",
        )

        # Node trace
        node_x = [pos[n][0] for n in asset_names]
        node_y = [pos[n][1] for n in asset_names]
        node_sizes = [max(25, eig_centrality[n] * 120) for n in asset_names]
        node_colors = [bet_centrality[n] for n in asset_names]

        # Determine node shapes
        node_symbols = []
        for n in asset_names:
            if n in ["Gold", "Silver"]:
                node_symbols.append("diamond")
            elif n == "RealEstate":
                node_symbols.append("square")
            else:
                node_symbols.append("circle")

        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode="markers+text",
            text=asset_names,
            textposition="top center",
            textfont=dict(size=11, color="#c9d1d9"),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Eigenvector Centrality: %{customdata[0]:.4f}<br>"
                "Betweenness Centrality: %{customdata[1]:.4f}"
                "<extra></extra>"
            ),
            customdata=list(zip(
                [eig_centrality[n] for n in asset_names],
                [bet_centrality[n] for n in asset_names],
            )),
            marker=dict(
                symbol=node_symbols,
                size=node_sizes,
                color=node_colors,
                colorscale="Viridis",
                colorbar=dict(
                    title=dict(
                        text="Betweenness",
                        font=dict(color="#c9d1d9"),
                    ),
                    tickfont=dict(color="#8b949e"),
                ),
                line=dict(color="#58a6ff", width=2),
            ),
        )

        fig_graph = go.Figure(data=[edge_trace, node_trace])
        fig_graph.update_layout(
            showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=500,
            margin=dict(l=20, r=20, t=20, b=20),
            font=dict(color="#c9d1d9"),
        )
        st.plotly_chart(fig_graph, use_container_width=True)

    with col_table:
        st.markdown("#### Centrality Scores")
        cent_df = pd.DataFrame({
            "Eigenvector": eig_array,
            "Betweenness": bet_array,
        }, index=asset_names).round(4)
        st.dataframe(cent_df, use_container_width=True)

        st.markdown("#### Correlation Heatmap")
        fig_hm = px.imshow(
            stressed_corr_df.round(3),
            color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1,
            text_auto=".2f",
        )
        fig_hm.update_layout(
            height=350,
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c9d1d9", size=9),
        )
        st.plotly_chart(fig_hm, use_container_width=True)


# ── Tab 2: Monte Carlo ─────────────────────────────────────────────
with tab2:
    st.markdown("### Monte Carlo Return Distribution")
    st.markdown(
        f"**{n_simulations:,}** simulations drawn from MVN(μ, Σ). "
        f"Stressed distribution uses α = {alpha:.2f}."
    )

    col_mc1, col_mc2 = st.columns([2, 1])

    with col_mc1:
        fig_mc = go.Figure()

        # Baseline histogram
        fig_mc.add_trace(go.Histogram(
            x=mc_baseline,
            nbinsx=80,
            name="Baseline",
            opacity=0.65,
            marker_color="#388bfd",
            histnorm="probability density",
        ))

        # Stressed histogram
        fig_mc.add_trace(go.Histogram(
            x=mc_stressed,
            nbinsx=80,
            name=f"Stressed (α={alpha:.2f})",
            opacity=0.55,
            marker_color="#f85149",
            histnorm="probability density",
        ))

        # VaR lines
        fig_mc.add_vline(x=-var_baseline, line_dash="dash", line_color="#388bfd",
                         annotation_text=f"VaR₉₅ baseline: {var_baseline:.5f}")
        fig_mc.add_vline(x=-var_stressed, line_dash="dash", line_color="#f85149",
                         annotation_text=f"VaR₉₅ stressed: {var_stressed:.5f}")

        fig_mc.update_layout(
            barmode="overlay",
            xaxis_title="Portfolio Return",
            yaxis_title="Probability Density",
            height=450,
            plot_bgcolor="rgba(10, 10, 26, 0.8)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c9d1d9"),
            legend=dict(bgcolor="rgba(13,17,23,0.8)", bordercolor="#30363d"),
            xaxis=dict(gridcolor="#21262d"),
            yaxis=dict(gridcolor="#21262d"),
        )
        st.plotly_chart(fig_mc, use_container_width=True)

    with col_mc2:
        st.markdown("#### Risk Metrics")
        metrics_df = pd.DataFrame({
            "Baseline": [
                f"{baseline_std:.6f}",
                f"{var_baseline:.6f}",
                f"{cvar_baseline:.6f}",
                f"{np.mean(mc_baseline):.6f}",
            ],
            "Stressed": [
                f"{stressed_std_val:.6f}",
                f"{var_stressed:.6f}",
                f"{cvar_stressed:.6f}",
                f"{np.mean(mc_stressed):.6f}",
            ],
        }, index=["σ_p", "VaR (95%)", "CVaR (95%)", "Mean Return"])
        st.dataframe(metrics_df, use_container_width=True)

        st.markdown("#### Diversification Analysis")
        st.metric("Baseline DR", f"{div_ratio_baseline:.4f}")
        st.metric("Stressed DR", f"{div_ratio_stressed:.4f}",
                  delta=f"{div_ratio_stressed - div_ratio_baseline:.4f}")

        st.latex(r"\text{DR} = \frac{\sum w_i \sigma_i}{\sigma_p}")
        st.caption("DR → 1 means diversification is collapsing under stress.")


# ── Tab 3: Risk Explosion ──────────────────────────────────────────
with tab3:
    st.markdown("### Risk Explosion Curve")
    st.markdown(
        "Portfolio volatility σ_p as stress intensity α sweeps from 0 to 1. "
        "The convex explosion demonstrates diversification breakdown."
    )

    col_re1, col_re2 = st.columns([2, 1])

    with col_re1:
        fig_re = go.Figure()

        fig_re.add_trace(go.Scatter(
            x=alpha_range,
            y=risk_curve,
            mode="lines",
            line=dict(
                color="#f85149",
                width=3,
                shape="spline",
            ),
            fill="tozeroy",
            fillcolor="rgba(248, 81, 73, 0.1)",
            name="σ_p(α)",
        ))

        # Mark current alpha
        fig_re.add_trace(go.Scatter(
            x=[alpha],
            y=[stressed_std_val],
            mode="markers",
            marker=dict(size=14, color="#ffa657", symbol="diamond",
                        line=dict(color="white", width=2)),
            name=f"Current α = {alpha:.2f}",
        ))

        fig_re.update_layout(
            xaxis_title="Stress Intensity (α)",
            yaxis_title="Portfolio Volatility (σ_p)",
            height=450,
            plot_bgcolor="rgba(10, 10, 26, 0.8)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c9d1d9"),
            legend=dict(bgcolor="rgba(13,17,23,0.8)", bordercolor="#30363d"),
            xaxis=dict(gridcolor="#21262d"),
            yaxis=dict(gridcolor="#21262d"),
        )
        st.plotly_chart(fig_re, use_container_width=True)

    with col_re2:
        st.markdown("#### Spectral Analysis")
        st.metric("λ_max", f"{lambda_max:.4f}")
        st.metric("Spectral Risk Ratio", f"{srr:.4f}")

        # Eigenvalue bar chart
        fig_eig = go.Figure()
        fig_eig.add_trace(go.Bar(
            x=[f"λ_{i+1}" for i in range(len(eigenvalues))],
            y=eigenvalues,
            marker_color=["#f85149" if i == 0 else "#388bfd" for i in range(len(eigenvalues))],
        ))
        fig_eig.update_layout(
            height=250,
            yaxis_title="Eigenvalue",
            plot_bgcolor="rgba(10, 10, 26, 0.8)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c9d1d9", size=10),
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(gridcolor="#21262d"),
            yaxis=dict(gridcolor="#21262d"),
        )
        st.plotly_chart(fig_eig, use_container_width=True)

        st.latex(r"\text{SRR} = \frac{\lambda_{\max}}{\sum_i \lambda_i}")
        st.caption("SRR → 1 means a single factor dominates all asset returns.")


# ── Tab 4: Contagion ───────────────────────────────────────────────
with tab4:
    st.markdown("### Capital Flow Contagion Dynamics")
    st.markdown(
        f"Weight evolution under contagion β = {beta:.2f}. "
        f"Max stable β = {max_beta:.4f}. "
        f"{'⚠️ **Near instability threshold!**' if beta > 0.8 * max_beta else '✅ Stable regime.'}"
    )

    col_ct1, col_ct2 = st.columns([2, 1])

    with col_ct1:
        fig_ct = go.Figure()

        colors = px.colors.qualitative.Set2
        for i, name in enumerate(asset_names):
            fig_ct.add_trace(go.Scatter(
                x=list(range(n_contagion_steps + 1)),
                y=contagion_trajectory[:, i],
                mode="lines+markers",
                name=name,
                line=dict(width=2.5, color=colors[i % len(colors)]),
                marker=dict(size=4),
            ))

        # Equal weight reference
        fig_ct.add_hline(
            y=1.0 / n_assets,
            line_dash="dot",
            line_color="rgba(255,255,255,0.3)",
            annotation_text="Equal weight",
        )

        fig_ct.update_layout(
            xaxis_title="Contagion Step (t)",
            yaxis_title="Portfolio Weight w(t)",
            height=450,
            plot_bgcolor="rgba(10, 10, 26, 0.8)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c9d1d9"),
            legend=dict(bgcolor="rgba(13,17,23,0.8)", bordercolor="#30363d"),
            xaxis=dict(gridcolor="#21262d"),
            yaxis=dict(gridcolor="#21262d"),
        )
        st.plotly_chart(fig_ct, use_container_width=True)

    with col_ct2:
        st.markdown("#### Final Weights")
        final_weights = contagion_trajectory[-1]
        weights_df = pd.DataFrame({
            "Initial": weights,
            "Final": final_weights,
            "Change": final_weights - weights,
        }, index=asset_names).round(4)
        st.dataframe(weights_df, use_container_width=True)

        st.markdown("#### Stability")
        st.metric("Max Stable β", f"{max_beta:.4f}")
        st.metric("Current β / β_max", f"{beta / max_beta:.2%}")

        st.latex(r"\beta < \frac{1}{\lambda_{\max}(A)}")
        st.caption("Exceeding this bound causes weight collapse to the dominant eigenvector.")


# ── Tab 5: Price History ───────────────────────────────────────────
with tab5:
    st.markdown("### Historical Price Data (Real Market)")
    st.markdown(
        f"Adjusted closing prices for **{n_assets}** assets over the selected period. "
        f"Data sourced **live** from Yahoo Finance."
    )

    col_ph1, col_ph2 = st.columns([2, 1])

    with col_ph1:
        # Normalized price chart (all starting at 100)
        normalized_prices = prices / prices.iloc[0] * 100
        fig_prices = go.Figure()

        colors_price = px.colors.qualitative.Plotly
        for i, col in enumerate(normalized_prices.columns):
            fig_prices.add_trace(go.Scatter(
                x=normalized_prices.index,
                y=normalized_prices[col],
                mode="lines",
                name=col,
                line=dict(width=2, color=colors_price[i % len(colors_price)]),
            ))

        fig_prices.update_layout(
            xaxis_title="Date",
            yaxis_title="Normalized Price (base = 100)",
            height=450,
            plot_bgcolor="rgba(10, 10, 26, 0.8)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c9d1d9"),
            legend=dict(bgcolor="rgba(13,17,23,0.8)", bordercolor="#30363d"),
            xaxis=dict(gridcolor="#21262d"),
            yaxis=dict(gridcolor="#21262d"),
            hovermode="x unified",
        )
        st.plotly_chart(fig_prices, use_container_width=True)

    with col_ph2:
        st.markdown("#### Asset Statistics")
        stats_df = pd.DataFrame({
            "Ann. Return": (log_returns.mean() * ann_factor).round(4),
            "Ann. Vol": (log_returns.std() * np.sqrt(ann_factor)).round(4),
            "Sharpe": ((log_returns.mean() * ann_factor) / (log_returns.std() * np.sqrt(ann_factor))).round(3),
            "Latest Price": prices.iloc[-1].round(2),
        })
        st.dataframe(stats_df, use_container_width=True)

        st.markdown("#### Return Distribution")
        fig_ret = go.Figure()
        for i, col in enumerate(log_returns.columns):
            fig_ret.add_trace(go.Box(
                y=log_returns[col],
                name=col,
                marker_color=colors_price[i % len(colors_price)],
            ))
        fig_ret.update_layout(
            height=250,
            yaxis_title="Daily Log Return",
            plot_bgcolor="rgba(10, 10, 26, 0.8)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c9d1d9", size=10),
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=False,
            xaxis=dict(gridcolor="#21262d"),
            yaxis=dict(gridcolor="#21262d"),
        )
        st.plotly_chart(fig_ret, use_container_width=True)


# ── Tab 6: Mathematics ─────────────────────────────────────────────
with tab6:
    st.markdown("### Mathematical Foundations")

    col_m1, col_m2 = st.columns(2)

    with col_m1:
        st.markdown("#### Real Data Pipeline")
        st.markdown(
            "Unlike synthetic models, this analysis uses **real market returns** "
            "fetched from Yahoo Finance. The statistical properties (fat tails, "
            "volatility clustering) are inherent to the data — not artificially generated."
        )

        st.markdown("#### Log Returns")
        st.latex(r"r(t) = \ln\!\left(\frac{P(t)}{P(t-1)}\right)")

        st.markdown("#### Portfolio Variance (Markowitz)")
        st.latex(r"\sigma_p^2 = \mathbf{w}^\top \Sigma \mathbf{w} = \sum_i \sum_j w_i\, w_j\, \sigma_{ij}")

        st.markdown("#### Monte Carlo Sampling")
        st.latex(r"\mathbf{R} \sim \mathcal{N}(\boldsymbol{\mu},\, \Sigma)")
        st.latex(r"\Sigma = LL^\top \quad \text{(Cholesky)}")
        st.latex(r"\mathbf{R} = \boldsymbol{\mu} + L\mathbf{Z}, \quad \mathbf{Z} \sim \mathcal{N}(\mathbf{0}, I)")

        st.markdown("#### Value-at-Risk")
        st.latex(r"\text{VaR}_\alpha = -Q_{1-\alpha}(r_p)")

    with col_m2:
        st.markdown("#### PSD-Safe Stress Operator")
        st.latex(r"\Sigma_{\text{stress}} = (1-\alpha)\Sigma + \alpha\Sigma_{\max}")
        st.latex(r"\Sigma_{\max} = \boldsymbol{\sigma}\boldsymbol{\sigma}^\top")
        st.markdown(
            "**PSD Proof**: For any **x** ≠ 0: "
            "xᵀΣ_stress x = (1−α)·xᵀΣx + α·xᵀΣ_max x ≥ 0 since both "
            "terms are non-negative. ∎"
        )

        st.markdown("#### GSVI (Graph-Weighted Systemic Vulnerability Index)")
        st.latex(r"\text{GSVI} = \sum_i w_i \cdot c_i")
        st.latex(r"c_i = \lambda_{\text{eig}} \cdot c_{\text{eig}}(i) + \lambda_{\text{bet}} \cdot c_{\text{bet}}(i)")

        st.markdown("#### Spectral Risk Ratio")
        st.latex(r"\text{SRR} = \frac{\lambda_{\max}}{\sum_i \lambda_i} = \frac{\lambda_{\max}}{n}")

        st.markdown("#### Diversification Ratio")
        st.latex(r"\text{DR} = \frac{\sum_i w_i \sigma_i}{\sigma_p}")

        st.markdown("#### Contagion Model with Stability")
        st.latex(r"w(t\!+\!1) = \frac{w(t) + \beta A w(t)}{\|w(t) + \beta A w(t)\|_1}")
        st.latex(r"\text{Stability: } \beta < \frac{1}{\lambda_{\max}(A)}")


# ── Tab 7: Net Worth ───────────────────────────────────────────────
with tab_nw:
    st.markdown("### 💎 Net Worth Calculator (Indian Context)")
    
    col_nw1, col_nw2 = st.columns([1, 1])
    
    with col_nw1:
        st.markdown("#### 🥇 Physical Gold")
        gold_g = st.number_input("Weight (grams)", min_value=0.0, value=st.session_state.get("gold_g_val", 0.0), step=10.0, key="gold_g_val")
        gold_purity = st.selectbox("Purity", ["24K", "22K", "18K"], key="gold_purity_val")
        gold_val = compute_physical_gold_value(gold_g, gold_purity)
        st.caption(f"Calculated Value: ₹ {gold_val:,.2f}")
        
        st.markdown("#### 🥈 Physical Silver")
        silver_g = st.number_input("Weight (grams)", min_value=0.0, value=st.session_state.get("silver_g_val", 0.0), step=100.0, key="silver_g_val")
        silver_val = compute_physical_silver_value(silver_g)
        st.caption(f"Calculated Value: ₹ {silver_val:,.2f}")
        
        st.markdown("#### 🏠 Real Estate")
        re_val = st.number_input("Net Property Value (₹)", min_value=0.0, value=st.session_state.get("re_val", 0.0), step=100000.0, key="re_val")
        
    with col_nw2:
        st.markdown("#### 💰 Cash & Deposits")
        cash_val = st.number_input("Savings/FD/PPF Balance (₹)", min_value=0.0, value=st.session_state.get("cash_val", 0.0), step=10000.0, key="cash_val")
        
        st.markdown("#### 📈 Equity / Markets")
        st.info(f"Live Equity Portfolio Tracked: {n_assets} assets")
        
        if "equity_holdings" not in st.session_state:
            default_df = pd.DataFrame({
                "Ticker": asset_names,
                "Current Value (₹)": [100000.0] * n_assets
            })
            st.session_state.equity_holdings = default_df
            
        edited_df = st.data_editor(st.session_state.equity_holdings, num_rows="dynamic", use_container_width=True, key="eq_editor")
        equity_val = edited_df["Current Value (₹)"].sum()
        st.caption(f"Total Market Value: ₹ {equity_val:,.2f}")
        
        st.markdown("#### 💳 Liabilities")
        liab_val = st.number_input("Total Debt (Loans/Credit) (₹)", min_value=0.0, value=st.session_state.get("liab_val", 0.0), step=50000.0, key="liab_val")

    assets_dict = {
        "Gold": gold_val,
        "Silver": silver_val,
        "Real Estate": re_val,
        "Cash": cash_val,
        "Equities": equity_val
    }
    liab_dict = {"Liabilities": liab_val}
    nw_summary = compute_net_worth(assets_dict, liab_dict)
    
    st.markdown("---")
    st.markdown("### 📊 Net Worth Summary")
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Assets", f"₹ {nw_summary['total_assets']:,.2f}")
    c2.metric("Total Liabilities", f"₹ {nw_summary['total_liabilities']:,.2f}")
    c3.metric("Net Worth", f"₹ {nw_summary['net_worth']:,.2f}")
    
    if nw_summary['total_assets'] > 0:
        fig_pie = px.pie(
            names=list(assets_dict.keys()), 
            values=list(assets_dict.values()), 
            hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig_pie.update_layout(
            height=300, 
            margin=dict(l=0, r=0, t=30, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c9d1d9")
        )
        st.plotly_chart(fig_pie, use_container_width=True)

# ── Tab 8: Tax Calculator ──────────────────────────────────────────
with tab_tax:
    st.markdown("""
    ## 🧾 Indian Tax Calculator — FY 2025-26
    **Simple. Accurate. No CA needed for a quick estimate.**
    
    This calculator helps you estimate your income tax liability for the 
    Financial Year April 2025 – March 2026.
    
    > 💡 **How to use**: Fill in the sections below one by one. 
    > Each field has a description explaining exactly what to enter. 
    > Your tax estimate updates automatically at the bottom.
    """)
    
    st.info("🔒 Your data is never saved or shared. Everything runs locally in your browser.")
    
    st.subheader("👤 Step 1: Basic Information")
    
    age = st.slider("Your Age", min_value=18, max_value=80, value=28)
    st.caption("Age affects your tax-free income limit. Senior citizens (60+) and super senior citizens (80+) get higher exemptions under the Old Regime.")
    
    regime = st.radio(
        "Which tax system do you want to use?", 
        ["🆕 New Regime (Recommended for most people)", "📜 Old Regime (Better if you have many deductions)"]
    )
    regime_val = "New Regime" if "New Regime" in regime else "Old Regime"
    
    with st.expander("🤔 Not sure which to pick? Click here for a 30-second explanation"):
        st.markdown("""
        **Think of it like two different phone plans:**
        
        📱 **New Regime** = A simple flat-rate plan  
        - Lower tax rates across the board  
        - No need to save bills or investment proofs  
        - ✅ Best for: Freshers, people without home loans, those who don't invest in tax-saving instruments  
        - **Most people under ₹15 LPA income save more here**
        
        📱 **Old Regime** = A customizable plan with lots of add-ons  
        - Higher base rates, BUT you get deductions (discounts)  
        - You need to prove investments: LIC, PPF, home loan EMI, etc.  
        - ✅ Best for: People paying home loan EMI, parents with children's tuition fees, 
          those already investing ₹1.5L+ in 80C instruments  
        
        **Still unsure?** Choose New Regime for now. We'll show you a comparison at the end 
        so you can see which one saves you more money! 💰
        """)
    
    st.subheader("💼 Step 2: Your Income")
    st.caption("Fill in whatever applies to you. Leave others at 0.")
    
    salary = st.number_input("Annual Salary (your yearly take-home before tax)", min_value=0.0, step=10000.0, value=600000.0, format="%f")
    st.info("""
    **What to enter here:**  
    Enter your **Annual CTC** (Cost to Company) or the total amount mentioned 
    in your offer letter for one year.
    
    **Examples:**
    - Monthly salary ₹50,000 → Enter ₹6,00,000
    - Offer letter says "₹8 LPA" → Enter ₹8,00,000
    - Your payslip shows ₹42,000/month + ₹8,000 HRA → Enter ₹(42,000+8,000)×12 = ₹6,00,000
    
    ⚠️ **Don't subtract PF or professional tax** — enter the gross CTC.
    """)
    
    hra_exemption = 0.0
    if regime_val == "Old Regime":
        pays_rent = st.checkbox("Yes, I pay rent and receive HRA from employer")
        if pays_rent:
            st.markdown("**(HRA Calculation logic is simplified here. Check with CA for exact ₹ amount to claim)**")
            hra_exemption = st.number_input("Calculated HRA Exemption (₹)", min_value=0.0, step=10000.0, value=0.0)
            
            st.caption("""
            **HRA = House Rent Allowance.** If your employer gives you a separate HRA component 
            in your salary and you actually pay rent, you can claim a tax exemption.
            
            **Check your payslip** — it usually lists "Basic Pay", "HRA", "Special Allowance" etc. 
            The HRA amount is what's written there. Your landlord should ideally give you rent receipts.
            """)
            
    freelance = st.number_input("Any extra income from freelancing, consulting, or side business? (₹)", min_value=0.0, step=10000.0, value=0.0)
    st.caption("""
    **Examples of what goes here:**
    - Got paid ₹50,000 for a website project → Enter 50,000
    - Earned ₹20,000 selling designs on Fiverr → Enter 20,000  
    - Earned from YouTube AdSense → Enter that amount
    - Tutoring students privately → Enter total received
    
    This is income you earned **outside your main job**, where no TDS was deducted 
    by an employer. If you received a 1099-equivalent form (Form 16A in India), 
    that income goes here.
    """)
    
    interest = st.number_input("Interest earned from Savings Account or Fixed Deposits this year (₹)", min_value=0.0, step=5000.0, value=0.0)
    st.info("""
    **How to find this number:**
    1. Log in to your bank's app or netbanking
    2. Look for "Interest Certificate" or "Form 26AS" 
    3. It shows total interest credited to your account this year
    
    **Common amounts by account type:**
    - Savings account: Usually ₹1,000 – ₹10,000/year (banks pay ~3-4% interest)
    - Fixed Deposit ₹1 lakh for 1 year: ~₹6,000–7,000 interest
    
    🎁 **Good news**: First ₹10,000 of savings account interest is tax-free under Section 80TTA 
    (Old Regime). We'll handle this automatically.
    """)
    
    rental = st.number_input("Do you earn rent from a property you own? (₹/year)", min_value=0.0, step=10000.0, value=0.0)
    st.caption("""
    If you own a flat/house that you've given on rent to someone else, 
    enter the total rent you collected this year.
    
    **Example:** Tenant pays you ₹15,000/month → Enter ₹1,80,000
    
    Note: 30% of rental income is automatically deducted for maintenance 
    (called Standard Deduction on Property). We handle this for you.
    """)
    
    st.subheader("📈 Step 3: Did You Sell Any Investments This Year?")
    st.caption("Capital gains = profit from selling stocks, mutual funds, gold, or property. Skip this section if you didn't sell anything.")
    
    sold_investments = st.checkbox("Yes, I sold some investments this year")
    
    stcg_eq, ltcg_eq, stcg_gold_re, ltcg_gold_re = 0.0, 0.0, 0.0, 0.0
    
    if sold_investments:
        with st.expander("📚 Quick Guide: What is Capital Gains Tax?", expanded=True):
            st.markdown("""
            When you **buy something** (stocks, gold, property) and **sell it later at a higher price**, 
            the profit is called a **Capital Gain**. The government taxes this profit.
            
            **Two types based on HOW LONG you held it:**
            
            | Holding Period | Type | Tax Rate |
            |---|---|---|
            | **Less than 1 year** (stocks/MF) | Short-Term (STCG) | **20%** flat |
            | **More than 1 year** (stocks/MF) | Long-Term (LTCG) | **12.5%** (first ₹1.25L is FREE) |
            | **Less than 2 years** (gold/property) | Short-Term | Your normal slab rate |
            | **More than 2 years** (gold/property) | Long-Term | **12.5%** |
            
            **How to find your gains:** Log in to Zerodha/Groww/Kite → Tax P&L report → 
            it shows exactly your STCG and LTCG split.
            """)
            
        stcg_eq = st.number_input("Profit from stocks/equity mutual funds sold within 1 year (Short-Term)", min_value=0.0, step=10000.0, value=0.0)
        st.caption("""
        Example: Bought Infosys shares in Jan 2025 for ₹1,00,000. Sold in Aug 2025 for ₹1,20,000.
        Profit = ₹20,000 → Enter 20,000 here.
        
        Where to find it: Zerodha → Console → Tax P&L | Groww → Reports → Capital Gains
        """)
        
        ltcg_eq = st.number_input("Profit from stocks/equity mutual funds held MORE than 1 year (Long-Term)", min_value=0.0, step=10000.0, value=0.0)
        st.info("""
        🎁 **Great news:** First ₹1,25,000 of long-term equity profit is completely TAX FREE every year!
        Only profit ABOVE ₹1.25 lakh is taxed at 12.5%.
        
        Example: LTCG = ₹2,00,000 → Taxable amount = ₹2,00,000 − ₹1,25,000 = ₹75,000 → Tax = ₹9,375
        We calculate this automatically.
        """)
        
        gold_profit = st.number_input("Profit from selling physical gold, silver, or Sovereign Gold Bonds (₹)", min_value=0.0, step=10000.0, value=0.0)
        st.caption("""
        Did you sell gold jewellery, gold coins, silver, or SGBs this year at a profit?
        Enter the profit amount (selling price minus original purchase price).
        
        Held for less than 2 years? → Taxed at your normal income slab rate
        Held for more than 2 years? → Taxed at 12.5% flat
        """)
        
        if gold_profit > 0:
            gold_holding = st.radio("How long did you hold this gold/silver?", 
                                     ["Less than 2 years", "More than 2 years"], 
                                     horizontal=True)
            if gold_holding == "Less than 2 years":
                stcg_gold_re += gold_profit
            else:
                ltcg_gold_re += gold_profit
                
        re_profit = st.number_input("Profit from selling a house, flat, or land (₹)", min_value=0.0, step=50000.0, value=0.0)
        with st.expander("How to calculate property profit"):
            st.markdown("""
            **Property Profit = Sale Price − Purchase Price − Improvement Costs − Brokerage**
            
            Example:
            - Bought flat in 2020 for ₹40,00,000
            - Sold in 2025 for ₹55,00,000  
            - Paid broker 1% = ₹55,000
            - Renovation costs = ₹2,00,000
            - **Profit = 55,00,000 − 40,00,000 − 55,000 − 2,00,000 = ₹12,45,000**
            
            Enter ₹12,45,000 in the box above.
            
            ⚠️ If you reinvest this profit in another property within 2 years, 
            you may get full exemption under Section 54. Consult a CA for this.
            """)
        
        if re_profit > 0:
            re_holding = st.radio("How long did you hold this property?", 
                                     ["Less than 2 years", "More than 2 years"], 
                                     horizontal=True, key="re_holding")
            if re_holding == "Less than 2 years":
                stcg_gold_re += re_profit
            else:
                ltcg_gold_re += re_profit
                

    deductions_80c, deductions_80d, nps_contrib, home_loan_interest = 0.0, 0.0, 0.0, 0.0
    
    if regime_val == "Old Regime":
        st.subheader("💰 Step 4: Your Tax-Saving Investments")
        st.success("""
        ✅ In the Old Regime, you can REDUCE your taxable income by showing these investments.
        The more you've invested in these, the less tax you pay!
        """)
        
        deductions_80c = st.number_input("Total invested in tax-saving instruments this year (Max ₹1,50,000)", min_value=0.0, max_value=150000.0, step=10000.0, value=0.0)
        with st.expander("📋 What counts under 80C? (Most common ones)"):
            st.markdown("""
            You can claim up to **₹1,50,000** total across ANY of these:
            
            | Investment | How to check |
            |---|---|
            | 💳 **EPF** (Employee Provident Fund) | Your payslip shows monthly deduction |
            | 🏦 **PPF** (Public Provident Fund) | Post office or SBI PPF account statement |
            | 🏠 **Home loan principal repayment** | Bank's loan statement |
            | 📋 **ELSS mutual funds** (tax-saving MF) | Groww/Kite portfolio |
            | 🛡️ **LIC premium** | LIC policy documents |
            | 👨👩👧 **Children's tuition fees** | School fee receipts |
            | 🏗️ **NSC / KVP** | Post office passbook |
            | 🏦 **5-year Tax Saving FD** | Bank statement |
            
            **Tip:** EPF is deducted automatically from salary. Check your payslip — 
            it's usually 12% of Basic Pay. That already counts!
            
            **Example:** EPF contribution ₹72,000 + LIC ₹30,000 + PPF ₹48,000 = ₹1,50,000 → Enter 1,50,000
            """)
            
        deductions_80d = st.number_input("Health insurance premium paid this year (₹)", min_value=0.0, step=5000.0, value=0.0)
        st.caption("""
        Paying for a health insurance policy? Enter the annual premium amount.
        
        Limits: Up to ₹25,000 for self/spouse/children. Extra ₹25,000 if you also pay 
        for parents' insurance (₹50,000 if parents are senior citizens).
        
        Check your insurance app or email for the premium receipt.
        """)
        
        nps_contrib = st.number_input("Additional NPS (National Pension System) contribution (Max ₹50,000)", min_value=0.0, max_value=50000.0, step=5000.0, value=0.0)
        st.caption("""
        If you've voluntarily put money into NPS (Tier 1 account) over and above 
        what your employer contributes, enter that amount here.
        This is an EXTRA deduction of up to ₹50,000 beyond the ₹1.5L 80C limit.
        
        Check the NPS app or NSDL website for your contribution history.
        """)
        
        home_loan_interest = st.number_input("Interest paid on home loan this year (Max ₹2,00,000 for self-occupied)", min_value=0.0, max_value=200000.0, step=10000.0, value=0.0)
        with st.expander("How to find home loan interest paid"):
            st.markdown("""
            Your bank sends an **Interest Certificate** every year (usually in March/April).
            It shows the exact interest vs principal split.
            
            Or: Log in to your bank's netbanking → Loans → Download Interest Certificate
            
            ⚠️ Note: Only the **INTEREST** part is deductible here, not the EMI principal 
            (principal goes under 80C above).
            
            Example EMI: ₹35,000/month, of which ₹28,000 is interest → Annual interest = ₹3,36,000 
            But cap is ₹2,00,000 → Enter 2,00,000
            """)
            
    # Calculate tax
    income_dict = {
        "salary": salary,
        "freelance": freelance,
        "interest": interest,
        "rental": rental
    }
    
    deductions_dict = {
        "hra": hra_exemption,
        "80c": deductions_80c,
        "80d": deductions_80d,
        "nps": nps_contrib,
        "home_loan_interest": home_loan_interest
    }
    
    capital_gains_dict = {
        "stcg_equity": stcg_eq,
        "ltcg_equity": ltcg_eq,
        "stcg_gold_re": stcg_gold_re,
        "ltcg_gold_re": ltcg_gold_re
    }
    
    tax_res = compute_tax(income_dict, regime_val, age, deductions_dict, capital_gains_dict)
    
    other_regime = "Old Regime" if regime_val == "New Regime" else "New Regime"
    tax_res_other = compute_tax(income_dict, other_regime, age, deductions_dict, capital_gains_dict)
    
    st.divider()
    st.subheader("📊 Your Tax Estimate")
    st.caption("This updates automatically based on what you've entered above.")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("💰 Total Tax Payable", f"₹{tax_res['total_tax']:,.0f}")
    col2.metric("📊 Effective Tax Rate", f"{tax_res['effective_rate']:.1f}%")
    
    # Estimate take home
    take_home = tax_res['gross_income'] - tax_res['total_tax']
    col3.metric("✅ In-Hand Income (Est.)", f"₹{max(0, take_home):,.0f}")
    
    st.markdown("### How we calculated this:")
    breakdown_data = {
        "Gross Income": f"₹ {tax_res['gross_income']:,.2f}",
        "− Standard Deduction": f"₹ -{tax_res['standard_deduction']:,.2f}",
        "− Other Deductions": f"₹ -{tax_res['total_deductions']:,.2f}",
        "= Taxable Income": f"₹ {tax_res['taxable_income']:,.2f}",
        "Income Tax (Slabs)": f"₹ {tax_res['income_tax']:,.2f}",
        "+ Capital Gains Tax": f"₹ {tax_res['cg_tax']:,.2f}",
        "− 87A Rebate": f"₹ -{tax_res['rebate_87a']:,.2f}",
        "+ Surcharge": f"₹ {tax_res['surcharge']:,.2f}",
        "+ Cess (4%)": f"₹ {tax_res['cess']:,.2f}",
        "= TOTAL TAX": f"₹ {tax_res['total_tax']:,.2f}",
    }
    
    df_breakdown = pd.DataFrame(list(breakdown_data.items()), columns=["Item", "Amount"])
    st.dataframe(df_breakdown, hide_index=True, use_container_width=True)
    
    st.markdown("### 🆚 New Regime vs Old Regime")
    fig_comp = go.Figure(data=[
        go.Bar(name='New Regime', x=['Tax Payable'], y=[(tax_res['total_tax'] if regime_val == "New Regime" else tax_res_other['total_tax'])]),
        go.Bar(name='Old Regime', x=['Tax Payable'], y=[(tax_res['total_tax'] if regime_val == "Old Regime" else tax_res_other['total_tax'])])
    ])
    fig_comp.update_layout(barmode='group', height=300, 
                           paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="#c9d1d9"), yaxis_title="Tax (₹)")
    st.plotly_chart(fig_comp, use_container_width=True)
    
    st.subheader("💡 Personalized Tax-Saving Tips")
    
    tips = []
    
    if deductions_80c < 150000 and regime_val == "Old Regime":
        remaining = 150000 - deductions_80c
        tips.append(f"📌 You can still invest ₹{remaining:,.0f} more in PPF/ELSS/LIC to maximize your 80C deduction and save up to ₹{remaining*0.30:,.0f} in tax.")
    
    if ltcg_eq > 0 and ltcg_eq <= 125000:
        tips.append("🎁 Your long-term equity gains are under ₹1,25,000 — you pay ZERO tax on them! Great job.")
    
    if ltcg_eq > 125000:
        tips.append("📌 Pro tip: You can 'harvest' ₹1,25,000 of LTCG each financial year tax-free. Consider booking partial profits strategically each March.")
    
    if nps_contrib < 50000 and regime_val == "Old Regime":
        tips.append(f"🏦 Investing in NPS gives you an EXTRA ₹50,000 deduction under 80CCD(1B) beyond your 80C limit. This could save you ₹{50000*0.30:,.0f} more.")
    
    if interest > 10000:
        tips.append("💰 Your FD/Savings interest is fully taxable above certain limits. Consider splitting large FDs across family members, or explore tax-free bonds for better post-tax returns.")
    
    new_regime_tax = tax_res['total_tax'] if regime_val == "New Regime" else tax_res_other['total_tax']
    old_regime_tax = tax_res['total_tax'] if regime_val == "Old Regime" else tax_res_other['total_tax']
    
    if new_regime_tax < old_regime_tax:
        savings = old_regime_tax - new_regime_tax
        tips.append(f"✅ The New Regime saves you ₹{savings:,.0f} this year. Unless you plan major deductions, stick with New Regime.")
    elif old_regime_tax < new_regime_tax:
        savings = new_regime_tax - old_regime_tax
        tips.append(f"✅ Old Regime saves you ₹{savings:,.0f} this year because of your deductions. Make sure to submit investment proofs to your employer before March.")
    else:
        tips.append("⚖️ Both regimes result in exactly the same tax liability for your income profile!")
        
    for tip in tips:
        st.success(tip)
        
    with st.expander("⚠️ Important Notes & Disclaimer"):
        st.markdown("""
        - This is an **estimate only** based on the information you entered.
        - Actual tax may differ based on exact HRA calculation, employer-specific benefits, 
          surcharge applicability, and other factors.
        - **Always verify with Form 16** received from your employer or consult a Chartered Accountant 
          for complex situations (multiple income sources, large capital gains, foreign income).
        - Tax laws may change. This calculator reflects rules as of **FY 2025-26 (AY 2026-27)**.
        - This tool does not file your taxes. Use the Income Tax Portal (incometax.gov.in) or 
          apps like ClearTax / TaxBuddy for actual filing.
        """)



# ─────────────────────────────────────────────────────────────────────
# Ethical AI Statement
# ─────────────────────────────────────────────────────────────────────

with st.expander("📜 Ethical AI Usage Statement"):
    st.markdown("""
    **RiskGraph 2.0 — Ethical AI & Responsible Use Declaration**

    This project was developed for **educational and research purposes** as part of a
    university mathematics innovation exhibition. The following principles guide its design:

    1. **Transparency**: All mathematical models, assumptions, and limitations are
       explicitly documented. No black-box algorithms are used.

    2. **Live Data Integrity**: Market data is sourced from Yahoo Finance via yfinance.
       Data is used as-is with no manipulation. All transformations (log returns,
       correlation estimation) follow standard statistical methodology.

    3. **No Investment Advice**: This system is a research prototype. Its outputs should
       **not** be interpreted as financial advice or used for real trading decisions.

    4. **Data Ethics**: Only publicly available market data is used. No proprietary data,
       personal information, or confidential data is processed.

    5. **Model Limitations**: The multivariate normal assumption underestimates tail risk
       (fat tails, skewness). Real markets exhibit non-Gaussian behavior, regime switching,
       and liquidity effects that require more sophisticated models.

    6. **AI Assistance**: Development tools were used responsibly with full human oversight.
       All mathematical formulations were verified by the research team.

    7. **Cross-Domain Responsibility**: While this framework generalizes to epidemiology
       and infrastructure networks, such applications require domain-specific validation.
    """)


# ─────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────

st.markdown(
    '<div class="footer-text">'
    'RiskGraph 2.0 — Live • Graph Theory × Probability × Linear Algebra × Quantitative Finance '
    '• Real-Time Market Data via Yahoo Finance '
    '• University Mathematics Innovation Exhibition 2026'
    '</div>',
    unsafe_allow_html=True,
)
