"""
╔══════════════════════════════════════════════════════════════════════╗
║  RiskGraph 2.0 — Live Data Module                                   ║
║  Real-Time Market Data Engine via yfinance                          ║
║                                                                     ║
║  Data Pipeline:                                                     ║
║  • Fetch real OHLCV data from Yahoo Finance (yfinance)              ║
║  • Compute log returns: r(t) = ln(P(t) / P(t-1))                   ║
║  • Estimate Pearson correlation & sample covariance                 ║
║  • Provide company metadata (sector, name, market cap)              ║
║                                                                     ║
║  Author: RiskGraph Research Team                                    ║
║  License: MIT                                                       ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import yfinance as yf
import time
from typing import Tuple, List, Dict, Optional


# ─────────────────────────────────────────────────────────────────────
# Live Data Fetching
# ─────────────────────────────────────────────────────────────────────

def fetch_live_prices(
    tickers: List[str],
    period: str = "1y",
) -> pd.DataFrame:
    """
    Fetch real historical closing prices from Yahoo Finance.

    ┌─────────────────────────────────────────────────────────────────┐
    │  Uses yfinance to download adjusted closing prices for all     │
    │  specified tickers over the requested period.                   │
    │                                                                 │
    │  Supported periods: 1mo, 3mo, 6mo, 1y, 2y, 5y, max           │
    │                                                                 │
    │  Returns a DataFrame with trading-day index and one column     │
    │  per ticker containing adjusted close prices.                   │
    └─────────────────────────────────────────────────────────────────┘

    Parameters
    ----------
    tickers : list of str
        Stock/ETF ticker symbols (e.g., ["AAPL", "MSFT", "GOOGL"]).
    period : str
        Lookback period for historical data (default: "1y").

    Returns
    -------
    pd.DataFrame
        Adjusted closing prices, shape (n_days, n_tickers).

    Raises
    ------
    ValueError
        If no valid data is returned for any ticker.
    """
    import re
    # Clean tickers
    clean_tickers = []
    for t in tickers:
        t = str(t).strip().upper()
        # Sanitize against injection-like edge cases
        t = re.sub(r'[^A-Z0-9.\-=^]', '', t)
        if t:
            clean_tickers.append(t)
    tickers = clean_tickers

    if not tickers:
        raise ValueError("No tickers provided. Please enter at least one valid ticker symbol.")

    # Download with exponential backoff for rate limits
    max_retries = 3
    for attempt in range(max_retries):
        try:
            data = yf.download(
                tickers=tickers,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
            )
            break
        except Exception as e:
            if attempt == max_retries - 1:
                raise ValueError(f"Failed to fetch data after {max_retries} attempts. Error: {str(e)}")
            time.sleep(2 ** attempt)  # Exponential backoff: 1s, 2s, 4s

    # Handle single vs multiple tickers
    if len(tickers) == 1:
        if data.empty:
            raise ValueError(f"No data found for ticker: {tickers[0]}")
        prices = data[["Close"]].copy()
        prices.columns = tickers
    else:
        if "Close" in data.columns.get_level_values(0):
            prices = data["Close"].copy()
        else:
            prices = data.copy()

    # Drop tickers with no data
    valid_cols = prices.dropna(axis=1, how="all").columns.tolist()
    invalid_cols = [t for t in tickers if t not in valid_cols]

    if not valid_cols:
        raise ValueError(
            f"No valid data found for any of the tickers: {tickers}. "
            "Please check the ticker symbols and try again."
        )

    prices = prices[valid_cols].dropna()

    if len(prices) < 5:
        raise ValueError(
            "Insufficient data points after cleaning. "
            "Try a longer data period or different tickers."
        )

    return prices, invalid_cols


def get_asset_info(tickers: List[str]) -> Dict[str, dict]:
    """
    Fetch company metadata for each ticker.

    Returns a dict mapping ticker → {name, sector, market_cap, currency}.
    Gracefully handles missing info.
    """
    info = {}
    for ticker in tickers:
        try:
            t = yf.Ticker(ticker)
            t_info = t.info
            info[ticker] = {
                "name": t_info.get("shortName", t_info.get("longName", ticker)),
                "sector": t_info.get("sector", "N/A"),
                "market_cap": t_info.get("marketCap", None),
                "currency": t_info.get("currency", "USD"),
            }
        except Exception:
            info[ticker] = {
                "name": ticker,
                "sector": "N/A",
                "market_cap": None,
                "currency": "USD",
            }
    return info


def fetch_real_assets(period: str = "1y") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetch real-time prices for Real Assets: Gold, Silver, and Real Estate.
    Returns prices and log returns DataFrames.
    """
    tickers = {
        "Gold": "GLD",
        "Silver": "SLV", 
        "RealEstate": "VNQ",
    }
    
    data = yf.download(list(tickers.values()), period=period, interval="1d", auto_adjust=True, progress=False)
    
    if "Close" in data.columns.get_level_values(0):
        prices = data["Close"].copy()
    else:
        prices = data.copy()
        
    rename_map = {v: k for k, v in tickers.items()}
    prices = prices.rename(columns=rename_map)
    prices = prices.ffill().dropna()
    
    returns = compute_log_returns(prices)
    return prices, returns


def get_spot_prices_inr() -> dict:
    """
    Fetch live spot prices for Gold and Silver from global futures, converted to INR.
    Returns per gram prices.
    """
    try:
        data = yf.download(["GC=F", "SI=F", "INR=X"], period="5d", interval="1d", progress=False)
        if "Close" in data.columns.get_level_values(0):
            close_prices = data["Close"].ffill().iloc[-1]
        else:
            close_prices = data.ffill().iloc[-1]
            
        gold_usd_oz = close_prices.get("GC=F", 2000.0)
        silver_usd_oz = close_prices.get("SI=F", 25.0)
        usd_inr = close_prices.get("INR=X", 83.0)
        
        # 1 troy oz = 31.1034768 grams
        gold_per_gram_inr = (gold_usd_oz / 31.1034768) * usd_inr
        silver_per_gram_inr = (silver_usd_oz / 31.1034768) * usd_inr
        
        return {
            "gold_per_gram_inr": float(gold_per_gram_inr),
            "silver_per_gram_inr": float(silver_per_gram_inr),
            "usd_inr": float(usd_inr)
        }
    except Exception:
        # Robust fallback if Yahoo Finance fails
        return {
            "gold_per_gram_inr": 6500.0,
            "silver_per_gram_inr": 75.0,
            "usd_inr": 83.0
        }

# ─────────────────────────────────────────────────────────────────────
# Return Computation
# ─────────────────────────────────────────────────────────────────────

def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute logarithmic returns from price series.

    ┌─────────────────────────────────────────────────────────────────┐
    │  Log Return Definition:                                         │
    │                                                                 │
    │  r(t) = ln(P(t) / P(t-1))                                     │
    │                                                                 │
    │  Properties:                                                    │
    │  • Time-additive: r(0,T) = Σ r(t-1, t)                        │
    │  • Approximately equal to simple returns for small Δt           │
    │  • Ensures prices remain strictly positive                      │
    │  • Enables use of multivariate normal distribution              │
    └─────────────────────────────────────────────────────────────────┘
    """
    # Prevent ln(0) = -inf by replacing exactly 0.0 with NaN
    cleaned_prices = prices.replace(0.0, np.nan).dropna(axis=1, how='all')
    log_returns = np.log(cleaned_prices / cleaned_prices.shift(1)).dropna()
    return log_returns


def estimate_correlation_matrix(log_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate Pearson correlation matrix from log returns.

    ┌─────────────────────────────────────────────────────────────────┐
    │  ρ(i,j) = Cov(rᵢ, rⱼ) / (σᵢ · σⱼ)                           │
    │  • ρ ∈ [-1, 1],  ρ(i,i) = 1,  symmetric                      │
    │  • Used as edge weights in the correlation graph                │
    └─────────────────────────────────────────────────────────────────┘
    """
    return log_returns.corr()


def estimate_covariance_matrix(log_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate sample covariance matrix from log returns.

    ┌─────────────────────────────────────────────────────────────────┐
    │  Σ = (1 / (n-1)) · Rᶜᵀ · Rᶜ                                  │
    │  where Rᶜ = R - μ̄  (centered return matrix)                    │
    │  • Symmetric positive semi-definite (PSD)                       │
    │  • Required for portfolio variance: σ²_p = wᵀΣw               │
    └─────────────────────────────────────────────────────────────────┘
    """
    return log_returns.cov()


def get_asset_std_devs(log_returns: pd.DataFrame) -> np.ndarray:
    """
    Extract per-asset standard deviations from log returns.

    Used for diversification ratio computation.
    """
    return log_returns.std().values


# ─────────────────────────────────────────────────────────────────────
# Main Pipeline
# ─────────────────────────────────────────────────────────────────────

def generate_full_dataset(
    tickers: List[str],
    period: str = "1y",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, List[str]]:
    """
    Full pipeline: fetch live data → log returns → correlation → covariance.

    This function maintains the same OUTPUT STRUCTURE as the old
    synthetic version, so graph_module.py and risk_engine.py work
    without any changes.

    Returns
    -------
    tuple of (prices, log_returns, correlation_matrix, covariance_matrix, std_devs, invalid_tickers)
        prices: pd.DataFrame of adjusted close prices
        log_returns: pd.DataFrame of daily log returns
        correlation_matrix: pd.DataFrame (n×n)
        covariance_matrix: pd.DataFrame (n×n)
        std_devs: np.ndarray of per-asset volatilities
        invalid_tickers: list of tickers that failed to download
    """
    prices, invalid_tickers = fetch_live_prices(tickers, period)
    log_returns = compute_log_returns(prices)
    corr = estimate_correlation_matrix(log_returns)
    cov = estimate_covariance_matrix(log_returns)
    std_devs = get_asset_std_devs(log_returns)

    return prices, log_returns, corr, cov, std_devs, invalid_tickers
