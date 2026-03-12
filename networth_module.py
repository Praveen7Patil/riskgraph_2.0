"""
╔══════════════════════════════════════════════════════════════════════╗
║  RiskGraph 2.0 — Net Worth Calculator                              ║
║  Physical Asset & Equity Portfolio Valuation in Indian Context      ║
║                                                                     ║
║  Author: RiskGraph Research Team                                    ║
║  License: MIT                                                       ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import pandas as pd
from typing import Dict, Any

from data_module import get_spot_prices_inr


def compute_physical_gold_value(weight_grams: float, purity: str) -> float:
    """
    Compute live INR value of physical gold holdings.
    
    Parameters
    ----------
    weight_grams : float
        Total weight in grams.
    purity : str
        Purity tier (24K, 22K, 18K).
    
    Returns
    -------
    float
        Total value in INR.
    """
    spots = get_spot_prices_inr()
    live_price_24k = spots["gold_per_gram_inr"]
    
    purity_factors = {"24K": 1.0, "22K": 22/24, "18K": 18/24}
    factor = purity_factors.get(purity, 1.0)
    
    return float(weight_grams * live_price_24k * factor)


def compute_physical_silver_value(weight_grams: float) -> float:
    """
    Compute live INR value of physical silver holdings.
    """
    spots = get_spot_prices_inr()
    return float(weight_grams * spots["silver_per_gram_inr"])


def compute_net_worth(
    assets: Dict[str, float],
    liabilities: Dict[str, float]
) -> Dict[str, Any]:
    """
    Compute Total Assets, Total Liabilities, and Net Worth.
    
    Returns a dictionary with summarized values.
    """
    total_assets = sum(v for v in assets.values() if v > 0)
    total_liabilities = sum(v for v in liabilities.values() if v > 0)
    
    net_worth = total_assets - total_liabilities
    
    return {
        "total_assets": total_assets,
        "total_liabilities": total_liabilities,
        "net_worth": net_worth,
        "asset_breakdown": assets,
        "liability_breakdown": liabilities
    }
