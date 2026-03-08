"""
GBI-EM Extension (Section 5 of the paper).

Applies the same Bayesian framework to model:
  1. Country-specific GBI-EM yields (different maturities per country)
  2. Aggregate GBI-EM index yield via bottom-up weighted aggregation
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.config import CCY_LIST, GBIEM_MATURITIES, REGRESSOR_NAMES

logger = logging.getLogger(__name__)


def build_gbiem_panel(
    gbiem_yields: pd.DataFrame,
    ust_real: pd.Series,
    fundamentals: dict[str, pd.DataFrame],
    model_type: str = "expectations",
) -> pd.DataFrame:
    """Build a panel for GBI-EM yields (same structure as 10y panel).

    Uses each country's GBI-EM maturity yield as the dependent variable
    instead of the standard 10y yield.
    """
    from data.data_loader import DataLoader

    # Reuse the panel builder logic but with GBI-EM yields
    rows: list[pd.DataFrame] = []

    for ccy in gbiem_yields.columns:
        if ccy not in CCY_LIST:
            continue

        df = pd.DataFrame(index=gbiem_yields.index)
        df["date"] = df.index
        df["ccy"] = ccy
        df["yield_10y"] = gbiem_yields[ccy]  # named yield_10y for compatibility
        df["maturity"] = GBIEM_MATURITIES.get(ccy, 10.0)

        # UST real rate
        df["ust_10y_real"] = ust_real.reindex(df.index, method="ffill")

        # Fundamentals (same mapping as 10y model)
        var_map = {
            "expectations": {
                "policy_rate": "policy_rate_exp",
                "gdp_growth": "gdp_growth_exp",
                "current_account": "current_account_exp",
                "budget_balance": "budget_balance_exp",
                "govt_debt": "govt_debt",
            },
            "realized": {
                "policy_rate": "policy_rate",
                "gdp_growth": "gdp_growth",
                "current_account": "current_account",
                "budget_balance": "budget_balance",
                "govt_debt": "govt_debt",
            },
        }
        mapping = var_map.get(model_type, var_map["expectations"])

        for reg_name, data_key in mapping.items():
            if data_key in fundamentals and ccy in fundamentals[data_key].columns:
                df[reg_name] = fundamentals[data_key][ccy].reindex(
                    df.index, method="ffill"
                )
            else:
                df[reg_name] = float("nan")

        rows.append(df)

    if not rows:
        return pd.DataFrame()

    panel = pd.concat(rows, ignore_index=True)
    return panel.dropna(subset=["yield_10y"]).reset_index(drop=True)


def aggregate_gbiem_index(
    country_fair_values: dict[str, dict],
    weights: pd.DataFrame,
    date: Optional[pd.Timestamp] = None,
) -> dict:
    """Aggregate country-wise fair values to a GBI-EM index yield estimate.

    Parameters
    ----------
    country_fair_values
        Output of simulate_confidence_intervals (for GBI-EM yields).
    weights
        GBI-EM index weights DataFrame (month-end, CCY columns).
    date
        Date for which to compute the aggregate.
        If None, uses the last available date.

    Returns
    -------
    dict with:
        ``"index_fair_value"`` — weighted average fair value yield
        ``"index_actual"``     — weighted average actual yield
        ``"index_dev_bp"``     — deviation in bp
        ``"country_contributions"`` — dict[ccy] → contribution details
    """
    if date is None:
        date = weights.index[-1]

    # Get weights for this date
    if date in weights.index:
        w = weights.loc[date]
    else:
        # Nearest available
        w = weights.iloc[-1]

    # Normalise weights to sum to 1
    available = [ccy for ccy in country_fair_values if ccy in w.index]
    w_subset = w[available]
    w_norm = w_subset / w_subset.sum()

    # Weighted aggregation
    index_fv = 0.0
    index_actual = 0.0
    contributions: dict[str, dict] = {}

    for ccy in available:
        fv = country_fair_values[ccy]
        wt = w_norm[ccy]
        index_fv += wt * fv["fair_value"]
        index_actual += wt * fv["actual"]
        contributions[ccy] = {
            "weight": round(wt, 4),
            "fair_value": fv["fair_value"],
            "actual": fv["actual"],
            "dev_bp": fv["dev_bp"],
            "z_score": fv["z_score"],
        }

    return {
        "index_fair_value": round(index_fv, 2),
        "index_actual": round(index_actual, 2),
        "index_dev_bp": round((index_actual - index_fv) * 100, 0),
        "country_contributions": contributions,
    }


def build_gbiem_historical_fit(
    country_fitted: dict[str, pd.DataFrame],
    weights: pd.DataFrame,
) -> pd.DataFrame:
    """Build historical GBI-EM index yield vs fitted (Figure 6/20).

    Returns DataFrame with columns: [date, actual, fitted].
    """
    dates = sorted(weights.index)
    rows: list[dict] = []

    for dt in dates:
        if dt in weights.index:
            w = weights.loc[dt]
        else:
            continue

        actual_sum = 0.0
        fitted_sum = 0.0
        w_total = 0.0

        for ccy, df in country_fitted.items():
            if ccy not in w.index:
                continue
            ccy_data = df[df["date"] == dt]
            if ccy_data.empty:
                # Try nearest month
                ccy_data = df[df["date"] <= dt]
                if ccy_data.empty:
                    continue
                ccy_data = ccy_data.iloc[[-1]]

            wt = w[ccy]
            actual_sum += wt * ccy_data["yield_10y"].iloc[0]
            fitted_sum += wt * ccy_data["fitted"].iloc[0]
            w_total += wt

        if w_total > 0:
            rows.append({
                "date": dt,
                "actual": actual_sum / w_total,
                "fitted": fitted_sum / w_total,
            })

    return pd.DataFrame(rows)
