"""
Backtesting engine for the fair value trading strategy.

Strategy (from Section 4 of the paper):
  - Open: when 10y yield is outside 95% CI of Bayesian fair value
  - Close: when yield returns within 80% CI (10th/90th percentile)
  - Position: +1 (long duration) when yield significantly above FV,
              −1 (short duration) when significantly below FV
  - Monthly return: P_c,t × Δi_c,t  (position × bp change in yield)

The backtest re-estimates the model monthly from mid-2016 using only
data available at each point in time (no look-ahead).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.config import (
    BACKTEST_START,
    CLOSE_CI_LEVELS,
    CLOSE_CI_PERCENTILE,
    OPEN_CI_LEVEL,
    PANEL_CURRENCIES,
    REGRESSOR_NAMES,
)

logger = logging.getLogger(__name__)


def run_backtest(
    panel: pd.DataFrame,
    open_ci: float = OPEN_CI_LEVEL,
    close_ci: float = CLOSE_CI_PERCENTILE,
    backtest_start: str = BACKTEST_START,
    currencies: list[str] | None = None,
    regressors: list[str] | None = None,
) -> dict:
    """Run the full rolling backtest.

    At each month:
      1. Estimate panel FE + OLS + Bayesian model on data up to that month
      2. Simulate confidence intervals
      3. Determine positions based on CI rules
      4. Compute monthly return = position × yield change (bp)

    Parameters
    ----------
    panel
        Long-format panel from DataLoader.
    open_ci
        Confidence level for opening trades (default 0.95 → 2.5/97.5%).
    close_ci
        CI percentile for closing trades (default 0.80 → 10/90%).
    backtest_start
        First month to trade.
    currencies
        Currencies to backtest. Defaults to PANEL_CURRENCIES.
    regressors
        Regressor column names.

    Returns
    -------
    dict with:
        ``"monthly_returns"`` — DataFrame: date × ccy, monthly returns (bp)
        ``"positions"``       — DataFrame: date × ccy, positions (+1/0/−1)
        ``"strategy_return"`` — Series: equal-weight strategy monthly return
        ``"cum_index"``       — Series: cumulative return index (base 100)
        ``"per_country"``     — dict[ccy] → per-country performance metrics
        ``"strategy_metrics"``— dict of overall strategy metrics
        ``"trade_log"``       — DataFrame: trade-level details
    """
    from src.panel_model import estimate_panel_fe
    from src.ols_model import estimate_all_countries_ols
    from src.bayesian_model import (
        estimate_bayesian,
        compute_fitted_values,
        simulate_confidence_intervals,
    )

    currencies = currencies or PANEL_CURRENCIES
    regressors = regressors or REGRESSOR_NAMES

    # Get unique months
    panel["date"] = pd.to_datetime(panel["date"])
    all_months = sorted(panel["date"].unique())
    bt_months = [m for m in all_months if m >= pd.Timestamp(backtest_start)]

    if len(bt_months) < 2:
        raise ValueError(f"Not enough months after {backtest_start}")

    # Position tracker
    positions: dict[str, int] = {ccy: 0 for ccy in currencies}
    results_rows: list[dict] = []
    trade_log: list[dict] = []

    open_lo = (1 - open_ci) / 2 * 100       # 2.5 for 95% CI
    open_hi = (1 + open_ci) / 2 * 100       # 97.5 for 95% CI
    close_lo = (1 - close_ci) / 2 * 100     # 10 for 80% CI
    close_hi = (1 + close_ci) / 2 * 100     # 90 for 80% CI

    for i, month in enumerate(bt_months):
        # Data available up to this month
        train = panel[panel["date"] <= month]

        # Skip if not enough data
        if len(train) < 100:
            continue

        # ── Estimate model ───────────────────────────────────────────────
        try:
            fe = estimate_panel_fe(train, regressors, currencies)
            ols = estimate_all_countries_ols(train, currencies, regressors)
            bayes = estimate_bayesian(fe, ols, currencies, regressors)
            fitted = compute_fitted_values(train, bayes, regressors)
            ci = simulate_confidence_intervals(
                bayes, train, regressors,
                n_draws=5_000,           # fewer draws for speed in backtest
                n_bootstrap=5_000,
            )
        except Exception as exc:
            logger.debug("Month %s estimation failed: %s", month, exc)
            continue

        # ── Signal generation and PnL ────────────────────────────────────
        for ccy in currencies:
            if ccy not in ci:
                continue

            info = ci[ccy]
            actual = info["actual"]
            dist = info["distribution"]

            # CI bounds from distribution
            ci_open_lo = np.percentile(dist, open_lo)
            ci_open_hi = np.percentile(dist, open_hi)
            ci_close_lo = np.percentile(dist, close_lo)
            ci_close_hi = np.percentile(dist, close_hi)

            prev_pos = positions[ccy]

            # Open trades
            if prev_pos == 0:
                if actual > ci_open_hi:
                    # Yield significantly above FV → long duration (expect yield to fall)
                    positions[ccy] = 1
                    trade_log.append({
                        "date": month, "ccy": ccy, "action": "open_long",
                        "yield": actual, "fair_value": info["fair_value"],
                    })
                elif actual < ci_open_lo:
                    # Yield significantly below FV → short duration (expect yield to rise)
                    positions[ccy] = -1
                    trade_log.append({
                        "date": month, "ccy": ccy, "action": "open_short",
                        "yield": actual, "fair_value": info["fair_value"],
                    })

            # Close trades
            elif prev_pos != 0:
                if ci_close_lo <= actual <= ci_close_hi:
                    trade_log.append({
                        "date": month, "ccy": ccy, "action": "close",
                        "yield": actual, "fair_value": info["fair_value"],
                    })
                    positions[ccy] = 0

            # Monthly return = position × yield change (in bp)
            if i > 0:
                prev_month = bt_months[i - 1]
                prev_data = panel[
                    (panel["date"] == prev_month) & (panel["ccy"] == ccy)
                ]
                if not prev_data.empty:
                    prev_yield = prev_data["yield_10y"].iloc[0]
                    delta_yield_bp = (actual - prev_yield) * 100
                    # Long duration profits when yields fall
                    monthly_ret = prev_pos * (-delta_yield_bp)
                else:
                    monthly_ret = 0.0

                results_rows.append({
                    "date": month,
                    "ccy": ccy,
                    "position": prev_pos,
                    "yield": actual,
                    "fair_value": info["fair_value"],
                    "return_bp": monthly_ret,
                })

    if not results_rows:
        logger.warning("No backtest results generated")
        return _empty_backtest()

    # ── Assemble results ─────────────────────────────────────────────────
    results_df = pd.DataFrame(results_rows)

    # Pivot to wide format
    monthly_returns = results_df.pivot(
        index="date", columns="ccy", values="return_bp"
    )
    positions_df = results_df.pivot(
        index="date", columns="ccy", values="position"
    )

    # Equal-weight strategy return
    active_cols = monthly_returns.columns
    strategy_return = monthly_returns[active_cols].mean(axis=1)
    strategy_return.name = "strategy_return_bp"

    # Cumulative index
    cum_index = 100 + strategy_return.cumsum() / 100
    cum_index.name = "cum_index"

    # Per-country metrics
    per_country = _compute_per_country_metrics(monthly_returns, positions_df)

    # Strategy-level metrics
    strategy_metrics = _compute_strategy_metrics(
        strategy_return, monthly_returns, positions_df
    )

    trade_log_df = pd.DataFrame(trade_log) if trade_log else pd.DataFrame()

    return {
        "monthly_returns": monthly_returns,
        "positions": positions_df,
        "strategy_return": strategy_return,
        "cum_index": cum_index,
        "per_country": per_country,
        "strategy_metrics": strategy_metrics,
        "trade_log": trade_log_df,
    }


def run_backtest_close_sensitivity(
    panel: pd.DataFrame,
    close_levels: list[float] | None = None,
    **kwargs,
) -> dict[float, dict]:
    """Run backtests with different close CI levels (Figure 16).

    Returns dict[close_ci] → backtest result.
    """
    close_levels = close_levels or CLOSE_CI_LEVELS
    results: dict[float, dict] = {}

    for cl in close_levels:
        logger.info("Backtest with close CI = %.0f%%", cl * 100)
        results[cl] = run_backtest(panel, close_ci=cl, **kwargs)

    return results


# ── Performance Metrics ──────────────────────────────────────────────────────


def _compute_per_country_metrics(
    monthly_returns: pd.DataFrame,
    positions: pd.DataFrame,
) -> dict[str, dict]:
    """Per-country backtest metrics (Figure 4/17)."""
    metrics: dict[str, dict] = {}

    for ccy in monthly_returns.columns:
        ret = monthly_returns[ccy].dropna()
        pos = positions[ccy].dropna()
        active = pos[pos != 0]

        if len(ret) < 2:
            continue

        # Only months with active position
        active_ret = ret[pos != 0]

        if len(active_ret) < 1:
            metrics[ccy] = {
                "avg_return_bp": 0, "volatility_bp": 0, "sharpe": 0,
                "n_trades": 0, "months_traded": 0,
            }
            continue

        avg_ret = active_ret.mean()
        vol = active_ret.std()
        sharpe = (avg_ret / vol * np.sqrt(12)) if vol > 0 else np.nan

        # Count trades (position changes from 0 to non-zero)
        pos_changes = pos.diff().fillna(0)
        n_trades = (pos_changes.abs() > 0).sum() // 2  # open+close = 1 trade

        metrics[ccy] = {
            "avg_return_bp": round(avg_ret, 2),
            "volatility_bp": round(vol, 2),
            "sharpe": round(sharpe, 2),
            "n_trades": int(n_trades),
            "months_traded": int((pos != 0).sum()),
        }

    return metrics


def _compute_strategy_metrics(
    strategy_return: pd.Series,
    monthly_returns: pd.DataFrame,
    positions: pd.DataFrame,
) -> dict:
    """Overall strategy metrics."""
    s = strategy_return.dropna()
    if len(s) < 2:
        return {}

    avg_ret = s.mean()
    vol = s.std()
    sharpe = (avg_ret / vol * np.sqrt(12)) if vol > 0 else np.nan

    # Total trades across all countries
    total_trades = 0
    for ccy in positions.columns:
        pos_changes = positions[ccy].diff().fillna(0).abs()
        total_trades += int((pos_changes > 0).sum()) // 2

    total_months = int((positions != 0).any(axis=1).sum())

    return {
        "avg_monthly_return_bp": round(avg_ret, 2),
        "monthly_volatility_bp": round(vol, 2),
        "sharpe": round(sharpe, 2),
        "total_trades": total_trades,
        "total_months_active": total_months,
        "n_months": len(s),
    }


def _empty_backtest() -> dict:
    return {
        "monthly_returns": pd.DataFrame(),
        "positions": pd.DataFrame(),
        "strategy_return": pd.Series(dtype=float),
        "cum_index": pd.Series(dtype=float),
        "per_country": {},
        "strategy_metrics": {},
        "trade_log": pd.DataFrame(),
    }
