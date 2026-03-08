"""
Fixed Effects Panel Model.

Implements: y_it = α_i + β'_FE × x_it + ε_it

The panel FE estimates serve as the Bayesian prior for the country-specific
model (see bayesian_model.py).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import PANEL_CURRENCIES, REGRESSOR_NAMES

logger = logging.getLogger(__name__)


def estimate_panel_fe(
    panel: pd.DataFrame,
    regressors: list[str] | None = None,
    currencies: list[str] | None = None,
) -> dict:
    """Estimate Fixed Effects panel model via within-estimator (OLS on demeaned data).

    Parameters
    ----------
    panel
        Long-format DataFrame with columns: [date, ccy, yield_10y, <regressors>].
    regressors
        Regressor column names. Defaults to ``REGRESSOR_NAMES``.
    currencies
        Currencies to include. Defaults to ``PANEL_CURRENCIES`` (ex-TRY).

    Returns
    -------
    dict with:
        ``"beta"``         — pd.Series of FE coefficient estimates
        ``"beta_cov"``     — pd.DataFrame covariance matrix of beta (Σ_FE)
        ``"alpha"``        — pd.Series of country fixed effects (α_i)
        ``"residuals"``    — pd.Series of residuals
        ``"r_squared"``    — float, R² of the panel model
        ``"n_obs"``        — int
        ``"n_countries"``  — int
        ``"panel_data"``   — the input panel filtered and cleaned
    """
    regressors = regressors or REGRESSOR_NAMES
    currencies = currencies or PANEL_CURRENCIES

    # Filter and clean
    df = panel[panel["ccy"].isin(currencies)].copy()
    cols_needed = ["date", "ccy", "yield_10y"] + regressors
    df = df[cols_needed].dropna()

    if df.empty:
        raise ValueError("No data after filtering for panel estimation")

    n_obs = len(df)
    n_countries = df["ccy"].nunique()
    k = len(regressors)

    logger.info(
        "Panel FE: %d obs, %d countries, %d regressors",
        n_obs, n_countries, k,
    )

    # ── Within Transformation (demean by entity) ─────────────────────────
    y = df["yield_10y"].values
    X = df[regressors].values

    # Group means
    groups = df["ccy"].values
    unique_groups = np.unique(groups)
    group_idx = {g: np.where(groups == g)[0] for g in unique_groups}

    y_demean = y.copy()
    X_demean = X.copy()
    group_means_y = {}
    group_means_X = {}

    for g, idx in group_idx.items():
        my = y[idx].mean()
        mX = X[idx].mean(axis=0)
        y_demean[idx] -= my
        X_demean[idx] -= mX
        group_means_y[g] = my
        group_means_X[g] = mX

    # ── OLS on demeaned data ─────────────────────────────────────────────
    XtX = X_demean.T @ X_demean
    XtX_inv = np.linalg.inv(XtX)
    beta = XtX_inv @ (X_demean.T @ y_demean)

    # Residuals and variance
    residuals = y_demean - X_demean @ beta
    dof = n_obs - n_countries - k
    sigma2 = (residuals @ residuals) / dof
    beta_cov = sigma2 * XtX_inv

    # R² (within)
    ss_res = residuals @ residuals
    ss_tot = y_demean @ y_demean
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    # Fixed effects (α_i = ȳ_i - β' × X̄_i)
    alpha = {}
    for g in unique_groups:
        alpha[g] = group_means_y[g] - group_means_X[g] @ beta

    # p-values
    se = np.sqrt(np.diag(beta_cov))
    t_stats = beta / se
    from scipy.stats import t as t_dist
    p_values = 2 * (1 - t_dist.cdf(np.abs(t_stats), dof))

    # Package results
    beta_series = pd.Series(beta, index=regressors, name="beta_FE")
    beta_cov_df = pd.DataFrame(beta_cov, index=regressors, columns=regressors)
    alpha_series = pd.Series(alpha, name="alpha_FE")

    # Full residuals in panel format
    df = df.copy()
    df["fitted"] = np.nan
    df["residual"] = np.nan
    for g, idx in group_idx.items():
        fitted_g = alpha[g] + X[idx] @ beta
        df.iloc[idx, df.columns.get_loc("fitted")] = fitted_g
        df.iloc[idx, df.columns.get_loc("residual")] = y[idx] - fitted_g

    return {
        "beta": beta_series,
        "beta_cov": beta_cov_df,
        "alpha": alpha_series,
        "se": pd.Series(se, index=regressors, name="se"),
        "t_stats": pd.Series(t_stats, index=regressors, name="t_stat"),
        "p_values": pd.Series(p_values, index=regressors, name="p_value"),
        "r_squared": round(r_squared, 4),
        "sigma2": sigma2,
        "n_obs": n_obs,
        "n_countries": n_countries,
        "dof": dof,
        "panel_data": df,
    }
