"""
Country-Specific OLS Model.

Estimates: y_it = α_i + β'_OLS,i × x_it + ε_it

for each country individually.  The OLS estimates and covariance matrices
are used as the likelihood in the Bayesian combination with the panel prior.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

from src.config import REGRESSOR_NAMES

logger = logging.getLogger(__name__)


def estimate_country_ols(
    panel: pd.DataFrame,
    ccy: str,
    regressors: list[str] | None = None,
) -> dict:
    """OLS regression for a single country.

    Parameters
    ----------
    panel
        Long-format panel DataFrame.
    ccy
        Currency code (e.g. ``"BRL"``).
    regressors
        Regressor column names.

    Returns
    -------
    dict with:
        ``"beta"``       — np.ndarray of coefficients (including intercept at [0])
        ``"beta_cov"``   — np.ndarray covariance matrix
        ``"alpha"``      — float intercept
        ``"betas_only"`` — np.ndarray (excluding intercept)
        ``"cov_betas"``  — np.ndarray covariance of betas only (Σ_OLS,i)
        ``"residuals"``  — np.ndarray
        ``"fitted"``     — np.ndarray
        ``"r_squared"``  — float
        ``"n_obs"``      — int
        ``"se"``         — np.ndarray standard errors
        ``"p_values"``   — np.ndarray
    """
    regressors = regressors or REGRESSOR_NAMES

    df = panel[panel["ccy"] == ccy].copy()
    cols = ["yield_10y"] + regressors
    df = df[cols].dropna()

    if len(df) < len(regressors) + 2:
        logger.warning(
            "%s: too few observations (%d) for OLS", ccy, len(df)
        )
        return _empty_result(ccy, regressors)

    y = df["yield_10y"].values
    X_raw = df[regressors].values
    n, k = X_raw.shape

    # Add intercept
    X = np.column_stack([np.ones(n), X_raw])
    k_full = k + 1

    # OLS
    XtX = X.T @ X
    try:
        XtX_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        logger.warning("%s: singular matrix in OLS", ccy)
        return _empty_result(ccy, regressors)

    beta_full = XtX_inv @ (X.T @ y)
    fitted = X @ beta_full
    residuals = y - fitted

    dof = n - k_full
    sigma2 = (residuals @ residuals) / dof if dof > 0 else np.nan
    beta_cov_full = sigma2 * XtX_inv

    # R²
    ss_res = residuals @ residuals
    ss_tot = ((y - y.mean()) ** 2).sum()
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    # Standard errors and p-values
    se = np.sqrt(np.diag(beta_cov_full))
    t_stats = beta_full / se
    p_values = 2 * (1 - t_dist.cdf(np.abs(t_stats), max(dof, 1)))

    # Extract betas (without intercept) and their covariance
    alpha = beta_full[0]
    betas_only = beta_full[1:]
    cov_betas = beta_cov_full[1:, 1:]

    return {
        "ccy": ccy,
        "beta_full": beta_full,
        "beta_cov_full": beta_cov_full,
        "alpha": alpha,
        "betas_only": betas_only,
        "cov_betas": cov_betas,         # Σ_OLS,i (for Bayesian)
        "residuals": residuals,
        "fitted": fitted,
        "r_squared": round(r_squared, 4),
        "sigma2": sigma2,
        "n_obs": n,
        "dof": dof,
        "se": se,
        "t_stats": t_stats,
        "p_values": p_values,
        "regressors": regressors,
        "dates": df.index if hasattr(df, "index") else None,
    }


def estimate_all_countries_ols(
    panel: pd.DataFrame,
    currencies: list[str] | None = None,
    regressors: list[str] | None = None,
) -> dict[str, dict]:
    """Run country-specific OLS for all currencies.

    Returns dict[ccy] → OLS result dict.
    """
    from src.config import CCY_LIST

    currencies = currencies or CCY_LIST
    regressors = regressors or REGRESSOR_NAMES

    results: dict[str, dict] = {}
    for ccy in currencies:
        if ccy not in panel["ccy"].unique():
            continue
        results[ccy] = estimate_country_ols(panel, ccy, regressors)

    logger.info("OLS estimated for %d countries", len(results))
    return results


def _empty_result(ccy: str, regressors: list[str]) -> dict:
    k = len(regressors)
    return {
        "ccy": ccy,
        "beta_full": np.full(k + 1, np.nan),
        "beta_cov_full": np.full((k + 1, k + 1), np.nan),
        "alpha": np.nan,
        "betas_only": np.full(k, np.nan),
        "cov_betas": np.full((k, k), np.nan),
        "residuals": np.array([]),
        "fitted": np.array([]),
        "r_squared": np.nan,
        "sigma2": np.nan,
        "n_obs": 0,
        "dof": 0,
        "se": np.full(k + 1, np.nan),
        "t_stats": np.full(k + 1, np.nan),
        "p_values": np.full(k + 1, np.nan),
        "regressors": regressors,
        "dates": None,
    }
