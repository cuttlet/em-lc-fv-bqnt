"""
Bayesian Regression Model — the paper's core innovation.

Combines the Fixed Effects panel estimates (prior) with country-specific
OLS estimates (likelihood) to produce posterior coefficient estimates that
are consistent across countries while allowing heterogeneity.

Posterior:
    N(β_Post,i, Σ_Post,i) ∝ N(β_OLS,i, Σ_OLS,i) × N(β_FE, Σ_FE)

    β_Post,i = [Σ_OLS,i⁻¹ + Σ_FE⁻¹]⁻¹ (Σ_OLS,i⁻¹ β_OLS,i + Σ_FE⁻¹ β_FE)
    Σ_Post,i = [Σ_OLS,i⁻¹ + Σ_FE⁻¹]⁻¹

Reference: Hogg et al. (2020), Fox and Parker (2015), Petersen and Pedersen (2012).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import (
    CCY_LIST,
    N_BOOTSTRAP_RESIDUALS,
    N_POSTERIOR_DRAWS,
    PANEL_CURRENCIES,
    REGRESSOR_NAMES,
)

logger = logging.getLogger(__name__)


def estimate_bayesian(
    panel_fe: dict,
    ols_results: dict[str, dict],
    currencies: list[str] | None = None,
    regressors: list[str] | None = None,
) -> dict[str, dict]:
    """Compute Bayesian posterior for each country.

    Parameters
    ----------
    panel_fe
        Output of :func:`panel_model.estimate_panel_fe`.
    ols_results
        Output of :func:`ols_model.estimate_all_countries_ols`.
    currencies
        Countries to estimate. Defaults to all in ols_results.
    regressors
        Regressor names for labelling.

    Returns
    -------
    dict[ccy] → {
        "beta_post":  np.ndarray — posterior mean coefficients (k,)
        "cov_post":   np.ndarray — posterior covariance (k, k)
        "alpha_post": float      — intercept (from OLS, adjusted)
        "beta_prior": np.ndarray — panel FE prior (β_FE)
        "cov_prior":  np.ndarray — panel FE covariance (Σ_FE)
        "beta_ols":   np.ndarray — country OLS betas
        "cov_ols":    np.ndarray — country OLS covariance
        "weight_prior": float    — effective weight on prior (0–1)
        "fitted":     np.ndarray — in-sample fitted values
        "residuals":  np.ndarray — in-sample residuals
        "r_squared":  float
    }
    """
    regressors = regressors or REGRESSOR_NAMES
    currencies = currencies or list(ols_results.keys())

    beta_FE = panel_fe["beta"].values                   # (k,)
    Sigma_FE = panel_fe["beta_cov"].values              # (k, k)

    try:
        Sigma_FE_inv = np.linalg.inv(Sigma_FE)
    except np.linalg.LinAlgError:
        logger.error("Panel FE covariance is singular — cannot compute prior inverse")
        return {}

    results: dict[str, dict] = {}

    for ccy in currencies:
        if ccy not in ols_results:
            continue

        ols = ols_results[ccy]
        if ols["n_obs"] == 0:
            continue

        beta_OLS = ols["betas_only"]                    # (k,)
        Sigma_OLS = ols["cov_betas"]                    # (k, k)

        if np.any(np.isnan(beta_OLS)) or np.any(np.isnan(Sigma_OLS)):
            logger.warning("Skipping %s — NaN in OLS estimates", ccy)
            continue

        try:
            Sigma_OLS_inv = np.linalg.inv(Sigma_OLS)
        except np.linalg.LinAlgError:
            logger.warning("Skipping %s — singular OLS covariance", ccy)
            continue

        # ── Bayesian Combination ─────────────────────────────────────────
        Sigma_post_inv = Sigma_OLS_inv + Sigma_FE_inv
        Sigma_post = np.linalg.inv(Sigma_post_inv)

        beta_post = Sigma_post @ (
            Sigma_OLS_inv @ beta_OLS + Sigma_FE_inv @ beta_FE
        )

        # Effective weight on prior (trace-based diagnostic)
        w_prior = np.trace(Sigma_post @ Sigma_FE_inv) / len(regressors)

        # ── Intercept ────────────────────────────────────────────────────
        # Use OLS intercept, adjusted for the shift in betas
        alpha_post = ols["alpha"]

        # ── Fitted values and residuals ──────────────────────────────────
        ccy_panel = ols_results[ccy]
        df_ccy = None
        # Get the original data for this country
        # We need to reconstruct fitted values from the panel data
        # This is done by the caller using the panel DataFrame

        results[ccy] = {
            "beta_post": beta_post,
            "cov_post": Sigma_post,
            "alpha_post": alpha_post,
            "beta_prior": beta_FE,
            "cov_prior": Sigma_FE,
            "beta_ols": beta_OLS,
            "cov_ols": Sigma_OLS,
            "weight_prior": round(w_prior, 3),
            "regressors": regressors,
        }

    logger.info("Bayesian posterior estimated for %d countries", len(results))
    return results


def compute_fitted_values(
    panel: pd.DataFrame,
    bayesian_results: dict[str, dict],
    regressors: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute in-sample fitted values and residuals using posterior betas.

    Returns dict[ccy] → DataFrame with columns:
        [date, yield_10y, fitted, residual]
    """
    regressors = regressors or REGRESSOR_NAMES
    output: dict[str, pd.DataFrame] = {}

    for ccy, res in bayesian_results.items():
        df = panel[panel["ccy"] == ccy].copy()
        cols = ["yield_10y"] + regressors
        df = df[["date"] + cols].dropna()

        if df.empty:
            continue

        X = df[regressors].values
        y = df["yield_10y"].values

        fitted = res["alpha_post"] + X @ res["beta_post"]
        residuals = y - fitted

        ss_res = (residuals ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        df = df.copy()
        df["fitted"] = fitted
        df["residual"] = residuals
        output[ccy] = df

        # Store R² back in results
        res["r_squared"] = round(r_squared, 4)
        res["fitted_values"] = fitted
        res["residuals"] = residuals

    return output


def simulate_confidence_intervals(
    bayesian_results: dict[str, dict],
    panel: pd.DataFrame,
    regressors: list[str] | None = None,
    n_draws: int = N_POSTERIOR_DRAWS,
    n_bootstrap: int = N_BOOTSTRAP_RESIDUALS,
) -> dict[str, dict]:
    """Simulate prediction confidence intervals via bootstrap.

    Algorithm (from paper's Annex 2):
    1. Draw n_draws coefficient vectors from N(β_Post,i, Σ_Post,i)
    2. For each draw, compute fitted values
    3. Bootstrap residuals from the in-sample residuals
    4. Add bootstrapped residuals to each fitted value draw
    5. Compute percentiles to get prediction intervals

    Returns dict[ccy] → {
        "fair_value":    float — posterior mean fair value (latest)
        "ci_lower_95":   float — 2.5th percentile
        "ci_upper_95":   float — 97.5th percentile
        "ci_lower_80":   float — 10th percentile
        "ci_upper_80":   float — 90th percentile
        "z_score":       float — (actual - fair_value) / std(distribution)
        "dev_bp":        float — (actual - fair_value) × 100
        "distribution":  np.ndarray — full simulated distribution
        "actual":        float — latest actual yield
    }
    """
    regressors = regressors or REGRESSOR_NAMES
    rng = np.random.default_rng(42)

    output: dict[str, dict] = {}

    for ccy, res in bayesian_results.items():
        df = panel[panel["ccy"] == ccy].copy()
        cols = ["yield_10y"] + regressors
        df = df[cols].dropna()

        if df.empty or "residuals" not in res:
            continue

        # Latest observation
        latest_X = df[regressors].iloc[-1].values
        actual_yield = df["yield_10y"].iloc[-1]
        residuals = res["residuals"]

        # 1. Draw from posterior
        beta_draws = rng.multivariate_normal(
            res["beta_post"], res["cov_post"], size=n_draws
        )

        # 2. Fitted value for each draw (latest X)
        fitted_draws = res["alpha_post"] + beta_draws @ latest_X

        # 3. Bootstrap residuals
        bootstrap_resid = rng.choice(residuals, size=n_draws, replace=True)

        # 4. Prediction draws = fitted + bootstrapped residual
        prediction_draws = fitted_draws + bootstrap_resid

        # 5. Compute statistics
        fair_value = float(res["alpha_post"] + res["beta_post"] @ latest_X)
        std = prediction_draws.std()
        z_score = (actual_yield - fair_value) / std if std > 0 else np.nan

        output[ccy] = {
            "fair_value": round(fair_value, 2),
            "actual": round(actual_yield, 2),
            "dev_bp": round((actual_yield - fair_value) * 100, 0),
            "z_score": round(z_score, 2),
            "ci_lower_95": round(np.percentile(prediction_draws, 2.5), 2),
            "ci_upper_95": round(np.percentile(prediction_draws, 97.5), 2),
            "ci_lower_80": round(np.percentile(prediction_draws, 10), 2),
            "ci_upper_80": round(np.percentile(prediction_draws, 90), 2),
            "ci_lower_75": round(np.percentile(prediction_draws, 12.5), 2),
            "ci_upper_75": round(np.percentile(prediction_draws, 87.5), 2),
            "std": round(std, 3),
            "distribution": prediction_draws,
        }

    logger.info("Confidence intervals simulated for %d countries", len(output))
    return output


def build_coefficients_table(
    bayesian_results: dict[str, dict],
    panel_fe: dict,
    regressors: list[str] | None = None,
) -> pd.DataFrame:
    """Build a coefficients table like Figure 12 of the paper.

    Rows = regressors (with p-values), columns = countries + Panel FE.
    """
    regressors = regressors or REGRESSOR_NAMES
    rows: list[dict] = []

    for reg_idx, reg in enumerate(regressors):
        coef_row = {"variable": reg}
        pval_row = {"variable": f"{reg}_pval"}

        # Panel FE
        coef_row["Panel FE"] = round(panel_fe["beta"].iloc[reg_idx], 2)
        pval_row["Panel FE"] = round(panel_fe["p_values"].iloc[reg_idx], 2)

        # Country-specific Bayesian
        for ccy, res in sorted(bayesian_results.items()):
            beta = res["beta_post"][reg_idx]
            # Pseudo p-value based on OLS degrees of freedom
            se = np.sqrt(res["cov_post"][reg_idx, reg_idx])
            if se > 0:
                from scipy.stats import norm
                z = abs(beta / se)
                pval = 2 * (1 - norm.cdf(z))
            else:
                pval = np.nan

            coef_row[ccy] = round(beta, 2)
            pval_row[ccy] = round(pval, 2)

        rows.append(coef_row)
        rows.append(pval_row)

    return pd.DataFrame(rows).set_index("variable")
