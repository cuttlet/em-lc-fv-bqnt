"""
Scenario Analysis.

Replaces Bloomberg consensus forecasts with user-supplied forecasts
(e.g. JPM house views) and re-computes fair values and Z-scores.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import REGRESSOR_NAMES

logger = logging.getLogger(__name__)


def run_scenario(
    bayesian_results: dict[str, dict],
    panel: pd.DataFrame,
    scenario_overrides: dict[str, dict[str, float]],
    regressors: list[str] | None = None,
    n_draws: int = 10_000,
) -> dict[str, dict]:
    """Compute fair values under a scenario.

    Parameters
    ----------
    bayesian_results
        Output of bayesian_model.estimate_bayesian.
    panel
        The original panel (needed for residuals and current X).
    scenario_overrides
        Nested dict: ``{ccy: {regressor: new_value, ...}}``.
        Only the overridden variables are replaced; others keep their
        latest actual values.
    n_draws
        Number of posterior draws for CI simulation.

    Returns
    -------
    dict[ccy] → {
        "fair_value_base": float,
        "fair_value_scenario": float,
        "actual": float,
        "dev_bp_base": float,
        "dev_bp_scenario": float,
        "z_score_scenario": float,
        "ci_lower_95": float,
        "ci_upper_95": float,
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

        latest_X = df[regressors].iloc[-1].values.copy()
        actual = df["yield_10y"].iloc[-1]
        residuals = res["residuals"]

        # Base fair value
        fv_base = res["alpha_post"] + res["beta_post"] @ latest_X

        # Scenario: override specific variables
        scenario_X = latest_X.copy()
        overrides = scenario_overrides.get(ccy, {})
        for reg_name, new_val in overrides.items():
            if reg_name in regressors:
                idx = regressors.index(reg_name)
                scenario_X[idx] = new_val

        fv_scenario = res["alpha_post"] + res["beta_post"] @ scenario_X

        # Simulate CI under scenario
        beta_draws = rng.multivariate_normal(
            res["beta_post"], res["cov_post"], size=n_draws
        )
        fitted_draws = res["alpha_post"] + beta_draws @ scenario_X
        bootstrap_resid = rng.choice(residuals, size=n_draws, replace=True)
        prediction_draws = fitted_draws + bootstrap_resid

        std = prediction_draws.std()
        z_score = (actual - fv_scenario) / std if std > 0 else np.nan

        output[ccy] = {
            "fair_value_base": round(fv_base, 2),
            "fair_value_scenario": round(fv_scenario, 2),
            "actual": round(actual, 2),
            "dev_bp_base": round((actual - fv_base) * 100, 0),
            "dev_bp_scenario": round((actual - fv_scenario) * 100, 0),
            "z_score_scenario": round(z_score, 2),
            "ci_lower_95": round(np.percentile(prediction_draws, 2.5), 2),
            "ci_upper_95": round(np.percentile(prediction_draws, 97.5), 2),
        }

    logger.info("Scenario analysis for %d countries", len(output))
    return output
