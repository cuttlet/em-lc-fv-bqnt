#!/usr/bin/env python3
"""
Main execution script for the EM LC Bond Fair Value model.

Usage:
    python run_model.py                       # expectations model (preferred)
    python run_model.py --realized            # realized fundamentals model
    python run_model.py --no-cache            # force-refresh data
    python run_model.py --skip-backtest       # skip backtesting (faster)
    python run_model.py --skip-gbiem          # skip GBI-EM extension
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.config import RESULTS_DIR, PANEL_CURRENCIES, REGRESSOR_NAMES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_model")


def main() -> None:
    parser = argparse.ArgumentParser(description="EM LC Bond Fair Value Model")
    parser.add_argument(
        "--realized",
        action="store_true",
        help="Use realized fundamentals instead of expectations (default: expectations)",
    )
    parser.add_argument("--no-cache", action="store_true", help="Force-refresh data")
    parser.add_argument("--skip-backtest", action="store_true", help="Skip backtesting")
    parser.add_argument("--skip-gbiem", action="store_true", help="Skip GBI-EM extension")
    args = parser.parse_args()

    model_type = "realized" if args.realized else "expectations"
    use_cache = not args.no_cache

    # ── Step 1: Load Data ────────────────────────────────────────────────
    logger.info("Step 1/5: Loading data (model_type=%s)", model_type)

    from data.data_loader import DataLoader
    loader = DataLoader()

    try:
        data = loader.load(model_type=model_type, use_cache=use_cache)
    except (FileNotFoundError, NotImplementedError) as exc:
        logger.error("Data load failed: %s", exc)
        sys.exit(1)

    panel = data["panel"]
    if panel.empty:
        logger.error("Empty panel — aborting.")
        sys.exit(1)

    logger.info(
        "  Panel: %d obs, %d countries, %d regressors",
        len(panel), panel["ccy"].nunique(), len(REGRESSOR_NAMES),
    )

    # ── Step 2: Panel Fixed Effects ──────────────────────────────────────
    logger.info("Step 2/5: Estimating Fixed Effects panel model")

    from src.panel_model import estimate_panel_fe
    panel_fe = estimate_panel_fe(panel)

    logger.info("  Panel FE R² = %.3f, %d obs", panel_fe["r_squared"], panel_fe["n_obs"])
    logger.info("  Betas: %s", dict(panel_fe["beta"].round(3)))

    # ── Step 3: Country OLS + Bayesian ───────────────────────────────────
    logger.info("Step 3/5: Estimating OLS + Bayesian model")

    from src.ols_model import estimate_all_countries_ols
    from src.bayesian_model import (
        estimate_bayesian,
        compute_fitted_values,
        simulate_confidence_intervals,
        build_coefficients_table,
    )

    ols_results = estimate_all_countries_ols(panel)
    bayesian_results = estimate_bayesian(panel_fe, ols_results)
    fitted_data = compute_fitted_values(panel, bayesian_results)
    ci_results = simulate_confidence_intervals(bayesian_results, panel)

    coeff_table = build_coefficients_table(bayesian_results, panel_fe)

    logger.info("  Bayesian model for %d countries", len(bayesian_results))
    for ccy, ci in sorted(ci_results.items()):
        logger.info(
            "    %s: actual=%.2f  FV=%.2f  dev=%+.0fbp  Z=%.2f",
            ccy, ci["actual"], ci["fair_value"], ci["dev_bp"], ci["z_score"],
        )

    # ── Step 4: Backtest ─────────────────────────────────────────────────
    backtest_results = None
    if not args.skip_backtest:
        logger.info("Step 4/5: Backtesting")
        from src.backtest import run_backtest

        try:
            backtest_results = run_backtest(panel)
            m = backtest_results["strategy_metrics"]
            logger.info(
                "  Backtest: Sharpe=%.2f, avg return=%.1fbp/mo, %d trades",
                m.get("sharpe", 0),
                m.get("avg_monthly_return_bp", 0),
                m.get("total_trades", 0),
            )
        except Exception as exc:
            logger.warning("Backtest failed: %s", exc)
    else:
        logger.info("Step 4/5: Skipped (--skip-backtest)")

    # ── Step 5: GBI-EM Extension ─────────────────────────────────────────
    gbiem_results = None
    if not args.skip_gbiem:
        logger.info("Step 5/5: GBI-EM extension")
        try:
            from src.gbiem import build_gbiem_panel, aggregate_gbiem_index

            gbiem_yields = loader.bbg.get_gbiem_yields(use_cache=use_cache)
            gbiem_weights = loader.bbg.get_gbiem_weights(use_cache=use_cache)

            gbiem_panel = build_gbiem_panel(
                gbiem_yields, data["ust_real"], data["fundamentals"], model_type
            )
            # Re-estimate model on GBI-EM panel
            gfe = estimate_panel_fe(gbiem_panel)
            gols = estimate_all_countries_ols(gbiem_panel)
            gbayes = estimate_bayesian(gfe, gols)
            gfitted = compute_fitted_values(gbiem_panel, gbayes)
            gci = simulate_confidence_intervals(gbayes, gbiem_panel)

            gbiem_agg = aggregate_gbiem_index(gci, gbiem_weights)

            gbiem_results = {
                "panel": gbiem_panel,
                "bayesian": gbayes,
                "fitted": gfitted,
                "ci": gci,
                "aggregate": gbiem_agg,
                "weights": gbiem_weights,
            }
            logger.info(
                "  GBI-EM: index FV=%.2f%%, actual=%.2f%%, dev=%+.0fbp",
                gbiem_agg["index_fair_value"],
                gbiem_agg["index_actual"],
                gbiem_agg["index_dev_bp"],
            )
        except (NotImplementedError, FileNotFoundError) as exc:
            logger.warning("GBI-EM extension skipped: %s", exc)
        except Exception as exc:
            logger.warning("GBI-EM extension failed: %s", exc)
    else:
        logger.info("Step 5/5: Skipped (--skip-gbiem)")

    # ── Save Results ─────────────────────────────────────────────────────
    output = {
        "data": data,
        "panel_fe": panel_fe,
        "ols_results": ols_results,
        "bayesian_results": bayesian_results,
        "fitted_data": fitted_data,
        "ci_results": ci_results,
        "coeff_table": coeff_table,
        "backtest_results": backtest_results,
        "gbiem_results": gbiem_results,
        "run_params": {
            "model_type": model_type,
            "run_time": datetime.now().isoformat(),
        },
    }

    pkl_path = RESULTS_DIR / "model_results.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(output, f)
    logger.info("Results saved to %s", pkl_path)

    # CSVs
    coeff_table.to_csv(RESULTS_DIR / "coefficients.csv")

    ci_df = pd.DataFrame(
        {ccy: {k: v for k, v in vals.items() if k != "distribution"}
         for ccy, vals in ci_results.items()}
    ).T
    ci_df.to_csv(RESULTS_DIR / "fair_values.csv")

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    (RESULTS_DIR / "last_run.txt").write_text(ts)

    logger.info("Done. Run `streamlit run dashboard.py` to view results.")


if __name__ == "__main__":
    main()
