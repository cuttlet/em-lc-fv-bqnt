"""
Unified data loader.

Assembles the monthly panel DataFrame from BQL (or manual CSV fallback),
ready for model estimation.

In BQNT: uses BQL natively (no API keys needed).
Offline:  falls back to CSVs in data/manual/.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from src.config import (
    CCY_LIST,
    MANUAL_DIR,
    PANEL_CURRENCIES,
    REGRESSOR_NAMES,
    SAMPLE_START,
)

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and assemble the monthly panel for the fair value model."""

    def __init__(self) -> None:
        self._bql = None

    @property
    def bql(self):
        """Lazy-init the BQL client."""
        if self._bql is None:
            from data.bql_client import BQLClient
            self._bql = BQLClient()
        return self._bql

    # Alias for backward compat (GBI-EM extension uses loader.bbg)
    @property
    def bbg(self):
        return self.bql

    # ── Main Load Method ─────────────────────────────────────────────

    def load(
        self,
        model_type: str = "expectations",
        start_date: str = SAMPLE_START,
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> dict:
        """Load all data needed by the model.

        Parameters
        ----------
        model_type
            ``"expectations"`` (ex-ante, paper's preferred) or
            ``"realized"`` (ex-post).

        Returns
        -------
        dict with keys:
            ``"yields_10y"``   — DataFrame, month-end, CCY columns (%)
            ``"panel"``        — Long-format panel: [date, ccy, yield_10y, <regressors>]
            ``"ust_real"``     — Series, UST 10y real rate
            ``"fundamentals"`` — dict of DataFrames per variable
        """
        # 1. 10y yields: try BQL, fall back to CSV
        yields_10y = pd.DataFrame()
        if self.bql.available:
            try:
                yields_10y = self.bql.get_10y_yields(
                    start_date=start_date, end_date=end_date, use_cache=use_cache
                )
            except Exception as exc:
                logger.warning("BQL yield fetch failed: %s", exc)

        if yields_10y.empty:
            logger.info("Loading 10y yields from manual CSV")
            yields_10y = self._load_manual_csv("yields_10y")

        if yields_10y.empty:
            raise FileNotFoundError(
                "No 10y yield data. Fill in identifiers.py tickers "
                "or place a CSV in data/manual/."
            )

        # 2. UST 10y real rate
        ust_real = pd.Series(dtype=float, name="ust_10y_real")
        if self.bql.available:
            try:
                ust_real = self.bql.get_ust_real_rate(
                    start_date=start_date, end_date=end_date, use_cache=use_cache
                )
            except Exception as exc:
                logger.warning("BQL UST real rate fetch failed: %s", exc)

        if ust_real.empty:
            logger.info("Loading UST real rate from manual CSV")
            df_ust = self._load_manual_csv("ust_10y_real")
            if not df_ust.empty:
                ust_real = df_ust.iloc[:, 0]
                ust_real.name = "ust_10y_real"

        # 3. Fundamentals
        fundamentals: dict[str, pd.DataFrame] = {}

        if model_type == "expectations":
            if self.bql.available:
                try:
                    forecasts = self.bql.get_consensus_forecasts(
                        start_date=start_date, end_date=end_date, use_cache=use_cache
                    )
                    fundamentals.update(forecasts)
                except Exception as exc:
                    logger.warning("BQL consensus fetch failed: %s", exc)

            # CSV fallback for any missing variables
            for var in ["policy_rate_exp", "gdp_growth_exp",
                        "current_account_exp", "budget_balance_exp"]:
                if var not in fundamentals:
                    df = self._load_manual_csv(var)
                    if not df.empty:
                        fundamentals[var] = df
        else:
            if self.bql.available:
                try:
                    realized = self.bql.get_realized_fundamentals(
                        start_date=start_date, end_date=end_date, use_cache=use_cache
                    )
                    fundamentals.update(realized)
                except Exception as exc:
                    logger.warning("BQL realized fetch failed: %s", exc)

            # CSV fallback for any missing variables
            for var in ["policy_rate", "gdp_growth", "current_account",
                        "budget_balance", "govt_debt"]:
                if var not in fundamentals:
                    df = self._load_manual_csv(var)
                    if not df.empty:
                        fundamentals[var] = df

        # Government debt (used in both model types, always realized)
        if "govt_debt" not in fundamentals:
            if self.bql.available:
                try:
                    from identifiers import DEBT_REALIZED_TICKERS
                    debt_map = {c: DEBT_REALIZED_TICKERS.get(c, "") for c in CCY_LIST}
                    debt_df = self.bql._query_multi_history(
                        debt_map, start_date, end_date
                    )
                    if not debt_df.empty:
                        fundamentals["govt_debt"] = debt_df.rolling(
                            12, min_periods=6
                        ).mean()
                except Exception:
                    pass

            if "govt_debt" not in fundamentals:
                df = self._load_manual_csv("govt_debt")
                if not df.empty:
                    fundamentals["govt_debt"] = df

        # 4. Build long-format panel
        panel = self._build_panel(yields_10y, ust_real, fundamentals, model_type)

        logger.info(
            "Loaded panel: %d obs, %d countries, %s to %s",
            len(panel),
            panel["ccy"].nunique(),
            panel["date"].min().strftime("%Y-%m"),
            panel["date"].max().strftime("%Y-%m"),
        )

        return {
            "yields_10y": yields_10y,
            "panel": panel,
            "ust_real": ust_real,
            "fundamentals": fundamentals,
            "model_type": model_type,
        }

    # ── Panel Builder ────────────────────────────────────────────────

    def _build_panel(
        self,
        yields_10y: pd.DataFrame,
        ust_real: pd.Series,
        fundamentals: dict[str, pd.DataFrame],
        model_type: str,
    ) -> pd.DataFrame:
        """Build long-format panel: [date, ccy, yield_10y, regressors...]."""
        rows: list[pd.DataFrame] = []

        for ccy in yields_10y.columns:
            if ccy not in CCY_LIST:
                continue

            df = pd.DataFrame(index=yields_10y.index)
            df["date"] = df.index
            df["ccy"] = ccy
            df["yield_10y"] = yields_10y[ccy]

            # UST real rate (same for all countries)
            df["ust_10y_real"] = ust_real.reindex(df.index, method="ffill")

            # Map variable names depending on model type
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
        panel = panel.dropna(subset=["yield_10y"]).reset_index(drop=True)
        return panel

    # ── Manual CSV Fallback ──────────────────────────────────────────

    def _load_manual_csv(self, name: str) -> pd.DataFrame:
        """Load a CSV from data/manual/<name>.csv.

        Expected format: first column = date, remaining columns = CCY codes.
        """
        for ext in (".csv", ".xlsx"):
            path = MANUAL_DIR / f"{name}{ext}"
            if path.exists():
                logger.info("Loading manual data from %s", path)
                if ext == ".csv":
                    df = pd.read_csv(path, parse_dates=[0], index_col=0)
                else:
                    df = pd.read_excel(path, parse_dates=[0], index_col=0)
                df.index = pd.DatetimeIndex(df.index)
                df.index.name = "date"
                return df.sort_index()

        return pd.DataFrame()
