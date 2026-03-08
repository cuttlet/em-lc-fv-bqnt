"""
Unified data loader.

Assembles the monthly panel DataFrame from Bloomberg (or manual CSV fallback)
and FRED, ready for model estimation.
"""

from __future__ import annotations

import logging
from pathlib import Path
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
        self._bbg = None
        self._fred = None

    @property
    def bbg(self):
        if self._bbg is None:
            from data.bloomberg_client import BloombergClient
            self._bbg = BloombergClient()
        return self._bbg

    @property
    def fred(self):
        if self._fred is None:
            from data.fred_client import FREDClient
            self._fred = FREDClient()
        return self._fred

    # ── Main Load Method ─────────────────────────────────────────────────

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
        # 1. Try Bloomberg, fall back to manual CSV
        try:
            yields_10y = self.bbg.get_10y_yields(
                start_date=start_date, end_date=end_date, use_cache=use_cache
            )
        except NotImplementedError:
            logger.info("Bloomberg unavailable — loading from manual CSV")
            yields_10y = self._load_manual_csv("yields_10y")

        if yields_10y.empty:
            raise FileNotFoundError(
                "No 10y yield data. Implement Bloomberg client or drop CSV in data/manual/."
            )

        # 2. UST 10y real rate
        ust_real = self.bbg.get_ust_real_rate(
            start_date=start_date, end_date=end_date, use_cache=use_cache
        )

        # 3. Fundamentals
        fundamentals: dict[str, pd.DataFrame] = {}

        if model_type == "expectations":
            try:
                forecasts = self.bbg.get_consensus_forecasts(
                    start_date=start_date, end_date=end_date, use_cache=use_cache
                )
                fundamentals.update(forecasts)
            except NotImplementedError:
                logger.info("Loading consensus forecasts from manual CSV")
                for var in ["policy_rate_exp", "gdp_growth_exp",
                            "current_account_exp", "budget_balance_exp"]:
                    df = self._load_manual_csv(var)
                    if not df.empty:
                        fundamentals[var] = df
        else:
            try:
                realized = self.bbg.get_realized_fundamentals(
                    start_date=start_date, end_date=end_date, use_cache=use_cache
                )
                fundamentals.update(realized)
            except NotImplementedError:
                logger.info("Loading realized fundamentals from manual CSV")
                for var in ["policy_rate", "gdp_growth", "current_account",
                            "budget_balance", "govt_debt"]:
                    df = self._load_manual_csv(var)
                    if not df.empty:
                        fundamentals[var] = df

        # Government debt (used in both model types, always realized)
        if "govt_debt" not in fundamentals:
            try:
                real = self.bbg.get_realized_fundamentals(
                    start_date=start_date, end_date=end_date, use_cache=use_cache
                )
                if "govt_debt" in real:
                    fundamentals["govt_debt"] = real["govt_debt"]
            except NotImplementedError:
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

    # ── Panel Builder ────────────────────────────────────────────────────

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

    # ── Manual CSV Fallback ──────────────────────────────────────────────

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
