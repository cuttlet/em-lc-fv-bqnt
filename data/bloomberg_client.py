"""
Bloomberg data client — rough sketch.

Fetches:
  1. 10y local currency government bond yields (monthly)
  2. Central bank policy rates (monthly)
  3. Realized macro fundamentals (GDP growth, CA, budget, debt)
  4. Bloomberg consensus forecasts for all ex-ante variables
  5. GBI-EM country yields and index weights

Requires Bloomberg Terminal + blpapi.

NOTE: This is a sketch.  The public interface is locked in — the rest
of the codebase depends only on the methods defined here.  Internal
implementation needs a live Bloomberg terminal to complete.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import (
    CACHE_DIR,
    CACHE_MAX_AGE_DAYS,
    CCY_LIST,
    CCY_TO_ISO3,
    COUNTRIES,
    GBIEM_MATURITIES,
)

logger = logging.getLogger(__name__)


def _cache_path(name: str) -> Path:
    return CACHE_DIR / f"bbg_{name}.parquet"


def _load_cache(name: str, max_age: int = CACHE_MAX_AGE_DAYS) -> Optional[pd.DataFrame]:
    path = _cache_path(name)
    if not path.exists():
        return None
    age = datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)
    if age > timedelta(days=max_age):
        return None
    try:
        return pd.read_parquet(path)
    except Exception:
        return None


def _save_cache(name: str, df: pd.DataFrame) -> None:
    try:
        df.to_parquet(_cache_path(name))
    except Exception as exc:
        logger.warning("Cache write failed for %s: %s", name, exc)


class BloombergClient:
    """Fetch bond yields, policy rates, macro data and consensus forecasts.

    All methods return DataFrames with:
      - DatetimeIndex (month-end)
      - Columns = currency codes (BRL, ZAR, ...)
    """

    def __init__(self) -> None:
        self._session = None

    # ── 10y Bond Yields ──────────────────────────────────────────────────

    def get_10y_yields(
        self,
        currencies: Optional[list[str]] = None,
        start_date: str = "2009-01-01",
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Monthly end-of-month 10y LC government bond yields (%).

        Bloomberg tickers like: GIBRZ10Y Index (Brazil), etc.

        Returns DataFrame: DatetimeIndex (month-end), columns = CCY codes.
        """
        currencies = currencies or CCY_LIST
        cache_key = "10y_yields"

        if use_cache:
            cached = _load_cache(cache_key)
            if cached is not None:
                return self._filter(cached, currencies, start_date, end_date)

        # TODO: Bloomberg BDH
        # tickers = {ccy: f"GI{iso3}10Y Index" for ccy, iso3 in ...}
        # fields = ["PX_LAST"]
        # periodicitySelection = "MONTHLY"
        raise NotImplementedError(
            "Bloomberg fetch not implemented. Place a CSV in data/manual/."
        )

    # ── Central Bank Policy Rates ────────────────────────────────────────

    def get_policy_rates(
        self,
        currencies: Optional[list[str]] = None,
        start_date: str = "2009-01-01",
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Monthly end-of-month central bank policy rates (%).

        Returns DataFrame: DatetimeIndex (month-end), columns = CCY codes.
        """
        currencies = currencies or CCY_LIST
        cache_key = "policy_rates"

        if use_cache:
            cached = _load_cache(cache_key)
            if cached is not None:
                return self._filter(cached, currencies, start_date, end_date)

        # TODO: Bloomberg BDH for each country's policy rate ticker
        raise NotImplementedError(
            "Bloomberg fetch not implemented. Place a CSV in data/manual/."
        )

    # ── Realized Macro Fundamentals ──────────────────────────────────────

    def get_realized_fundamentals(
        self,
        currencies: Optional[list[str]] = None,
        start_date: str = "2009-01-01",
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Realized macro variables (monthly).

        Returns dict with keys:
          ``"gdp_growth"``      — Real GDP growth YoY (%), 1Y lag
          ``"current_account"`` — CA % GDP, 12M rolling avg
          ``"budget_balance"``  — Fiscal balance % GDP, 12M rolling avg
          ``"govt_debt"``       — Govt debt % GDP, 12M rolling avg

        Each value is a DataFrame: month-end index, CCY columns.
        """
        currencies = currencies or CCY_LIST
        cache_key = "realized_fundamentals"

        if use_cache:
            cached = _load_cache(cache_key)
            if cached is not None:
                # Stored as multi-level columns: (variable, ccy)
                out = {}
                for var in ["gdp_growth", "current_account", "budget_balance", "govt_debt"]:
                    if var in cached.columns.get_level_values(0):
                        out[var] = cached[var]
                if out:
                    return out

        # TODO: Bloomberg BDH
        # GDP growth: e.g. "BRGDYOY% Index" (or Haver series)
        # CA/GDP: e.g. "BZCABAL% Index"
        # Budget: e.g. "BRFBGDP% Index"
        # Debt: e.g. "BRGDDP%G Index"
        # Apply rolling_12m transform for CA, budget, debt
        raise NotImplementedError(
            "Bloomberg fetch not implemented. Place a CSV in data/manual/."
        )

    # ── Consensus Forecasts (Ex-Ante Variables) ──────────────────────────

    def get_consensus_forecasts(
        self,
        currencies: Optional[list[str]] = None,
        start_date: str = "2009-01-01",
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Bloomberg consensus 1Y-ahead forecasts (monthly).

        Returns dict with keys:
          ``"policy_rate_exp"``      — CB rate forecast, interpolated quarterly
          ``"gdp_growth_exp"``       — GDP growth forecast, interpolated yearly
          ``"current_account_exp"``  — CA % GDP forecast, interpolated yearly
          ``"budget_balance_exp"``   — Budget balance forecast, interpolated yearly

        Each value: month-end DatetimeIndex, CCY columns.
        """
        currencies = currencies or CCY_LIST
        cache_key = "consensus_forecasts"

        if use_cache:
            cached = _load_cache(cache_key)
            if cached is not None:
                out = {}
                for var in ["policy_rate_exp", "gdp_growth_exp",
                            "current_account_exp", "budget_balance_exp"]:
                    if var in cached.columns.get_level_values(0):
                        out[var] = cached[var]
                if out:
                    return out

        # TODO: Bloomberg BDH / BDP for consensus forecasts
        # Policy rate: "BZBCFCY Index" (Brazil CB rate forecast current year)
        #              "BZBCFNY Index" (next year), interpolate quarterly
        # GDP: "BZBCGDPC Index" / "BZBCGDPN Index", interpolate yearly
        # CA: similar pattern
        # Budget: similar pattern
        #
        # Interpolation logic:
        #   yearly: linear interpolation between CY and NY forecasts
        #           weighted by months remaining in CY
        #   quarterly: same but with quarterly granularity
        raise NotImplementedError(
            "Bloomberg fetch not implemented. Place a CSV in data/manual/."
        )

    # ── UST 10y Real Rate ────────────────────────────────────────────────

    def get_ust_real_rate(
        self,
        start_date: str = "2009-01-01",
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> pd.Series:
        """US 10y TIPS yield (%), end of month.

        Falls back to FRED if Bloomberg unavailable.
        """
        cache_key = "ust_10y_real"

        if use_cache:
            cached = _load_cache(cache_key)
            if cached is not None:
                s = cached.iloc[:, 0]
                return self._filter_series(s, start_date, end_date)

        # Fallback: FRED
        try:
            from data.fred_client import FREDClient
            fc = FREDClient()
            return fc.get_ust_10y_real(start_date=start_date, end_date=end_date)
        except Exception as exc:
            logger.warning("UST real rate fetch failed: %s", exc)
            return pd.Series(dtype=float, name="ust_10y_real")

    # ── GBI-EM Yields and Weights ────────────────────────────────────────

    def get_gbiem_yields(
        self,
        currencies: Optional[list[str]] = None,
        start_date: str = "2009-01-01",
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Country-specific GBI-EM yields (%), at each country's GBI-EM maturity.

        Returns DataFrame: month-end index, CCY columns.
        """
        currencies = currencies or CCY_LIST
        cache_key = "gbiem_yields"

        if use_cache:
            cached = _load_cache(cache_key)
            if cached is not None:
                return self._filter(cached, currencies, start_date, end_date)

        # TODO: Bloomberg BDH using GBIEM_MATURITIES for each country
        raise NotImplementedError(
            "Bloomberg fetch not implemented. Place a CSV in data/manual/."
        )

    def get_gbiem_weights(
        self,
        currencies: Optional[list[str]] = None,
        start_date: str = "2009-01-01",
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """GBI-EM GD country index weights (%), monthly.

        Returns DataFrame: month-end index, CCY columns. Weights sum to ~100.
        """
        currencies = currencies or CCY_LIST
        cache_key = "gbiem_weights"

        if use_cache:
            cached = _load_cache(cache_key)
            if cached is not None:
                return self._filter(cached, currencies, start_date, end_date)

        # TODO: Bloomberg or JPM data
        raise NotImplementedError(
            "Bloomberg fetch not implemented. Place a CSV in data/manual/."
        )

    # ── Helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _filter(
        df: pd.DataFrame,
        currencies: list[str],
        start_date: Optional[str],
        end_date: Optional[str],
    ) -> pd.DataFrame:
        cols = [c for c in currencies if c in df.columns]
        out = df[cols]
        if start_date:
            out = out.loc[out.index >= start_date]
        if end_date:
            out = out.loc[out.index <= end_date]
        return out

    @staticmethod
    def _filter_series(
        s: pd.Series,
        start_date: Optional[str],
        end_date: Optional[str],
    ) -> pd.Series:
        if start_date:
            s = s.loc[s.index >= start_date]
        if end_date:
            s = s.loc[s.index <= end_date]
        return s

    def close(self) -> None:
        if self._session is not None:
            try:
                self._session.stop()
            except Exception:
                pass
            self._session = None
