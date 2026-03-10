"""
BQL data client for the EM LC Bond Fair Value model (BQNT).

Replaces the blpapi sketch + FRED client from the standalone version.
All data is fetched via Bloomberg Query Language (BQL) which is
natively available in the BQNT managed Jupyter environment.

Methods mirror the old BloombergClient interface so the rest of
the codebase (data_loader, model modules) works without changes.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import (
    CACHE_DIR,
    CACHE_MAX_AGE_DAYS,
    CCY_LIST,
    GBIEM_MATURITIES,
    SAMPLE_START,
)

logger = logging.getLogger(__name__)


# ── Cache helpers ─────────────────────────────────────────────────────

def _cache_path(name: str) -> Path:
    return CACHE_DIR / f"bql_{name}.parquet"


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


# ── BQL Client ────────────────────────────────────────────────────────

class BQLClient:
    """Fetch all model data via BQL.

    All public methods return DataFrames with:
      - DatetimeIndex (month-end)
      - Columns = currency codes (BRL, ZAR, ...)
    """

    def __init__(self) -> None:
        try:
            import bql
            self.bq = bql.Service()
            self._bql = bql
            logger.info("BQL service initialized")
        except ImportError:
            logger.error(
                "bql not available. This client requires the BQNT environment. "
                "For local development, use manual CSV fallback."
            )
            self.bq = None
            self._bql = None

    @property
    def available(self) -> bool:
        return self.bq is not None

    # ── Core BQL query helpers ────────────────────────────────────────

    def _query_single_history(
        self,
        ticker: str,
        start_date: str,
        end_date: Optional[str] = None,
    ) -> pd.Series:
        """Fetch a single time series from BQL.

        Returns a month-end resampled Series.
        """
        if not self.available or not ticker:
            return pd.Series(dtype=float)

        bq = self.bq
        bql = self._bql

        # Build date range — BQL expects relative dates or date strings
        date_range = bq.func.range(start_date, end_date or "0D", frq="M")
        field = bq.data.px_last(dates=date_range)

        req = bql.Request(ticker, field)

        try:
            resp = bq.execute(req)
            raw = resp[0].df()
        except Exception as exc:
            logger.warning("BQL query failed for %s: %s", ticker, exc)
            return pd.Series(dtype=float)

        if raw.empty:
            logger.warning("BQL returned empty data for %s", ticker)
            return pd.Series(dtype=float)

        s = self._extract_series(raw)
        s.name = ticker
        return s

    def _query_multi_history(
        self,
        ticker_map: dict[str, str],
        start_date: str,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch multiple time series, returning a DataFrame with CCY columns.

        Parameters
        ----------
        ticker_map
            ``{ccy: bloomberg_ticker}`` — empty strings are skipped.
        """
        if not self.available:
            return pd.DataFrame()

        bq = self.bq
        bql = self._bql

        # Filter out empty tickers
        active = {ccy: tkr for ccy, tkr in ticker_map.items() if tkr}
        if not active:
            logger.warning("No valid tickers provided")
            return pd.DataFrame()

        date_range = bq.func.range(start_date, end_date or "0D", frq="M")
        field = bq.data.px_last(dates=date_range)
        tickers = list(active.values())
        ticker_to_ccy = {v: k for k, v in active.items()}

        # BQL universe for multiple securities
        universe = bq.univ.list(*tickers)
        req = bql.Request(universe, field)

        try:
            resp = bq.execute(req)
            raw = resp[0].df()
        except Exception as exc:
            logger.warning("BQL multi-query failed: %s", exc)
            return pd.DataFrame()

        if raw.empty:
            logger.warning("BQL returned empty data for multi-query")
            return pd.DataFrame()

        result = self._pivot_bql_response(raw, ticker_to_ccy)
        return result

    def _extract_series(self, raw: pd.DataFrame) -> pd.Series:
        """Extract a clean time series from a BQL response DataFrame.

        BQL .df() returns a DataFrame with:
          - Index: MultiIndex (ID, DATE) or single DatetimeIndex
          - Columns: the field value(s)
        """
        df = raw.copy()

        # Get the value column (last column that isn't ID/DATE metadata)
        value_col = df.columns[-1]

        # Case 1: MultiIndex with (ID, DATE)
        if isinstance(df.index, pd.MultiIndex):
            df = df.reset_index()

        # Normalize column names to lowercase for matching
        col_map = {c: c.upper() for c in df.columns}
        df_upper = df.rename(columns=col_map)

        # Find the date column
        date_col = None
        for candidate in ["DATE", "DATES", "date", "dates"]:
            uc = candidate.upper()
            if uc in df_upper.columns:
                date_col = [c for c in df.columns if c.upper() == uc][0]
                break

        # Find value column (not ID, not DATE)
        skip = set()
        for c in df.columns:
            cu = c.upper()
            if cu in ("ID", "DATE", "DATES", "TICKER"):
                skip.add(c)
        val_candidates = [c for c in df.columns if c not in skip]
        value_col = val_candidates[-1] if val_candidates else df.columns[-1]

        if date_col is not None:
            df[date_col] = pd.to_datetime(df[date_col])
            s = df.set_index(date_col)[value_col]
        else:
            # Index is already dates
            df.index = pd.to_datetime(df.index)
            s = df[value_col]

        s = pd.to_numeric(s, errors="coerce")
        s = s.sort_index().dropna()
        s.index.name = "date"

        # Resample to month-end
        if not s.empty:
            s = s.resample("ME").last().dropna()

        return s

    def _pivot_bql_response(
        self,
        raw: pd.DataFrame,
        ticker_to_ccy: dict[str, str],
    ) -> pd.DataFrame:
        """Pivot a multi-security BQL response into CCY-column format.

        BQL .df() for multiple securities returns:
          - Index: MultiIndex (ID, DATE)  — or flat with ID column
          - Columns: value field(s)
        """
        df = raw.copy()

        # Reset MultiIndex if present
        if isinstance(df.index, pd.MultiIndex):
            df = df.reset_index()

        # Normalize — find ID, DATE, and value columns
        id_col = None
        date_col = None
        for c in df.columns:
            cu = str(c).upper()
            if cu in ("ID", "TICKER"):
                id_col = c
            elif cu in ("DATE", "DATES"):
                date_col = c

        skip = {id_col, date_col} - {None}
        val_candidates = [c for c in df.columns if c not in skip]
        value_col = val_candidates[-1] if val_candidates else df.columns[-1]

        if id_col is None or date_col is None:
            # Fallback: try treating each column as a ticker
            logger.debug("BQL response has no ID/DATE columns, trying column-based")
            df.index = pd.to_datetime(df.index)
            result = df.rename(columns=ticker_to_ccy)
            result.index.name = "date"
            result = result.resample("ME").last()
            return result

        df[date_col] = pd.to_datetime(df[date_col])
        df[value_col] = pd.to_numeric(df[value_col], errors="coerce")

        # Map ticker IDs to CCY codes
        # BQL may return ID with or without yellow key suffix
        def map_id(bbg_id):
            bbg_id = str(bbg_id).strip()
            if bbg_id in ticker_to_ccy:
                return ticker_to_ccy[bbg_id]
            # Try without yellow key (e.g. "GIBRZ10Y Index" → "GIBRZ10Y")
            for tkr, ccy in ticker_to_ccy.items():
                if bbg_id.startswith(tkr.split()[0]):
                    return ccy
            return bbg_id

        df["ccy"] = df[id_col].apply(map_id)

        # Pivot to wide format: date × ccy
        try:
            result = df.pivot_table(
                index=date_col, columns="ccy", values=value_col,
                aggfunc="last",
            )
        except Exception as exc:
            logger.warning("Pivot failed: %s", exc)
            return pd.DataFrame()

        result.index.name = "date"
        result = result.sort_index()

        # Ensure month-end
        result = result.resample("ME").last()

        return result

    # ── Public API (matches old BloombergClient interface) ────────────

    def get_10y_yields(
        self,
        currencies: Optional[list[str]] = None,
        start_date: str = SAMPLE_START,
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Monthly end-of-month 10y LC government bond yields (%)."""
        currencies = currencies or CCY_LIST
        cache_key = "10y_yields"

        if use_cache:
            cached = _load_cache(cache_key)
            if cached is not None:
                return self._filter(cached, currencies, start_date, end_date)

        from identifiers import YIELD_10Y_TICKERS
        ticker_map = {c: YIELD_10Y_TICKERS.get(c, "") for c in currencies}

        active_count = sum(1 for v in ticker_map.values() if v)
        logger.info("Fetching 10y yields for %d/%d tickers via BQL",
                     active_count, len(ticker_map))

        df = self._query_multi_history(ticker_map, start_date, end_date)

        if not df.empty:
            logger.info("Got 10y yields: %d rows, columns=%s",
                        len(df), list(df.columns))
            _save_cache(cache_key, df)
        else:
            logger.warning("BQL returned no 10y yield data")

        return df

    def get_ust_real_rate(
        self,
        start_date: str = SAMPLE_START,
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> pd.Series:
        """US 10y TIPS yield (%), end of month."""
        cache_key = "ust_10y_real"

        if use_cache:
            cached = _load_cache(cache_key)
            if cached is not None:
                s = cached.iloc[:, 0]
                s.name = "ust_10y_real"
                return self._filter_series(s, start_date, end_date)

        from identifiers import UST_REAL_TICKER
        logger.info("Fetching UST real rate (%s) via BQL", UST_REAL_TICKER)
        s = self._query_single_history(UST_REAL_TICKER, start_date, end_date)
        s.name = "ust_10y_real"

        if not s.empty:
            _save_cache(cache_key, s.to_frame())

        return s

    def get_policy_rates(
        self,
        currencies: Optional[list[str]] = None,
        start_date: str = SAMPLE_START,
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Monthly end-of-month central bank policy rates (%)."""
        currencies = currencies or CCY_LIST
        cache_key = "policy_rates"

        if use_cache:
            cached = _load_cache(cache_key)
            if cached is not None:
                return self._filter(cached, currencies, start_date, end_date)

        from identifiers import POLICY_RATE_TICKERS
        ticker_map = {c: POLICY_RATE_TICKERS.get(c, "") for c in currencies}

        df = self._query_multi_history(ticker_map, start_date, end_date)

        if not df.empty:
            _save_cache(cache_key, df)

        return df

    def get_realized_fundamentals(
        self,
        currencies: Optional[list[str]] = None,
        start_date: str = SAMPLE_START,
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Realized macro variables (monthly).

        Returns dict with keys:
          ``"policy_rate"``      — CB policy rates
          ``"gdp_growth"``       — Real GDP growth YoY (%), with 1Y lag applied
          ``"current_account"``  — CA % GDP, 12M rolling avg applied
          ``"budget_balance"``   — Fiscal balance % GDP, 12M rolling avg applied
          ``"govt_debt"``        — Govt debt % GDP, 12M rolling avg applied
        """
        currencies = currencies or CCY_LIST
        out: dict[str, pd.DataFrame] = {}

        from identifiers import (
            GDP_REALIZED_TICKERS,
            CA_REALIZED_TICKERS,
            BUDGET_REALIZED_TICKERS,
            DEBT_REALIZED_TICKERS,
        )

        # Policy rates
        policy = self.get_policy_rates(currencies, start_date, end_date, use_cache)
        if not policy.empty:
            out["policy_rate"] = policy

        # GDP growth (apply 1Y lag)
        gdp_map = {c: GDP_REALIZED_TICKERS.get(c, "") for c in currencies}
        gdp = self._query_multi_history(gdp_map, start_date, end_date)
        if not gdp.empty:
            out["gdp_growth"] = gdp.shift(12)  # 1-year lag

        # Current account (apply 12M rolling average)
        ca_map = {c: CA_REALIZED_TICKERS.get(c, "") for c in currencies}
        ca = self._query_multi_history(ca_map, start_date, end_date)
        if not ca.empty:
            out["current_account"] = ca.rolling(12, min_periods=6).mean()

        # Budget balance (apply 12M rolling average)
        budget_map = {c: BUDGET_REALIZED_TICKERS.get(c, "") for c in currencies}
        budget = self._query_multi_history(budget_map, start_date, end_date)
        if not budget.empty:
            out["budget_balance"] = budget.rolling(12, min_periods=6).mean()

        # Government debt (apply 12M rolling average)
        debt_map = {c: DEBT_REALIZED_TICKERS.get(c, "") for c in currencies}
        debt = self._query_multi_history(debt_map, start_date, end_date)
        if not debt.empty:
            out["govt_debt"] = debt.rolling(12, min_periods=6).mean()

        return out

    def get_consensus_forecasts(
        self,
        currencies: Optional[list[str]] = None,
        start_date: str = SAMPLE_START,
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Bloomberg consensus 1Y-ahead forecasts (monthly).

        For each variable, fetches Current Year (CY) and Next Year (NY)
        forecast tickers and interpolates to a rolling 1Y-ahead series.

        Returns dict with keys:
          ``"policy_rate_exp"``      — Interpolated CB rate forecast
          ``"gdp_growth_exp"``       — Interpolated GDP growth forecast
          ``"current_account_exp"``  — Interpolated CA % GDP forecast
          ``"budget_balance_exp"``   — Interpolated budget balance forecast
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

        from identifiers import (
            POLICY_RATE_FORECAST_TICKERS,
            GDP_FORECAST_TICKERS,
            CA_FORECAST_TICKERS,
            BUDGET_FORECAST_TICKERS,
        )

        out: dict[str, pd.DataFrame] = {}

        forecast_configs = [
            ("policy_rate_exp", POLICY_RATE_FORECAST_TICKERS),
            ("gdp_growth_exp", GDP_FORECAST_TICKERS),
            ("current_account_exp", CA_FORECAST_TICKERS),
            ("budget_balance_exp", BUDGET_FORECAST_TICKERS),
        ]

        for var_name, ticker_dict in forecast_configs:
            df = self._fetch_and_interpolate_forecasts(
                ticker_dict, currencies, start_date, end_date
            )
            if not df.empty:
                out[var_name] = df

        # Cache as multi-level columns
        if out:
            try:
                combined = pd.concat(out, axis=1)
                _save_cache(cache_key, combined)
            except Exception:
                pass

        return out

    def _fetch_and_interpolate_forecasts(
        self,
        ticker_dict: dict[str, dict[str, str]],
        currencies: list[str],
        start_date: str,
        end_date: Optional[str],
    ) -> pd.DataFrame:
        """Fetch CY/NY forecast pairs and interpolate to 1Y-ahead monthly.

        Interpolation formula (rolling 1Y-ahead):
          At month m (1-12) of year Y:
            forecast = ((12 - m + 1) / 12) * CY + ((m - 1) / 12) * NY

          In January: ~100% CY forecast
          In December: ~100% NY forecast
        """
        # Collect CY and NY tickers
        cy_map: dict[str, str] = {}
        ny_map: dict[str, str] = {}

        for ccy in currencies:
            entry = ticker_dict.get(ccy, {})
            cy_map[ccy] = entry.get("cy", "")
            ny_map[ccy] = entry.get("ny", "")

        cy_df = self._query_multi_history(cy_map, start_date, end_date)
        ny_df = self._query_multi_history(ny_map, start_date, end_date)

        if cy_df.empty and ny_df.empty:
            return pd.DataFrame()

        # Align indices
        common_ccys = list(
            set(cy_df.columns if not cy_df.empty else [])
            & set(ny_df.columns if not ny_df.empty else [])
        )

        if not common_ccys:
            # Return whichever is available
            return cy_df if not cy_df.empty else ny_df

        # Interpolate
        all_dates = cy_df.index.union(ny_df.index)
        cy_aligned = cy_df[common_ccys].reindex(all_dates).ffill()
        ny_aligned = ny_df[common_ccys].reindex(all_dates).ffill()

        # Month-based weights
        months = cy_aligned.index.month  # 1-12
        w_cy = (12 - months + 1) / 12    # weight on current year
        w_ny = (months - 1) / 12          # weight on next year

        # Broadcast weights to DataFrame shape
        w_cy_df = pd.DataFrame(
            np.tile(w_cy.values.reshape(-1, 1), (1, len(common_ccys))),
            index=cy_aligned.index, columns=common_ccys,
        )
        w_ny_df = pd.DataFrame(
            np.tile(w_ny.values.reshape(-1, 1), (1, len(common_ccys))),
            index=ny_aligned.index, columns=common_ccys,
        )

        interpolated = w_cy_df * cy_aligned + w_ny_df * ny_aligned
        interpolated = interpolated.resample("ME").last().dropna(how="all")

        return interpolated

    # ── GBI-EM ────────────────────────────────────────────────────────

    def get_gbiem_yields(
        self,
        currencies: Optional[list[str]] = None,
        start_date: str = SAMPLE_START,
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Country-specific GBI-EM yields at each country's index maturity."""
        currencies = currencies or CCY_LIST
        cache_key = "gbiem_yields"

        if use_cache:
            cached = _load_cache(cache_key)
            if cached is not None:
                return self._filter(cached, currencies, start_date, end_date)

        from identifiers import GBIEM_YIELD_TICKERS
        ticker_map = {c: GBIEM_YIELD_TICKERS.get(c, "") for c in currencies}

        df = self._query_multi_history(ticker_map, start_date, end_date)

        if not df.empty:
            _save_cache(cache_key, df)

        return df

    def get_gbiem_weights(
        self,
        currencies: Optional[list[str]] = None,
        start_date: str = SAMPLE_START,
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """GBI-EM GD country index weights (%)."""
        currencies = currencies or CCY_LIST
        cache_key = "gbiem_weights"

        if use_cache:
            cached = _load_cache(cache_key)
            if cached is not None:
                return self._filter(cached, currencies, start_date, end_date)

        from identifiers import GBIEM_WEIGHT_TICKERS
        ticker_map = {c: GBIEM_WEIGHT_TICKERS.get(c, "") for c in currencies}

        df = self._query_multi_history(ticker_map, start_date, end_date)

        if not df.empty:
            _save_cache(cache_key, df)

        return df

    # ── Helpers ───────────────────────────────────────────────────────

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
        """No-op — BQL service doesn't need explicit cleanup."""
        pass
