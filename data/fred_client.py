"""
FRED data client for the LC bond fair value model.

Fetches:
  - US 10y TIPS yield (real rate) — monthly end-of-month
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
from dotenv import load_dotenv

from src.config import CACHE_DIR, CACHE_MAX_AGE_DAYS

load_dotenv()
logger = logging.getLogger(__name__)

# FRED series IDs
TIPS_10Y_SERIES = "DFII10"        # 10-Year Treasury Inflation-Indexed Security
UST_10Y_NOMINAL = "DGS10"        # 10-Year Treasury Constant Maturity Rate

_CACHE_PATH = CACHE_DIR / "fred_ust_real.parquet"


class FREDClient:
    """FRED wrapper for US Treasury data."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = api_key or os.getenv("FRED_API_KEY", "")
        if not self.api_key:
            logger.warning(
                "FRED_API_KEY not set. Get a free key at "
                "https://fred.stlouisfed.org/docs/api/api_key.html"
            )

    def get_ust_10y_real(
        self,
        start_date: str = "2009-01-01",
        end_date: Optional[str] = None,
        use_cache: bool = True,
    ) -> pd.Series:
        """US 10y TIPS yield (%), resampled to month-end.

        Returns Series with month-end DatetimeIndex, name ``"ust_10y_real"``.
        """
        end_date = end_date or datetime.now().strftime("%Y-%m-%d")

        if use_cache and _CACHE_PATH.exists():
            age = datetime.now() - datetime.fromtimestamp(
                _CACHE_PATH.stat().st_mtime
            )
            if age <= timedelta(days=CACHE_MAX_AGE_DAYS):
                try:
                    cached = pd.read_parquet(_CACHE_PATH).iloc[:, 0]
                    mask = (cached.index >= start_date) & (cached.index <= end_date)
                    out = cached.loc[mask]
                    if not out.empty:
                        logger.debug("Loaded UST real rate from cache")
                        return out
                except Exception:
                    pass

        try:
            from fredapi import Fred

            fred = Fred(api_key=self.api_key)

            # Try TIPS yield first
            s = fred.get_series(
                TIPS_10Y_SERIES,
                observation_start=start_date,
                observation_end=end_date,
            )
            s = s.dropna()
            s.index = pd.DatetimeIndex(s.index)

            # Resample to month-end (last observation of each month)
            s = s.resample("ME").last().dropna()
            s.name = "ust_10y_real"
            s.index.name = "date"

            # Cache
            try:
                s.to_frame().to_parquet(_CACHE_PATH)
            except Exception as exc:
                logger.warning("Cache write failed: %s", exc)

            logger.info("Fetched %d months of UST 10y real rate from FRED", len(s))
            return s

        except ImportError:
            logger.error("fredapi not installed — run: pip install fredapi")
            return pd.Series(dtype=float, name="ust_10y_real")
        except Exception as exc:
            logger.error("FRED fetch failed: %s", exc)
            return pd.Series(dtype=float, name="ust_10y_real")
