"""
Bloomberg Identifiers for EM LC Bond Fair Value Model (BQNT)
============================================================

All Bloomberg tickers used by the model are defined here.
The BQL client reads from this file to construct queries.

HOW TO FILL IN:
  1. On your Bloomberg terminal, search for the correct ticker
     (use SECF, ALLQ, or type the name and hit <Index>/<Govt>)
  2. Replace "" (empty strings) with the verified ticker
  3. Tickers marked # VERIFY may be approximate — confirm on terminal

NOTE: All tickers should include the yellow key suffix
      (e.g., "GIBRZ10Y Index", "BZSTSETA Index", "GTII10 Govt")
"""

from __future__ import annotations


# ═══════════════════════════════════════════════════════════════════════
# SECTION 1: 10-YEAR LOCAL CURRENCY GOVERNMENT BOND YIELDS
# ═══════════════════════════════════════════════════════════════════════
# Dependent variable: monthly end-of-month generic 10y govt bond yield (%)
# Search tip: on BBG type "{country name} generic 10y govt" → SECF

YIELD_10Y_TICKERS: dict[str, str] = {
    # ── LATAM ──
    "BRL": "GIBRZ10Y Index",       # Brazil generic 10y govt
    "COP": "",                      # TODO: Colombia generic 10y govt
    "MXN": "",                      # TODO: Mexico generic 10y govt
    "PEN": "",                      # TODO: Peru generic 10y govt
    "CLP": "",                      # TODO: Chile generic 10y govt
    # ── EMEA ──
    "ZAR": "GSAB10YR Index",       # South Africa generic 10y govt  # VERIFY
    "TRY": "",                      # TODO: Turkiye generic 10y govt
    "ILS": "",                      # TODO: Israel generic 10y govt
    # ── CEE ──
    "HUF": "",                      # TODO: Hungary generic 10y govt
    "RON": "",                      # TODO: Romania generic 10y govt
    "PLN": "",                      # TODO: Poland generic 10y govt
    "CZK": "",                      # TODO: Czech Republic generic 10y govt
    # ── ASIA ──
    "INR": "GIND10YR Index",       # India generic 10y govt  # VERIFY
    "IDR": "",                      # TODO: Indonesia generic 10y govt
    "KRW": "",                      # TODO: Korea generic 10y govt
    "MYR": "",                      # TODO: Malaysia generic 10y govt
    "THB": "",                      # TODO: Thailand generic 10y govt
    "CNY": "",                      # TODO: China generic 10y govt
}


# ═══════════════════════════════════════════════════════════════════════
# SECTION 2: US TREASURY 10Y REAL RATE (TIPS YIELD)
# ═══════════════════════════════════════════════════════════════════════
# Global factor: US 10y TIPS yield, end-of-month
# Same for both realized and expectations models
# Replaces the FRED DFII10 series used in the standalone version

UST_REAL_TICKER: str = "GTII10 Govt"  # Generic US 10y TIPS yield  # VERIFY
# Alternative: "H15T10Y Index" (H.15 10y TIPS), "USGGBE10 Index" (breakeven)


# ═══════════════════════════════════════════════════════════════════════
# SECTION 3: CENTRAL BANK POLICY RATES (REALIZED)
# ═══════════════════════════════════════════════════════════════════════
# Monthly end-of-month central bank policy/target rates (%)
# Used in the realized-fundamentals model

POLICY_RATE_TICKERS: dict[str, str] = {
    # ── LATAM ──
    "BRL": "BZSTSETA Index",       # Brazil SELIC target rate
    "COP": "CORRRMIN Index",       # Colombia overnight lending rate  # VERIFY
    "MXN": "MXONBR Index",        # Mexico overnight rate  # VERIFY
    "PEN": "",                      # TODO: Peru reference rate
    "CLP": "",                      # TODO: Chile monetary policy rate
    # ── EMEA ──
    "ZAR": "SARBREP Index",       # South Africa repo rate  # VERIFY
    "TRY": "",                      # TODO: Turkey 1-week repo rate
    "ILS": "",                      # TODO: Israel base rate
    # ── CEE ──
    "HUF": "",                      # TODO: Hungary base rate
    "RON": "",                      # TODO: Romania monetary policy rate
    "PLN": "",                      # TODO: Poland reference rate
    "CZK": "",                      # TODO: Czech 2-week repo rate
    # ── ASIA ──
    "INR": "",                      # TODO: India repo rate
    "IDR": "IDBIRATE Index",      # Indonesia BI rate  # VERIFY
    "KRW": "",                      # TODO: Korea base rate
    "MYR": "",                      # TODO: Malaysia OPR
    "THB": "",                      # TODO: Thailand 1-day repo
    "CNY": "",                      # TODO: China 1Y LPR
}


# ═══════════════════════════════════════════════════════════════════════
# SECTION 4: CONSENSUS FORECAST TICKERS (EXPECTATIONS MODEL)
# ═══════════════════════════════════════════════════════════════════════
# For the expectations (ex-ante) model, we need Bloomberg consensus
# survey forecasts: Current Year (CY) and Next Year (NY) pairs.
#
# The model interpolates between CY and NY to produce a rolling
# 1-year-ahead forecast at monthly frequency.
#
# Search tip: on BBG type "ECST" → search for survey tickers
#             or use ECFC for forecast functions
#
# Structure: { "CCY": {"cy": "<CY ticker>", "ny": "<NY ticker>"} }
# Leave both "" if unknown.

# ── 4a: Policy Rate Forecasts ──
# Quarterly Bloomberg consensus CB rate forecasts
# (Paper: "1Y ahead interpolated quarterly forecasts")
POLICY_RATE_FORECAST_TICKERS: dict[str, dict[str, str]] = {
    "BRL": {"cy": "",  "ny": ""},   # TODO: Brazil CB rate forecast CY/NY
    "COP": {"cy": "",  "ny": ""},   # TODO
    "MXN": {"cy": "",  "ny": ""},   # TODO
    "PEN": {"cy": "",  "ny": ""},   # TODO
    "CLP": {"cy": "",  "ny": ""},   # TODO
    "ZAR": {"cy": "",  "ny": ""},   # TODO
    "TRY": {"cy": "",  "ny": ""},   # TODO
    "ILS": {"cy": "",  "ny": ""},   # TODO
    "HUF": {"cy": "",  "ny": ""},   # TODO
    "RON": {"cy": "",  "ny": ""},   # TODO
    "PLN": {"cy": "",  "ny": ""},   # TODO
    "CZK": {"cy": "",  "ny": ""},   # TODO
    "INR": {"cy": "",  "ny": ""},   # TODO
    "IDR": {"cy": "",  "ny": ""},   # TODO
    "KRW": {"cy": "",  "ny": ""},   # TODO
    "MYR": {"cy": "",  "ny": ""},   # TODO
    "THB": {"cy": "",  "ny": ""},   # TODO
    "CNY": {"cy": "",  "ny": ""},   # TODO
}

# ── 4b: GDP Growth Forecasts ──
# Annual Bloomberg consensus real GDP growth forecasts (YoY %)
# (Paper: "1Y ahead interpolated yearly forecasts")
GDP_FORECAST_TICKERS: dict[str, dict[str, str]] = {
    "BRL": {"cy": "",  "ny": ""},   # TODO: e.g. "BZBCGDPC Index" / "BZBCGDPN Index"
    "COP": {"cy": "",  "ny": ""},   # TODO
    "MXN": {"cy": "",  "ny": ""},   # TODO
    "PEN": {"cy": "",  "ny": ""},   # TODO
    "CLP": {"cy": "",  "ny": ""},   # TODO
    "ZAR": {"cy": "",  "ny": ""},   # TODO
    "TRY": {"cy": "",  "ny": ""},   # TODO
    "ILS": {"cy": "",  "ny": ""},   # TODO
    "HUF": {"cy": "",  "ny": ""},   # TODO
    "RON": {"cy": "",  "ny": ""},   # TODO
    "PLN": {"cy": "",  "ny": ""},   # TODO
    "CZK": {"cy": "",  "ny": ""},   # TODO
    "INR": {"cy": "",  "ny": ""},   # TODO
    "IDR": {"cy": "",  "ny": ""},   # TODO
    "KRW": {"cy": "",  "ny": ""},   # TODO
    "MYR": {"cy": "",  "ny": ""},   # TODO
    "THB": {"cy": "",  "ny": ""},   # TODO
    "CNY": {"cy": "",  "ny": ""},   # TODO
}

# ── 4c: Current Account Forecasts ──
# Annual Bloomberg consensus CA balance (% GDP) forecasts
# (Paper: "1Y ahead interpolated yearly forecasts")
CA_FORECAST_TICKERS: dict[str, dict[str, str]] = {
    "BRL": {"cy": "",  "ny": ""},   # TODO
    "COP": {"cy": "",  "ny": ""},   # TODO
    "MXN": {"cy": "",  "ny": ""},   # TODO
    "PEN": {"cy": "",  "ny": ""},   # TODO
    "CLP": {"cy": "",  "ny": ""},   # TODO
    "ZAR": {"cy": "",  "ny": ""},   # TODO
    "TRY": {"cy": "",  "ny": ""},   # TODO
    "ILS": {"cy": "",  "ny": ""},   # TODO
    "HUF": {"cy": "",  "ny": ""},   # TODO
    "RON": {"cy": "",  "ny": ""},   # TODO
    "PLN": {"cy": "",  "ny": ""},   # TODO
    "CZK": {"cy": "",  "ny": ""},   # TODO
    "INR": {"cy": "",  "ny": ""},   # TODO
    "IDR": {"cy": "",  "ny": ""},   # TODO
    "KRW": {"cy": "",  "ny": ""},   # TODO
    "MYR": {"cy": "",  "ny": ""},   # TODO
    "THB": {"cy": "",  "ny": ""},   # TODO
    "CNY": {"cy": "",  "ny": ""},   # TODO
}

# ── 4d: Budget Balance Forecasts ──
# Annual Bloomberg consensus fiscal/budget balance (% GDP) forecasts
# (Paper: "1Y ahead interpolated yearly forecasts")
BUDGET_FORECAST_TICKERS: dict[str, dict[str, str]] = {
    "BRL": {"cy": "",  "ny": ""},   # TODO
    "COP": {"cy": "",  "ny": ""},   # TODO
    "MXN": {"cy": "",  "ny": ""},   # TODO
    "PEN": {"cy": "",  "ny": ""},   # TODO
    "CLP": {"cy": "",  "ny": ""},   # TODO
    "ZAR": {"cy": "",  "ny": ""},   # TODO
    "TRY": {"cy": "",  "ny": ""},   # TODO
    "ILS": {"cy": "",  "ny": ""},   # TODO
    "HUF": {"cy": "",  "ny": ""},   # TODO
    "RON": {"cy": "",  "ny": ""},   # TODO
    "PLN": {"cy": "",  "ny": ""},   # TODO
    "CZK": {"cy": "",  "ny": ""},   # TODO
    "INR": {"cy": "",  "ny": ""},   # TODO
    "IDR": {"cy": "",  "ny": ""},   # TODO
    "KRW": {"cy": "",  "ny": ""},   # TODO
    "MYR": {"cy": "",  "ny": ""},   # TODO
    "THB": {"cy": "",  "ny": ""},   # TODO
    "CNY": {"cy": "",  "ny": ""},   # TODO
}


# ═══════════════════════════════════════════════════════════════════════
# SECTION 5: REALIZED MACRO FUNDAMENTALS
# ═══════════════════════════════════════════════════════════════════════
# Monthly macro series used in the realized-fundamentals model.
# GDP Growth: YoY real GDP growth (%), the BQL client applies 1Y lag
# Current Account: CA balance % GDP, the BQL client applies 12M rolling avg
# Budget Balance: Fiscal balance % GDP, the BQL client applies 12M rolling avg
# Government Debt: Govt debt % GDP, the BQL client applies 12M rolling avg
#
# Note: Government debt is used in BOTH model types (always realized)
#
# Search tip: on BBG type "ECST {country} GDP" for GDP series, etc.

GDP_REALIZED_TICKERS: dict[str, str] = {
    "BRL": "",   # TODO: e.g. "BRGDYOY% Index" — Brazil real GDP YoY
    "COP": "",   # TODO
    "MXN": "",   # TODO
    "PEN": "",   # TODO
    "CLP": "",   # TODO
    "ZAR": "",   # TODO
    "TRY": "",   # TODO
    "ILS": "",   # TODO
    "HUF": "",   # TODO
    "RON": "",   # TODO
    "PLN": "",   # TODO
    "CZK": "",   # TODO
    "INR": "",   # TODO
    "IDR": "",   # TODO
    "KRW": "",   # TODO
    "MYR": "",   # TODO
    "THB": "",   # TODO
    "CNY": "",   # TODO
}

CA_REALIZED_TICKERS: dict[str, str] = {
    "BRL": "",   # TODO: e.g. "BZCABAL% Index" — Brazil CA balance % GDP
    "COP": "",   # TODO
    "MXN": "",   # TODO
    "PEN": "",   # TODO
    "CLP": "",   # TODO
    "ZAR": "",   # TODO
    "TRY": "",   # TODO
    "ILS": "",   # TODO
    "HUF": "",   # TODO
    "RON": "",   # TODO
    "PLN": "",   # TODO
    "CZK": "",   # TODO
    "INR": "",   # TODO
    "IDR": "",   # TODO
    "KRW": "",   # TODO
    "MYR": "",   # TODO
    "THB": "",   # TODO
    "CNY": "",   # TODO
}

BUDGET_REALIZED_TICKERS: dict[str, str] = {
    "BRL": "",   # TODO: Brazil fiscal balance % GDP
    "COP": "",   # TODO
    "MXN": "",   # TODO
    "PEN": "",   # TODO
    "CLP": "",   # TODO
    "ZAR": "",   # TODO
    "TRY": "",   # TODO
    "ILS": "",   # TODO
    "HUF": "",   # TODO
    "RON": "",   # TODO
    "PLN": "",   # TODO
    "CZK": "",   # TODO
    "INR": "",   # TODO
    "IDR": "",   # TODO
    "KRW": "",   # TODO
    "MYR": "",   # TODO
    "THB": "",   # TODO
    "CNY": "",   # TODO
}

DEBT_REALIZED_TICKERS: dict[str, str] = {
    "BRL": "",   # TODO: e.g. "BRGDDP%G Index" — Brazil govt debt % GDP
    "COP": "",   # TODO
    "MXN": "",   # TODO
    "PEN": "",   # TODO
    "CLP": "",   # TODO
    "ZAR": "",   # TODO
    "TRY": "",   # TODO
    "ILS": "",   # TODO
    "HUF": "",   # TODO
    "RON": "",   # TODO
    "PLN": "",   # TODO
    "CZK": "",   # TODO
    "INR": "",   # TODO
    "IDR": "",   # TODO
    "KRW": "",   # TODO
    "MYR": "",   # TODO
    "THB": "",   # TODO
    "CNY": "",   # TODO
}


# ═══════════════════════════════════════════════════════════════════════
# SECTION 6: GBI-EM YIELDS (COUNTRY-SPECIFIC MATURITIES)
# ═══════════════════════════════════════════════════════════════════════
# Country-specific GBI-EM bond yields at each country's index maturity.
# Maturities vary 3–11y across countries (see src/config.py GBIEM_MATURITIES).
# These are generic govt yields at the appropriate tenor, NOT the 10y yields above.
#
# If a country's GBI-EM maturity is 10y, you can reuse the 10y ticker.

GBIEM_YIELD_TICKERS: dict[str, str] = {
    "BRL": "",   # TODO: Brazil 5y govt yield  (GBI-EM maturity = 5y)
    "COP": "",   # TODO: Colombia 7y govt yield (GBI-EM maturity = 7y)
    "MXN": "",   # TODO: Mexico 10y govt yield  (same as 10y, maturity = 10y)
    "PEN": "",   # TODO: Peru 7y govt yield     (GBI-EM maturity = 7y)
    "CLP": "",   # TODO: Chile 5y govt yield    (GBI-EM maturity = 5y)
    "ZAR": "",   # TODO: South Africa 10y govt  (same as 10y, maturity = 10y)
    "HUF": "",   # TODO: Hungary 7y govt yield  (GBI-EM maturity = 7y)
    "INR": "",   # TODO: India 7y govt yield    (GBI-EM maturity = 7y)
    "RON": "",   # TODO: Romania 5y govt yield  (GBI-EM maturity = 5y)
    "IDR": "",   # TODO: Indonesia 7y govt yield(GBI-EM maturity = 7y)
    "PLN": "",   # TODO: Poland 5y govt yield   (GBI-EM maturity = 5y)
    "CZK": "",   # TODO: Czech 5y govt yield    (GBI-EM maturity = 5y)
    "ILS": "",   # TODO: Israel 5y govt yield   (GBI-EM maturity = 5y)
    "KRW": "",   # TODO: Korea 3y govt yield    (GBI-EM maturity = 3y)
    "MYR": "",   # TODO: Malaysia 5y govt yield (GBI-EM maturity = 5y)
    "THB": "",   # TODO: Thailand 5y govt yield (GBI-EM maturity = 5y)
    "CNY": "",   # TODO: China 3y govt yield    (GBI-EM maturity = 3y)
}


# ═══════════════════════════════════════════════════════════════════════
# SECTION 7: GBI-EM INDEX WEIGHTS
# ═══════════════════════════════════════════════════════════════════════
# GBI-EM GD country weights (%).
# Option A: Single index ticker that has country weight breakdowns
# Option B: Individual country weight tickers
# Option C: Leave blank and provide via manual CSV (data/manual/gbiem_weights.csv)
#
# This is often sourced from JPM index publications rather than BBG.
# If you have a BBG source, fill in below. Otherwise use CSV fallback.

GBIEM_WEIGHT_TICKER: str = ""  # TODO: GBI-EM GD index weight ticker (if available)

# Per-country weight tickers (alternative to single index ticker)
GBIEM_WEIGHT_TICKERS: dict[str, str] = {
    "BRL": "",   # TODO: or provide weights via CSV
    "COP": "",
    "MXN": "",
    "PEN": "",
    "CLP": "",
    "ZAR": "",
    "HUF": "",
    "INR": "",
    "RON": "",
    "IDR": "",
    "PLN": "",
    "CZK": "",
    "ILS": "",
    "KRW": "",
    "MYR": "",
    "THB": "",
    "CNY": "",
}
