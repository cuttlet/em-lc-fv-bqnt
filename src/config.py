"""
Configuration for EM Local Currency Bond Fair Value model.

All constants, country definitions, variable specs, and paths.
Reference: JPM "EM Quant Series: Fair Value in Local Currency Bonds" (Oct 2023).
"""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────

ROOT_DIR    = Path(__file__).parent.parent
DATA_DIR    = ROOT_DIR / "data"
CACHE_DIR   = DATA_DIR / "cache"
RESULTS_DIR = DATA_DIR / "results"
MANUAL_DIR  = DATA_DIR / "manual"

for _d in (CACHE_DIR, RESULTS_DIR, MANUAL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── Cache ────────────────────────────────────────────────────────────────────

CACHE_MAX_AGE_DAYS: int = 1

# ── Country Universe ─────────────────────────────────────────────────────────
# 18 EM countries from the paper (Figure 2)
# Key = currency code, value = (ISO3, display name)

COUNTRIES: dict[str, dict] = {
    "BRL": {"iso3": "BRA", "name": "Brazil",       "region": "LATAM"},
    "ZAR": {"iso3": "ZAF", "name": "South Africa", "region": "EMEA"},
    "COP": {"iso3": "COL", "name": "Colombia",     "region": "LATAM"},
    "TRY": {"iso3": "TUR", "name": "Türkiye",      "region": "EMEA"},
    "MXN": {"iso3": "MEX", "name": "Mexico",       "region": "LATAM"},
    "PEN": {"iso3": "PER", "name": "Peru",         "region": "LATAM"},
    "HUF": {"iso3": "HUN", "name": "Hungary",      "region": "CEE"},
    "INR": {"iso3": "IND", "name": "India",        "region": "ASIA"},
    "RON": {"iso3": "ROU", "name": "Romania",      "region": "CEE"},
    "IDR": {"iso3": "IDN", "name": "Indonesia",    "region": "ASIA"},
    "CLP": {"iso3": "CHL", "name": "Chile",        "region": "LATAM"},
    "PLN": {"iso3": "POL", "name": "Poland",       "region": "CEE"},
    "CZK": {"iso3": "CZE", "name": "Czech Rep.",   "region": "CEE"},
    "ILS": {"iso3": "ISR", "name": "Israel",       "region": "EMEA"},
    "KRW": {"iso3": "KOR", "name": "Korea",        "region": "ASIA"},
    "MYR": {"iso3": "MYS", "name": "Malaysia",     "region": "ASIA"},
    "THB": {"iso3": "THA", "name": "Thailand",     "region": "ASIA"},
    "CNY": {"iso3": "CHN", "name": "China",        "region": "ASIA"},
}

CCY_LIST: list[str] = list(COUNTRIES.keys())
ISO3_LIST: list[str] = [v["iso3"] for v in COUNTRIES.values()]

CCY_TO_ISO3: dict[str, str] = {k: v["iso3"] for k, v in COUNTRIES.items()}
ISO3_TO_CCY: dict[str, str] = {v: k for k, v in CCY_TO_ISO3.items()}

REGIONS: dict[str, list[str]] = {}
for _ccy, _info in COUNTRIES.items():
    REGIONS.setdefault(_info["region"], []).append(_ccy)

# TRY excluded from panel estimation (idiosyncratic dynamics) — included for display
PANEL_EXCLUDE: set[str] = {"TRY"}
PANEL_CURRENCIES: list[str] = [c for c in CCY_LIST if c not in PANEL_EXCLUDE]

# ── Dependent Variable ───────────────────────────────────────────────────────

# 10-year local currency government bond yield (%)
# Bloomberg tickers: e.g. "GIBRZ10Y Index" for Brazil
# These are fetched via bloomberg_client

# ── Explanatory Variables (Figure 7) ─────────────────────────────────────────

# Models with Realized Variables (ex-post)
REALIZED_VARIABLES: dict[str, dict] = {
    "ust_10y_real": {
        "label": "UST 10y Real Rate (%)",
        "transform": "end_of_month",
        "source": "fred",
        "description": "US 10y TIPS yield, end of month",
    },
    "policy_rate": {
        "label": "Central Bank Policy Rates (%)",
        "transform": "end_of_month",
        "source": "bloomberg",
        "description": "Domestic central bank policy rate, end of month",
    },
    "gdp_growth": {
        "label": "Real GDP Growth (%)",
        "transform": "yoy_1y_ago",
        "source": "bloomberg",
        "description": "Real GDP growth over one-year ago",
    },
    "current_account": {
        "label": "Current Account (%GDP)",
        "transform": "rolling_12m",
        "source": "bloomberg",
        "description": "Current account balance as % of GDP, 12M rolling average",
    },
    "budget_balance": {
        "label": "Budget Balance (%GDP)",
        "transform": "rolling_12m",
        "source": "bloomberg",
        "description": "Fiscal balance as % of GDP, 12M rolling average",
    },
    "govt_debt": {
        "label": "Government Debt (%GDP)",
        "transform": "rolling_12m",
        "source": "bloomberg",
        "description": "Government debt as % of GDP, 12M rolling average",
    },
}

# Models with Expectation Variables (ex-ante) — paper's preferred
EXPECTATION_VARIABLES: dict[str, dict] = {
    "ust_10y_real": {
        "label": "UST 10y Real Rate (%)",
        "transform": "end_of_month",
        "source": "fred",
        "description": "US 10y TIPS yield, end of month (same as realized)",
    },
    "policy_rate_exp": {
        "label": "Bloomberg CB Policy Rate Forecast (%)",
        "transform": "interpolated_quarterly",
        "source": "bloomberg",
        "description": "1Y ahead interpolated quarterly Bloomberg consensus forecasts",
    },
    "gdp_growth_exp": {
        "label": "Bloomberg GDP Growth Forecast (%)",
        "transform": "interpolated_yearly",
        "source": "bloomberg",
        "description": "1Y ahead interpolated yearly Bloomberg consensus forecasts",
    },
    "current_account_exp": {
        "label": "Bloomberg CA Forecast (%GDP)",
        "transform": "interpolated_yearly",
        "source": "bloomberg",
        "description": "1Y ahead interpolated yearly Bloomberg consensus forecasts",
    },
    "budget_balance_exp": {
        "label": "Bloomberg Budget Balance Forecast (%GDP)",
        "transform": "interpolated_yearly",
        "source": "bloomberg",
        "description": "1Y ahead interpolated yearly Bloomberg consensus forecasts",
    },
    "govt_debt": {
        "label": "Government Debt (%GDP)",
        "transform": "rolling_12m",
        "source": "bloomberg",
        "description": "Realized — used in both models (stable, policy-determined)",
    },
}

# Variable names used in regression (column names in the panel DataFrame)
REGRESSOR_NAMES: list[str] = [
    "ust_10y_real",
    "policy_rate",
    "gdp_growth",
    "current_account",
    "budget_balance",
    "govt_debt",
]

# ── Expected coefficient signs (economic priors) ─────────────────────────────
# From Figure 12: positive = higher fundamental → higher yield

EXPECTED_SIGNS: dict[str, int] = {
    "ust_10y_real":     1,    # higher US real rates → higher EM yields
    "policy_rate":      1,    # higher policy rate → higher yields
    "gdp_growth":       1,    # higher growth → tighter monetary → higher yields
    "current_account": -1,    # surplus → less risk → lower yields
    "budget_balance":  -1,    # surplus → less risk → lower yields
    "govt_debt":        1,    # more debt → higher risk premium → higher yields
}

# ── Model Parameters ─────────────────────────────────────────────────────────

SAMPLE_START: str = "2010-01-01"      # post-GFC, monthly
DATA_FREQ: str = "ME"                 # month-end

# Bayesian posterior simulation
N_POSTERIOR_DRAWS: int = 10_000       # from the paper
N_BOOTSTRAP_RESIDUALS: int = 10_000

# Backtest
BACKTEST_START: str = "2016-07-01"    # mid-2016, paper's starting point
OPEN_CI_LEVEL: float = 0.95          # open trade when outside 95% CI
CLOSE_CI_PERCENTILE: float = 0.80    # close when back within 80% CI
# Alternative close levels tested (Figure 16)
CLOSE_CI_LEVELS: list[float] = [0.75, 0.80, 0.85, 0.90]

# ── GBI-EM Extension ─────────────────────────────────────────────────────────
# Country-specific GBI-EM maturities (years) — varies 3–11y
# These determine which yield to model for the GBI-EM analysis

GBIEM_MATURITIES: dict[str, float] = {
    "BRL": 5.0,  "ZAR": 10.0, "COP": 7.0,  "MXN": 10.0,
    "PEN": 7.0,  "HUF": 7.0,  "INR": 7.0,  "RON": 5.0,
    "IDR": 7.0,  "CLP": 5.0,  "PLN": 5.0,  "CZK": 5.0,
    "ILS": 5.0,  "KRW": 3.0,  "MYR": 5.0,  "THB": 5.0,
    "CNY": 3.0,
}

# ── Display ──────────────────────────────────────────────────────────────────
# BQNT uses a light Jupyter theme — no dark overrides needed.
# Chart styling is handled in src/dashboard.py via plotly_white template.

REGION_COLOURS: dict[str, str] = {
    "LATAM": "#1f77b4",
    "EMEA":  "#ff7f0e",
    "CEE":   "#2ca02c",
    "ASIA":  "#d62728",
}
