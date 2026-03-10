# EM LC Bond Fair Value — BQNT

Bayesian fair value model for 10y EM local currency government bond yields, built for Bloomberg BQNT.

Based on: *JPMorgan EM Quant Series — Fair Value in Local Currency Bonds* (October 2023).

---

## Quick Start

1. **Fill in identifiers** — Open `identifiers.py` and add Bloomberg tickers for your universe (see comments for guidance)
2. **Open the notebook** — `em_lc_fv.ipynb`
3. **Run cells 1–3** — Loads data via BQL, estimates the model, and launches the interactive dashboard

---

## What It Does

- Estimates **fair value yields** for 10y LC government bonds across 18 EM countries
- **Bayesian regression** combines panel fixed effects (prior) with country-specific OLS (likelihood)
- Simulates **prediction confidence intervals** via 10,000 posterior draws + bootstrap residuals
- Computes **Z-scores and deviations** from fair value for rich/cheap signals
- Supports **scenario analysis** — swap consensus for house forecasts
- Backtests a **systematic trading strategy** (open at 95% CI, close at 80% CI)
- Extends the framework to **GBI-EM yields** with bottom-up index aggregation
- Interactive **ipywidgets dashboard** with 6 tabs

---

## Project Structure

```
em-lc-fv-bqnt/
├── em_lc_fv.ipynb            Main notebook (run model + dashboard)
├── identifiers.py            Bloomberg tickers — FILL THIS IN
├── run_model.py              Pipeline (importable + CLI)
├── README.md
├── requirements.txt
│
├── data/
│   ├── bql_client.py         BQL data fetcher
│   ├── data_loader.py        Unified loader (BQL → CSV fallback)
│   ├── cache/                Parquet cache (auto)
│   ├── results/              Model output (pickle + CSV)
│   └── manual/               Drop CSV data here (offline fallback)
│
└── src/
    ├── config.py             Constants, countries, parameters
    ├── dashboard.py          ipywidgets dashboard (6 tabs)
    ├── panel_model.py        Fixed Effects panel regression
    ├── ols_model.py          Country-specific OLS
    ├── bayesian_model.py     Bayesian posterior combination
    ├── backtest.py           Monthly rolling backtest
    ├── gbiem.py              GBI-EM extension + index aggregation
    └── scenario.py           Scenario analysis
```

---

## Data Pipeline

All data flows through **BQL** (`data/bql_client.py`), which reads tickers from `identifiers.py`.

| Data | BQL Source | Fallback |
|---|---|---|
| 10y LC bond yields | Generic govt yield tickers | `data/manual/yields_10y.csv` |
| UST 10y real rate | TIPS yield ticker | `data/manual/ust_10y_real.csv` |
| Consensus forecasts | Survey CY/NY tickers (interpolated) | `data/manual/policy_rate_exp.csv`, etc. |
| Realized fundamentals | Macro tickers (with transforms) | `data/manual/policy_rate.csv`, etc. |
| GBI-EM yields | Maturity-specific govt tickers | `data/manual/gbiem_yields.csv` |
| GBI-EM weights | Index weight tickers | `data/manual/gbiem_weights.csv` |

### `identifiers.py` — What to Fill In

| Section | What | How Many |
|---|---|---|
| **YIELD_10Y_TICKERS** | Generic 10y govt yield per country | 18 tickers |
| **UST_REAL_TICKER** | US 10y TIPS yield | 1 ticker |
| **POLICY_RATE_TICKERS** | CB policy rates per country | 18 tickers |
| **Consensus (4 blocks)** | CY/NY pairs for rate, GDP, CA, budget | 4 × 18 pairs |
| **Realized (4 blocks)** | GDP, CA, budget, debt per country | 4 × 18 tickers |
| **GBI-EM yields** | Maturity-specific yields per country | 17 tickers |
| **GBI-EM weights** | Index weights per country | 17 tickers |

---

## Model Overview

### Bayesian Regression (Core Innovation)

```
N(β_Post,i, Σ_Post,i) ∝ N(β_OLS,i, Σ_OLS,i) × N(β_FE, Σ_FE)
```

- **Prior**: Panel FE estimates — what coefficients "should" look like from the cross-section
- **Likelihood**: Country OLS — what the country's own data says
- **Posterior**: Weighted combination — more weight on prior when OLS is noisy

### Explanatory Variables

| Variable | Realized | Expectations | Expected Sign |
|---|---|---|---|
| UST 10y Real Rate | End-of-month TIPS | Same | + |
| CB Policy Rate | End-of-month | 1Y-ahead quarterly forecast | + |
| Real GDP Growth | YoY, 1Y lag | 1Y-ahead yearly forecast | + |
| Current Account (%GDP) | 12M rolling avg | 1Y-ahead yearly forecast | − |
| Budget Balance (%GDP) | 12M rolling avg | 1Y-ahead yearly forecast | − |
| Government Debt (%GDP) | 12M rolling avg | Same (always realized) | + |

### Coverage: 18 EM Countries

| Region | Currencies |
|---|---|
| LATAM | BRL, COP, MXN, PEN, CLP |
| EMEA | ZAR, TRY*, ILS |
| CEE | HUF, RON, PLN, CZK |
| ASIA | INR, IDR, KRW, MYR, THB, CNY |

*TRY excluded from panel estimation due to idiosyncratic dynamics.

---

## Dashboard Tabs

| Tab | Contents |
|---|---|
| **Valuations** | Z-score bar chart, yields vs CI, summary table |
| **Historical Fit** | Per-country actual vs fitted time series |
| **Coefficients** | Bayesian betas + Panel FE estimates |
| **Backtest** | Cumulative return, per-country metrics, trade log |
| **Scenario** | Editable fundamentals, re-computed fair values |
| **GBI-EM** | Index-level fair value, country contributions |

---

## Key Parameters

All in `src/config.py`:

| Parameter | Value | Description |
|---|---|---|
| `SAMPLE_START` | `2010-01-01` | Post-GFC sample start |
| `N_POSTERIOR_DRAWS` | 10,000 | Posterior draws for CI |
| `OPEN_CI_LEVEL` | 0.95 | Open trade outside 95% CI |
| `CLOSE_CI_PERCENTILE` | 0.80 | Close within 80% CI |
| `BACKTEST_START` | `2016-07-01` | First backtest month |
| `PANEL_EXCLUDE` | {TRY} | Excluded from panel estimation |
