# EM LC Bond Fair Value — Bayesian Framework for Local Currency Government Bonds

A Python implementation of a Bayesian fair value model for 10y EM local currency government bond yields, with a Streamlit dashboard for interactive analysis.

Based on: *JPMorgan EM Quant Series — Fair Value in Local Currency Bonds* (October 2023).

---

## What it does

- Estimates **fair value yields** for 10y local currency government bonds across 18 EM countries
- Uses a **Bayesian regression** that combines panel fixed effects (prior) with country-specific OLS (likelihood) to get consistent but heterogeneous coefficient estimates
- Simulates **prediction confidence intervals** via 10,000 posterior draws + bootstrap residuals
- Computes **Z-scores and deviations** from fair value for rich/cheap signals
- Supports **scenario analysis** — swap Bloomberg consensus for house forecasts
- Backtests a **systematic trading strategy** (open at 95% CI, close at 80% CI)
- Extends the framework to **GBI-EM yields** with bottom-up index aggregation
- Displays everything in a **Streamlit dashboard** with 6 tabs

---

## Model Overview

### Key Innovation: Bayesian Regression

Standard approaches have trade-offs:
- **Country-specific OLS**: flexible but overfits with small samples, produces inconsistent/wrong-sign coefficients
- **Panel Fixed Effects**: consistent betas but forces identical sensitivities across all countries

The **Bayesian approach** navigates this trade-off:

```
N(β_Post,i, Σ_Post,i) ∝ N(β_OLS,i, Σ_OLS,i) × N(β_FE, Σ_FE)
```

- **Prior**: Panel FE estimates (β_FE, Σ_FE) — what coefficients "should" look like based on the cross-section
- **Likelihood**: Country OLS estimates (β_OLS,i, Σ_OLS,i) — what the country's own data says
- **Posterior**: Weighted combination — more weight on the prior when country OLS is noisy, more weight on OLS when the country has strong data

Result: consistent estimates with correct economic signs while allowing meaningful cross-country heterogeneity.

### Dependent Variable

10-year local currency government bond yield (%), monthly end-of-month.

### Explanatory Variables (Figure 7)

The paper tests both **realized** (ex-post) and **expectations** (ex-ante) variables. Expectations outperform realized in both in-sample fit (R² 0.74 vs 0.56) and out-of-sample forecasting.

| Variable | Realized (ex-post) | Expectations (ex-ante) | Expected Sign |
|---|---|---|---|
| **UST 10y Real Rate** | End-of-month TIPS yield | Same | + |
| **Central Bank Policy Rate** | End-of-month | Bloomberg 1Y-ahead quarterly forecast | + |
| **Real GDP Growth** | YoY, 1-year lag | Bloomberg 1Y-ahead yearly forecast | + |
| **Current Account (%GDP)** | 12M rolling average | Bloomberg 1Y-ahead yearly forecast | − |
| **Budget Balance (%GDP)** | 12M rolling average | Bloomberg 1Y-ahead yearly forecast | − |
| **Government Debt (%GDP)** | 12M rolling average | 12M rolling average (same) | + |

### Currency Coverage

18 EM countries:

| Region | Currencies |
|---|---|
| **LATAM** | BRL, COP, MXN, PEN, CLP |
| **EMEA** | ZAR, TRY*, ILS |
| **CEE** | HUF, RON, PLN, CZK |
| **ASIA** | INR, IDR, KRW, MYR, THB, CNY |

*TRY excluded from panel estimation due to idiosyncratic dynamics.

---

## Gap Analysis vs Existing `em-fx-fv` Code

| Component | Available in em-fx-fv? | Status in this project |
|---|---|---|
| 10y EM LC bond yields | No (REER-based models) | **Bloomberg sketch** + CSV fallback |
| UST 10y real rate | FRED client exists | **Adapted** from FRED |
| Consensus forecasts | No | **Bloomberg sketch** + CSV fallback |
| Realized macro fundamentals | IMF/WB clients exist (annual) | **Bloomberg sketch** (needs monthly) |
| Fixed Effects Panel regression | Not present | **Fully built** |
| Country-specific OLS | Constrained OLS exists (different) | **Fully built** |
| Bayesian regression (core innovation) | Not present | **Fully built** |
| Posterior simulation + CI bootstrap | Not present | **Fully built** |
| Mean-reversion backtest (CI-based) | Z-score backtest exists (different logic) | **Fully built** |
| GBI-EM extension + index aggregation | Not present | **Fully built** |
| Scenario analysis | Pattern exists in BEER dashboard | **Fully built** |
| Streamlit dashboard | Full pattern exists | **Fully built** (6 tabs) |
| Caching infrastructure | Mature system | **Reused pattern** |

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
# Add your FRED API key
```

### 3. Provide data

**Option A — Bloomberg** (requires terminal + `blpapi`):
Implement the fetch methods in `data/bloomberg_client.py`.

**Option B — Manual CSV** (no Bloomberg needed):
Drop CSVs into `data/manual/` — see `data/manual/README.md` for formats.

At minimum you need `yields_10y.csv` and the fundamentals CSVs.

---

## Running

```bash
python run_model.py                       # expectations model (preferred)
python run_model.py --realized            # realized fundamentals
python run_model.py --no-cache            # force-refresh data
python run_model.py --skip-backtest       # skip backtesting (faster)
python run_model.py --skip-gbiem          # skip GBI-EM extension
```

### Launch the dashboard

```bash
streamlit run dashboard.py
```

---

## Project Structure

```
em-lc-fv/
│
├── run_model.py              Main pipeline (5 steps)
├── dashboard.py              Streamlit app (6 tabs)
├── requirements.txt
├── .env.example
│
├── data/
│   ├── bloomberg_client.py   Bloomberg wrapper (SKETCH — needs implementation)
│   ├── fred_client.py        FRED: UST 10y TIPS yield
│   ├── data_loader.py        Unified loader + panel builder
│   ├── cache/                Parquet cache (auto)
│   ├── results/              Model output (pickle + CSV)
│   └── manual/               Drop data CSVs here
│
└── src/
    ├── config.py             Constants, countries, variable specs, parameters
    ├── panel_model.py        Fixed Effects panel (within-estimator OLS)
    ├── ols_model.py          Country-specific OLS regressions
    ├── bayesian_model.py     Bayesian combination (prior + likelihood → posterior)
    ├── backtest.py           Monthly rolling backtest (CI-based open/close)
    ├── gbiem.py              GBI-EM extension (multi-maturity, index aggregation)
    └── scenario.py           Scenario analysis (swap forecasts)
```

---

## Dashboard Tabs

| Tab | Contents | Paper Reference |
|---|---|---|
| **Current Valuations** | Z-score bar chart, yields vs CI chart, summary table | Figures 1, 3, 13, 14 |
| **Historical Fit** | Per-country actual vs fitted yield time series | Annex 1 |
| **Coefficients** | Bayesian betas per country + Panel FE, with p-values | Figure 12 |
| **Backtest** | Cumulative strategy return, per-country metrics, trade log | Figures 16, 17 |
| **Scenario Analysis** | Editable fundamentals table, re-computed fair values | Figures 5, 15 |
| **GBI-EM** | Index-level fair value, country contributions, yield vs CI | Figures 6, 18, 19, 20 |

---

## Pipeline Steps

1. **Load Data** — Bloomberg or manual CSV → monthly panel [date, ccy, yield_10y, regressors]
2. **Panel Fixed Effects** — within-estimator OLS on demeaned data → β_FE, Σ_FE (prior)
3. **Country OLS + Bayesian** — per-country OLS → β_OLS,i, Σ_OLS,i → posterior combination → β_Post,i, Σ_Post,i → 10,000-draw CI simulation
4. **Backtest** — rolling monthly re-estimation from mid-2016, open at 95% CI, close at 80% CI, return = position × yield change
5. **GBI-EM** — same framework on GBI-EM maturities, aggregate via index weights

---

## Key Parameters

All in `src/config.py`:

| Parameter | Value | Description |
|---|---|---|
| `SAMPLE_START` | `2010-01-01` | Post-GFC sample start |
| `N_POSTERIOR_DRAWS` | `10,000` | Draws from posterior for CI |
| `N_BOOTSTRAP_RESIDUALS` | `10,000` | Bootstrap draws for prediction CI |
| `OPEN_CI_LEVEL` | `0.95` | Open trade when outside 95% CI |
| `CLOSE_CI_PERCENTILE` | `0.80` | Close when back within 80% CI |
| `BACKTEST_START` | `2016-07-01` | First backtest month |
| `PANEL_EXCLUDE` | `{TRY}` | Excluded from panel estimation |

---

## Backtesting Strategy

### Signal Logic
- **Open long duration** (expect yield to fall): when actual yield > 97.5th percentile of fair value distribution
- **Open short duration** (expect yield to rise): when actual yield < 2.5th percentile
- **Close**: when yield returns within 10th–90th percentile range (80% CI)

### Return Calculation
```
return_c,t = P_c,t × Δi_c,t
```
Where P is position (+1 long duration, −1 short, 0 flat) and Δi is the monthly yield change in bp. Long duration profits when yields fall.

### Results from the Paper
- **66 total trades**, average holding period of **5 months**
- **39bp average monthly yield convergence**
- **Sharpe ratio 1.32** (at 80% CI close level)
- Profitable for **all but one** country in sample

---

## Relationship to em-fx-fv

| | em-fx-fv (BEER/FEER) | em-lc-fv |
|---|---|---|
| **Dependent variable** | REER (real effective exchange rate) | 10y LC bond yield |
| **Model type** | BEER-MIDAS regression / FEER | Bayesian panel + country OLS |
| **Fundamentals** | GDP per cap, debt, CA, ToT, real rates | UST real rate, policy rate, GDP, CA, budget, debt |
| **Innovation** | MIDAS for mixed-frequency, netting-off | Bayesian prior-likelihood combination |
| **Signal** | Z-score of REER vs fair value | CI-based (95% open / 80% close) |
| **Frequency** | Quarterly | Monthly |

**Reused patterns:** Streamlit architecture, caching, logging conventions, data client structure, pickle + CSV output, project layout.
