# Manual Data

Drop data CSVs here if you don't have Bloomberg access.

## Required Files

### 10y Bond Yields (`yields_10y.csv`)
Monthly end-of-month 10y local currency government bond yields (%).
```csv
date,BRL,ZAR,COP,TRY,MXN,PEN,HUF,INR,RON,IDR,CLP,PLN,CZK,ILS,KRW,MYR,THB,CNY
2010-01-31,13.20,8.50,8.80,9.50,8.30,7.20,8.80,7.60,7.90,10.10,6.20,6.10,4.30,4.80,5.50,4.20,3.80,3.50
...
```

### Consensus Forecasts (for expectations model)

One file per variable:

- `policy_rate_exp.csv` — Bloomberg CB rate forecasts (1Y ahead, interpolated quarterly)
- `gdp_growth_exp.csv` — Bloomberg GDP growth forecasts (1Y ahead, interpolated yearly)
- `current_account_exp.csv` — Bloomberg CA %GDP forecasts (1Y ahead, interpolated yearly)
- `budget_balance_exp.csv` — Bloomberg budget balance %GDP forecasts (1Y ahead, interpolated yearly)

### Realized Fundamentals (for realized model)

- `policy_rate.csv` — Central bank policy rates (%)
- `gdp_growth.csv` — Real GDP growth YoY (%)
- `current_account.csv` — Current account %GDP (12M rolling avg)
- `budget_balance.csv` — Budget balance %GDP (12M rolling avg)
- `govt_debt.csv` — Government debt %GDP (12M rolling avg)

### GBI-EM Data (optional, for Section 5 extension)

- `gbiem_yields.csv` — Country-specific GBI-EM yields
- `gbiem_weights.csv` — GBI-EM GD country index weights (%)

All files: first column = date (month-end), remaining columns = currency codes.
