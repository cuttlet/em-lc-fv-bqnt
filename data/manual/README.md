# Manual Data (CSV Fallback)

Drop CSVs here if BQL is unavailable (e.g., offline development).

All files: first column = date (month-end), remaining columns = currency codes.

## Required Files

| File | Description |
|---|---|
| `yields_10y.csv` | 10y LC govt bond yields (%) |
| `ust_10y_real.csv` | US 10y TIPS yield (%) — single column |

## Expectations Model

| File | Description |
|---|---|
| `policy_rate_exp.csv` | CB rate forecasts (1Y-ahead, interpolated) |
| `gdp_growth_exp.csv` | GDP growth forecasts (1Y-ahead, interpolated) |
| `current_account_exp.csv` | CA %GDP forecasts (1Y-ahead, interpolated) |
| `budget_balance_exp.csv` | Budget balance %GDP forecasts (1Y-ahead, interpolated) |

## Realized Model

| File | Description |
|---|---|
| `policy_rate.csv` | Central bank policy rates (%) |
| `gdp_growth.csv` | Real GDP growth YoY (%) |
| `current_account.csv` | Current account %GDP (12M rolling avg) |
| `budget_balance.csv` | Budget balance %GDP (12M rolling avg) |
| `govt_debt.csv` | Government debt %GDP (12M rolling avg) |

## GBI-EM (Optional)

| File | Description |
|---|---|
| `gbiem_yields.csv` | Country-specific GBI-EM yields |
| `gbiem_weights.csv` | GBI-EM GD country index weights (%) |

## Format Example

```csv
date,BRL,ZAR,COP,TRY,MXN,PEN,HUF,INR,RON,IDR,CLP,PLN,CZK,ILS,KRW,MYR,THB,CNY
2010-01-31,13.20,8.50,8.80,9.50,8.30,7.20,8.80,7.60,7.90,10.10,6.20,6.10,4.30,4.80,5.50,4.20,3.80,3.50
```
