# Details

The short version is in the [README](../README.md).

## The battery result for 2026

A 10 MW / 20 MWh battery that trades only on the German day-ahead market, 1 January to 30 December 2026. Each day at 12:00, the plan picks tomorrow's schedule. The schedule is then paid at the real price.

| Plan made with | Income, EUR per MW per year | Share of perfect | Full cycles per year |
|---|---|---|---|
| Perfect prices (not possible in practice) | 86,507 | 100 % | 513 |
| **Price forecast, refitted each month** | **71,493** | **83 %** | 483 |
| Same prices as a week before | 69,514 | 80 % | 515 |
| Same prices as the day before | 69,191 | 80 % | 512 |

- **The gain from the forecast is small.** It is 2.3 points against the week-before rule (95 % interval -0.2 to 5.2, so not proven) and 2.6 points against the day-before rule (0.9 to 4.6).
- **Wear counts.** Income is after a wear cost of 6 EUR per MWh charged or discharged ([source and formula](../configs/assets.yaml)). At 0, 3, 10 and 15 EUR, the forecast plan earns 82,968, 76,894, 64,670 and 57,607 EUR per MW per year. Without a wear cost, the week-before rule is as good as the forecast.
- **The 1 h battery (10 MW / 10 MWh)** earns 36,955 EUR per MW per year with the forecast, 78 % of perfect.
- **Only inputs from before the auction.** The wind and solar forecasts of the grid operators come out at about 18:00, after the auction, so the model does not use them.

Limits: no intraday or reserve income, no grid or trading fees, every order fills at the auction price. The weather input is the stored forecast, which can be newer than the one from 12:00, so the forecast result is slightly too good. The result covers 358 of 364 days: 5 lack a price for the day itself or for a simple rule, and 25 October (clock change) lacks a full forecast. "Perfect" means perfect prices for one day at a time.

```bash
uv run python scripts/run_year.py    # recomputes all numbers from data/year_2026.parquet, about 10 minutes
```

A test in CI recomputes January and compares it with the published numbers. [`scripts/refit_forecasts.py`](../scripts/refit_forecasts.py) makes the forecasts.

## The industrial site in 2026

The site is an example, not a real customer. It has a constant load of 8 MW, a process of 6 MW that must run 8 hours a day, 10 MWp of solar and a 10 MW / 20 MWh battery. Each day the plan uses the price forecast. The site then pays the real day-ahead price. The reference is the same site with the process from 08:00 to 16:00 and an idle battery. It pays 10,270,254 EUR per year.

| Plan | Saving, EUR per year | Saving | Highest grid power |
|---|---|---|---|
| Process and battery | 963,976 | 9.4 % | 14 MW |
| Process only | 381,316 | 3.7 % | 14 MW |

- **The grid limit is the peak of the reference, 14 MW.** So the plan does not raise a grid fee that depends on the highest power.
- **Wear counts**, at 6 EUR per MWh charged or discharged, as for the battery alone.
- **Limits:** the process can stop and start at any quarter hour at no cost. The solar output comes from one average weather value for Germany, and the plan and the bill use the same value. 340 quarter hours lack this value and count as no sun. Grid fees and taxes are not included.
- The result covers 361 of 364 days. 8 and 9 August lack prices, and 25 October lacks a full forecast.

```bash
uv run python scripts/export_flex_react.py    # recomputes the numbers, about 2 minutes
```

## Assumptions

The models make these simplifications:

- **Price-taker.** No market impact; our dispatch never moves the clearing price.
- **Perfect fills at the clearing price.** Every committed MWh settles at the day-ahead price.
- **Market scope.** Day-ahead (full) + FCR + aFRR capacity (made-up but representative reserve prices, not real ones). The **intraday (IDC)** layer is a *simplified, perfect-foresight ceiling* on the value of intraday access (`market/intraday.py`, representative DA-ID spread) — not the full continuous order book or event-driven re-optimisation. aFRR *energy* activation, intraday auctions (IDA), and imbalance (reBAP) are out of scope. DA-only revenue is **lower than published full-stack benchmarks** — correct, not a bug.
- **No charge and discharge at the same time.** The day-ahead, reserve and industrial models enforce it with a binary variable. The intraday and CVaR models do not yet, so at negative prices they can plan both at once.
- **15-min MTU structural break (2025-09-30).** Models trained across it mix two regimes; the 2026 result is after the break.

## Architecture

```
data/      L0 ingestion → canonical 15-min DE-LU parquet   (vendored; no API token)
features/  leakage-safe point-in-time feature builders      (vendored; corrupt-future tested)
forecast/  probabilistic day-ahead price forecast           (vendored XGBoost quantile P10/P50/P90)
optimiser/ SoC-aware LP/MILP dispatch (linopy + HiGHS)       ← the heart
backtest/  oracle / value-capture replay + rolling-horizon MPC
market/    sequential five-market simulator + PICASSO buffer
risk/      CVaR + linear degradation overlay
```

The data, feature, and forecast layers are **vendored and adapted** from the sibling `loadforecast` project (a German day-ahead load and price forecaster). The bundled price model serves the demos. It was trained with forecasts that come out after the auction. Without them it does worse than "same prices as the day before", so the 2026 result does not use it. The genuine net-new engineering here is the **SoC-aware optimiser, the honest value-capture backtest, the MPC loop, the five-market simulator, and the risk overlay.**

Every prediction respects an **issue-time cutoff of D-1 12:00 Europe/Berlin** (the EPEX day-ahead gate). A "corrupt-future" test scrambles every post-cutoff value and asserts the resulting features are byte-identical — leakage is tested, not hoped for. The publication times are in [`availability.py`](../src/bessopt/features/availability.py).

## All commands

Dependencies are managed with [**uv**](https://docs.astral.sh/uv/). `uv sync` creates
`.venv` (CPython 3.11, pinned in `.python-version`), installs runtime + dev deps from the
committed `uv.lock`, and builds `bessopt` editable.

```bash
uv sync                       # create .venv + install everything (reproducible from uv.lock)

# 1. Verify install + tests (tests that need the full market data skip until step 2)
uv run pytest -q

# 2. (Optional) refresh the parquet from public APIs (no token needed)
uv run python -m bessopt.data.refresh --rebuild --start 2022-01-01

# 3. perfect-foresight oracle: €/MW/yr + SoC plots, 1h & 2h
uv run python scripts/run_oracle.py

# 4. VCR chart of the bundled price model
uv run python scripts/run_vcr.py

# 5. rolling-horizon MPC vs static-daily uplift
uv run python scripts/run_mpc.py

# 6. value stack: revenue by market (DA + FCR + aFRR), 1h vs 2h
uv run python scripts/run_valuestack.py

# 7. risk (CVaR efficient frontier) + degradation sensitivity
uv run python scripts/run_risk.py

# 7b. Intraday (IDC) — value of intraday access vs DA-ID spread (simplified)
uv run python scripts/run_idc.py

# 8. daily pipeline (score + next-day dispatch + log to MLflow)
uv run python -m bessopt.pipeline --window-days 60

# 9. dashboard: flexibility, procurement, battery
uv run streamlit run dashboards/app.py

# 10. Industrial flexibility — cost-optimal scheduling of a >10 MW consumer (MILP)
uv run python scripts/run_flex.py
```

## Two products, one engine

The same MILP/HiGHS core serves both sides of the meter:
- **Merchant battery** (revenue-max): day-ahead + reserves value stack, VCR backtest, MPC, CVaR.
- **Industrial consumer** (`bessopt/flex/`, cost-min): schedule a flexible process + on-site PV + battery against EPEX spot to minimise annual procurement cost, against the same site with a fixed day shift and an idle battery. See the Flexibility tab of the dashboard.

## Daily pipeline

`bessopt/pipeline.py` scores the trailing window, plans the next day, logs to MLflow (SQLite) and writes `outputs/results.json` and charts. The [GitHub Actions workflow](../.github/workflows/daily.yml) starts only by hand, because it needs live market data. [`tests.yml`](../.github/workflows/tests.yml) runs ruff and pytest on each pull request and on each push to `main`.
