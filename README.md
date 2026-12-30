# Industrial Energy Optimiser

A German (DE-LU) power-market optimiser across the **forecast → procurement → flexibility** lifecycle,
plus a merchant-battery value-capture engine. A Python core (linopy + HiGHS, XGBoost) behind a FastAPI
service, with React/TypeScript and Streamlit front-ends.

## Interactive demo — forecast → procurement → flexibility

A **React + TypeScript** front-end over a **Python / FastAPI** solver:

- **Forecasting** — XGBoost quantile day-ahead price model, scored by the share of the perfect income that it reaches (**value capture, VCR**).
- **Procurement** — spot vs fixed vs hedged: the cost-vs-certainty frontier.
- **Flexibility** — a **MILP** (HiGHS) scheduling a >10 MW industrial consumer into the cheapest hours;
  solve one day or the full window live, **perfect-foresight vs forecast**.

```bash
uv sync                                            # Python deps (CPython 3.11, via uv)
uv run python -m bessopt.data.refresh --rebuild    # fetch DE market data (no API token; ~1 min)
uv run python serve/flex_api.py                    # solver API -> http://localhost:8000
# then, in a second terminal:
cd react-demo && npm install && npm run dev        # app -> http://localhost:5173
```

> The market parquet is gitignored — the refresh above rebuilds it (public SMARD / Energy-Charts /
> Open-Meteo, no token). The bundled price-model checkpoint means the forecaster runs out of the box.

## The battery result for 2026

A 10 MW / 20 MWh battery that trades only on the German day-ahead market, 1 January to 30 December 2026. Each day at 12:00, the plan picks tomorrow's schedule. The schedule is then paid at the real price.

| Plan made with | Income, EUR per MW per year | Share of perfect | Full cycles per year |
|---|---|---|---|
| Perfect prices (not possible in practice) | 86,507 | 100 % | 513 |
| **Price forecast, refitted each month** | **71,493** | **83 %** | 483 |
| Same prices as a week before | 69,514 | 80 % | 515 |
| Same prices as the day before | 69,191 | 80 % | 512 |

- **The gain from the forecast is small.** It is 2.3 points against the week-before rule (95 % interval -0.2 to 5.2, so not proven) and 2.6 points against the day-before rule (0.9 to 4.6).
- **Wear counts.** Income is after a wear cost of 6 EUR per MWh charged or discharged ([source and formula](configs/assets.yaml)). At 0, 3, 10 and 15 EUR, the forecast plan earns 82,968, 76,894, 64,670 and 57,607 EUR per MW per year. Without a wear cost, the week-before rule is as good as the forecast.
- **The 1 h battery (10 MW / 10 MWh)** earns 36,955 EUR per MW per year with the forecast, 78 % of perfect.
- **Only inputs from before the auction.** The wind and solar forecasts of the grid operators come out at about 18:00, after the auction, so the model does not use them.

Limits: no intraday or reserve income, no grid or trading fees, every order fills at the auction price. The weather input is the stored forecast, which can be newer than the one from 12:00, so the forecast result is slightly too good. The result covers 358 of 364 days: 5 lack a price for the day itself or for a simple rule, and 25 October (clock change) lacks a full forecast. "Perfect" means perfect prices for one day at a time.

```bash
uv run python scripts/run_year.py    # recomputes all numbers from data/year_2026.parquet, about 10 minutes
```

A test in CI recomputes January and compares it with the published numbers. [`scripts/refit_forecasts.py`](scripts/refit_forecasts.py) makes the forecasts.

## The asset (and why two of it)

The 1h and 2h assets differ **only** in energy capacity (10 vs 20 MWh). Running the identical optimiser at both durations is the cleanest way to surface the duration economics — and, once the PICASSO reserve buffer is modelled (Phase 5), to *derive* (not assert) why the 2h asset is worth meaningfully more.

## Loud assumptions (state them, don't hide them)

This MVP makes deliberate simplifications. Naming them is what separates understanding the model from running it:

- **Price-taker.** No market impact; our dispatch never moves the clearing price.
- **Perfect fills at the clearing price.** Every committed MWh settles at the day-ahead price.
- **Market scope.** Day-ahead (full) + FCR + aFRR capacity (M5, representative reserve prices). The **intraday (IDC)** layer is a *simplified, perfect-foresight ceiling* on the value of intraday access (`market/intraday.py`, representative DA-ID spread) — not the full continuous order book or event-driven re-optimisation. aFRR *energy* activation, intraday auctions (IDA), and imbalance (reBAP) are out of scope. DA-only revenue is **lower than published full-stack benchmarks** — correct, not a bug. State the scope of every number.
- **No charge and discharge at the same time.** The day-ahead, reserve and industrial models enforce it with a binary variable. The intraday and CVaR models do not yet, so at negative prices they can plan both at once.
- **15-min MTU structural break (2025-09-30).** Models trained across it mix two regimes; the 2026 result is after the break.

## Architecture (six layers, built bottom-up)

```
data/      L0 ingestion → canonical 15-min DE-LU parquet   (vendored; no API token)
features/  leakage-safe point-in-time feature builders      (vendored; corrupt-future tested)
forecast/  probabilistic day-ahead price forecast           (vendored XGBoost quantile P10/P50/P90)
optimiser/ SoC-aware LP/MILP dispatch (linopy + HiGHS)       ← the heart
backtest/  oracle / value-capture replay + rolling-horizon MPC
market/    sequential five-market simulator + PICASSO buffer (Phase 5)
risk/      CVaR + linear degradation overlay                 (Phase 6)
```

The data, feature, and forecast layers are **vendored and adapted** from the sibling `loadforecast` project (a German day-ahead load and price forecaster). The bundled price model serves the demos. It was trained with forecasts that come out after the auction. Without them it does worse than "same prices as the day before", so the 2026 result does not use it. The genuine net-new engineering here is the **SoC-aware optimiser, the honest value-capture backtest, the MPC loop, the five-market simulator, and the risk overlay.**

Every prediction respects an **issue-time cutoff of D-1 12:00 Europe/Berlin** (the EPEX day-ahead gate). A "corrupt-future" test scrambles every post-cutoff value and asserts the resulting features are byte-identical — leakage is tested, not hoped for. The publication times are in [`availability.py`](src/bessopt/features/availability.py).

## Quickstart

Dependencies are managed with [**uv**](https://docs.astral.sh/uv/). `uv sync` creates
`.venv` (CPython 3.11, pinned in `.python-version`), installs runtime + dev deps from the
committed `uv.lock`, and builds `bessopt` editable.

```bash
# from bess-optimiser/
uv sync                       # create .venv + install everything (reproducible from uv.lock)

# 1. Verify install + tests (tests that need the full market data skip until step 2)
uv run pytest -q

# 2. (Optional) refresh the parquet from public APIs (no token needed)
uv run python -m bessopt.data.refresh --rebuild --start 2022-01-01

# 3. Phase 1 — perfect-foresight oracle: €/MW/yr + SoC plots, 1h & 2h
uv run python scripts/run_oracle.py

# 4. Phase 3 — VCR chart of the bundled price model
uv run python scripts/run_vcr.py

# 5. Phase 4 — rolling-horizon MPC vs static-daily uplift
uv run python scripts/run_mpc.py

# 6. Phase 5 — value stack: revenue by market (DA + FCR + aFRR), 1h vs 2h
uv run python scripts/run_valuestack.py

# 7. Phase 6 — risk (CVaR efficient frontier) + degradation sensitivity
uv run python scripts/run_risk.py

# 7b. Intraday (IDC) — value of intraday access vs DA-ID spread (simplified)
uv run python scripts/run_idc.py

# 8. Phase 7 — daily pipeline (score + next-day dispatch + log to MLflow)
uv run python -m bessopt.pipeline --window-days 60

# 9. Phase 7 — operator dashboard (incl. the "Industrial flex" tab)
uv run streamlit run dashboards/app.py

# 10. Industrial flexibility — cost-optimal scheduling of a >10 MW consumer (MILP)
uv run python scripts/run_flex.py
```

## Two products, one engine

The same MILP/HiGHS core serves both sides of the meter:
- **Merchant battery** (revenue-max): day-ahead + reserves value stack, VCR backtest, MPC, CVaR.
- **Industrial consumer** (`bessopt/flex/`, cost-min): schedule a flexible process + on-site PV + battery against EPEX spot to minimise annual procurement cost, against the same site with a fixed day shift and an idle battery. See the dashboard's **🏭 Industrial flex** tab.

## Productionisation (lightweight, gate-closure paced)

- **Daily pipeline** (`bessopt/pipeline.py`): load → score the trailing window (VCR/τ/€per-MW-yr, 1h & 2h) → next-day forecast + dispatch → log to **MLflow** (SQLite backend) → write `outputs/results.json` + charts. No Airflow — a `GitHub Actions` cron (`.github/workflows/daily.yml`) runs it after the day-ahead settles and commits the refreshed dashboard artifacts; `tests.yml` runs ruff + pytest on every push.
- **Dashboard** (`dashboards/app.py`): a Streamlit app with two parts — (1) **"Simulate your BESS"**: an interactive what-if where you set power / energy / efficiency / SoC band / **degradation cost (0–40 €/MWh slider)** and get live economics (€/MW/yr, cycling, SoC plot, DA+FCR+aFRR split) via `bessopt/simulate.py`; and (2) a viewer of the daily pipeline outputs (value capture, value stack, CVaR frontier, next-day dispatch, freshness badge).
- The workflows activate once the repo is pushed to a GitHub remote (`git init` + push). Latency is not a concern — the loop is paced by the D-1 12:00 gate.

Common uv commands: `uv add <pkg>` (add a runtime dep), `uv add --dev <pkg>` (dev dep),
`uv lock --upgrade` (refresh the lockfile), `uv sync --no-dev` (production install).

## Roadmap

| Milestone | Deliverable |
|---|---|
| **M0** Data layer + as-of helper | Point-in-time-correct DE-LU 15-min dataset |
| **M1** Perfect-foresight optimiser | SoC plots + oracle €/MW/yr, 1h vs 2h |
| **M2** Probabilistic price forecast | P10/P50/P90 through the as-of helper |
| **M3** ⭐ Headline VCR chart | Oracle vs forecast revenue, VCR annotated |
| **M4** Rolling-horizon MPC | Uplift over static daily solve |
| **M5** ⭐ Value-stack + PICASSO | ✅ Revenue-by-market (DA+FCR+aFRR); 1h-vs-2h mix derived from the buffer |
| **M6** Risk + degradation | ✅ CVaR efficient frontier + linear throughput-cost sensitivity |
| **M7** Productionisation | ✅ Daily pipeline + MLflow + Streamlit dashboard + GitHub Actions cron |

Reserve prices in M5 are **representative** (`data/sources/regelleistung.py`) until the live
regelleistung.net feed is wired — the reserve revenue magnitudes illustrate the mechanism, not actuals.

## License

MIT. Data: CC-BY 4.0 (SMARD / Bundesnetzagentur, Energy-Charts / Fraunhofer ISE, ENTSO-E).
