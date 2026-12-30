# Industrial Energy Optimiser

Plans when a battery or a large factory should buy and sell power on the German day-ahead market. It forecasts tomorrow's prices, finds the best schedule with a mixed-integer model, and checks the result against real prices.

**[Open the demo](https://connectashish028.github.io/industrial-energy-optimiser/)**: the 2026 results in the browser, no installation.

## Result: a battery in 2026

![Battery income in 2026 in EUR per MW per year: 86,507 with perfect prices, 71,493 with the price forecast, 69,514 with the prices of a week before, 69,191 with the prices of the day before](docs/year_2026.png)

**With the price forecast, a 10 MW / 20 MWh battery earns 71,493 EUR per MW per year. That is 83 % of the income with perfect prices.**

- **The forecast adds little.** It gains 2.3 points of the perfect income over last week's prices (95 % interval -0.2 to 5.2, so not proven) and 2.6 points over yesterday's prices (0.9 to 4.6).
- **It leaves out the grid operators' wind and solar forecasts**, because they come out after the auction. The stored weather forecast can still be newer than 12:00, so the result is slightly too good.
- **Wear is included** at 6 EUR per MWh charged or discharged.
- **It is day-ahead income only.** It has no intraday or reserve income and no fees.

The full table, the skipped days and the other assumptions are in the [details](docs/details.md).

## Result: an industrial site in 2026

A site with 8 MW of constant load, a 6 MW process for 8 hours a day, solar and the same battery saves **9.4 %** of its energy cost against a fixed day shift. Without the battery it saves 3.7 %. The plan uses the price forecast, includes battery wear and never needs a larger grid connection. See the [details](docs/details.md#the-industrial-site-in-2026).

## What is inside

| Part | What it does |
|---|---|
| Price forecast | XGBoost quantile model, refitted each month for the 2026 result |
| Battery optimiser | Mixed-integer model (linopy, HiGHS) with state of charge, efficiency and wear |
| Backtest | Plans each day with the forecast, then pays it at the real price |
| Industrial site | Moves a flexible process of more than 10 MW, with solar and a battery, to cheap hours |
| Procurement | Compares spot, fixed and hedged supply by cost and risk |
| Demo app | React and TypeScript on a FastAPI solver |

The reserve and intraday models run on made-up prices. They show the method, not real income.

## Run it

You need [uv](https://docs.astral.sh/uv/), and Node.js for the demo app.

```bash
uv sync
uv run pytest -q                                   # tests that need the full market data are skipped
uv run python scripts/run_year.py                  # recomputes the 2026 result, about 10 minutes
uv run python scripts/plot_year.py                 # draws the chart
```

To solve your own settings in the demo app, first get the market data (public sources, no token):

```bash
uv run python -m bessopt.data.refresh --rebuild
uv run python serve/flex_api.py                    # solver on http://localhost:8000
cd react-demo && npm install && npm run dev        # second terminal, app on http://localhost:5173
```

## License

Code: [MIT](LICENSE). Data: CC-BY 4.0 (SMARD / Bundesnetzagentur, Energy-Charts / Fraunhofer ISE, ENTSO-E, Open-Meteo).
