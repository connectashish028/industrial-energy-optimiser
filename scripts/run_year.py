"""The 2026 result: what a battery earns with a forecast, with a simple rule and with perfect prices.

Each day at 12:00 every plan picks its schedule for the next day, and the schedule
is paid at the real day-ahead price. All plans use the same battery and the same
days. Prices and forecasts come from data/year_2026.parquet, so no download is
needed. About 10 minutes on 4 cores. Writes outputs/year_2026.json and
outputs/year_2026_daily.csv:

    uv run python scripts/run_year.py
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date
from functools import partial

import numpy as np
import pandas as pd

from bessopt.backtest.baselines import seasonal_naive_price_predict
from bessopt.backtest.oracle import daterange, run_oracle
from bessopt.backtest.replay import run_replay
from bessopt.config import REPO_ROOT, load_assets
from bessopt.optimiser.annualise import eur_per_mw_year
from bessopt.optimiser.spec import BatterySpec

DATA = REPO_ROOT / "data" / "year_2026.parquet"
START, END = date(2026, 1, 1), date(2026, 12, 30)
WEAR_COSTS = (0.0, 3.0, 10.0, 15.0)  # next to the value in configs/assets.yaml

PLANS = {
    "forecast": lambda df, issue: df[["p10", "p50", "p90"]],
    "week_before": partial(seasonal_naive_price_predict, lag_days=7),
    "day_before": partial(seasonal_naive_price_predict, lag_days=1),
}


def daily_result(plan: str, spec: BatterySpec, start: date = START, end: date = END) -> pd.DataFrame:
    """Income after wear (EUR), full cycles and price error of `plan` per day."""
    df = pd.read_parquet(DATA)
    if plan == "perfect":
        days = run_oracle(df, spec, start, end).per_day.set_index("date")
        return pd.DataFrame({"income": days.revenue, "cycles": days.cycles, "price_error": 0.0})
    result = run_replay(df, PLANS[plan], spec, start, end, progress=False)
    log = result.dispatch_log
    flow = (log.charge_mw + log.discharge_mw) * spec.slot_hours / (2 * spec.energy_mwh)
    cycles = flow.groupby(log.target_ts.dt.tz_convert("Europe/Berlin").dt.date).sum()
    days = result.per_day.set_index("date")
    return pd.DataFrame({"income": days.rev_forecast, "cycles": cycles, "price_error": days.mae_day})


def gain_interval(income: pd.DataFrame, baseline: str) -> list[float]:
    """95 % interval of (forecast - baseline) / perfect. It draws whole weeks, because days are alike."""
    week = pd.to_datetime(income.index).to_period("W")
    weeks = income.groupby(week).sum()
    draws = np.random.default_rng(0).integers(0, len(weeks), size=(5000, len(weeks)))
    total = {c: weeks[c].to_numpy()[draws].sum(axis=1) for c in weeks}
    gain = (total["forecast"] - total[baseline]) / total["perfect"]
    return [round(float(x), 4) for x in np.percentile(gain, [2.5, 97.5])]


def summarise(daily: dict[str, pd.DataFrame], spec: BatterySpec) -> tuple[dict, pd.DataFrame]:
    """Score all plans on the days that every plan has."""
    income = pd.concat({p: d.income for p, d in daily.items()}, axis=1).dropna()
    skipped = [str(d) for d in daterange(START, END) if d not in income.index]
    share = income.sum() / income.perfect.sum()
    summary = {
        "days": len(income),
        "skipped_days": skipped,
        "plans": {
            p: {
                "eur_per_mw_year": round(eur_per_mw_year(income[p].sum(), len(income), spec.power_mw)),
                "share_of_perfect": round(float(share[p]), 4),
                "cycles_per_year": round(float(d.cycles[income.index].mean()) * 365),
                "price_error_eur_mwh": round(float(d.price_error[income.index].mean()), 1),
            }
            for p, d in daily.items()
        },
        "forecast_gain_95": {b: gain_interval(income, b) for b in ("week_before", "day_before")},
    }
    return summary, income


def main() -> int:
    assets = load_assets()
    two_hours = assets["asset_2h"]
    cases = dict(assets) | {
        f"asset_2h, wear {w:g}": replace(two_hours, deg_cost_eur_per_mwh=w) for w in WEAR_COSTS
    }
    plans = ("perfect", *PLANS)
    with ProcessPoolExecutor(4) as pool:
        jobs = {(c, p): pool.submit(daily_result, p, spec) for c, spec in cases.items() for p in plans}
        results = {key: job.result() for key, job in jobs.items()}

    out = {"window": [str(START), str(END)],
           "forecast_repo_commit": pd.read_parquet(DATA).attrs["forecast_repo_commit"], "cases": {}}
    for case, spec in cases.items():
        summary, income = summarise({p: results[case, p] for p in plans}, spec)
        out["cases"][case] = {"wear_eur_per_mwh": spec.deg_cost_eur_per_mwh, **summary}
        if case == "asset_2h":
            income.round(2).to_csv(REPO_ROOT / "outputs" / "year_2026_daily.csv", index_label="date")

        print(f"\n{case}: wear {spec.deg_cost_eur_per_mwh:g} EUR/MWh, {summary['days']} days")
        print(pd.DataFrame(summary["plans"]).T.to_string())
        print("forecast gain, 95 % interval:", summary["forecast_gain_95"])
    print("\nSkipped days:", ", ".join(summary["skipped_days"]))
    (REPO_ROOT / "outputs" / "year_2026.json").write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
