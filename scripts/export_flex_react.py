"""The 2026 result of the industrial site, for the Flexibility tab of the React app.

Each day the plan uses the price forecast from data/year_2026.parquet. It is then
charged at the real price, plus battery wear, and compared with a fixed day shift
and an idle battery. No download is needed. About 2 minutes. Writes
react-demo/src/data/flex.json:

    uv run python scripts/export_flex_react.py
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from bessopt.backtest.oracle import daterange
from bessopt.config import REPO_ROOT, load_data_config
from bessopt.data.loader import target_index_for
from bessopt.flex import ConsumerSpec, naive_cost, optimise_day
from bessopt.flex.pv import pv_available

START, END = date(2026, 1, 1), date(2026, 12, 30)
OUT = REPO_ROOT / "react-demo" / "src" / "data" / "flex.json"
SITE = ConsumerSpec()
SITES = {"with_battery": SITE, "process_only": replace(SITE, battery=None)}


@dataclass
class SiteDay:
    saving: float
    reference_cost: float
    chart: dict


def site_days(spec: ConsumerSpec, start: date = START, end: date = END) -> dict[date, SiteDay]:
    """Saving and 15-min plan of each day that has all prices and forecasts."""
    df = pd.read_parquet(REPO_ROOT / "data" / "year_2026.parquet")
    price_col = load_data_config()["price_col"]
    soc = spec.battery.soc_min_mwh if spec.battery else None
    days = {}
    for day in daterange(start, end):
        slots = target_index_for(day)
        rows = df.reindex(slots)
        price, forecast = rows[price_col].to_numpy(float), rows["p50"].to_numpy(float)
        if np.isnan(price).any() or np.isnan(forecast).any():
            continue
        pv = pv_available(df, slots, spec.pv_capacity_mwp)
        plan = optimise_day(forecast, pv, spec, soc_init=soc)
        soc = plan.soc_end_mwh if spec.battery else None
        reference_cost, reference_grid = naive_cost(price, pv, spec)
        days[day] = SiteDay(
            saving=reference_cost - plan.cost_at(price, spec.slot_hours),
            reference_cost=reference_cost,
            chart={
                "time": slots.tz_convert("Europe/Berlin").strftime("%H:%M").tolist(),
                "price": price.round(2).tolist(),
                "forecast": forecast.round(2).tolist(),
                "grid_plan": (plan.grid_mw.round(2) + 0.0).tolist(),  # + 0.0 turns -0.0 into 0.0
                "grid_reference": reference_grid.round(2).tolist(),
                "process_on": plan.proc_on.astype(int).tolist(),
            },
        )
    return days


def summarise(days: dict[date, SiteDay]) -> dict:
    saving = sum(d.saving for d in days.values())
    return {
        "saving_eur_year": round(saving * 365 / len(days)),
        "saving_pct": round(100 * saving / sum(d.reference_cost for d in days.values()), 1),
        "grid_peak_mw": round(max(max(d.chart["grid_plan"]) for d in days.values()), 1),
    }


def main() -> int:
    with ProcessPoolExecutor(2) as pool:
        results = dict(zip(SITES, pool.map(site_days, SITES.values()), strict=True))
    battery, process = results["with_battery"], results["process_only"]

    ranked = sorted(battery, key=lambda day: battery[day].saving)
    chart_days = {"worst": ranked[0], "median": ranked[len(ranked) // 2], "best": ranked[-1]}
    out = {
        "window": [str(START), str(END)],
        "days": len(battery),
        "skipped_days": [str(d) for d in daterange(START, END) if d not in battery],
        "site": {
            "baseline_mw": SITE.baseline_load_mw, "process_mw": SITE.proc_power_mw,
            "process_hours": SITE.proc_hours_per_day, "pv_mwp": SITE.pv_capacity_mwp,
            "battery_mw": SITE.battery.power_mw, "battery_mwh": SITE.battery.energy_mwh,
            "wear_eur_per_mwh": SITE.battery.deg_cost_eur_per_mwh,
        },
        "reference": {
            "cost_eur_year": round(sum(d.reference_cost for d in battery.values()) * 365 / len(battery)),
            "grid_peak_mw": round(max(max(d.chart["grid_reference"]) for d in battery.values()), 1),
        },
        **{name: summarise(days) for name, days in results.items()},
        "daily": [
            {"date": str(day), "with_battery": round(d.saving, 2),
             "process_only": round(process[day].saving, 2), "reference_cost": round(d.reference_cost, 2)}
            for day, d in battery.items()
        ],
        "chart_days": {
            name: {"date": str(day), "saving": round(battery[day].saving, 2), **battery[day].chart}
            for name, day in chart_days.items()
        },
    }
    OUT.write_text(json.dumps(out) + "\n", encoding="utf-8")
    print({k: out[k] for k in ("days", "skipped_days", "reference", *SITES)})
    print({name: str(day) for name, day in chart_days.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
