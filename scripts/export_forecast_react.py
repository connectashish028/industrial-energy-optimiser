"""Export the 2026 result and one month of forecasts for the React Forecasting tab.

Reads outputs/year_2026.json and data/year_2026.parquet, so it needs no download:

    uv run python scripts/export_forecast_react.py
"""

from __future__ import annotations

import json

import pandas as pd

from bessopt.config import REPO_ROOT

MONTH = "2026-06"


def main() -> int:
    year = json.loads((REPO_ROOT / "outputs" / "year_2026.json").read_text())
    assets = []
    for name, case in (("1H", "asset_1h"), ("2H", "asset_2h")):
        plans = year["cases"][case]["plans"]
        assets.append({
            "name": name,
            "oracle": plans["perfect"]["eur_per_mw_year"],
            "forecast": plans["forecast"]["eur_per_mw_year"],
            "vcr": round(plans["forecast"]["share_of_perfect"] * 100, 1),
            "simple_rule": round(plans["week_before"]["share_of_perfect"] * 100, 1),
        })

    df = pd.read_parquet(REPO_ROOT / "data" / "year_2026.parquet").tz_convert("Europe/Berlin")
    df = df.rename(columns={"price__germany_luxembourg": "actual"}).loc[MONTH]
    inside = df.actual.between(df.p10, df.p90).mean()
    hourly = df.iloc[::4].astype(float).round(1)
    out = {
        "assets": assets,
        "days": year["cases"]["asset_2h"]["days"],
        "mae": year["cases"]["asset_2h"]["plans"]["forecast"]["price_error_eur_mwh"],
        "period": {"label": f"{df.index[0]:%B %Y} (hourly)", "inside_band_pct": round(inside * 100)},
        "series": [{"t": f"{t:%Y-%m-%dT%H:%M}", **{c: float(row[c]) for c in ("actual", "p10", "p50", "p90")}}
                   for t, row in hourly.iterrows()],
    }
    path = REPO_ROOT / "react-demo" / "src" / "data" / "forecast.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {path.relative_to(REPO_ROOT)}: {len(out['series'])} hours")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
