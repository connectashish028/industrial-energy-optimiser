"""Refit the price model at the start of each month of 2026 and store its forecasts.

The model for a month sees only older data: it trains up to 4 weeks before the
month and stops early on those 4 weeks. Its inputs are the ones that the sister
repository `german-day-ahead-forecast` lists as public before the 12:00 auction.

One limit: the weather input is the stored forecast, which can be newer than the
one from noon of the day before.

Run it from this repository, with a checkout of the sister repository. About 5
minutes on 4 cores. Writes data/year_2026.parquet:

    uv run python scripts/refit_forecasts.py --forecast-repo ../german-day-ahead-forecast
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from functools import partial
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import xgboost as xgb

from bessopt.backtest.oracle import daterange
from bessopt.config import REPO_ROOT
from bessopt.data.loader import issue_time_for, load_de_lu_15min, target_index_for

PRICE = "price__germany_luxembourg"
IRRADIANCE = "weather__shortwave_radiation"  # for the solar output of the industrial site
QUANTILES = {"p10": 0.10, "p50": 0.50, "p90": 0.90}
FIRST_DAY, LAST_DAY = date(2022, 1, 15), date(2026, 12, 30)
MONTHS = pd.date_range("2026-01-01", "2026-12-01", freq="MS")
FOUR_WEEKS = pd.Timedelta(days=28)
OUT = REPO_ROOT / "data" / "year_2026.parquet"


def day_features(repo: Path, delivery: date) -> pd.DataFrame:
    sys.path.insert(0, str(repo / "src"))
    from loadforecast.features.build import price_features

    df = _data(repo)
    issue = issue_time_for(delivery)
    near = df.loc[issue - pd.Timedelta(days=20):issue + pd.Timedelta(days=2)]
    x = price_features(near, issue).astype("float32")
    x = x[x.index.isin(target_index_for(delivery))]
    return x.assign(price=df[PRICE].reindex(x.index), day=pd.Timestamp(delivery))


_DATA: dict[Path, pd.DataFrame] = {}


def _data(repo: Path) -> pd.DataFrame:
    if repo not in _DATA:
        _DATA[repo] = load_de_lu_15min(repo / "smard_merged_15min.parquet")
    return _DATA[repo]


def day_weight(day: pd.Timestamp, public_holidays) -> float:
    """The sample weights of the sister repository's training script."""
    old_year = 0.5 if day.year < 2024 else 1.0
    return old_year * (3.0 if day.dayofweek == 6 or day in public_holidays else 1.0)


def forecast_month(table: pd.DataFrame, month: pd.Timestamp) -> pd.DataFrame:
    inputs = table.columns.drop(["price", "day"])
    known = table.dropna(subset=["price"])
    train = known[known.day < month - FOUR_WEEKS]
    stop = known[(known.day >= month - FOUR_WEEKS) & (known.day < month)]
    target = table[(table.day >= month) & (table.day < month + pd.offsets.MonthBegin(1))]

    de = holidays.country_holidays("DE", years=range(FIRST_DAY.year, LAST_DAY.year + 1))
    weight = train.day.map({d: day_weight(d, de) for d in train.day.unique()})
    pred = {}
    for name, q in QUANTILES.items():
        model = xgb.XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=q, learning_rate=0.05, max_depth=6,
            n_estimators=800, tree_method="hist", early_stopping_rounds=30, random_state=42,
            n_jobs=1,
        )
        model.fit(train[inputs], train.price, sample_weight=weight,
                  eval_set=[(stop[inputs], stop.price)], verbose=False)
        pred[name] = model.predict(target[inputs])
    # The three models are independent, so sort each row to keep p10 <= p50 <= p90.
    values = np.sort(np.column_stack(list(pred.values())), axis=1)
    return pd.DataFrame(values, index=target.index, columns=list(QUANTILES))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--forecast-repo", type=Path, required=True)
    repo = ap.parse_args().forecast_repo.resolve()

    with ProcessPoolExecutor(4) as pool:
        days = list(daterange(FIRST_DAY, LAST_DAY))
        table = pd.concat(pool.map(partial(day_features, repo), days, chunksize=30))
        forecasts = pd.concat(pool.map(partial(forecast_month, table), MONTHS))

    # The baselines need the prices of the week before the first day.
    start = target_index_for(date(2025, 12, 25))[0]
    end = target_index_for(LAST_DAY)[-1]
    out = _data(repo)[[PRICE, IRRADIANCE]].loc[start:end].join(forecasts).astype("float32").round(2)
    out.attrs["forecast_repo_commit"] = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    out.to_parquet(OUT)
    print(f"Wrote {OUT.relative_to(REPO_ROOT)}: {len(out)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
