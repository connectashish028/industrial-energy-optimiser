"""Days with a clock change: 92 or 100 quarter-hours, and the issue time stays at D-1 12:00."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from bessopt.backtest.baselines import seasonal_naive_price_predict
from bessopt.backtest.mpc import run_mpc
from bessopt.data.loader import issue_time_for, target_index_for
from bessopt.optimiser.spec import BatterySpec

PRICE = "price__germany_luxembourg"
DAYS = [(date(2026, 3, 29), 92), (date(2026, 3, 30), 96), (date(2026, 10, 25), 100), (date(2026, 10, 26), 96)]


@pytest.mark.parametrize(("delivery", "quarter_hours"), DAYS)
def test_target_index_is_the_local_day(delivery, quarter_hours):
    local = target_index_for(delivery).tz_convert("Europe/Berlin")
    assert len(local) == quarter_hours
    assert set(local.date) == {delivery}


@pytest.mark.parametrize("delivery", [d for d, _ in DAYS])
def test_issue_time_is_noon_of_the_day_before(delivery):
    issue = issue_time_for(delivery).tz_convert("Europe/Berlin")
    assert (issue.date(), issue.hour) == (delivery - timedelta(days=1), 12)


@pytest.mark.parametrize("delivery", [d for d, _ in DAYS])
def test_baseline_covers_the_delivery_day(delivery):
    index = pd.date_range("2026-01-01", "2026-12-31", freq="15min", tz="UTC")
    df = pd.DataFrame({PRICE: np.arange(len(index), dtype=float)}, index=index)
    fc = seasonal_naive_price_predict(df, issue_time_for(delivery))
    assert fc.index.equals(target_index_for(delivery))


def test_mpc_runs_each_quarter_hour_once_over_a_clock_change():
    index = pd.date_range("2026-03-27", "2026-04-02", freq="15min", tz="UTC")
    df = pd.DataFrame({PRICE: 50.0}, index=index)

    def flat(frame, t0, n_slots):
        assert t0.tz_convert("Europe/Berlin").hour == 0
        return np.full(n_slots, 50.0)

    run = run_mpc(df, flat, BatterySpec(), date(2026, 3, 28), date(2026, 3, 30))
    expected = [t for d in (28, 29, 30) for t in target_index_for(date(2026, 3, d))]
    assert list(run.realised["target_ts"]) == expected
