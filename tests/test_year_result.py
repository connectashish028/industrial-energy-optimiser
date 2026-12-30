"""The published 2026 result comes from the stored prices and forecasts."""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest

from bessopt.config import REPO_ROOT, load_assets
from bessopt.features.availability import is_available_at
from scripts.run_year import PLANS, daily_result

OUTPUTS = REPO_ROOT / "outputs"
SPEC = load_assets()["asset_2h"]


@pytest.fixture(scope="module")
def published():
    return pd.read_csv(OUTPUTS / "year_2026_daily.csv", index_col="date", parse_dates=True)


@pytest.mark.parametrize("plan", ["perfect", *PLANS])
def test_january_income_is_reproduced(published, plan):
    days = daily_result(plan, SPEC, date(2026, 1, 1), date(2026, 1, 31))
    january = published.loc["2026-01", plan]
    assert len(january) == 31
    # A tie between two equally good plans can move the state of charge, so allow 0.1 %.
    assert days.income.sum() == pytest.approx(january.sum(), rel=1e-3)


def test_summary_matches_the_daily_income(published):
    case = json.loads((OUTPUTS / "year_2026.json").read_text())["cases"]["asset_2h"]
    assert case["days"] == len(published)
    assert case["wear_eur_per_mwh"] == SPEC.deg_cost_eur_per_mwh
    for plan, row in case["plans"].items():
        yearly = published[plan].mean() * 365 / SPEC.power_mw
        assert row["eur_per_mw_year"] == pytest.approx(yearly, abs=1)
        assert row["share_of_perfect"] == pytest.approx(published[plan].sum() / published.perfect.sum(), abs=1e-4)


@pytest.mark.parametrize("page", ["README.md", "docs/details.md"])
def test_pages_show_the_published_income(page):
    text = (REPO_ROOT / page).read_text(encoding="utf-8")
    plans = json.loads((OUTPUTS / "year_2026.json").read_text())["cases"]["asset_2h"]["plans"]
    assert [plan for plan, row in plans.items() if f"{row['eur_per_mw_year']:,}" not in text] == []


@pytest.mark.parametrize("column", ["fc_gen__photovoltaics_and_wind", "fc_cons__residual_load"])
def test_forecasts_from_the_evening_are_not_known_at_noon(column):
    noon = pd.Timestamp("2026-06-09 12:00", tz="Europe/Berlin")
    assert is_available_at(column, pd.Timestamp("2026-06-09 23:45", tz="Europe/Berlin"), noon)
    assert not is_available_at(column, pd.Timestamp("2026-06-10 00:00", tz="Europe/Berlin"), noon)
