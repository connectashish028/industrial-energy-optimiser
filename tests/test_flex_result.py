"""The published 2026 result of the industrial site comes from the stored prices and forecasts."""

from __future__ import annotations

import json
from datetime import date

import pytest

from bessopt.config import REPO_ROOT
from scripts.export_flex_react import OUT, SITES, site_days

PUBLISHED = json.loads(OUT.read_text(encoding="utf-8"))


@pytest.mark.parametrize("site", SITES)
def test_january_saving_is_reproduced(site):
    days = site_days(SITES[site], date(2026, 1, 1), date(2026, 1, 31))
    january = {d["date"]: d[site] for d in PUBLISHED["daily"] if d["date"] < "2026-02"}
    assert [str(d) for d in days] == list(january)
    # The solver stops 0.01 % from the best cost, so equally good plans can differ a little.
    assert sum(d.saving for d in days.values()) == pytest.approx(sum(january.values()), rel=5e-3)


@pytest.mark.parametrize("site", SITES)
def test_summary_matches_the_daily_savings(site):
    daily = PUBLISHED["daily"]
    saving = sum(d[site] for d in daily)
    assert PUBLISHED["days"] == len(daily)
    assert PUBLISHED[site]["saving_eur_year"] == pytest.approx(saving * 365 / len(daily), abs=1)
    assert PUBLISHED[site]["saving_pct"] == pytest.approx(
        100 * saving / sum(d["reference_cost"] for d in daily), abs=0.05)
    assert PUBLISHED[site]["grid_peak_mw"] <= PUBLISHED["reference"]["grid_peak_mw"]


def test_chart_days_are_the_worst_median_and_best_day():
    ranked = sorted(PUBLISHED["daily"], key=lambda d: d["with_battery"])
    rule = {"worst": ranked[0], "median": ranked[len(ranked) // 2], "best": ranked[-1]}
    assert {k: d["date"] for k, d in PUBLISHED["chart_days"].items()} == {k: d["date"] for k, d in rule.items()}


@pytest.mark.parametrize("page", ["README.md", "docs/details.md", "react-demo/README.md"])
def test_pages_show_the_published_saving(page):
    text = (REPO_ROOT / page).read_text(encoding="utf-8")
    assert [s for s in SITES if f"{PUBLISHED[s]['saving_pct']} %" not in text] == []
