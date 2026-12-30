"""Draw the README chart from outputs/year_2026.json.

    uv run python scripts/plot_year.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bessopt.config import REPO_ROOT  # noqa: E402

LABELS = {
    "perfect": "Perfect prices\n(known in advance)",
    "forecast": "Price forecast\n(this project)",
    "week_before": "Same prices as\na week before",
    "day_before": "Same prices as\nthe day before",
}
INK, MUTED, BLUE, GRAY = "#191919", "#666666", "#257de0", "#c4c4c4"


def main() -> None:
    case = json.loads((REPO_ROOT / "outputs" / "year_2026.json").read_text())["cases"]["asset_2h"]
    income = [case["plans"][plan]["eur_per_mw_year"] for plan in LABELS]

    fig, ax = plt.subplots(figsize=(8, 3.6), facecolor="white")
    bars = ax.barh(
        list(LABELS.values()), income, height=0.45,
        color=[BLUE if plan == "forecast" else GRAY for plan in LABELS],
    )
    ax.bar_label(bars, [f"{value:,}" for value in income], padding=6, color=INK, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, max(income) * 1.12)
    ax.xaxis.set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=11, labelcolor=INK)
    ax.spines[:].set_visible(False)
    fig.text(0.02, 0.94, "Battery income in 2026, EUR per MW per year", fontsize=14, weight="bold", color=INK)
    fig.text(
        0.02, 0.87, f"10 MW / 20 MWh, German day-ahead market, after wear cost, {case['days']} days",
        fontsize=10.5, color=MUTED,
    )
    fig.subplots_adjust(left=0.2, right=0.98, top=0.83, bottom=0.02)
    fig.savefig(REPO_ROOT / "docs" / "year_2026.png", dpi=200)


if __name__ == "__main__":
    main()
