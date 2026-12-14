"""Footers and chart helpers shared by the betting chart sets."""

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import mgplot as mg

from election.constants import RFOOTER

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

BETTING_LFOOTER = "Betting odds observed daily at sportsbet.com.au (gaps = missing observations). "
PROBABILITY_LFOOTER = (
    "Probabilities adjusted for bookmaker's overround. "
    "Long-shot probabilities may be over-stated because of long-shot bias. "
)
MIN_TIME_SERIES_DAYS = 2


def plot_latest_probabilities(
    probs: pd.DataFrame,
    colorise: Callable[[list[str]], list[str]],
    title_stem: str,
    show: bool,
) -> None:
    """Plot the latest probabilities as a horizontal bar chart, smallest at the bottom."""
    observed = probs.dropna(how="all")
    if observed.empty:
        print(f"Warning: No data to plot for {title_stem}")
        return
    latest = observed.iloc[-1].dropna().sort_values(ascending=True)
    names = [str(n) for n in latest.index]

    _fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(range(len(latest)), latest.to_numpy(), color=colorise(names))
    ax.set_yticks(range(len(latest)))
    ax.set_yticklabels(names)
    for bar, value in zip(bars, latest.to_numpy(), strict=True):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center",
            ha="left",
            fontsize=9,
        )

    mg.finalise_plot(
        ax,
        title=f"{title_stem}: latest win probabilities ({observed.index[-1]})",
        rheader="Probabilities based on odds from sportsbet.com.au",
        xlabel="Probability (%)",
        ylabel=None,
        lfooter=PROBABILITY_LFOOTER,
        rfooter=RFOOTER,
        show=show,
    )


def enough_for_time_series(df: pd.DataFrame, what: str) -> bool:
    """Return True if there are at least two observed days to draw; say why not otherwise."""
    if df.empty or df.isna().all().all():
        print(f"Warning: No data to plot for {what}")
        return False
    if len(df.dropna(how="all")) < MIN_TIME_SERIES_DAYS:
        print(f"Warning: Need at least 2 days of data to plot {what}")
        return False
    return True
