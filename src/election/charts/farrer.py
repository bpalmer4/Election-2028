"""Sportsbet odds on the 2026 Farrer by-election (archived: the market closed in May 2026)."""

from typing import TYPE_CHECKING

import mgplot as mg

from election.analysis.odds import to_probabilities
from election.charts.common import (
    BETTING_LFOOTER,
    PROBABILITY_LFOOTER,
    enough_for_time_series,
    plot_latest_probabilities,
)
from election.constants import RFOOTER
from election.data.betting import load_farrer_odds

if TYPE_CHECKING:
    import pandas as pd

FOLDER = "farrer-by-election"
TITLE = "Farrer by-election betting (archive)"

# Candidate colours (mgplot does not know every candidate label)
FARRER_COLORS: dict[str, str] = {
    "Independent": "darkorange",
    "Nationals": "forestgreen",
    "One Nation": "#f36c21",  # One Nation orange
    "Liberal Party": "royalblue",
    "Labor": "#dd0000",
    "Greens": "limegreen",
}


def farrer_colorise(names: list[str]) -> list[str]:
    """Return colours for Farrer by-election candidates."""
    return [FARRER_COLORS.get(n, "darkgrey") for n in names]


def plot_series(df: pd.DataFrame, what: str, *, ylabel: str, rounding: int, lfooter: str, show: bool) -> None:
    """Plot one line per candidate over the life of the market."""
    if not enough_for_time_series(df, what):
        return
    mg.multi_start(
        df,
        function=mg.line_plot_finalise,
        starts=(0,),
        color=farrer_colorise([str(c) for c in df.columns]),
        title=f"Farrer by-election: {what} over time",
        xlabel=None,
        ylabel=ylabel,
        legend=True,
        width=3,
        annotate=True,
        rounding=rounding,
        dropna=False,
        lfooter=lfooter,
        rfooter=RFOOTER,
        show=show,
    )


def run(show: bool = False) -> None:
    """Draw the Farrer by-election charts."""
    odds = load_farrer_odds()
    probs = to_probabilities(odds)
    plot_latest_probabilities(probs, farrer_colorise, "Farrer by-election", show)
    plot_series(odds, "odds", ylabel="Decimal Odds ($)", rounding=2, lfooter=BETTING_LFOOTER, show=show)
    plot_series(
        probs, "win probabilities", ylabel="Probability (%)", rounding=1, lfooter=PROBABILITY_LFOOTER, show=show
    )
