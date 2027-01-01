"""Sportsbet odds on who is Prime Minister after the next federal election (new; no notebook before)."""

import logging
import math
from typing import TYPE_CHECKING

import mgplot as mg

from election.analysis.odds import to_probabilities
from election.charts.common import PROBABILITY_LFOOTER, enough_for_time_series, plot_latest_probabilities
from election.constants import RFOOTER
from election.data.betting import load_next_pm_odds

if TYPE_CHECKING:
    import pandas as pd

FOLDER = "next-pm"
TITLE = "Next Prime Minister betting"

# A candidate gets their own line if their probability has ever reached this;
# the rest are summed into one "All others" line.
LINE_THRESHOLD = 5.0  # per cent
ALL_OTHERS = "All others"
LEGEND_HEADROOM = 1.35  # y-axis top as a multiple of the highest line
OTHERS_COLOR = "darkgrey"

# Tells apart the lines of one party: solid for its highest latest probability, and so on down
LINE_STYLES = ("solid", "dashed", "dotted", "dashdot")

# Both charts are coloured by party. Sportsbet does not give parties, so they are
# kept here by hand, spelt as Sportsbet spells the names; update if anyone moves.
PARTY_COLORS = {
    "Labor": "#dd0000",
    "Coalition": "royalblue",
    "One Nation": "darkorange",
    "Greens": "#009900",
}
CANDIDATE_PARTIES = {
    "Andrew Charlon": "Labor",  # sic
    "Andrew Charlton": "Labor",
    "Anika Wells": "Labor",
    "Anthony Albanese": "Labor",
    "Jason Clare": "Labor",
    "Jim Chalmers": "Labor",
    "Rebecca White": "Labor",
    "Richard Marles": "Labor",
    "Tanya Plibersek": "Labor",
    "Tony Burke": "Labor",
    "Andrew Hastie": "Coalition",
    "Angus Taylor": "Coalition",
    "David Littleproud": "Coalition",
    "Gladys Berejiklian": "Coalition",
    "Jacinta Price": "Coalition",
    "Josh Frydenberg": "Coalition",
    "Barnaby Joyce": "One Nation",
    "Lee Hanson": "One Nation",
    "Pauline Hanson": "One Nation",
    "Larissa Waters": "Greens",
}

logger = logging.getLogger(__name__)


def leaders(probs: pd.DataFrame) -> list[str]:
    """Return the candidates who have ever reached LINE_THRESHOLD, highest latest probability first."""
    peak = probs.max()
    latest = probs.dropna(how="all").iloc[-1]
    names = [str(n) for n in peak[peak >= LINE_THRESHOLD].index]
    return sorted(names, key=lambda n: float(latest.get(n, 0.0)), reverse=True)


def party_colors(names: list[str]) -> list[str]:
    """Return each candidate's party colour; OTHERS_COLOR, with a warning, if not in CANDIDATE_PARTIES."""
    unknown = [n for n in names if n not in CANDIDATE_PARTIES]
    if unknown:
        logger.warning("No party recorded in CANDIDATE_PARTIES for: %s", ", ".join(unknown))
    return [PARTY_COLORS[CANDIDATE_PARTIES[n]] if n in CANDIDATE_PARTIES else OTHERS_COLOR for n in names]


def line_styles(colors: list[str]) -> list[str]:
    """Return a line style for each line, so that lines sharing a colour can be told apart.

    The first line of each colour takes the first of LINE_STYLES, the second the next, and so on.
    """
    return [LINE_STYLES[colors[:i].count(color) % len(LINE_STYLES)] for i, color in enumerate(colors)]


def with_all_others(probs: pd.DataFrame, lead: list[str]) -> pd.DataFrame:
    """Return the leading candidates' columns plus an All others column summing the rest."""
    rest = [c for c in probs.columns if c not in lead]
    out = probs[lead].copy()
    out[ALL_OTHERS] = probs[rest].sum(axis=1, min_count=1)
    return out


def plot_probabilities(probs: pd.DataFrame, show: bool) -> None:
    """Plot the probability of each leading candidate being PM: colour for party, line style within it."""
    if not enough_for_time_series(probs, "next-PM probabilities"):
        return
    lead = leaders(probs)
    lines = with_all_others(probs, lead)
    colors = [*party_colors(lead), OTHERS_COLOR]  # All others is the last column
    # Headroom above the highest line, so the legend across the top covers no data
    top = math.ceil(float(lines.max().max()) * LEGEND_HEADROOM / 5) * 5
    mg.multi_start(
        lines,
        function=mg.line_plot_finalise,
        starts=(0,),
        color=colors,
        style=line_styles(colors),
        title="Probability of being PM after the next Australian Federal election",
        rheader=f"Own line if ever {LINE_THRESHOLD:.0f}% or more",
        xlabel=None,
        ylabel="Probability (%)",
        ylim=(0, top),
        legend={"loc": "upper center", "ncol": 4, "fontsize": "small"},
        width=3,
        annotate=True,
        rounding=1,
        dropna=False,
        lfooter=PROBABILITY_LFOOTER,
        rfooter=RFOOTER,
        show=show,
    )


def run(show: bool = False) -> None:
    """Draw the next-PM charts."""
    probs = to_probabilities(load_next_pm_odds())
    plot_latest_probabilities(probs, party_colors, "Next Prime Minister", show)
    plot_probabilities(probs, show)
