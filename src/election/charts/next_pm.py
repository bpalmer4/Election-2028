"""Sportsbet odds on who is Prime Minister after the next federal election (new; no notebook before)."""

import math
from typing import TYPE_CHECKING

import matplotlib as mpl
import mgplot as mg
from matplotlib.colors import ListedColormap, to_hex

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


def leaders(probs: pd.DataFrame) -> list[str]:
    """Return the candidates who have ever reached LINE_THRESHOLD, highest latest probability first."""
    peak = probs.max()
    latest = probs.dropna(how="all").iloc[-1]
    names = [str(n) for n in peak[peak >= LINE_THRESHOLD].index]
    return sorted(names, key=lambda n: float(latest.get(n, 0.0)), reverse=True)


def candidate_colors(lead: list[str]) -> dict[str, str]:
    """Return a distinct qualitative colour for each leading candidate.

    Colours mark candidates, not parties: they do not depend on anyone's current
    party. Everyone else (and All others) is OTHERS_COLOR; see color_of.
    """
    cmap = mpl.colormaps["tab10"]
    if not isinstance(cmap, ListedColormap):
        raise TypeError("tab10 is expected to be a ListedColormap")
    palette = [to_hex(c) for c in cmap(range(cmap.N))]
    return {name: palette[i % len(palette)] for i, name in enumerate(lead)}


def color_of(colors: dict[str, str], names: list[str]) -> list[str]:
    """Return each name's colour, OTHERS_COLOR for names without one."""
    return [colors.get(n, OTHERS_COLOR) for n in names]


def with_all_others(probs: pd.DataFrame, lead: list[str]) -> pd.DataFrame:
    """Return the leading candidates' columns plus an All others column summing the rest."""
    rest = [c for c in probs.columns if c not in lead]
    out = probs[lead].copy()
    out[ALL_OTHERS] = probs[rest].sum(axis=1, min_count=1)
    return out


def plot_probabilities(probs: pd.DataFrame, colors: dict[str, str], show: bool) -> None:
    """Plot the probability of each leading candidate being PM after the next election."""
    if not enough_for_time_series(probs, "next-PM probabilities"):
        return
    lines = with_all_others(probs, list(colors))
    # Headroom above the highest line, so the legend across the top covers no data
    top = math.ceil(float(lines.max().max()) * LEGEND_HEADROOM / 5) * 5
    mg.multi_start(
        lines,
        function=mg.line_plot_finalise,
        starts=(0,),
        color=color_of(colors, [str(c) for c in lines.columns]),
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
    colors = candidate_colors(leaders(probs))
    plot_latest_probabilities(probs, lambda names: color_of(colors, names), "Next Prime Minister", show)
    plot_probabilities(probs, colors, show)
