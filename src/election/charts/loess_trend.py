"""LOESS trends through the voting-intention and preferred-PM polls."""

import logging
from typing import TYPE_CHECKING, NotRequired, TypedDict

import matplotlib.pyplot as plt
import mgplot as mg
import numpy as np
import pandas as pd

from election.analysis.loess import loess_smooth
from election.constants import RFOOTER
from election.data.history import COALITION, OTHER, get_election_result, get_last_election
from election.data.polls import load_polling_data

if TYPE_CHECKING:
    from matplotlib.axes import Axes

logger = logging.getLogger(__name__)

FOLDER = "LOESS-trend"
TITLE = "LOESS poll trends"

LFOOTER = "Australia. Polling data sourced from Wikipedia. "
SYMBOLS = list("os^v<>Dx1234+*pHh")
DEFAULT_LINE_WIDTH = 2.5
MINOR_IND = "Minor & Ind Primary Vote"


class SeriesSpec(TypedDict):
    """One poll column to scatter and smooth."""

    col: str
    color: str
    label: str
    lw: NotRequired[float]


class ChartSpec(TypedDict):
    """A chart of several smoothed series."""

    name: str
    series: list[SeriesSpec]


# party in the column name -> chart name, colour
VOTE_CHARTS = {
    "ALP": ("Labor", "#dd0000"),
    "L/NP": ("Coalition", "#0000dd"),
    "GRN": ("Greens", "#009900"),
    "ONP": ("One Nation", "darkorange"),
}


def _satisfaction(leader: str) -> ChartSpec:
    """Return the satisfied / dissatisfied / don't know chart for one leader."""
    return ChartSpec(
        name=f"{leader} - Satisfaction",
        series=[
            SeriesSpec(col=f"{leader} Satisfied", color="#00aa00", label="Satisfied", lw=3),
            SeriesSpec(col=f"{leader} Dissatisfied", color="#dd0000", label="Dissatisfied", lw=2),
            SeriesSpec(col=f"{leader} Don't know", color="gray", label="Don't know", lw=1.5),
        ],
    )


# Line widths differ for accessibility
ATTITUDINAL_CHARTS = [
    ChartSpec(
        name="Preferred Prime Minister",
        series=[
            SeriesSpec(col="Preferred prime minister Albanese", color="#dd0000", label="Albanese", lw=3),
            SeriesSpec(col="Preferred prime minister Ley", color="#0000dd", label="Ley", lw=2),
            SeriesSpec(col="Preferred prime minister Taylor", color="#00aaff", label="Taylor", lw=2),
            SeriesSpec(col="Preferred prime minister Don't know", color="gray", label="Don't know", lw=1.5),
        ],
    ),
    _satisfaction("Albanese"),
    _satisfaction("Ley"),
    _satisfaction("Taylor"),
]


def plot_scatter_on_ax(
    ax: Axes,
    df: pd.DataFrame,
    col: str,
    color: str,
    add_labels: bool = True,
) -> None:
    """Scatter one column's polls, a different marker per pollster."""
    for i, brand in enumerate(sorted(df["Brand"].unique())):
        selection = df[df["Brand"] == brand][col]
        if selection.empty or selection.isna().all():
            continue
        if not isinstance(selection.index, pd.PeriodIndex):
            raise TypeError("Polls are expected to have a PeriodIndex")
        ax.scatter(
            selection.index.asi8,  # ordinals, as mgplot plots periods
            selection.to_numpy(),
            color=color,
            s=20,
            marker=SYMBOLS[i % len(SYMBOLS)],
            alpha=0.5,
            label=brand if add_labels else None,
        )


def create_chart_with_loess(
    df: pd.DataFrame,
    series_list: list[SeriesSpec],
    name: str,
    *,
    show: bool,
    footnote: str = "",
    day_span: int = 90,
) -> None:
    """Draw the polls and their LOESS trends; a single vote series also gets its 2025 result."""
    smoothed_df = pd.DataFrame()
    colors: list[str] = []
    widths: list[float] = []

    _fig, ax = plt.subplots()
    for i, s in enumerate(series_list):
        # Only add pollster labels for the first series to avoid duplicates
        plot_scatter_on_ax(ax, df, s["col"], s["color"], add_labels=(i == 0))
        smoothed_df[s["label"]] = loess_smooth(df, s["col"], day_span=day_span)
        colors.append(s["color"])
        widths.append(s.get("lw", DEFAULT_LINE_WIDTH))

    # Polls where at least one series has data
    total_polls = df[[s["col"] for s in series_list]].notna().any(axis=1).sum()

    if len(series_list) == 1:
        result = get_election_result(series_list[0]["col"])
        if result is not None:
            ax.axhline(result, label=f"2025 Result: {result:.1f}%", color=colors[0], ls="--", lw=1)

    mg.line_plot(smoothed_df, ax=ax, color=colors, width=widths, annotate=True)
    mg.finalise_plot(
        ax,
        title=f"{name} - {day_span}-day LOESS Trend",
        xlabel=None,
        ylabel="Percent (%)",
        legend={"loc": "best", "fontsize": "xx-small", "ncol": 3},
        rfooter=RFOOTER,
        lfooter=f"{LFOOTER} {footnote} n={total_polls} polls. ".replace("  ", " "),
        show=show,
    )


def plot_vote_loess(data: pd.DataFrame, show: bool) -> None:
    """Plot a LOESS trend for each major party's vote columns, then the Minor & Ind remainder."""
    data = data.copy()
    used = []
    for col in data.columns:
        if "vote" not in col:
            continue
        for party, (name, color) in VOTE_CHARTS.items():
            if party in col:
                used.append(col)
                create_chart_with_loess(
                    data, [SeriesSpec(col=col, color=color, label=col)], f"{name} - {col}", show=show
                )

    # Everything else with a vote is Minor & Ind (recomputed here, so the
    # footer can say which columns it covers)
    remaining = [c for c in data.columns if c not in used and "vote" in c]
    data[MINOR_IND] = data[remaining].sum(axis=1, skipna=True)
    data.loc[data[remaining].isna().all(axis=1), MINOR_IND] = np.nan
    create_chart_with_loess(
        data,
        [SeriesSpec(col=MINOR_IND, color="grey", label=MINOR_IND)],
        f"Minor & Ind - {MINOR_IND}",
        show=show,
        footnote=f"Minor & Ind={remaining}. ",
    )


def plot_attitudinal_loess(data: pd.DataFrame, show: bool) -> None:
    """Plot LOESS trends for the preferred-PM and leader-satisfaction series present in the data."""
    if data.empty:
        print("No attitudinal data to plot")
        return
    for chart in ATTITUDINAL_CHARTS:
        valid_series = [s for s in chart["series"] if s["col"] in data.columns]
        if not valid_series:
            print(f"No data for chart: {chart['name']}")
            continue
        try:
            create_chart_with_loess(data, valid_series, chart["name"], show=show)
        except Exception:
            logger.exception("Could not plot %s", chart["name"])


def run(show: bool = False) -> None:
    """Draw the LOESS trend charts."""
    vi = load_polling_data("voting_intention")
    problematic = int(vi["problematic"].sum()) if "problematic" in vi.columns else 0
    print(f"Voting intention: {len(vi)} rows, {vi.index.min()} to {vi.index.max()}, {problematic} problematic")
    e25 = get_last_election()
    primary_total = e25[COALITION] + e25["ALP"] + e25["GRN"] + e25["ON"] + e25[OTHER]
    print(f"2025 primary votes sum to {primary_total:.1f}% (should be 100)")
    plot_vote_loess(vi, show)

    pm = load_polling_data("preferred_pm")
    print(f"Preferred PM: {len(pm)} rows, {pm.index.min()} to {pm.index.max()}")
    plot_attitudinal_loess(pm, show)
