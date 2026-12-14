"""Federal election history since 1946: primaries, 2pp by government, preferences and seats."""

import matplotlib.pyplot as plt
import mgplot as mg
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from election.checks import ensure
from election.constants import COLOR_COALITION, COLOR_LABOR, RFOOTER
from election.data.history import labor_preference_flows, load_election_outcomes, load_seats

FOLDER = "previous-elections"
TITLE = "Previous election outcomes"

LFOOTER = "Australia. Data sourced from the Australian Electoral Commission. "

COALITION_PARTIES = ["LP", "LNP", "NP", "CLP"]
E_OTHERS = ["DLP", "DEM", "GRN", "ON", "UAP", "Others"]
PRIMARY = ["ALP", "LP", "LNP", "NP", "CLP", "DLP", "DEM", "GRN", "ON", "UAP", "Others"]
PRIMARY_SUM_LOWER, PRIMARY_SUM_UPPER = 99.8, 100.2
GOVERNMENTS = 2  # Labor and Coalition
MARKER_LABOR, MARKER_COALITION = "o", "s"
LINE_WIDTH = 2.5


def check_the_data(table: pd.DataFrame) -> None:
    """Check the election table for consistency."""
    ensure(table.index.is_monotonic_increasing, "Election years are not in order")
    row_sums = table[PRIMARY].sum(axis=1, skipna=True)
    ensure(row_sums.between(PRIMARY_SUM_LOWER, PRIMARY_SUM_UPPER).all(), "Primary votes do not sum to 100")
    ensure((table["ALP"] < table["Labor2pp"]).all(), "Labor primary not below Labor 2pp")
    ensure(table["GovtBefore"].nunique() == GOVERNMENTS, "GovtBefore is not just Labor/Coalition")
    ensure(table["GovtAfter"].nunique() == GOVERNMENTS, "GovtAfter is not just Labor/Coalition")
    ensure((table["Date"].dt.year == table.index).all(), "Date year does not match the Year index")


def minor_parties(table: pd.DataFrame, show: bool) -> None:
    """Plot the primary votes for minor parties and independents."""
    colors = ["hotpink", "cornflowerblue", "green", "darkorange", "gold", "grey"]
    _fig, ax = plt.subplots()
    table[E_OTHERS].plot.bar(stacked=True, ax=ax, width=0.8, color=dict(zip(E_OTHERS, colors, strict=True)))

    # Add total labels above each stacked bar
    for i, total in enumerate(table[E_OTHERS].sum(axis=1)):
        ax.text(i, total + 0.5, f"{total:.1f}", ha="center", va="bottom", rotation=90, fontsize=9, color="black")

    mg.finalise_plot(
        ax,
        title="Primary votes in House for non-Coalition/Labor candidates",
        xlabel="Australian Federal Election",
        ylabel="Per cent",
        lfooter=LFOOTER,
        rfooter=RFOOTER,
        show=show,
    )


def mainstream_parties(table: pd.DataFrame, show: bool) -> None:
    """Plot the primary votes for the two mainstream parties."""
    mainstream = table.copy()
    mainstream["Coalition"] = mainstream[COALITION_PARTIES].sum(axis=1)
    mainstream = mainstream.rename(columns={"ALP": "Labor"})

    _fig, ax = plt.subplots()
    mainstream[["Coalition", "Labor"]].plot.bar(
        stacked=True, ax=ax, width=0.8, color=[COLOR_COALITION, COLOR_LABOR]
    )
    for i, (lib, lab) in enumerate(zip(mainstream["Coalition"], mainstream["Labor"], strict=True)):
        ax.text(i, lib - 1, f"{lib:.1f}", ha="center", va="top", rotation=90, fontsize=9, color="white")
        ax.text(i, lib + 2.5, f"{lab:.1f}", ha="center", va="bottom", rotation=90, fontsize=9, color="white")

    mg.finalise_plot(
        ax,
        title="Primary votes in House for the Coalition/Labor parties",
        xlabel="Australian Federal Election",
        ylabel="Per cent",
        legend={"loc": "lower left"},
        rfooter=RFOOTER,
        lfooter=LFOOTER,
        show=show,
    )


def add_government(
    table: pd.DataFrame,
    start: int,
    ending: int,
    *,
    cycles: pd.DataFrame,
    colors: dict[str, str],
    markers: dict[str, str],
) -> None:
    """Add one run of governments (elections start..ending) as a column of governing-side 2pp.

    The column goes into cycles, and its colour and marker into colors and markers.
    """
    name = f"{start}-{ending}"
    selection = table.index[(table.index >= start) & (table.index <= ending)]
    values = table.loc[selection, "Labor2pp"]
    if table.loc[start, "GovtAfter"] == "Coalition":
        values = 100 - values
        colors[name] = COLOR_COALITION
        markers[name] = MARKER_COALITION
    else:
        colors[name] = COLOR_LABOR
        markers[name] = MARKER_LABOR
    values.index = pd.Index(table.loc[selection, "Date"])
    cycles[name] = values


def change_points(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    """Split the elections into runs of the same government, for plotting."""
    # identify changes of government at an election ...
    changes = table["GovtBefore"] != table["GovtAfter"]
    change_points_array = changes[changes].index.to_numpy()
    final = table.index[-1]
    if final not in change_points_array:
        change_points_array = np.append(change_points_array, final)

    # construct separate runs for each government
    cycles = pd.DataFrame(index=table["Date"])
    colors: dict[str, str] = {}
    markers: dict[str, str] = {}
    start = table.index[0]
    for ending in change_points_array:
        add_government(table, start, ending, cycles=cycles, colors=colors, markers=markers)
        start = ending

    # special case - newly elected government
    if final in change_points_array:
        add_government(table, start, final, cycles=cycles, colors=colors, markers=markers)

    return cycles, colors, markers


def plot_government_cycles(table: pd.DataFrame, show: bool) -> None:
    """Plot the governing side's 2pp at each election, one line per run of government."""
    cycles, colors, markers = change_points(table)
    _fig, ax = plt.subplots()
    for column in cycles.columns:
        cycles[column].plot.line(ax=ax, c=colors[column], linewidth=LINE_WIDTH)
        ax.scatter(cycles.index, cycles[column], marker=markers[column], color=colors[column])

    custom_lines = [
        Line2D([0], [0], color=COLOR_LABOR, lw=LINE_WIDTH, marker=MARKER_LABOR),
        Line2D([0], [0], color=COLOR_COALITION, lw=LINE_WIDTH, marker=MARKER_COALITION),
    ]
    ax.legend(custom_lines, ["Labor Government", "Coalition Government"])
    ax.tick_params(axis="x", rotation=0)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("center")

    mg.finalise_plot(
        ax,
        xlabel=None,
        ylabel="Per cent",
        rfooter=RFOOTER,
        lfooter=LFOOTER,
        axhline={"y": 50, "color": "black", "linestyle": "--", "linewidth": 0.5},
        title="House Two Party Preferred Vote Share at Election",
        show=show,
    )


def pref_flows(show: bool) -> None:
    """Plot Green and other preference flows to Labor at recent elections."""
    df = labor_preference_flows()
    if df.empty:
        print("Warning: No valid preference data found. Skipping chart creation.")
        return

    _fig, ax = plt.subplots(figsize=(12, 8))
    width = 0.35
    x = range(len(df.index))
    bars1 = ax.bar(
        [i - width / 2 for i in x],
        df["Green"],
        width,
        label="Green preferences to Labor",
        color="seagreen",
        alpha=0.8,
    )
    bars2 = ax.bar(
        [i + width / 2 for i in x],
        df["Other"],
        width,
        label="Other parties to Labor",
        color="orchid",
        alpha=0.8,
    )

    # Value labels inside the foot of each bar
    placement = 3
    for bar in (*bars1, *bars2):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            placement,
            f"{bar.get_height():.1f}",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=10,
            color="white",
        )
    ax.set_xticks(list(x))
    ax.set_xticklabels(df.index, rotation=0)

    mg.finalise_plot(
        ax,
        title="Federal Elections: Preference flows to Labor over time",
        ylabel="Per cent of preferences",
        xlabel=None,
        rfooter=RFOOTER,
        lfooter=LFOOTER,
        axhline={"y": 50, "color": "black", "linestyle": "--", "linewidth": 0.5},
        legend=True,
        show=show,
    )


def plot_2pp_vs_seat_share(table: pd.DataFrame, show: bool) -> None:
    """Scatter: Labor 2pp vs Labor share of ALP+Coalition seats, by election."""
    seats = load_seats().rename(columns={"ALP": "AlpSeats", "Coalition": "CoaSeats", "Other": "OthSeats"})
    joined = table.join(seats, how="inner").copy()
    joined["AlpSeatShare"] = joined["AlpSeats"] / (joined["AlpSeats"] + joined["CoaSeats"]) * 100

    _fig, ax = plt.subplots()
    labor_govt = joined["GovtAfter"] == "Labor"
    for mask, color, label in (
        (labor_govt, COLOR_LABOR, "Labor government formed"),
        (~labor_govt, COLOR_COALITION, "Coalition government formed"),
    ):
        ax.scatter(
            joined.loc[mask, "Labor2pp"],
            joined.loc[mask, "AlpSeatShare"],
            color=color,
            s=55,
            label=label,
            zorder=3,
        )
    for year, row in joined.iterrows():
        ax.annotate(
            str(year),
            (row["Labor2pp"], row["AlpSeatShare"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
            alpha=0.7,
        )
    ax.axvline(50, color="grey", linestyle="--", linewidth=0.7, alpha=0.5)

    mg.finalise_plot(
        ax,
        title="Labor 2pp vs ALP / (ALP + Coalition) seats",
        xlabel="Labor two-party-preferred (%)",
        ylabel="ALP / (ALP + Coalition) seats (%)",
        legend={"loc": "best", "fontsize": "small"},
        axhline={"y": 50, "color": "grey", "linestyle": "--", "linewidth": 0.7},
        rfooter=RFOOTER,
        lfooter=LFOOTER,
        show=show,
    )


def plot_crossbench_share(show: bool) -> None:
    """Bar chart: share of House of Representatives seats held by non-major parties."""
    seats = load_seats()
    seats["Total"] = seats[["ALP", "Coalition", "Other"]].sum(axis=1)
    seats["OtherShare"] = seats["Other"] / seats["Total"] * 100

    _fig, ax = plt.subplots()
    bars = ax.bar([str(y) for y in seats.index], seats["OtherShare"], color="grey", width=0.8)
    for bar, n in zip(bars, seats["Other"], strict=True):
        height = bar.get_height()
        if height <= 0:
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.15,
            f"{int(n)}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.tick_params(axis="x", rotation=90)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("center")

    mg.finalise_plot(
        ax,
        title="Crossbench share of the House of Representatives",
        xlabel="Australian Federal Election",
        ylabel="Non-major-party seats (%)",
        rfooter=RFOOTER,
        lfooter=LFOOTER,
        show=show,
    )


def run(show: bool = False) -> None:
    """Draw the previous-election charts."""
    table = load_election_outcomes()
    check_the_data(table)
    print(f"Elections {table.index[0]}-{table.index[-1]}: {len(table)} in the table")
    minor_parties(table, show)
    mainstream_parties(table, show)
    plot_government_cycles(table, show)
    pref_flows(show)
    plot_2pp_vs_seat_share(table, show)
    plot_crossbench_share(show)
