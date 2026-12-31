"""Posterior time series: credible-interval bands, the median, raw polls, optional LOESS."""

from typing import TYPE_CHECKING, TypedDict, Unpack

import matplotlib.pyplot as plt
import mgplot as mg
import pandas as pd

from election.analysis.loess import loess_smooth

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes
    from mgplot import FinaliseKwargs

POLLSTER_SYMBOLS = list("os^v<>Dp*hH+x1234")
COLOR_FRACS = (0.3, 0.5, 0.7)  # colormap shades for the bands (matching the house effects chart)
FIXED_ALPHA = 0.4


def _rgba_to_hex(rgba: tuple[float, float, float, float]) -> str:
    """Convert an RGBA tuple to a hex string (for mgplot)."""
    return f"#{int(rgba[0] * 255):02x}{int(rgba[1] * 255):02x}{int(rgba[2] * 255):02x}"


def _ordinals(index: pd.Index) -> list[int]:
    """Return the ordinals of a PeriodIndex (as mgplot plots periods)."""
    if not isinstance(index, pd.PeriodIndex):
        raise TypeError(f"Expected a PeriodIndex, got {type(index).__name__}")
    return [int(o) for o in index.asi8]


def _plot_raw_polls(ax: Axes, poll_data: pd.DataFrame, poll_column: str, pollster_column: str, color: str) -> None:
    """Scatter the raw polls, a different marker per pollster."""
    for i, pollster in enumerate(sorted(poll_data[pollster_column].unique())):
        selection = poll_data[poll_data[pollster_column] == pollster][poll_column]
        if selection.empty or selection.isna().all():
            continue
        ax.scatter(
            _ordinals(selection.index),
            selection.to_numpy(),
            color=color,
            s=25,
            marker=POLLSTER_SYMBOLS[i % len(POLLSTER_SYMBOLS)],
            alpha=0.6,
            label=pollster,
            zorder=5,
        )


def _plot_loess(
    ax: Axes, poll_data: pd.DataFrame, poll_column: str, color: str, day_span: int
) -> pd.Series | None:
    """Overlay a LOESS of the raw polls (dash-dot); return it, or None if there are no polls."""
    # drop missing polls before loess_smooth sorts: the sort is not stable, so
    # this keeps the order of same-day polls as the overlay always had it
    polls = poll_data[[poll_column]].dropna()
    if polls.empty:
        return None
    loess = loess_smooth(polls, poll_column, day_span=day_span).rename(f"LOESS {day_span}-day")
    mg.line_plot(loess, ax=ax, color=color, style="-.", width=1.5, annotate=True)
    return loess


def plot_posterior_timeseries(
    data: pd.DataFrame,
    poll_data: pd.DataFrame | None = None,
    poll_column: str | None = None,
    *,
    pollster_column: str = "Brand",
    election_result: float | None = None,
    legend_stem: str = "Model Estimate",
    palette: str = "Blues",
    start: pd.Period | None = None,
    cuts: Sequence[float] = (0.005, 0.025, 0.16),
    color_fracs: Sequence[float] = COLOR_FRACS,
    ax: Axes | None = None,
    loess_day_span: int | None = None,
) -> tuple[Axes, pd.Series | None]:
    """Draw a posterior time series onto ax (a new one if None) without finalising it.

    Args:
        data: samples, one row per day (PeriodIndex), one column per draw
        poll_data: raw polls (PeriodIndex) to scatter, one marker per pollster
        poll_column: the poll column to scatter
        pollster_column: the column naming each poll's pollster
        election_result: draw this previous result as a dashed line
        legend_stem: stem for the legend labels
        palette: matplotlib colormap name
        start: drop samples before this day
        cuts: lower-tail probabilities of the credible intervals
        color_fracs: colormap shade for each interval
        ax: axes to draw on
        loess_day_span: if given, overlay a LOESS of the polls with this window

    Returns:
        The axes, and the LOESS series drawn (or None).

    """
    if len(cuts) != len(color_fracs):
        raise ValueError("Cuts and color_fracs must have the same length")
    cmap = plt.get_cmap(palette)
    samples = data if start is None else data[data.index >= start]
    main_color = _rgba_to_hex(cmap(0.7))  # points, reference line
    median_color = _rgba_to_hex(cmap(0.9))  # darker shade for the median line

    # raw polls first, so the bands overlay them
    if ax is None:
        _, ax = plt.subplots()
    if poll_data is not None and poll_column is not None:
        _plot_raw_polls(ax, poll_data, poll_column, pollster_column, main_color)

    if election_result is not None:
        ax.axhline(
            election_result,
            color=main_color,
            linestyle="--",
            linewidth=1.5,
            label=f"2025 Result: {election_result:.1f}%",
            zorder=4,
        )

    for cut, color_frac in zip(cuts, color_fracs, strict=True):
        if not 0 < cut < 0.5:  # noqa: PLR2004 - a lower-tail probability
            raise ValueError("Cuts must be between 0 and 0.5")
        band = pd.DataFrame(
            {"lower": samples.quantile(q=cut, axis=1), "upper": samples.quantile(q=1 - cut, axis=1)},
            index=samples.index,
        )
        ax = mg.fill_between_plot(
            band,
            ax=ax,
            color=_rgba_to_hex(cmap(color_frac)),
            alpha=FIXED_ALPHA,
            label=f"{legend_stem} {int((1 - 2 * cut) * 100)}% Credible Interval",
        )

    median = samples.quantile(q=0.5, axis=1).rename(f"{legend_stem} Median")
    ax = mg.line_plot(median, ax=ax, color=median_color, width=1, annotate=True, rounding=1)

    loess: pd.Series | None = None
    if loess_day_span is not None and poll_data is not None and poll_column is not None:
        loess = _plot_loess(ax, poll_data, poll_column, median_color, loess_day_span)
    return ax, loess


class TimeseriesOptions(TypedDict, total=False):
    """plot_posterior_timeseries options, for plot_and_finalise."""

    poll_data: pd.DataFrame | None
    poll_column: str | None
    pollster_column: str
    election_result: float | None
    legend_stem: str
    palette: str
    start: pd.Period | None
    cuts: Sequence[float]
    color_fracs: Sequence[float]
    loess_day_span: int | None


def plot_and_finalise(
    data: pd.DataFrame, options: TimeseriesOptions, **kwargs: Unpack[FinaliseKwargs]
) -> pd.Series | None:
    """Draw a posterior time series on new axes and finalise (save) it; return any LOESS drawn.

    options go to plot_posterior_timeseries; kwargs to mg.finalise_plot (title, lfooter, ...).
    """
    ax, loess = plot_posterior_timeseries(data, **options)
    mg.finalise_plot(ax, **kwargs)
    return loess
