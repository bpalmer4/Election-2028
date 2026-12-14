"""Horizontal bar chart of a trace's scalar posteriors (sigma_obs, nu, ...)."""

import math
from typing import TYPE_CHECKING, Unpack

import matplotlib.pyplot as plt
import mgplot as mg

from election.models.grw.extraction import get_scalar_var, get_scalar_var_names

if TYPE_CHECKING:
    import pandas as pd
    import xarray as xr
    from mgplot import FinaliseKwargs

SCALE_THRESHOLD = 1.3  # medians larger than this (in absolute value) are scaled down
CUTS = (2.5, 16)  # percentiles: 95% and 68% intervals
COLOR_FRACS = (0.4, 0.7)


def _auto_scale(samples: pd.Series, median: float) -> tuple[pd.Series, int]:
    """Scale samples down by a power of ten when the median is large."""
    if abs(median) <= SCALE_THRESHOLD:
        return samples, 1
    scale = 10 ** math.floor(math.log10(abs(median * 10)))
    return samples / scale, max(int(scale), 1)


def _away_from_zero(samples: pd.Series, median: float, tail: float) -> bool:
    """Return True if the posterior excludes zero with this tail probability."""
    if median < 0:
        return bool(samples.quantile(1 - tail) < 0)
    return bool(samples.quantile(tail) > 0)


def plot_posteriors_bar(
    trace: xr.DataTree,
    series_name: str = "Model",
    palette: str = "Blues",
    **kwargs: Unpack[FinaliseKwargs],
) -> None:
    """Plot each scalar posterior as nested 95% and 68% bars with its median.

    Args:
        trace: posterior DataTree from PyMC sampling
        series_name: name of the data series (e.g., "2PP vote ALP")
        palette: matplotlib colormap name (e.g., "Blues", "Reds", "Greens")
        **kwargs: passed to mg.finalise_plot (they override the defaults here;
            figsize defaults to 9 x 2)

    """
    scalar_vars = get_scalar_var_names(trace)
    posteriors: dict[str, pd.Series] = {}
    labels: dict[str, str] = {}
    all_significant_99 = True
    all_significant_95 = True
    for var in scalar_vars:
        samples = get_scalar_var(var, trace)
        median = float(samples.quantile(0.5))
        all_significant_99 &= _away_from_zero(samples, median, 0.01)
        all_significant_95 &= _away_from_zero(samples, median, 0.05)
        scaled_samples, scale = _auto_scale(samples, median)
        posteriors[var] = scaled_samples
        labels[var] = f"{var}/{scale}" if scale != 1 else var

    cmap = plt.get_cmap(palette)
    _, ax = plt.subplots(figsize=kwargs.setdefault("figsize", (9.0, 2.0)))
    bar_height = 0.7
    sorted_vars = sorted(scalar_vars)
    for i, var in enumerate(sorted_vars):
        samples = posteriors[var]
        for j, p in enumerate(CUTS):
            lower = samples.quantile(p / 100.0)
            upper = samples.quantile((100 - p) / 100.0)
            ax.barh(
                i,
                width=upper - lower,
                left=lower,
                height=bar_height * (1 - j * 0.25),
                color=cmap(COLOR_FRACS[j]),
                alpha=0.7,
                label=f"{100 - 2 * p:.0f}% HDI" if i == 0 else "_",
                zorder=j + 1,
            )
        median = float(samples.quantile(0.5))
        ax.vlines(
            median,
            i - bar_height / 2,
            i + bar_height / 2,
            color="black",
            linestyle="-",
            linewidth=1,
            zorder=10,
            label="Median" if i == 0 else "_",
        )
        ax.text(
            median,
            i,
            f"{median:.3f}",
            ha="center",
            va="center",
            fontsize="small",
            fontweight="bold",
            color="white",
            zorder=15,
        )

    ax.axvline(x=0, color="darkred", linestyle="-", linewidth=1.5, zorder=15)
    ax.set_yticks(list(range(len(scalar_vars))))
    ax.set_yticklabels([labels[var] for var in sorted_vars])
    ax.invert_yaxis()

    lfooter = ""
    if any(_auto_scale(posteriors[v], float(posteriors[v].quantile(0.5)))[1] != 1 for v in sorted_vars):
        lfooter = "Some variables have been scaled (as indicated). "
    if all_significant_99:
        lfooter += "All coefficients are different from zero (>99% probability)."
    elif all_significant_95:
        lfooter += "All coefficients are different from zero (>95% probability)."

    kwargs.setdefault("title", f"Scalar Posteriors: {series_name}")
    kwargs.setdefault("xlabel", "Parameter value")
    kwargs.setdefault("legend", {"loc": "best", "fontsize": "x-small"})
    if lfooter:  # mgplot prints any lfooter given, so never pass None
        kwargs.setdefault("lfooter", lfooter)
    mg.finalise_plot(ax, **kwargs)
