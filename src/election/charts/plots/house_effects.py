"""House-effect charts: one bar per pollster, and before/after an era break."""

from typing import TYPE_CHECKING, Unpack

import matplotlib.pyplot as plt
import mgplot as mg
import numpy as np
import pandas as pd

from election.models.grw.extraction import get_house_effects_var

if TYPE_CHECKING:
    import xarray as xr
    from mgplot import FinaliseKwargs

    from election.models.grw.model import GrwInputs

CUTS = (2.5, 12.5, 25)  # percentiles: 95%, 75% and 50% intervals
COLOR_FRACS = (0.3, 0.5, 0.7)
ERA_BEFORE, ERA_AFTER = 0, 1


def plot_house_effects_bar(
    trace: xr.DataTree,
    firm_map: dict[int, str],
    model_name: str = "Model",
    poll_counts: dict[str, int] | None = None,
    palette: str = "Blues",
    **kwargs: Unpack[FinaliseKwargs],
) -> pd.Series:
    """Plot each pollster's house effect as nested interval bars, lowest first; return the medians.

    Args:
        trace: posterior DataTree
        firm_map: house-effect index -> pollster name (inputs.back_firm_map)
        model_name: the model's name, for the title and footer
        poll_counts: polls per pollster, shown in the labels
        palette: matplotlib colormap name
        **kwargs: passed to mg.finalise_plot

    """
    df = get_house_effects_var(trace).rename(index=firm_map)
    medians = df.quantile(0.5, axis=1).sort_values()
    df = df.reindex(medians.index)
    if poll_counts:
        posteriors = {f"{name} (n={poll_counts.get(str(name), '?')})": df.loc[name] for name in df.index}
    else:
        posteriors = {str(name): df.loc[name] for name in df.index}
    kwargs.setdefault("title", f"House Effects: {model_name}")
    kwargs.setdefault("xlabel", "Relative effect (percentage points)")
    _plot_bar_chart(posteriors, model_name, palette, **kwargs)
    return medians


def _era_summaries(trace: xr.DataTree, inputs: GrwInputs) -> dict[str, dict[int, dict[str, float]]]:
    """Return posterior summaries per pollster, per era."""
    samples = get_house_effects_var(trace)
    by_brand: dict[str, dict[int, dict[str, float]]] = {}
    for unit, label in inputs.back_firm_map.items():
        s = samples.loc[unit]
        if not isinstance(s, pd.Series):
            raise TypeError(f"Expected one row of samples for unit {unit}")
        brand = inputs.brand_list[int(inputs.unit_brand[unit])]
        by_brand.setdefault(brand, {})[int(inputs.unit_era[unit])] = {
            "median": float(s.quantile(0.5)),
            "lo95": float(s.quantile(0.025)),
            "hi95": float(s.quantile(0.975)),
            "lo50": float(s.quantile(0.25)),
            "hi50": float(s.quantile(0.75)),
            "n": float(inputs.poll_counts[label]),
        }
    return by_brand


def plot_house_effects_eras(
    trace: xr.DataTree,
    inputs: GrwInputs,
    model_name: str = "Model",
    palette: str = "Blues",
    **kwargs: Unpack[FinaliseKwargs],
) -> pd.DataFrame:
    """Plot each pollster's house effect before and after the era break; return the summary.

    One row per pollster: the pre-break estimate (lighter) above the
    post-break estimate (darker), each with a median dot, 50% (thick) and
    95% (thin) intervals, joined by a dotted line when both exist.

    Returns a frame indexed by pollster: pre, post, shift (post - pre),
    n_pre, n_post. Missing eras are NaN / 0.
    """
    era_break = inputs.era_break
    if era_break is None:
        raise ValueError("plot_house_effects_eras needs inputs with an era_break.")
    by_brand = _era_summaries(trace, inputs)

    # order by post-break median; pre-only pollsters at the bottom
    def _sort_key(brand: str) -> tuple[bool, float]:
        eras = by_brand[brand]
        return (ERA_AFTER not in eras, eras[ERA_AFTER if ERA_AFTER in eras else ERA_BEFORE]["median"])

    order = sorted(by_brand, key=_sort_key)
    cmap = plt.get_cmap(palette)
    era_style = {
        ERA_BEFORE: (cmap(0.45), -0.17, f"Before {era_break:%-d %b %Y}"),
        ERA_AFTER: (cmap(0.9), 0.17, f"From {era_break:%-d %b %Y}"),
    }

    _, ax = plt.subplots(figsize=(10, len(order) * 0.6 + 1))
    # legend proxies in era order (the first pollster drawn may be post-only)
    for color, _dy, legend_label in era_style.values():
        ax.plot([], [], color=color, linewidth=1.5, label=legend_label)
    label_transform = ax.get_yaxis_transform()  # value labels sit just right of the axes
    for i, brand in enumerate(order):
        eras = by_brand[brand]
        if len(eras) == len(era_style):
            ax.plot(
                [eras[ERA_BEFORE]["median"], eras[ERA_AFTER]["median"]],
                [i + era_style[ERA_BEFORE][1], i + era_style[ERA_AFTER][1]],
                color="grey",
                linestyle=":",
                linewidth=1,
                zorder=1,
            )
        for era, r in eras.items():
            color, dy, _legend_label = era_style[era]
            y = i + dy
            ax.hlines(y, r["lo95"], r["hi95"], color=color, linewidth=1.5, zorder=2)
            ax.hlines(y, r["lo50"], r["hi50"], color=color, linewidth=6, zorder=3)
            ax.plot(r["median"], y, "o", color="white", markeredgecolor=color, zorder=4)
            ax.text(
                1.01,
                y,
                f"{r['median']:+.1f}",
                transform=label_transform,
                ha="left",
                va="center",
                fontsize=8,
                color=color,
                clip_on=False,
            )

    def _n(brand: str, era: int) -> int:
        return int(by_brand[brand][era]["n"]) if era in by_brand[brand] else 0

    def _median(brand: str, era: int) -> float:
        return by_brand[brand][era]["median"] if era in by_brand[brand] else np.nan

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{b} (n={_n(b, ERA_BEFORE)}/{_n(b, ERA_AFTER)})" for b in order], fontsize=9)
    ax.invert_yaxis()

    kwargs.setdefault("title", f"House Effects Before/After Break: {model_name}")
    kwargs.setdefault("xlabel", "Relative effect (percentage points)")
    kwargs.setdefault("axvline", {"x": 0, "color": "black", "linestyle": "-", "linewidth": 0.5})
    kwargs.setdefault("legend", {"loc": "best", "fontsize": "x-small"})
    kwargs.setdefault("rfooter", model_name)
    mg.finalise_plot(ax, **kwargs)

    summary = pd.DataFrame(
        {
            "pre": [_median(b, ERA_BEFORE) for b in order],
            "post": [_median(b, ERA_AFTER) for b in order],
            "n_pre": [_n(b, ERA_BEFORE) for b in order],
            "n_post": [_n(b, ERA_AFTER) for b in order],
        },
        index=pd.Index(order, name="pollster"),
    )
    summary.insert(2, "shift", summary["post"] - summary["pre"])
    return summary


def _plot_bar_chart(
    posteriors: dict[str, pd.Series], model_name: str, palette: str, **kwargs: Unpack[FinaliseKwargs]
) -> None:
    """Plot each posterior as nested interval bars with its median, plus a median-house line."""
    cmap = plt.get_cmap(palette)
    n_vars = len(posteriors)
    _, ax = plt.subplots(figsize=(10, n_vars * 0.5 + 1))
    bar_height = 0.7
    for i, (_name, samples) in enumerate(posteriors.items()):
        for j, p in enumerate(CUTS):
            lower = samples.quantile(p / 100.0)
            upper = samples.quantile((100 - p) / 100.0)
            ax.barh(
                i,
                width=upper - lower,
                left=lower,
                height=bar_height * (1 - j * 0.15),
                color=cmap(COLOR_FRACS[j]),
                alpha=0.8,
                label=f"{100 - 2 * p:.0f}% HDI" if i == 0 else "_",
                zorder=j + 1,
            )
        median = float(samples.quantile(0.5))
        ax.text(
            median,
            i,
            f"{median:.1f}",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="white",
            zorder=100,
        )

    ax.set_yticks(range(n_vars))
    ax.set_yticklabels(list(posteriors), fontsize=9)
    ax.invert_yaxis()

    # dashed line at the median position (between the bars and the text)
    ax.axhline(
        (n_vars - 1) / 2,
        color="darkgrey",
        linestyle="--",
        linewidth=1.5,
        zorder=10,
        label="Median House",
    )

    kwargs.setdefault("axvline", {"x": 0, "color": "black", "linestyle": "-", "linewidth": 0.5, "zorder": 99})
    kwargs.setdefault("title", "Posterior Distributions")
    kwargs.setdefault("xlabel", "Value")
    kwargs.setdefault("legend", {"loc": "upper right", "fontsize": "x-small"})
    kwargs.setdefault("rfooter", model_name)
    mg.finalise_plot(ax, **kwargs)
