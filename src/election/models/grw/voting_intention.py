"""GRW aggregation of voting intention: each primary vote, and each 2pp variant."""

import re
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any, Literal

import matplotlib.pyplot as plt
import mgplot as mg
import numpy as np
import pandas as pd

from election import paths
from election.analysis.blocs import combine_medians, normalise_to_100
from election.charts.plots.house_effects import plot_house_effects_bar, plot_house_effects_eras
from election.charts.plots.posterior_timeseries import TimeseriesOptions, plot_and_finalise
from election.charts.plots.posteriors_bar import plot_posteriors_bar
from election.checks import ensure
from election.constants import MIDDLE_DATE, RFOOTER
from election.data.history import get_election_result, get_last_election
from election.data.polls import derived_2pp_variants, format_flow_rates, latest_poll_file, load_polling_data
from election.models.grw import store
from election.models.grw.diagnostics import check_model_diagnostics, check_residuals, glitches_text
from election.models.grw.extraction import get_vector_var
from election.models.grw.fitting import build_inputs, run_fit
from election.models.grw.settings import ModelSettings, SamplerSettings

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    import xarray as xr
    from matplotlib.axes import Axes
    from mgplot import FinaliseKwargs

    from election.models.grw.model import GrwInputs

SERIES = "voting_intention"
CHART_DIR = paths.CHARTS / "bayesian-aggregation"
LFOOTER = "Australia. Polling data sourced from Wikipedia. "

# House-effect structural break. Set to a date string (e.g. "2026-03-01") to
# give each pollster "pre" and "post" house effects either side of that date;
# the post effect is partially pooled towards the pre effect, with a zero
# median within each era. (Requires the zero_median constraint.)
# None = a single house effect per pollster.
# Currently off: a LOO comparison on 24 Nov 2026 found no predictive gain from a
# 1 Mar 2026 break in any series (best case ONP primary, +2.4 ± 2.2 ELPD).
ERA_BREAK: str | None = None

# House effect constraint: "zero_median" (default) or "zero_sum"
# - zero_median: median of ALL house effects = 0
# - zero_sum: mean of included pollsters = 0 (excludes those with < min_polls)
MODEL = ModelSettings(
    innovation=0.125,
    likelihood="StudentT",
    constraint="zero_median",
    min_polls=5,  # only used with zero_sum
    era_break=ERA_BREAK,
)
SAMPLER = SamplerSettings(max_tree_depth=13)  # up from the default 10 for zero_median

# Primary vote parties to fit
PRIMARIES = ["ALP", "L/NP", "GRN", "ONP", "Minor & Ind"]

# Palettes for plots (matplotlib colormap names)
PALETTES = {"ALP": "Reds", "L/NP": "Blues", "GRN": "Greens", "ONP": "YlOrBr", "Minor & Ind": "BuPu"}

# Solid party colours for the combined charts (lines + dots)
PARTY_COLORS = {"ALP": "#dd0000", "L/NP": "#0000dd", "GRN": "#009900", "ONP": "darkorange", "Minor & Ind": "gray"}

# Key political events: axvline-compatible dicts for finalise_plot
LEADER_CHANGES: list[dict[str, Any]] = [
    {
        "x": pd.Period("2026-02-13", freq="D").ordinal,
        "color": "darkblue",
        "linestyle": "--",
        "linewidth": 0.75,
        "label": "Taylor Lib leader",
    },
    {
        "x": pd.Period("2026-03-11", freq="D").ordinal,
        "color": "forestgreen",
        "linestyle": ":",
        "linewidth": 0.75,
        "label": "Canavan Nat leader",
    },
]

# Dashed reference line at the 50% level for the bloc and 2pp charts
HALF_LINE = {"y": 50, "color": "black", "linewidth": 0.75, "linestyle": "--"}


@dataclass(frozen=True)
class Fit:
    """One column to fit: a party's primary vote, or one 2pp variant."""

    kind: Literal["primary", "2pp"]
    party: str
    counter: str = ""  # 2pp only
    variant: str = ""  # 2pp only: "pollster", or a derived variant's name

    @property
    def title(self) -> str:
        """Return the label used in chart titles."""
        if self.kind == "primary":
            return f"Primary vote {self.party}"
        return f"2pp {self.party} vs {self.counter} ({self.variant})"

    @property
    def slug(self) -> str:
        """Return the file-name stem for this fit's trace."""
        return re.sub(r"[^a-z0-9]+", "-", self.title.lower()).strip("-")

    @property
    def columns(self) -> tuple[str, ...]:
        """Return the column(s) a poll needs to be in this fit; the first is the one modelled."""
        if self.kind == "primary":
            return (primary_column(self.party),)
        return tpp_columns(self.variant, self.party, self.counter)

    @property
    def column(self) -> str:
        """Return the column modelled."""
        return self.columns[0]

    def select(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the polls in this fit: those with every needed column populated."""
        return df[df[list(self.columns)].notna().all(axis=1)].copy()


def primary_column(party: str) -> str:
    """Return the column holding a party's primary vote share."""
    return "Minor & Ind Primary Vote" if party == "Minor & Ind" else f"Primary vote {party}"


def tpp_columns(variant: str, party: str, counter: str) -> tuple[str, str]:
    """Return (party column, counter column) for a 2pp variant.

    "pollster" reads the pollster-reported columns; every other variant reads
    the derived ``2PP {variant} ...`` columns built by data.polls.add_derived_2pp.
    """
    if variant == "pollster":
        return f"2PP vote {party}", f"2PP vote {counter}"
    return f"2PP {variant} {party}", f"2PP {variant} {counter}"


def tpp_election_result(party: str, counter: str) -> float | None:
    """Return the 2025 2pp share for party against counter (only ALP v L/NP has one)."""
    if {party, counter} != {"ALP", "L/NP"}:
        return None
    labor2pp = float(get_last_election()["Labor2pp"])
    return labor2pp if party == "ALP" else 100 - labor2pp


def synthetic_footers() -> dict[str, str]:
    """Return the footer note per derived variant, spelling out its flow rates."""
    return {v["name"]: f" {v['label']} flows: {format_flow_rates(v['flows'])}." for v in derived_2pp_variants()}


def fits() -> list[Fit]:
    """Return every fit, primaries first, then the 2pp variants.

    "pollster" 2pp fits use the pollster-reported columns; every other variant
    is a derived series (named in data.polls) built from primaries via a flow dict.
    """
    return [
        *(Fit("primary", party) for party in PRIMARIES),
        Fit("2pp", "ALP", "L/NP", "pollster"),
        Fit("2pp", "ALP", "ONP", "pollster"),
        *(Fit("2pp", "ALP", v["counter"], v["name"]) for v in derived_2pp_variants()),
    ]


# --- data
NUMERIC_COLS = [
    "2PP vote ALP",
    "2PP vote L/NP",
    "2PP vote ONP",
    "Primary vote ALP",
    "Primary vote L/NP",
    "Primary vote GRN",
    "Primary vote ONP",
    "Primary vote IND",
    "Primary vote OTH",
    "Sample size",
]
MAJOR_PRIMARIES = ["Primary vote ALP", "Primary vote L/NP", "Primary vote GRN", "Primary vote ONP"]


@cache
def load_polls(source: Path) -> pd.DataFrame:
    """Load and prepare one voting-intention capture for modelling (cached per file)."""
    df = load_polling_data("voting_intention", source=source)
    if "parsed_date" in df.columns and MIDDLE_DATE not in df.columns:
        df[MIDDLE_DATE] = pd.to_datetime(df["parsed_date"])
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Minor & Ind: the sum of the remaining primary-vote columns (NaN if all are)
    remaining = [c for c in df.columns if c not in MAJOR_PRIMARIES and "Primary vote" in c]
    df["Minor & Ind Primary Vote"] = df[remaining].sum(axis=1, skipna=True)
    df.loc[df[remaining].isna().all(axis=1), "Minor & Ind Primary Vote"] = np.nan
    print(f"{source.name}: {len(df)} polls, {df[MIDDLE_DATE].min():%Y-%m-%d} to {df[MIDDLE_DATE].max():%Y-%m-%d}")
    return df


# --- estimate
def _fit_and_save(
    fit: Fit, source: Path, sampler: SamplerSettings, records: dict[str, store.FitRecord]
) -> tuple[GrwInputs, xr.DataTree] | None:
    """Fit one column, save its trace, and record it in the manifest; None if it was skipped."""
    result = run_fit(fit.select(load_polls(source)), fit.column, MODEL, sampler)
    if result is None:
        records.pop(fit.slug, None)
    else:
        store.save_trace(SERIES, fit.slug, result[1])
        records[fit.slug] = store.FitRecord(
            slug=fit.slug,
            title=fit.title,
            column=fit.column,
            source=source.name,
            estimated=store.now(),
            model=MODEL.as_dict(),
            sampler=sampler.as_dict(),
        )
    store.write_manifest(SERIES, records)
    return result


def estimate(sampler: SamplerSettings, only: str | None = None) -> None:
    """Fit every voting-intention column (or those whose title contains only) and save the traces; no charts."""
    source = latest_poll_file("voting_intention")
    records = store.read_manifest(SERIES)
    chosen = [f for f in fits() if only is None or only.lower() in f.title.lower()]
    ensure(bool(chosen), f"No voting-intention fit matches {only!r}")
    for fit in chosen:
        _fit_and_save(fit, source, sampler, records)


# --- analyse
@dataclass
class _Analysed:
    """A fit's charted results, for the combined charts."""

    polls: pd.DataFrame  # PeriodIndex
    median: pd.Series
    loess: pd.Series | None


def _house_effect_header(inputs: GrwInputs, constraint: str) -> str:
    """Return the house-effect chart's right header, naming the constraint."""
    if constraint == "zero_median" and inputs.era_break is not None:
        return f"Median house effect = 0 in each era (break {inputs.era_break:%-d %b %Y})"
    if constraint == "zero_median":
        return "Median house effect = 0"
    return f"Sum to zero: {', '.join(inputs.he_sum_inclusions)}"


def _event_lines(era_break: pd.Timestamp | None) -> list[dict[str, Any]]:
    """Return the vertical lines for the time-series charts: leader changes (+ the break)."""
    if era_break is None:
        return LEADER_CHANGES
    return [
        *LEADER_CHANGES,
        {
            "x": pd.Period(era_break, freq="D").ordinal,
            "color": "grey",
            "linestyle": "-.",
            "linewidth": 0.75,
            "label": "House-effect break",
        },
    ]


def analyse_fit(
    fit: Fit,
    polls: pd.DataFrame,
    inputs: GrwInputs,
    trace: xr.DataTree,
    *,
    settings: ModelSettings,
    show: bool,
) -> _Analysed:
    """Draw one fit's charts: scalar posteriors, house effects, time series (+LOESS), residuals."""
    title, palette = fit.title, PALETTES.get(fit.party, "Blues")
    glitches = glitches_text(check_model_diagnostics(trace, verbose=False))

    plot_posteriors_bar(trace, series_name=title, rfooter=RFOOTER, lfooter=LFOOTER, palette=palette, show=show)
    rheader = _house_effect_header(inputs, settings.constraint)
    plot_house_effects_bar(
        trace,
        inputs.back_firm_map,
        model_name=title,
        poll_counts=inputs.poll_counts,
        palette=palette,
        rheader=rheader,
        rfooter=RFOOTER,
        lfooter=LFOOTER,
        show=show,
    )
    if inputs.era_break is not None:
        shift_sd = float(trace.posterior["era_shift_sd"].median())
        era_shifts = plot_house_effects_eras(
            trace,
            inputs,
            model_name=title,
            palette=palette,
            rheader=rheader,
            lheader=f"Pooling SD of pre→post shift (median) = {shift_sd:.2f} pp",
            rfooter=RFOOTER,
            lfooter=f"{LFOOTER}n = polls pre/post break.",
            show=show,
        )
        print(f"\nHouse effects before/after {inputs.era_break:%-d %b %Y} (pp):")
        print(era_shifts.round(2).to_string())

    df_plot = polls.copy()
    df_plot.index = pd.PeriodIndex(df_plot[MIDDLE_DATE], freq="D")
    n_polls = len(df_plot)
    ensure(n_polls == sum(inputs.poll_counts.values()), "Poll count does not match the model inputs")

    samples = get_vector_var("voting_intention", trace) - inputs.centre_offset
    samples.index = pd.period_range(inputs.day_zero, periods=len(samples), freq="D")
    if fit.kind == "primary":
        election_result = get_election_result(fit.column)
        footer_note = ""
    else:
        election_result = tpp_election_result(fit.party, fit.counter)
        footer_note = synthetic_footers().get(fit.variant, "")
    options: TimeseriesOptions = {
        "poll_data": df_plot,
        "poll_column": fit.column,
        "election_result": election_result,
        "palette": palette,
    }
    finalise: FinaliseKwargs = {
        "ylabel": "Vote share (%)",
        "axvline": _event_lines(inputs.era_break),
        "legend": {"loc": "best", "fontsize": "xx-small", "ncol": 2},
        "lheader": glitches,
        "rheader": f"SD of daily innovation = {settings.innovation}",
        "rfooter": RFOOTER,
        "lfooter": f"{LFOOTER}n={n_polls} polls.{footer_note}",
        "show": show,
    }
    plain = finalise.copy()
    plain["title"] = f"Voting Intention: {title}"
    plot_and_finalise(samples, options, **plain)
    # the same fit with a 120-day LOESS overlay, reused for the combined LOESS chart
    with_loess = options.copy()
    with_loess["loess_day_span"] = 120
    finalise["title"] = f"Voting Intention: {title} — Bayesian + LOESS"
    loess = plot_and_finalise(samples, with_loess, **finalise)

    check_residuals(inputs, trace, verbose=True, show=show, series_label=title)
    return _Analysed(polls=df_plot, median=samples.quantile(q=0.5, axis=1).rename(title), loess=loess)


def _scatter_polls(ax: Axes, parties: Sequence[str], polls: dict[str, pd.DataFrame]) -> None:
    """Scatter each party's raw primary-vote polls in its colour."""
    for party in parties:
        poll_df = polls.get(party)
        if poll_df is None or poll_df.empty:
            continue
        vals = poll_df[primary_column(party)].dropna()
        if vals.empty:
            continue
        if not isinstance(vals.index, pd.PeriodIndex):
            raise TypeError("Polls are expected to have a PeriodIndex")
        ax.scatter(
            vals.index.asi8, vals.to_numpy(), color=PARTY_COLORS.get(party, "black"), s=18, alpha=0.4, zorder=3
        )


def plot_primary_medians_combined(
    medians: dict[str, pd.Series], polls: dict[str, pd.DataFrame], show: bool
) -> None:
    """Draw every primary's posterior median (normalised to sum to 100) over its raw polls, 9x9."""
    _fig, ax = plt.subplots(figsize=(9.0, 9.0))
    _scatter_polls(ax, [p for p in PRIMARIES if p in medians], polls)
    medians_df = normalise_to_100({p: medians[p] for p in PRIMARIES if p in medians})
    colors = [PARTY_COLORS.get(str(p), "black") for p in medians_df.columns]
    mg.line_plot(medians_df, ax=ax, color=colors, style="solid", width=2, annotate=True)
    mg.finalise_plot(
        ax,
        title="Primary Vote — Posterior Medians",
        xlabel=None,
        ylabel="Vote share (%)",
        legend={"loc": "best", "fontsize": "small"},
        figsize=(9.0, 9.0),
        rfooter=RFOOTER,
        lfooter=f"{LFOOTER}Median lines normalised to sum to 100.",
        show=show,
    )


def plot_primary_loess_combined(
    loess: dict[str, pd.Series | None],
    polls: dict[str, pd.DataFrame],
    day_span: int,
    show: bool,
) -> None:
    """Draw every primary's LOESS (normalised to sum to 100) over its raw polls, 9x9.

    The LOESS series are those drawn on each party's time-series overlay; each
    is reindexed to a daily grid (linearly interpolated) so they align.
    """
    _fig, ax = plt.subplots(figsize=(9.0, 9.0))
    _scatter_polls(ax, [p for p in PRIMARIES if loess.get(p) is not None], polls)
    daily: dict[str, pd.Series] = {}
    for party in PRIMARIES:
        s = loess.get(party)
        if s is None or s.empty:
            continue
        daily[party] = s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="D")).interpolate()
    loess_df = normalise_to_100(daily)
    colors = [PARTY_COLORS.get(str(p), "black") for p in loess_df.columns]
    mg.line_plot(loess_df, ax=ax, color=colors, style="solid", width=2, annotate=True)
    mg.finalise_plot(
        ax,
        title=f"Primary Vote — {day_span}-day LOESS",
        xlabel=None,
        ylabel="Vote share (%)",
        legend={"loc": "best", "fontsize": "small"},
        figsize=(9.0, 9.0),
        rfooter=RFOOTER,
        lfooter=f"{LFOOTER}{day_span}-day LOESS lines normalised to sum to 100.",
        show=show,
    )


def plot_2pp_medians_combined(medians: dict[str, pd.Series], show: bool) -> None:
    """Draw every 2pp variant's posterior median, lines only, 9x9, coloured by counter party."""
    if not medians:
        return
    _fig, ax = plt.subplots(figsize=(9.0, 9.0))
    medians_df = pd.DataFrame(medians)
    # labels are "<party> vs <counter> (<variant>)"
    colors = [PARTY_COLORS.get(str(c).split(" vs ")[1].split(" (")[0], "black") for c in medians_df.columns]
    mg.line_plot(
        medians_df,
        ax=ax,
        color=colors,
        style=["-", "--", ":", "-."] * int(len(medians_df.columns) / 4 + 1),
        width=2,
        annotate=True,
    )
    mg.finalise_plot(
        ax,
        title="ALP 2pp — Posterior Medians (all variants)",
        xlabel=None,
        ylabel="ALP 2pp share (%)",
        legend={"loc": "best", "fontsize": "small"},
        axhline=HALF_LINE,
        figsize=(9.0, 9.0),
        rfooter=RFOOTER,
        lfooter=f"{LFOOTER}Flow sources: {', '.join(v['label'] for v in derived_2pp_variants())}.",
        show=show,
    )


def plot_blocs_combined(medians: dict[str, pd.Series], show: bool) -> None:
    """Draw the Major-vs-Other and Left-vs-Right bloc charts from the primary medians.

    Each bloc is a weighted sum of the party medians (on their common dates),
    normalised so the two blocs sum to 100 each day. Major = ALP + L/NP,
    Other = the rest; Left = ALP + GRN + half of Minor & Ind, Right = L/NP +
    ONP + half of Minor & Ind.
    """
    blocs = (
        (
            "Major vs Other — Posterior Medians",
            {
                "Major (ALP + L/NP)": {"ALP": 1.0, "L/NP": 1.0},
                "Other": {"GRN": 1.0, "ONP": 1.0, "Minor & Ind": 1.0},
            },
            ["#800080", "gray"],
            "Major = ALP + L/NP primaries; Other = GRN + ONP + Minor & Ind primaries. Normalised to 100.",
        ),
        (
            "Left vs Right — Posterior Medians",
            {
                "Left (ALP + GRN + ½ Minor & Ind)": {"ALP": 1.0, "GRN": 1.0, "Minor & Ind": 0.5},
                "Right (L/NP + ONP + ½ Minor & Ind)": {"L/NP": 1.0, "ONP": 1.0, "Minor & Ind": 0.5},
            },
            ["#dd0000", "#0000dd"],
            (
                "Left = ALP + GRN + ½·Minor & Ind; Right = L/NP + ONP + ½·Minor & Ind "
                "(Minor & Ind split 50/50). Normalised to 100."
            ),
        ),
    )
    for title, weights, colors, lfooter in blocs:
        frame = normalise_to_100({name: combine_medians(medians, w) for name, w in weights.items()})
        _fig, ax = plt.subplots()
        mg.line_plot(frame, ax=ax, color=colors, style="solid", width=2, annotate=True)
        mg.finalise_plot(
            ax,
            title=title,
            xlabel=None,
            ylabel="Primary vote share (%)",
            legend={"loc": "best", "fontsize": "small"},
            axhline=HALF_LINE,
            rfooter=RFOOTER,
            lfooter=lfooter,
            show=show,
        )


def _primary_combined(done: dict[Fit, _Analysed], show: bool) -> None:
    """Draw the combined primary-vote charts: medians, LOESS, and the voting blocs."""
    primaries = {f.party: a for f, a in done.items() if f.kind == "primary"}
    medians = {party: a.median for party, a in primaries.items()}
    primary_polls = {party: a.polls for party, a in primaries.items()}
    plot_primary_medians_combined(medians, primary_polls, show)
    plot_primary_loess_combined({party: a.loess for party, a in primaries.items()}, primary_polls, 120, show)
    plot_blocs_combined(medians, show)


# a fit's polls, model inputs, trace and settings; None if the fit was skipped
type Fitted = tuple[pd.DataFrame, GrwInputs, xr.DataTree, ModelSettings]


def _chart_fits(source: Callable[[Fit], Fitted | None], show: bool) -> None:
    """Chart each fit as soon as source delivers it; each combined chart once its fits are done.

    source either fits the column now (run) or loads its saved trace (analyse),
    so both draw the same charts with the same code.
    """
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    mg.set_chart_dir(str(CHART_DIR))
    mg.clear_chart_dir()

    all_fits = fits()
    last_primary = [f for f in all_fits if f.kind == "primary"][-1]
    done: dict[Fit, _Analysed] = {}
    for fit in all_fits:
        if (fitted := source(fit)) is not None:
            polls, inputs, trace, settings = fitted
            done[fit] = analyse_fit(fit, polls, inputs, trace, settings=settings, show=show)
            plt.close("all")
        if fit == last_primary:
            _primary_combined(done, show)
    tpp = {f"{f.party} vs {f.counter} ({f.variant})": a.median for f, a in done.items() if f.kind == "2pp"}
    plot_2pp_medians_combined(tpp, show)


def run(sampler: SamplerSettings, show: bool = False) -> None:
    """Fit, save and chart each voting-intention column in turn (charts/bayesian-aggregation/)."""
    source = latest_poll_file("voting_intention")
    records = store.read_manifest(SERIES)

    def fit_now(fit: Fit) -> Fitted | None:
        result = _fit_and_save(fit, source, sampler, records)
        if result is None:
            return None
        inputs, trace = result
        return fit.select(load_polls(source)), inputs, trace, MODEL

    _chart_fits(fit_now, show)


def analyse(show: bool = False) -> None:
    """Draw every voting-intention chart from the saved traces (charts/bayesian-aggregation/)."""
    records = store.read_manifest(SERIES)
    missing = [f.title for f in fits() if f.slug not in records]
    ensure(not missing, f"No saved fit for {missing}: run the estimate step")

    def load_saved(fit: Fit) -> Fitted:
        rec = records[fit.slug]
        settings = ModelSettings.from_dict(rec.model)
        polls = fit.select(load_polls(paths.POLL_DATA / rec.source))
        print(f"\n--- {fit.title} (fitted {rec.estimated} to {rec.source})")
        inputs = build_inputs(polls, fit.column, settings, verbose=False)
        return polls, inputs, store.load_trace(SERIES, fit.slug), settings

    _chart_fits(load_saved, show)
