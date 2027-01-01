"""GRW aggregation of attitudinal polling, per leadership era.

Preferred PM (two-way, the PM's lead over each opponent, and three-way shares)
and leader satisfaction (satisfied, dissatisfied and net).
"""

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cache
from typing import TYPE_CHECKING, Literal

import matplotlib.pyplot as plt
import mgplot as mg
import numpy as np
import pandas as pd

from election import paths
from election.charts.plots.house_effects import plot_house_effects_bar
from election.charts.plots.posterior_timeseries import plot_posterior_timeseries
from election.charts.plots.posteriors_bar import plot_posteriors_bar
from election.checks import ensure
from election.constants import MIDDLE_DATE, RFOOTER
from election.data.polls import latest_poll_file, load_polling_data
from election.models.grw import store
from election.models.grw.diagnostics import check_residuals
from election.models.grw.extraction import get_vector_var
from election.models.grw.fitting import build_inputs, run_fit
from election.models.grw.settings import ModelSettings, SamplerSettings

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    import xarray as xr
    from matplotlib.axes import Axes

    from election.models.grw.model import GrwInputs

SERIES = "attitudinal"
CHART_DIR = paths.CHARTS / "bayesian-attitudinal"
LFOOTER = "Australia. Polling data sourced from Wikipedia. "
ANNOTATION_LENGTH = 50  # a Brand longer than this is an annotation row, not a pollster

# Higher innovation (0.3) than voting intention because attitudinal
# data is sparser and more volatile.
MODEL = ModelSettings(
    innovation=0.3,
    likelihood="StudentT",
    constraint="zero_median",
    min_polls=3,  # only used with zero_sum
    min_fit_polls=5,
)
# Net satisfaction is modelled directly, on each poll's own net, because some
# polls publish only a net. Net, like a preferred PM lead, is the difference of
# two series that each step by MODEL.innovation a day, so its step is sqrt(2)
# times as large.
DIFFERENCE_MODEL = replace(MODEL, innovation=MODEL.innovation * math.sqrt(2))
SAMPLER = SamplerSettings(max_tree_depth=12)

PRIME_MINISTER = "Albanese"  # leads are the PM's margin over each opponent

Measure = Literal["ppm", "satisfied", "dissatisfied", "net", "lead", "three_way"]
MEASURES: tuple[Measure, ...] = ("ppm", "satisfied", "dissatisfied", "net", "lead", "three_way")
STANDARD_MEASURES: tuple[Measure, ...] = ("ppm", "satisfied", "dissatisfied", "net")
DIFFERENCES: frozenset[Measure] = frozenset({"net", "lead"})  # can be negative, and zero is a real reading
MEASURE_TITLES: dict[Measure, str] = {
    "ppm": "Preferred Prime Minister",
    "satisfied": "Satisfaction - Satisfied",
    "dissatisfied": "Satisfaction - Dissatisfied",
    "net": "Net Satisfaction",
    "lead": f"{PRIME_MINISTER} Lead as Preferred PM",
    "three_way": "Three-way Preferred PM",
}
MEASURE_YLABELS: dict[Measure, str] = {
    "ppm": "Percent (%)",
    "satisfied": "Percent (%)",
    "dissatisfied": "Percent (%)",
    "net": "Percentage points",
    "lead": "Percentage points",
    "three_way": "Percent of those naming one of the three",
}


@dataclass(frozen=True)
class LeaderEra:
    """A leadership era for attitudinal polling."""

    leader: str  # leader surname (matches the CSV column naming)
    party: str  # "Labor", "Coalition" or "One Nation"
    start: str | None  # ISO date, or None (from the beginning of the data)
    end: str | None  # ISO date, or None (to the end of the data)
    ppm_palette: str  # palette for every chart but satisfied and dissatisfied
    ppm_color: str  # colour for the preferred PM comparison chart
    measures: tuple[Measure, ...] = STANDARD_MEASURES  # the measures modelled for this leader


# Each era defines a leader, their party, date range and plot colours. To add
# a new leader (e.g. a third Coalition leader or second Labor leader), append
# an entry: the code handles any number of eras per party.
LEADER_ERAS = [
    LeaderEra(PRIME_MINISTER, "Labor", None, None, "Reds", "#dd0000", measures=(*STANDARD_MEASURES, "three_way")),
    LeaderEra("Ley", "Coalition", None, "2026-02-13", "Blues", "#0000dd"),
    LeaderEra("Taylor", "Coalition", "2026-02-13", None, "Purples", "#6600cc", measures=MEASURES),
    LeaderEra(
        "Hanson",
        "One Nation",
        None,
        None,
        "Oranges",
        "#ff8c00",
        measures=("satisfied", "dissatisfied", "net", "lead", "three_way"),
    ),
]

# Satisfaction palette sequences, cycled per era within a party: each entry is
# a different hue family for clear visual distinction.
SAT_PALETTES = ["Greens", "BuPu", "YlOrBr"]
DIS_PALETTES = ["Oranges", "RdPu", "BuGn"]

# Transition dates for vertical marker lines (leader changes)
TRANSITIONS = [("2026-02-13", "Taylor replaces Ley")]


def _sat_palette_map() -> dict[str, tuple[str, str]]:
    """Return leader -> (satisfied palette, dissatisfied palette), by position within party."""
    count: dict[str, int] = {}
    result: dict[str, tuple[str, str]] = {}
    for era in LEADER_ERAS:
        idx = count.get(era.party, 0)
        result[era.leader] = (SAT_PALETTES[idx % len(SAT_PALETTES)], DIS_PALETTES[idx % len(DIS_PALETTES)])
        count[era.party] = idx + 1
    return result


SAT_PALETTE_MAP = _sat_palette_map()


def columns_for_era(era: LeaderEra) -> dict[Measure, str]:
    """Return measure -> column name for a leader era."""
    return {
        "ppm": f"Preferred prime minister {era.leader}",
        "satisfied": f"{era.leader} Satisfied",
        "dissatisfied": f"{era.leader} Dissatisfied",
        # the rest are calculated in load_polls
        "net": f"{era.leader} Net Satisfaction",
        "lead": f"{PRIME_MINISTER} lead over {era.leader}",
        "three_way": f"Three-way share {era.leader}",
    }


def model_for(measure: Measure) -> ModelSettings:
    """Return the model settings for a measure."""
    return DIFFERENCE_MODEL if measure in DIFFERENCES else MODEL


def palette_for(era: LeaderEra, measure: Measure) -> str:
    """Return the palette for an era and measure."""
    sat_pal, dis_pal = SAT_PALETTE_MAP[era.leader]
    if measure == "satisfied":
        return sat_pal
    return dis_pal if measure == "dissatisfied" else era.ppm_palette


def legend_for(era: LeaderEra, measure: Measure) -> str:
    """Return the legend stem for an era and measure: the leader, or for a lead, the opponent."""
    return f"v {era.leader}" if measure == "lead" else era.leader


def in_era(df: pd.DataFrame, era: LeaderEra) -> pd.Series:
    """Return whether each poll is within a leader's era."""
    mask = pd.Series(data=True, index=df.index)
    if era.start is not None:
        mask &= df[MIDDLE_DATE] >= pd.Timestamp(era.start)
    if era.end is not None:
        mask &= df[MIDDLE_DATE] < pd.Timestamp(era.end)
    return mask


def filter_df_to_era(df: pd.DataFrame, era: LeaderEra) -> pd.DataFrame:
    """Return the polls within a leader's era."""
    return df[in_era(df, era)].copy()


def _add_transition_lines(ax: Axes) -> None:
    """Add vertical dotted lines at leadership transition dates."""
    for date_str, label in TRANSITIONS:
        ax.axvline(
            pd.Period(date_str, freq="D").ordinal,
            color="grey",
            linestyle=":",
            linewidth=1.5,
            zorder=3,
            label=label,
        )


@dataclass(frozen=True)
class Fit:
    """One column to fit: a measure for one leader era."""

    era: LeaderEra
    measure: Measure

    @property
    def column(self) -> str:
        """Return the column modelled."""
        return columns_for_era(self.era)[self.measure]

    @property
    def title(self) -> str:
        """Return the label used in chart titles."""
        return f"{self.era.leader} - {self.column}"

    @property
    def slug(self) -> str:
        """Return the file-name stem for this fit's trace."""
        return f"{self.era.leader.lower()}-{self.measure}"

    def select(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the polls this fit models: the era's polls, less 3-way preferred PM polls."""
        df_model = filter_df_to_era(df, self.era)
        if self.measure == "ppm":  # 3-way rows (e.g. Hanson) are excluded from PPM only
            df_model = df_model[~df_model["_ppm_3way"]].copy()
        return df_model


def eras_by_party() -> dict[str, list[LeaderEra]]:
    """Return the eras grouped by party, in LEADER_ERAS order."""
    grouped: dict[str, list[LeaderEra]] = defaultdict(list)
    for era in LEADER_ERAS:
        grouped[era.party].append(era)
    return grouped


def fits() -> list[Fit]:
    """Return every fit, by measure, then party, then era."""
    return [
        Fit(era, measure)
        for measure in MEASURES
        for eras in eras_by_party().values()
        for era in eras
        if measure in era.measures
    ]


# --- data
def _to_number(values: pd.Series) -> pd.Series:
    """Return values as numbers, reading text such as '46%', '+4' or '-3'; missing if unreadable.

    Wikipedia writes negatives with a true minus sign, not a hyphen.
    """
    text = values.astype("string").str.replace("\N{MINUS SIGN}", "-").str.replace("%", "").str.strip()
    return pd.to_numeric(text, errors="coerce").astype("Float64").astype(float)


def _net_satisfaction(df: pd.DataFrame, leader: str) -> pd.Series:
    """Return each poll's net satisfaction for a leader: satisfied less dissatisfied where a poll gives both.

    The published net is used only for polls that give nothing else, because
    Wikipedia's net is sometimes mistyped (e.g. -8 for Taylor's 37/29, Resolve, 13-16 May 2026).
    """
    missing = pd.Series(np.nan, index=df.index)
    satisfied, dissatisfied, published = (
        _to_number(df[col]) if (col := f"{leader} {kind}") in df.columns else missing
        for kind in ("Satisfied", "Dissatisfied", "Net")
    )
    return (satisfied - dissatisfied).fillna(published)


def _add_contests(df: pd.DataFrame) -> None:
    """Add the PM's lead over each opponent, and each candidate's three-way share, to df in place.

    A lead comes only from two-way questions. A three-way question names the PM,
    the Coalition leader of the day and Hanson; its shares are of those naming
    one of the three, because pollsters differ widely in how many they leave
    undecided (about 30% for RedBridge, none for Newspoll).
    """
    missing = pd.Series(np.nan, index=df.index)
    named = {
        era.leader: df[col] if (col := columns_for_era(era)["ppm"]) in df.columns else missing
        for era in LEADER_ERAS
    }
    n_named = pd.DataFrame({leader: values.notna() for leader, values in named.items()}).sum(axis=1)
    for era in LEADER_ERAS:
        if "lead" in era.measures:
            lead = named[PRIME_MINISTER] - named[era.leader]
            df[columns_for_era(era)["lead"]] = lead.where(n_named == 2)  # noqa: PLR2004 - two-way

    contenders = [era for era in LEADER_ERAS if "three_way" in era.measures]
    for era in contenders:
        df[columns_for_era(era)["three_way"]] = np.nan
    for coalition in (era for era in contenders if era.party == "Coalition"):
        trio = [era for era in contenders if era.party != "Coalition"] + [coalition]
        # a missing candidate makes the total, and so every share, missing
        total = sum((named[era.leader] for era in trio), start=pd.Series(0.0, index=df.index))
        for era in trio:
            col = columns_for_era(era)["three_way"]
            df[col] = df[col].where(~in_era(df, coalition), named[era.leader] / total * 100)


@cache
def load_polls(source: Path) -> pd.DataFrame:
    """Load and prepare one attitudinal capture for modelling (cached per file)."""
    df = load_polling_data("preferred_pm", source=source)
    if "parsed_date" in df.columns and MIDDLE_DATE not in df.columns:
        df[MIDDLE_DATE] = pd.to_datetime(df["parsed_date"])

    # drop annotation/marker rows (non-numeric Brand values that are very long)
    marker_mask = df["Brand"].str.len() > ANNOTATION_LENGTH
    if marker_mask.any():
        print(f"Dropped {marker_mask.sum()} annotation row(s)")
        df = df[~marker_mask].copy()

    # 3-way PPM rows have a third candidate (e.g. Hanson): excluded from PPM
    # analysis, but their satisfaction data is still valid. A column, so it
    # survives index changes and filtering.
    two_way = ["Albanese", "Unsure", "Don't know", *(e.leader for e in LEADER_ERAS if e.party == "Coalition")]
    third_party_cols = [
        c
        for c in df.columns
        if c.startswith("Preferred prime minister") and not any(c.endswith(s) for s in two_way)
    ]
    for col in third_party_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["_ppm_3way"] = df[third_party_cols].notna().any(axis=1) if third_party_cols else False
    print(f"Identified {df['_ppm_3way'].sum()} non-2-way PPM rows (excluded from PPM analysis only)")

    numeric_cols: list[str] = []
    for era in LEADER_ERAS:
        numeric_cols.extend(c for c in columns_for_era(era).values() if c not in numeric_cols)
        if (dk_col := f"{era.leader} Don't know") not in numeric_cols:
            numeric_cols.append(dk_col)
    numeric_cols.append("Preferred prime minister Don't know")
    for col in numeric_cols:
        if col in df.columns:
            df[col] = _to_number(df[col])
    for era in LEADER_ERAS:
        df[columns_for_era(era)["net"]] = _net_satisfaction(df, era.leader)
    _add_contests(df)
    print(f"{source.name}: {len(df)} polls, {df[MIDDLE_DATE].min():%Y-%m-%d} to {df[MIDDLE_DATE].max():%Y-%m-%d}")
    return df


# --- estimate
def _fit_and_save(
    fit: Fit, source: Path, sampler: SamplerSettings, records: dict[str, store.FitRecord]
) -> tuple[GrwInputs, xr.DataTree] | None:
    """Fit one column, save its trace, and record it in the manifest; None if it was skipped."""
    df = load_polls(source)
    settings = model_for(fit.measure)
    result: tuple[GrwInputs, xr.DataTree] | None = None
    if fit.column in df.columns:
        result = run_fit(fit.select(df), fit.column, settings, sampler)
    else:
        print(f"Skipping {fit.column} - not in data")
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
            model=settings.as_dict(),
            sampler=sampler.as_dict(),
        )
    store.write_manifest(SERIES, records)
    return result


def estimate(sampler: SamplerSettings, only: str | None = None) -> None:
    """Fit every attitudinal column (or those whose title contains only) and save the traces; no charts."""
    source = latest_poll_file("preferred_pm")
    records = store.read_manifest(SERIES)
    chosen = [f for f in fits() if only is None or only.lower() in f.title.lower()]
    ensure(bool(chosen), f"No attitudinal fit matches {only!r}")
    for fit in chosen:
        _fit_and_save(fit, source, sampler, records)


# --- analyse
@dataclass(frozen=True)
class _Estimate:
    """A fit's posterior samples (one row per day), and the polls it covers."""

    samples: pd.DataFrame
    polls: pd.DataFrame  # PeriodIndex; the era's polls with a value in column
    column: str
    palette: str


def _polls_with_value(df: pd.DataFrame, column: str, *, zero_is_missing: bool = True) -> pd.DataFrame:
    """Return the polls with a value in column, on a daily PeriodIndex.

    A zero percentage means missing; a net or lead of zero is a real reading.
    """
    values = df[column].replace(0, np.nan) if zero_is_missing else df[column]
    df_plot = df[values.notna()].copy()
    df_plot.index = pd.PeriodIndex(df_plot[MIDDLE_DATE], freq="D")
    return df_plot


def analyse_fit(
    fit: Fit, df: pd.DataFrame, inputs: GrwInputs, trace: xr.DataTree, *, settings: ModelSettings, show: bool
) -> _Estimate:
    """Draw one fit's own charts (scalar posteriors, house effects, residuals); return its estimate."""
    df_model = fit.select(df)
    palette = palette_for(fit.era, fit.measure)

    plot_posteriors_bar(trace, series_name=fit.title, rfooter=RFOOTER, lfooter=LFOOTER, palette=palette, show=show)
    if settings.constraint == "zero_median":
        rheader = "Median house effect = 0"
    else:
        rheader = f"Sum to zero: {', '.join(inputs.he_sum_inclusions)}"
    plot_house_effects_bar(
        trace,
        inputs.back_firm_map,
        model_name=fit.title,
        poll_counts=inputs.poll_counts,
        palette=palette,
        rheader=rheader,
        rfooter=RFOOTER,
        lfooter=LFOOTER,
        show=show,
    )
    check_residuals(inputs, trace, verbose=True, show=show)

    samples = get_vector_var("voting_intention", trace) - inputs.centre_offset
    samples.index = pd.period_range(inputs.day_zero, periods=len(samples), freq="D")
    polls = _polls_with_value(df_model, fit.column, zero_is_missing=fit.measure not in DIFFERENCES)
    return _Estimate(samples, polls, fit.column, palette)


def _plot_combined(
    curves: Sequence[tuple[str, pd.DataFrame, pd.DataFrame | None, str | None, str]],
    *,
    title: str,
    ylabel: str,
    n_polls: int,
    show: bool,
    zero_line: bool = False,
    ncol: int = 2,
) -> None:
    """Draw several eras' posterior time series on one 12x6 chart, with leader-change lines.

    Each curve is (legend stem, samples, polls or None, poll column or None, palette).
    """
    _, ax = plt.subplots(figsize=(12, 6))
    for legend_stem, samples, polls, column, palette in curves:
        ax, _ = plot_posterior_timeseries(
            samples, poll_data=polls, poll_column=column, legend_stem=legend_stem, palette=palette, ax=ax
        )
    if zero_line:
        ax.axhline(0, color="black", linestyle="-", linewidth=0.5, zorder=2)
    _add_transition_lines(ax)
    mg.finalise_plot(
        ax,
        title=title,
        ylabel=ylabel,
        legend={"loc": "best", "fontsize": "xx-small", "ncol": ncol},
        rfooter=RFOOTER,
        lfooter=f"{LFOOTER}n={n_polls} polls.",
        show=show,
    )


def _all_parties(est: dict[tuple[str, Measure], _Estimate], measure: Measure, show: bool) -> None:
    """Draw every party's estimates of one measure on one chart, lines only."""
    done = [(e, est[e.leader, measure]) for e in LEADER_ERAS if (e.leader, measure) in est]
    if not done:
        return
    counts = [len(x.polls) for _, x in done]
    _plot_combined(
        [(legend_for(e, measure), x.samples, None, None, x.palette) for e, x in done],
        title=MEASURE_TITLES[measure],
        ylabel=MEASURE_YLABELS[measure],
        # the three-way shares all come from the same polls
        n_polls=max(counts) if measure == "three_way" else sum(counts),
        show=show,
        zero_line=measure in DIFFERENCES,
        ncol=3,
    )


# a fit's model inputs, trace and settings; None if the fit was skipped
type Fitted = tuple[GrwInputs, xr.DataTree, ModelSettings]


def _chart_fits(df: pd.DataFrame, source: Callable[[Fit], Fitted | None], show: bool) -> None:
    """Chart each fit as soon as source delivers it; each combined chart once its fits are done.

    source either fits the column now (run) or loads its saved trace (analyse),
    so both draw the same charts with the same code.
    """
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    mg.set_chart_dir(str(CHART_DIR))
    mg.clear_chart_dir()

    est: dict[tuple[str, Measure], _Estimate] = {}
    for measure in MEASURES:
        for party, eras in eras_by_party().items():
            for era in eras:
                fit = Fit(era, measure)
                if measure not in era.measures or (fitted := source(fit)) is None:
                    continue
                inputs, trace, settings = fitted
                est[era.leader, measure] = analyse_fit(fit, df, inputs, trace, settings=settings, show=show)
            done = [(e, est[e.leader, measure]) for e in eras if (e.leader, measure) in est]
            if done:
                _plot_combined(
                    [(legend_for(e, measure), x.samples, x.polls, x.column, x.palette) for e, x in done],
                    title=f"{MEASURE_TITLES[measure]}: {party}",
                    ylabel=MEASURE_YLABELS[measure],
                    n_polls=sum(len(x.polls) for _, x in done),
                    show=show,
                    zero_line=measure in DIFFERENCES,
                )
            plt.close("all")

    # preferred PM, every party on one chart, lines only. The poll count is the
    # era's polls with a preferred PM value, 3-way polls included (as before).
    ppm_eras = [e for e in LEADER_ERAS if (e.leader, "ppm") in est]
    n_ppm = sum(len(_polls_with_value(filter_df_to_era(df, e), columns_for_era(e)["ppm"])) for e in ppm_eras)
    _plot_combined(
        [(e.leader, est[e.leader, "ppm"].samples, None, None, est[e.leader, "ppm"].palette) for e in ppm_eras],
        title="Preferred Prime Minister",
        ylabel="Percent (%)",
        n_polls=n_ppm,
        show=show,
        ncol=3,
    )
    for measure in ("net", "lead", "three_way"):
        _all_parties(est, measure, show)
    plt.close("all")


def run(sampler: SamplerSettings, show: bool = False) -> None:
    """Fit, save and chart each attitudinal column in turn (charts/bayesian-attitudinal/)."""
    source = latest_poll_file("preferred_pm")
    records = store.read_manifest(SERIES)

    def fit_now(fit: Fit) -> Fitted | None:
        result = _fit_and_save(fit, source, sampler, records)
        return None if result is None else (*result, model_for(fit.measure))

    _chart_fits(load_polls(source), fit_now, show)


def analyse(show: bool = False) -> None:
    """Draw every attitudinal chart from the saved traces (charts/bayesian-attitudinal/)."""
    records = store.read_manifest(SERIES)
    ensure(bool(records), "No saved attitudinal fits: run the estimate step")
    sources = {rec.source for rec in records.values()}
    ensure(len(sources) == 1, f"Attitudinal fits come from different poll files: {sorted(sources)}")
    df = load_polls(paths.POLL_DATA / sources.pop())

    def load_saved(fit: Fit) -> Fitted | None:
        if (rec := records.get(fit.slug)) is None:
            print(f"No saved fit for {fit.title} - skipping")
            return None
        print(f"\n--- {fit.title} (fitted {rec.estimated} to {rec.source})")
        settings = ModelSettings.from_dict(rec.model)
        inputs = build_inputs(fit.select(df), fit.column, settings, verbose=False)
        return inputs, store.load_trace(SERIES, fit.slug), settings

    _chart_fits(df, load_saved, show)
