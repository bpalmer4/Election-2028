"""Sampler diagnostics, and per-pollster residual checks for methodology changes."""

from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

import arviz as az
import matplotlib.pyplot as plt
import mgplot as mg
import numpy as np
import pandas as pd
from scipy import stats

if TYPE_CHECKING:
    import xarray as xr

    from election.models.grw.model import GrwInputs

# --- sampler diagnostic thresholds
MAX_R_HAT = 1.01
MIN_ESS = 400
MAX_MCSE_RATIO = 0.05
MAX_DIVERGENCE_RATE = 1 / 10_000
MAX_TREE_DEPTH_RATE = 0.05
MIN_BFMI = 0.3
TREE_DEPTH_IGNORE_BELOW = 10

# --- residual checks
MIN_POLLS_FOR_RESIDUAL_CHECK = 5
RECENT_POLL_COUNT = 5  # number of most recent polls to highlight
SIGMA_MULTIPLIER = 3  # number of standard deviations for outlier detection
OUTLIER_PCT_THRESHOLD = 0.03  # flag if more than 3% outside (expect ~1% at 3 sigma)
SIGNIFICANCE_LEVEL = 0.05  # p-value threshold for statistical tests
RECENT_2SD_FLAG = 2  # this many recent polls outside 2 sigma flags a pollster


def _report(issues: list[str], is_problem: bool, message: str, issue: str, verbose: bool) -> None:
    """Print one diagnostic line (WARNING-prefixed if a problem) and record the issue."""
    if verbose:
        print(f"{'WARNING: ' if is_problem else ''}{message}")
    if is_problem:
        issues.append(issue)


def _tree_depth_check(trace: xr.DataTree, issues: list[str], verbose: bool) -> None:
    """Check how often the sampler hit its tree-depth limit."""
    stats_ = trace.sample_stats
    if hasattr(stats_, "reached_max_treedepth"):
        at_max_rate = float(stats_.reached_max_treedepth.to_numpy().mean())
        max_observed = int(stats_.tree_depth.to_numpy().max())
        _report(
            issues,
            at_max_rate >= MAX_TREE_DEPTH_RATE,
            f"Tree depth at configured max: {at_max_rate:.2%} (max observed: {max_observed})",
            f"Tree depth: {at_max_rate:.2%}",
            verbose,
        )
        return
    tree_depth = stats_.tree_depth.to_numpy()
    max_depth = int(tree_depth.max())
    if max_depth >= TREE_DEPTH_IGNORE_BELOW:
        at_max_rate = float((tree_depth == max_depth).mean())
        _report(
            issues,
            at_max_rate >= MAX_TREE_DEPTH_RATE,
            f"Tree depth at max ({max_depth}): {at_max_rate:.2%} (comparing to observed max)",
            f"Tree depth: {at_max_rate:.2%}",
            verbose,
        )
    elif verbose:
        print("Tree depth check skipped (max depth too low).")


def check_model_diagnostics(trace: xr.DataTree, verbose: bool = True) -> list[str]:
    """Check the sampled trace for problems; return the critical issues (empty if none).

    - R-hat (Gelman-Rubin) > 1.01: chains have not converged to the same distribution.
    - ESS (effective sample size) < 400: high autocorrelation or short chains.
    - MCSE/sd ratio > 5%: too few samples for reliable posterior means.
    - Divergent transitions above 1/10,000: the sampler struggled with the geometry.
    - Tree depth saturation >= 5%: the sampler is working harder than expected.
    - BFMI < 0.3: poor exploration of the energy distribution.
    """
    issues: list[str] = []
    # round_to="none": no rounding. The default ("auto") returns formatted strings, and
    # None rounds to 2 significant figures, which turns an R-hat of 1.04 into 1.0 and
    # silently disables the R-hat check.
    summary = az.summary(trace, round_to="none")
    if not isinstance(summary, pd.DataFrame):
        raise TypeError(f"az.summary returned {type(summary).__name__}, not a DataFrame")

    statistic = float(summary["r_hat"].max())
    _report(issues, statistic > MAX_R_HAT, f"Maximum R-hat: {statistic:.4f}", f"R-hat: {statistic:.4f}", verbose)

    statistic = float(summary[["ess_tail", "ess_bulk"]].min().min())
    _report(issues, statistic < MIN_ESS, f"Minimum ESS: {int(statistic)}", f"ESS: {int(statistic)}", verbose)

    statistic = float((summary["mcse_mean"] / summary["sd"]).max())
    _report(
        issues,
        statistic > MAX_MCSE_RATIO,
        f"Maximum MCSE/sd ratio: {statistic:.3f}",
        f"MCSE/sd: {statistic:.3f}",
        verbose,
    )

    try:
        diverging_count = int(np.sum(trace.sample_stats.diverging))
    except ValueError, AttributeError:
        diverging_count = 0
    total_samples = trace.posterior.sizes["draw"] * trace.posterior.sizes["chain"]
    divergence_rate = diverging_count / total_samples
    _report(
        issues,
        divergence_rate > MAX_DIVERGENCE_RATE,
        f"Divergent transitions: {diverging_count}/{total_samples} ({divergence_rate:.4%})",
        f"Divergences: {diverging_count}",
        verbose,
    )

    with suppress(AttributeError):  # samplers without tree-depth stats
        _tree_depth_check(trace, issues, verbose)

    # arviz >=1.0 returns a DataTree (per-chain "energy" variable), not an ndarray
    statistic = float(az.bfmi(trace)["energy"].min())
    _report(issues, statistic < MIN_BFMI, f"Minimum BFMI: {statistic:.2f}", f"BFMI: {statistic:.2f}", verbose)
    return issues


def glitches_text(issues: list[str]) -> str:
    """Return the chart header naming the sampling issues, or "" if none."""
    return f"Sampling issues: {', '.join(issues)}" if issues else ""


# --- residual checks
@dataclass(frozen=True)
class _Suspect:
    """A pollster whose residuals suggest a methodology change, for plotting."""

    firm_name: str
    firm_days: np.ndarray
    firm_residuals: np.ndarray
    issues: list[str]


def _plot_residuals(
    suspect: _Suspect,
    sigma_mean: float,
    day_zero: pd.Period,
    column: str,
    show: bool,
) -> None:
    """Plot one pollster's residuals over time, with the +/-N sigma band and a linear trend."""
    x_ordinals = [(day_zero + int(d)).ordinal for d in suspect.firm_days]
    _, ax = plt.subplots(figsize=(9.0, 4.5))

    sigma_band = SIGMA_MULTIPLIER * sigma_mean
    ax.axhspan(-sigma_band, sigma_band, alpha=0.2, color="green", label=f"±{SIGMA_MULTIPLIER}σ")
    ax.axhline(0, color="black", linestyle="-", linewidth=0.5)
    ax.scatter(x_ordinals, suspect.firm_residuals, s=50, alpha=0.7, zorder=5)

    outliers = np.abs(suspect.firm_residuals) > sigma_band
    if outliers.any():
        ax.scatter(
            [x for x, o in zip(x_ordinals, outliers, strict=True) if o],
            suspect.firm_residuals[outliers],
            s=80,
            facecolors="none",
            edgecolors="red",
            linewidths=2,
            label=f"Outside ±{SIGMA_MULTIPLIER}σ",
            zorder=6,
        )

    # The trend is a straight line, so only its endpoints are needed. Using the
    # endpoints rather than one point per poll keeps the index unique and
    # monotonic even when a pollster has several polls on the same date.
    poly = np.poly1d(np.polyfit(suspect.firm_days, suspect.firm_residuals, 1))
    trend_days = np.unique([int(suspect.firm_days.min()), int(suspect.firm_days.max())])
    trend_periods = pd.PeriodIndex([day_zero + int(d) for d in trend_days], freq="D")
    trend_series = pd.Series(poly(trend_days), index=trend_periods, name="Trend")
    ax = mg.line_plot(trend_series, ax=ax, color="red", style="--", alpha=0.5)

    mg.finalise_plot(
        ax,
        title=f"Residuals: {suspect.firm_name} - {column}",
        xlabel=None,
        ylabel="Residual (percentage points)",
        legend={"loc": "best", "fontsize": "x-small"},
        lfooter="Issues: " + "; ".join(suspect.issues) if suspect.issues else "",
        show=show,
    )


def _firm_record(
    firm_name: str,
    mask: np.ndarray,
    residuals: np.ndarray,
    poll_days: np.ndarray,
    sigma_mean: float,
) -> tuple[dict[str, object], _Suspect | None]:
    """Return one pollster's residual diagnostics, and its plot data if it is suspect."""
    n_polls = int(mask.sum())
    firm_residuals = residuals[mask]
    firm_days = poll_days[mask]

    # proportion outside +/-N sigma
    n_outside = int((np.abs(firm_residuals) > SIGMA_MULTIPLIER * sigma_mean).sum())
    pct_outside = n_outside / n_polls

    # heteroskedasticity, Breusch-Pagan-like: regress squared residuals on day number
    lin = stats.linregress(firm_days, firm_residuals**2)
    slope, het_pvalue = float(lin.slope), float(lin.pvalue)

    # recent outliers: flag 1+ at 3 sigma or 2+ at 2 sigma
    recent_residuals = residuals[np.where(mask)[0][-RECENT_POLL_COUNT:]]
    n_recent_3s = int((np.abs(recent_residuals) > 3 * sigma_mean).sum())
    n_recent_2s = int((np.abs(recent_residuals) > 2 * sigma_mean).sum())
    recent_outlier_flag = n_recent_3s >= 1 or n_recent_2s >= RECENT_2SD_FLAG

    # Welch's t-test for a mean shift between the first and second halves
    half = len(firm_residuals) // 2
    first_half, second_half = firm_residuals[:half], firm_residuals[half:]
    mean_shift = float(second_half.mean() - first_half.mean())
    mean_shift_pvalue = float(stats.ttest_ind(first_half, second_half, equal_var=False).pvalue)

    issues: list[str] = []
    if pct_outside > OUTLIER_PCT_THRESHOLD:
        issues.append(f"{pct_outside:.0%} outside ±{SIGMA_MULTIPLIER}σ")
    if het_pvalue < SIGNIFICANCE_LEVEL:
        issues.append(f"variance {'increasing' if slope > 0 else 'decreasing'} (p={het_pvalue:.3f})")
    if recent_outlier_flag:
        issues.append(f"recent: {n_recent_3s}@3σ, {n_recent_2s}@2σ")
    if mean_shift_pvalue < SIGNIFICANCE_LEVEL:
        issues.append(f"mean shift {mean_shift:+.2f} (p={mean_shift_pvalue:.3f})")

    record: dict[str, object] = {
        "pollster": firm_name,
        "n_polls": n_polls,
        "n_outside_3sd": n_outside,
        "pct_outside_3sd": pct_outside,
        "het_pvalue": het_pvalue,
        "het_slope": slope,
        "recent_3s": n_recent_3s,
        "recent_2s": n_recent_2s,
        "mean_shift": mean_shift,
        "mean_shift_pvalue": mean_shift_pvalue,
        "suspect": bool(issues),
    }
    suspect = _Suspect(firm_name, firm_days, firm_residuals, issues) if issues else None
    return record, suspect


def _print_residual_report(results_df: pd.DataFrame, sigma_mean: float) -> None:
    """Print the per-pollster residual diagnostics."""
    print("\n=== Residual Diagnostics by Pollster ===")
    print(f"Model sigma_obs: {sigma_mean:.2f}")
    print(f"Minimum polls required: {MIN_POLLS_FOR_RESIDUAL_CHECK}\n")
    for _, row in results_df.iterrows():
        print(f"{row['pollster']} (n={row['n_polls']}){' ⚠️ SUSPECT' if row['suspect'] else ''}")
        print(
            f"  Outside ±{SIGMA_MULTIPLIER}σ: {row['n_outside_3sd']}/{row['n_polls']} "
            f"({row['pct_outside_3sd']:.1%})"
        )
        if row["het_pvalue"] < SIGNIFICANCE_LEVEL:
            note = f"variance {'increasing' if row['het_slope'] > 0 else 'decreasing'}"
        else:
            note = "homoskedastic"
        print(f"  Heteroskedasticity p-value: {row['het_pvalue']:.3f} ({note})")
        print(f"  Recent outliers: {row['recent_3s']}@3σ, {row['recent_2s']}@2σ (of {RECENT_POLL_COUNT})")
        print(f"  Mean shift: {row['mean_shift']:+.2f} (t-test p={row['mean_shift_pvalue']:.3f})")
        print()
    suspects = results_df[results_df["suspect"]]
    if len(suspects) > 0:
        print(f"⚠️  {len(suspects)} pollster(s) flagged for potential methodology issues:")
        for name in suspects["pollster"]:
            print(f"   - {name}")
    else:
        print("✓ No pollsters flagged for methodology concerns.")


def check_residuals(
    inputs: GrwInputs,
    trace: xr.DataTree,
    *,
    verbose: bool = True,
    plot_suspects: bool = True,
    show: bool = False,
    series_label: str | None = None,
) -> pd.DataFrame:
    """Check residuals by pollster for signs of a methodology change; plot the suspects.

    Residual = observed - (voting intention + house effect), at posterior means.
    For each pollster (or pollster-era) with at least MIN_POLLS_FOR_RESIDUAL_CHECK polls:
    the share outside +/-N sigma, a heteroskedasticity test, recent outliers, and a
    Welch t-test for a mean shift between the first and second halves. Any of these
    makes the pollster suspect.

    Returns one row per pollster checked (pollster, n_polls, n_outside_3sd,
    pct_outside_3sd, het_pvalue, het_slope, recent_3s, recent_2s, mean_shift,
    mean_shift_pvalue, suspect).
    """
    vi_mean = trace.posterior["voting_intention"].mean(dim=["chain", "draw"]).to_numpy()
    he_mean = trace.posterior["house_effects"].mean(dim=["chain", "draw"]).to_numpy()
    sigma_mean = float(trace.posterior["sigma_obs"].mean(dim=["chain", "draw"]).to_numpy())

    poll_days = inputs.poll_day.to_numpy()
    poll_firms = inputs.poll_firm_number.to_numpy()
    residuals = inputs.zero_centered_y.to_numpy() - (vi_mean[poll_days] + he_mean[poll_firms])

    records: list[dict[str, object]] = []
    suspects: list[_Suspect] = []
    for firm_name in inputs.firm_list:
        mask = poll_firms == inputs.firm_map[firm_name]
        if mask.sum() < MIN_POLLS_FOR_RESIDUAL_CHECK:
            continue
        record, suspect = _firm_record(firm_name, mask, residuals, poll_days, sigma_mean)
        records.append(record)
        if suspect is not None:
            suspects.append(suspect)

    results_df = pd.DataFrame(records)
    if verbose and len(results_df) > 0:
        _print_residual_report(results_df, sigma_mean)

    if plot_suspects:
        label = series_label if series_label is not None else inputs.column
        for suspect in suspects:
            _plot_residuals(suspect, sigma_mean, inputs.day_zero, label, show)
    return results_df
