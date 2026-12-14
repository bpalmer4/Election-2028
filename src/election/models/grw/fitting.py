"""Prepare, build and sample one GRW fit."""

from typing import TYPE_CHECKING

import pymc as pm
import xarray as xr

from election.models.grw.diagnostics import check_model_diagnostics, glitches_text
from election.models.grw.model import GrwInputs, grw_model, prepare_data_for_analysis

if TYPE_CHECKING:
    import pandas as pd

    from election.models.grw.settings import ModelSettings, SamplerSettings


def build_inputs(df: pd.DataFrame, column: str, settings: ModelSettings, verbose: bool = True) -> GrwInputs:
    """Prepare one column's polls under the settings' house-effect constraint.

    Exclusions apply only to the zero_sum constraint; the era break only to zero_median.
    """
    df_analysis = df[df[column].notna()].copy()
    poll_counts = df_analysis["Brand"].value_counts()
    if settings.constraint == "zero_sum":
        he_sum_exclusions = [str(b) for b in poll_counts[poll_counts < settings.min_polls].index]
        if verbose:
            print(f"Excluded from sum-to-zero (n<{settings.min_polls}): {he_sum_exclusions}")
        return prepare_data_for_analysis(df_analysis, column, he_sum_exclusions=he_sum_exclusions)
    if verbose:
        print(f"House-effect break: {settings.era_break}")
    return prepare_data_for_analysis(df_analysis, column, era_break=settings.era_break)


def draw_samples(model: pm.Model, sampler: SamplerSettings) -> xr.DataTree:
    """Sample the model's posterior with numpyro NUTS."""
    with model:
        trace = pm.sample(
            draws=sampler.draws,
            tune=sampler.tune,
            cores=sampler.cores,
            target_accept=sampler.target_accept,
            nuts_sampler="numpyro",
            nuts_sampler_kwargs={"max_tree_depth": sampler.max_tree_depth},
            random_seed=sampler.seed,
            progressbar=sampler.progressbar,
            return_inferencedata=True,
        )
    if not isinstance(trace, xr.DataTree):
        raise TypeError(f"pm.sample returned {type(trace).__name__}, not a DataTree")
    return trace


def run_fit(
    df: pd.DataFrame,
    column: str,
    settings: ModelSettings,
    sampler: SamplerSettings,
) -> tuple[GrwInputs, xr.DataTree] | None:
    """Fit the GRW to one column; return its inputs and trace, or None if too few polls."""
    print(f"\n{'=' * 60}\nProcessing: {column}\n{'=' * 60}")
    df_analysis = df[df[column].notna()]
    poll_counts = df_analysis["Brand"].value_counts()
    print(f"Polls: {len(df_analysis)}")
    print(f"Pollsters: {list(poll_counts.index)}")
    print(f"Constraint: {settings.constraint}")
    if len(df_analysis) < settings.min_fit_polls:
        print(f"WARNING: Only {len(df_analysis)} polls - skipping (need at least {settings.min_fit_polls})")
        return None

    inputs = build_inputs(df, column, settings)
    model = grw_model(
        inputs, innovation=settings.innovation, likelihood=settings.likelihood, constraint=settings.constraint
    )
    trace = draw_samples(model, sampler)
    if glitches := glitches_text(check_model_diagnostics(trace, verbose=True)):
        print(f"WARNING: {glitches}")
    print(f"Completed: {column}")
    return inputs, trace
