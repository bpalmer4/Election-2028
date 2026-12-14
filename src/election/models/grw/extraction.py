"""Extract posterior samples from a trace as pandas objects."""

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    import xarray as xr


def get_vector_var(var_name: str, trace: xr.DataTree) -> pd.DataFrame:
    """Return a vector variable's samples: one row per element, one column per (chain, draw)."""
    data = trace.posterior[var_name].stack(sample=("chain", "draw"))  # noqa: PD013 - xarray, not pandas
    return pd.DataFrame(data.to_numpy(), index=range(data.shape[0]))


def get_scalar_var(var_name: str, trace: xr.DataTree) -> pd.Series:
    """Return a scalar variable's samples, chains and draws stacked."""
    data = trace.posterior[var_name].stack(sample=("chain", "draw"))  # noqa: PD013 - xarray, not pandas
    return pd.Series(data.to_numpy().flatten())


def get_scalar_var_names(trace: xr.DataTree) -> list[str]:
    """Return the names of the scalar (non-vector) posterior variables."""
    posterior = trace.posterior
    return [str(name) for name in posterior.data_vars if set(posterior[name].dims) == {"chain", "draw"}]


def get_house_effects_var(trace: xr.DataTree) -> pd.DataFrame:
    """Return house-effect samples (one row per pollster), combined or zero-sum-split.

    Handles a single house_effects variable, or zero_sum_he plus an optional
    unconstrained_he. Raises ValueError if neither is present.
    """
    posterior_vars = list(trace.posterior.data_vars)
    if "house_effects" in posterior_vars:
        return get_vector_var("house_effects", trace)
    if "zero_sum_he" in posterior_vars:
        df_zero = get_vector_var("zero_sum_he", trace)
        if "unconstrained_he" in posterior_vars:
            return pd.concat([df_zero, get_vector_var("unconstrained_he", trace)], ignore_index=True)
        return df_zero
    raise ValueError("No house effects variables found in trace")
