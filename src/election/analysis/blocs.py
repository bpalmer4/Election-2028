"""Combine per-party posterior-median series into totals and voting blocs."""

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Mapping


def normalise_to_100(series: Mapping[str, pd.Series]) -> pd.DataFrame:
    """Rescale a set of posterior-median series so they sum to 100 at each date.

    Why this is needed: every party's primary is fit as its own independent
    Gaussian random walk, each over only the polls that report that party,
    with its own house-effect centring. Nothing in the model ties the series
    together, so their posterior medians do not sum to exactly 100. A practical
    contributor is partial polls: a pollster may report only some primaries, so
    that poll informs the series it covers but is not reconciled against the
    others. (Even with fully-complete polls the independent fits would not sum
    to exactly 100; this is not just rounding.) The raw per-party estimates are
    presented from their own fits, and rescaled here purely for the
    summed/derived views so the components add to 100.

    Aligns the series on their common (intersection) date range, then divides
    each by the row total.
    """
    df = pd.DataFrame(dict(series)).dropna()
    return df.div(df.sum(axis=1), axis=0) * 100.0


def combine_medians(medians: Mapping[str, pd.Series], weights: Mapping[str, float]) -> pd.Series:
    """Return the weighted element-wise sum of party posterior-median series.

    weights maps party -> weight; parties without a series are skipped. Series
    are aligned on their common (intersection) date range so the sum is well
    defined even though each party's GRW is fit over a different span of polls.
    """
    parts = [medians[p] * w for p, w in weights.items() if p in medians]
    return pd.concat(parts, axis=1).dropna().sum(axis=1)
