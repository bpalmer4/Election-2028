"""LOESS smoothing of poll series on a daily PeriodIndex."""

import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess


def loess_smooth(data: pd.DataFrame, column: str, day_span: int = 90) -> pd.Series:
    """Return the LOESS trend of one column, indexed by the dates of its polls.

    day_span sets the smoothing window: the fraction of the data used for each
    local fit is day_span divided by the span of the series in days (capped at 1).
    Where several polls share a date the first fitted value is kept.
    """
    series = data.sort_index()[column].dropna()
    if not isinstance(series.index, pd.PeriodIndex):
        raise TypeError(f"Expected a PeriodIndex, got {type(series.index).__name__}")
    ordinals = series.index.asi8
    denominator = int(np.max(ordinals) - np.min(ordinals))
    fraction = min(day_span / denominator, 1) if denominator else 1
    smoothed = lowess(series, ordinals, frac=fraction)
    result = pd.Series(smoothed[:, 1], index=series.index, name=f"LOESS {day_span}-day smoothing")
    return result[~result.index.duplicated(keep="first")]
