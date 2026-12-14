"""Convert bookmaker odds to probabilities."""

import logging
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

MIN_ROW_TOTAL = 1e-10


def to_probabilities(odds: pd.DataFrame) -> pd.DataFrame:
    """Convert decimal odds to probabilities in per cent, removing the over-round.

    Each row's implied probabilities (1/odds) are scaled to sum to 100, which
    removes the bookmaker's over-round. Non-positive odds are treated as missing.
    Long-shot probabilities may still be over-stated (long-shot bias).
    """
    if odds.empty:
        raise ValueError("Cannot convert empty odds DataFrame")

    if (odds <= 0).any().any():
        logger.warning("Found non-positive odds values; they are excluded from the probabilities")
        odds = odds.where(odds > 0)
    if odds.isna().all().all():
        raise ValueError("No valid positive odds found for probability conversion")

    with np.errstate(divide="ignore", invalid="ignore"):
        raw_probs = 1 / odds
    total = raw_probs.sum(axis=1)
    if not (total > MIN_ROW_TOTAL).any():
        raise ValueError("No valid probability calculations possible - all row totals are zero or too small")

    result = raw_probs.div(total, axis=0) * 100
    logger.info("Probability conversion: %d/%d valid data points", result.notna().sum().sum(), result.size)
    return result
