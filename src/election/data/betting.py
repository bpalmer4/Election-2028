"""Load the Sportsbet odds captured by election.collect into wide daily frames.

Each CSV holds one row per (capture time, outcome): ``Datetime,Party,Odds``.
The loaders pivot that to one column per outcome on a daily PeriodIndex, with
every day in the span present (missing captures are NaN rows, which show as
gaps in the charts).
"""

import logging
from typing import TYPE_CHECKING

import pandas as pd

from election import paths

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

logger = logging.getLogger(__name__)

WINNER_CSV = paths.BETTING_DATA / "sportsbet-2028-election-winner.csv"
NEXT_PM_CSV = paths.BETTING_DATA / "sportsbet-2028-next-pm.csv"
FARRER_CSV = paths.BETTING_DATA / "sportsbet-2026-farrer-by-election.csv"

# Outcomes Sportsbet has renamed over the life of the winner market: each list
# is amalgamated into one column, named for its first entry.
WINNER_RENAMES = (("Liberal and/or Nationals", "Coalition"),)

MIN_AMALGAMATE = 2


def amalg_columns(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Amalgamate columns into one column, named for the first, placed last.

    Each row may have a value in at most one of the columns; that value (or NaN
    if none) is used.
    """
    if len(columns) < MIN_AMALGAMATE:
        raise ValueError("Need at least 2 columns to amalgamate")
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in DataFrame: {missing}")

    cols = list(columns)
    multi_value_rows = df[cols].notna().sum(axis=1).gt(1)
    if multi_value_rows.any():
        problem_rows = df[multi_value_rows].index.tolist()
        raise ValueError(
            f"Rows have multiple non-NaN values in columns {cols}: {problem_rows[:5]}..."
            f" (showing first 5 of {len(problem_rows)} problem rows)"
        )

    combined = df[cols].bfill(axis=1).iloc[:, 0]
    df = df.drop(columns=cols)
    df[cols[0]] = combined
    return df


def _read_long(csv: Path) -> pd.DataFrame:
    """Read a capture CSV, check it, and drop rows that are not priced outcomes."""
    try:
        df = pd.read_csv(csv, index_col=0)
    except pd.errors.EmptyDataError as e:
        raise ValueError(f"Data file is empty: {csv}") from e

    # Captures before mid-2025 used variable/value for Party/Odds
    if {"variable", "value"}.issubset(df.columns):
        df = df.rename(columns={"variable": "Party", "value": "Odds"})
    if not {"Party", "Odds"}.issubset(df.columns):
        raise ValueError(f"Unexpected CSV format. Expected 'Party' and 'Odds' columns, got: {list(df.columns)}")
    if df.empty:
        raise ValueError(f"No data found in {csv}")

    # Sportsbet sometimes shows a market note in an outcome row, with no price
    # (e.g. "Coalition = Liberal & Nationals ONLY..." from 25 Jun 2026). Until
    # January 2027 the winner scraper recorded it with Odds N/A; it is not an
    # outcome, so drop it.
    odds = pd.to_numeric(df["Odds"], errors="coerce")
    unpriced = odds.isna()
    if unpriced.any():
        counts = df.loc[unpriced, "Party"].value_counts()
        for party, n in counts.items():
            logger.info("Dropping %d unpriced row(s) for %r in %s", n, party, csv.name)
    df = df.assign(Odds=odds)[~unpriced]
    if df.empty:
        raise ValueError(f"No priced odds in {csv}")
    if (df["Odds"] < 0).any():
        raise ValueError(f"Negative odds detected in {csv}")
    return df


def load_odds(
    csv: Path,
    amalgamate: Sequence[Sequence[str]] = (),
    bridge_single_gaps: bool = False,
) -> pd.DataFrame:
    """Return decimal odds, one column per outcome, one row per day.

    Args:
        csv: a capture CSV (Datetime, Party, Odds).
        amalgamate: groups of outcome names that are one outcome renamed;
            each group present is merged with amalg_columns.
        bridge_single_gaps: carry a value forward over a one-day gap; longer
            gaps remain NaN (visible as breaks in the charts).

    """
    long = _read_long(csv)
    # pivot, not pivot_table: a repeated (capture, outcome) should raise, not be averaged
    df = long.pivot(columns="Party", values="Odds")  # noqa: PD010

    # One capture per day: the first, if a day was captured more than once
    df.index = pd.PeriodIndex(df.index, freq="D")
    df = df[~df.index.duplicated(keep="first")].sort_index()

    for group in amalgamate:
        present = [col for col in group if col in df.columns]
        if len(present) >= MIN_AMALGAMATE:
            df = amalg_columns(df, present)

    df = df.reindex(pd.period_range(start=df.index.min(), end=df.index.max(), freq="D"))
    if bridge_single_gaps:
        df = df.ffill(limit=1)

    logger.info("Loaded %s: %d days, %d outcomes: %s", csv.name, len(df), len(df.columns), list(df.columns))
    return df


def load_winner_odds() -> pd.DataFrame:
    """Return odds on which party wins the next federal election."""
    return load_odds(WINNER_CSV, amalgamate=WINNER_RENAMES, bridge_single_gaps=True)


def load_next_pm_odds() -> pd.DataFrame:
    """Return odds on who is Prime Minister after the next federal election."""
    return load_odds(NEXT_PM_CSV)


def load_farrer_odds() -> pd.DataFrame:
    """Return odds on the 2026 Farrer by-election (market closed May 2026)."""
    return load_odds(FARRER_CSV)
