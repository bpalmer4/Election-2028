"""Load past federal election results from historic-data/ (edited by hand)."""

import logging
from functools import cache

import pandas as pd

from election import paths

logger = logging.getLogger(__name__)

ELECTION_OUTCOMES = paths.HISTORIC_DATA / "election-outcomes.csv"
SEATS = paths.HISTORIC_DATA / "seats.csv"

COALITION_LIST = ["LP", "LNP", "NP", "CLP"]
OTHER_LIST = ["DLP", "DEM", "UAP", "Others"]
COALITION = "Coalition"
OTHER = "Other"
LAST_ELECTION_YEAR = 2025

LABOR_TRANSFERS = "Australian Labor Party Transfer Votes"
COALITION_TRANSFERS = "Liberal/National Coalition Transfer Votes"


def load_election_outcomes() -> pd.DataFrame:
    """Return the election-outcomes table, indexed by year, with Date parsed and "-" as NaN."""
    return pd.read_csv(
        ELECTION_OUTCOMES,
        header=0,
        index_col=0,
        sep=r"\s+",
        comment="#",
        na_values="-",
        parse_dates=["Date"],
    )


def load_seats() -> pd.DataFrame:
    """Return House of Representatives seats won (ALP, Coalition, Other), indexed by year."""
    return pd.read_csv(SEATS, comment="#").set_index("Year")


@cache
def get_last_election() -> pd.Series:
    """Return the 2025 election result, for annotating charts.

    Party primaries (with Coalition and Other totals) and Labor2pp, in per cent.
    """
    election_df = pd.read_csv(
        ELECTION_OUTCOMES,
        sep=" ",
        skipinitialspace=True,
        header=0,
        comment="#",
        na_values=["", "-"],
    ).fillna(0)  # make sure NA values are 0 for numeric addition

    # Convert all columns to numeric where possible
    for col in election_df.columns:
        try:
            election_df[col] = pd.to_numeric(election_df[col])
        except ValueError:
            continue

    # only keep numeric columns and filter for 2025 election results
    df_numeric = election_df.select_dtypes(include=["number"])
    election_2025 = df_numeric[df_numeric["Year"] == LAST_ELECTION_YEAR].iloc[0]

    election_2025[COALITION] = election_2025[COALITION_LIST].sum()
    election_2025[OTHER] = election_2025[OTHER_LIST].sum()
    return election_2025.drop(labels=["Year", *COALITION_LIST, *OTHER_LIST])


def get_election_result(column: str) -> float | None:
    """Return the 2025 election result for a poll column, or None if there is none.

    Args:
        column: Poll column name (e.g., "2PP vote ALP", "Primary vote L/NP")

    """
    election = get_last_election()
    results_map = {
        "2PP vote ALP": election["Labor2pp"],
        "2PP vote L/NP": 100 - election["Labor2pp"],
        "Primary vote ALP": election["ALP"],
        "Primary vote L/NP": election[COALITION],
        "Primary vote GRN": election["GRN"],
        "Primary vote ONP": election["ON"],
        "Minor & Ind Primary Vote": election[OTHER],
    }
    return results_map.get(column)


def _flows_for_election(frame: pd.DataFrame, year: str) -> pd.Series | None:
    """Return the Green and Other flows to Labor (0-1) from one election's flow file."""
    frame = frame.dropna(how="all", axis=1).dropna(how="all", axis=0)
    frame = frame[frame.index.notna()]

    # Column names vary across elections: find the Labor and Coalition transfer votes
    labor_col = next((c for c in frame.columns if LABOR_TRANSFERS in c), None)
    coalition_col = next((c for c in frame.columns if COALITION_TRANSFERS in c), None)
    if labor_col is None or coalition_col is None:
        logger.warning("No transfer-vote columns in the %s flows; columns: %s", year, frame.columns.tolist())
        return None

    row_sums = frame[coalition_col] + frame[labor_col]
    if "GRN" in frame.index:
        green = frame.loc["GRN", labor_col] / row_sums["GRN"]
    else:
        logger.warning("No GRN data found in %s", year)
        green = 0.0

    rest = frame.drop(labels=["GRN", "LP", "NP"], errors="ignore")
    other = rest[labor_col].sum() / (rest[labor_col].sum() + rest[coalition_col].sum())
    return pd.Series([green, other], index=["Green", "Other"], name=year)


def labor_preference_flows() -> pd.DataFrame:
    """Return the share (%) of Green and of all other non-Coalition preferences flowing to Labor.

    One row per election with an AEC flow file in historic-data/preferences,
    indexed by year (a string). Empty if there are no usable files.
    """
    results = []
    for file in sorted(paths.PREFERENCES.glob("*two-party-preferred-flow-by-party.csv")):
        year = file.stem.split("-")[0]
        try:
            frame = pd.read_csv(file, comment="#", sep=",", header=0, index_col=0, na_values="-")
            flows = _flows_for_election(frame, year)
        except KeyError, ValueError:
            logger.exception("Error processing preference file %s", file.name)
            continue
        if flows is not None:
            results.append(flows)

    if not results:
        logger.warning("No valid preference data found in %s", paths.PREFERENCES)
        return pd.DataFrame()
    return (pd.concat(results, axis=1).T * 100).sort_index()
