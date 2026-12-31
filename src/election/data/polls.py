"""Load the Wikipedia polls captured by election.collect, cleaned for modelling.

Each capture is a dated CSV in poll-data/ (voting_intention_next_<date>.csv,
preferred_pm_next_<date>.csv). Loading takes the newest, indexes it by poll
date, merges pollster spelling variants, and for voting intention checks the
2pp pairs and adds the derived series (the Minor & Ind primary and the 2pp
series derived from primaries through preference flows).
"""

import logging
from functools import lru_cache
from typing import TYPE_CHECKING, Literal, TypedDict

import numpy as np
import pandas as pd

from election import paths

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

PollKind = Literal["voting_intention", "preferred_pm"]

# 2pp pair sums must fall in this range post-renormalisation; otherwise the
# pair is cleared.
TPP_SUM_LOWER = 99
TPP_SUM_UPPER = 101
TPP_PAIR = 2  # each 2pp matchup has two sides

# Essential publishes 2pp with implicit undecided; the two reported values
# sum below 100. If the raw sum is in this band we redistribute proportionally
# to total 100.
ESSENTIAL_REDIST_LOWER = 85
ESSENTIAL_REDIST_UPPER = 99

# 2025 preference flow file used by the 2025-flow derived 2pp builder. Source:
# Australian Electoral Commission, 2025 federal election, two-party-preferred
# flow of preferences by party (national, ALP vs L/NP).
PREF_FLOWS_2025 = paths.PREFERENCES / "2025-two-party-preferred-flow-by-party.csv"

# ALP share of preferences (0-1) for an ALP-vs-ONP matchup. The AEC didn't
# run national ALP-vs-ONP 2pp counts in 2025, so we use reference flow
# sets from elsewhere. The "Minor & Ind" bucket combines IND with Wikipedia's Others (OTH in
# older captures) because pollsters don't all break IND out: applying
# separate IND vs Others rates would amplify pollster bucketing noise rather
# than reduce it.
#
# Bonham SA 2026 rates: from Kevin Bonham, "The Amazing 2026 South Australian
# Election: Final Lower House Results And Poll Performance" (Apr 2026).
# https://kevinbonham.blogspot.com/2026/04/the-amazing-2026-south-australian.html
# These are his modelled estimates from the published distributions of
# preferences, not official flows: no ECSA flow data for 2026 could be found as
# of 1 Jan 2027, so replace these rates if it is published. He gave Liberal, GRN
# and IND rates only; we apply his Liberal rate to all of L/NP, and his IND rate
# to the combined Minor & Ind bucket.
BONHAM_SA26_FLOWS = {"L/NP": 0.339, "GRN": 0.848, "Minor & Ind": 0.559}

# ALP share (0-1) of ONP preferences, ALP vs L/NP, at the 2026 Victorian election.
# From Kevin Bonham, "Victoria 2026: Final Lower House Results And Poll
# Performance" (24 Dec 2026).
# https://kevinbonham.blogspot.com/2026/12/victoria-2026-final-lower-house-results.html
# He puts the flow at "around 87%" to the Coalition at 3CP exclusions
# between the Coalition and Labor. He thinks 87% is likely an underestimate for
# ONP first-preference voters. He published no GRN or minor-party rates, so the
# "synth-vic26" variant takes those from the 2025 federal election.
BONHAM_VIC26_ONP_FLOW = 0.13

# Pooled ALP share (0-1) of all other parties' preferences, ALP vs ONP, at the
# 2026 Victorian election. From Ben Raue, The Tally Room, "Did One Nation really
# not get any preferences?" (Dec 2026). https://www.tallyroom.com.au/69298
# ONP averaged 50.4% across 14 ALP-ONP counts. A weak source: a simple average
# of partial, early counts, in seats where the VEC expected an ALP-ONP finish.
# No split by party was published, so every bucket gets the same rate and the
# series does not respond to votes moving between L/NP, GRN and Minor & Ind.
TALLY_ROOM_VIC26_POOLED_FLOW = 0.496
TALLY_ROOM_VIC26_ONP_FLOWS = dict.fromkeys(("L/NP", "GRN", "Minor & Ind"), TALLY_ROOM_VIC26_POOLED_FLOW)

# Theoretical clean-round flows. GRN strongly prefers ALP over ONP; L/NP
# weakly prefers ONP over ALP; Minor & Ind sits roughly mid-range (the bucket
# blends ALP-favouring IND with ONP-favouring minor parties).
# Currently unused: the "synth-th" variant in derived_2pp_variants() that
# consumes these flows is commented out. Kept here so re-enabling it is a
# one-line uncomment.
THEORETICAL_ONP_FLOWS = {"L/NP": 0.25, "GRN": 0.90, "Minor & Ind": 0.50}

# Pollster aliases, keyed on the normalised brand (lowercased, "(MRP)" label
# removed, whitespace stripped). Wikipedia labels the RedBridge/Accent series
# inconsistently: sometimes plain "RedBridge"/"Redbridge".
BRAND_ALIASES = {"redbridge": "redbridge/accent"}

MAJOR_PRIMARIES = (
    "Primary vote ALP",
    "Primary vote L/NP",
    "Primary vote GRN",
    "Primary vote ONP",
)
MINOR_IND = "Minor & Ind"
MINOR_IND_PRIMARY = "Minor & Ind Primary Vote"


class Variant(TypedDict):
    """Recipe for a derived ALP 2pp series: ``2PP {name} ALP`` and ``2PP {name} {counter}``."""

    name: str
    counter: str
    flows: dict[str, float]  # bucket -> ALP share of its preferences (0-1)
    label: str  # how chart footers name the flow set


def _normalise_brands(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse pollster brand spelling variants into one name per pollster.

    Brands are matched on a key that is lowercased, whitespace-stripped and
    has any "(MRP)" label removed (so MRP polls fold into their parent
    pollster), then passed through BRAND_ALIASES. Each key is restored to its
    most common original spelling (MRP rows included in the count), drawn
    from the spellings that match the key directly, so an alias target keeps
    its own capitalisation.
    """
    if "Brand" not in df.columns:
        return df
    df = df.copy()
    stripped = df["Brand"].astype("string").str.replace(r"\(MRP\)", "", case=False, regex=True).str.strip()
    key = stripped.str.lower().replace(BRAND_ALIASES)

    canonical: dict[str, str] = {}
    for k in key.dropna().unique():
        name = str(k)
        direct = stripped[stripped.str.lower() == name]
        pool = direct if not direct.empty else stripped[key == name]
        canonical[name] = str(pool.value_counts().index[0])

    df["Brand"] = key.map(canonical)
    return df


def format_flow_rates(flows: dict[str, float]) -> str:
    """Format an ALP-share flow dict as 'L/NP 33.9, GRN 84.8, Minor & Ind 55.9'.

    Integers print without a decimal point (25 not 25.0); fractional values
    round to one decimal place.
    """
    parts = []
    for key, val in flows.items():
        pct = round(val * 100, 1)
        parts.append(f"{key} {int(pct)}" if pct == int(pct) else f"{key} {pct}")
    return ", ".join(parts)


@lru_cache(maxsize=1)
def alp_flow_rates_2025() -> dict[str, float]:
    """Return the ALP share (0-1) of each non-major bucket's preferences at the 2025 election.

    These are ALP-vs-L/NP flows. Buckets: GRN, ONP, Minor & Ind. "Minor & Ind"
    is the weighted average of IND + every other minor party in the AEC flow file.
    """
    df = pd.read_csv(PREF_FLOWS_2025)
    rates: dict[str, float] = {}
    for ab, key in (("GRN", "GRN"), ("ON", "ONP")):
        row = df[df["PartyAb"] == ab].iloc[0]
        rates[key] = float(row["Australian Labor Party Transfer Percentage"]) / 100.0
    minor = df[~df["PartyAb"].isin(["LP", "NP", "GRN", "ON"]) & df["PartyAb"].notna()]
    alp_votes = minor["Australian Labor Party Transfer Votes"].sum()
    lnp_votes = minor["Liberal/National Coalition Transfer Votes"].sum()
    rates[MINOR_IND] = float(alp_votes / (alp_votes + lnp_votes))
    return rates


def derived_2pp_variants() -> list[Variant]:
    """Return the recipe for every derived ALP 2pp series.

    Names must be unique, as they name the derived columns. The order sets the
    line styles on the combined 2pp chart: this one keeps lines of the same
    colour (counter party) distinguishable. Labels are kept short, as longer
    ones overrun the chart footers.
    """
    return [
        Variant(name="synth-2025", counter="L/NP", flows=alp_flow_rates_2025(), label="2025 election"),
        Variant(name="synth-sa26", counter="ONP", flows=BONHAM_SA26_FLOWS, label="Bonham SA26"),
        Variant(name="synth-vic26-onp", counter="ONP", flows=TALLY_ROOM_VIC26_ONP_FLOWS, label="Tally Room Vic26"),
        Variant(
            name="synth-vic26",
            counter="L/NP",
            flows={**alp_flow_rates_2025(), "ONP": BONHAM_VIC26_ONP_FLOW},
            label="2025/Bonham Vic26",
        ),
        # synth-th (theoretical clean-round flows) disabled: uncomment to re-enable.
        # Variant(name="synth-th", counter="ONP", flows=THEORETICAL_ONP_FLOWS, label="Theoretical"),  # noqa: ERA001
    ]


def _validate_and_normalise_2pp(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalise 2pp values on every row.

    Each Wikipedia row reports one 2pp matchup, so any row with any
    ``2PP vote ...`` value should have exactly two such values populated.
    Violations are cleared.

    For Essential rows where the two populated 2pp values sum to
    [ESSENTIAL_REDIST_LOWER, ESSENTIAL_REDIST_UPPER] (implicit undecided),
    the values are renormalised proportionally to 100.

    Any 2pp pair whose post-renormalisation sum still falls outside
    [TPP_SUM_LOWER, TPP_SUM_UPPER] is cleared.
    """
    tpp_cols = [c for c in df.columns if c.startswith("2PP vote ")]
    if len(tpp_cols) < TPP_PAIR or "Brand" not in df.columns:
        return df

    df = df.copy()

    # 1. Each row with 2pp data should have exactly two non-NaN 2pp values.
    n_populated = df[tpp_cols].notna().sum(axis=1)
    bad_shape = (n_populated > 0) & (n_populated != TPP_PAIR)
    if bad_shape.any():
        logger.warning("Clearing 2pp on %d row(s) with != 2 populated 2pp values.", bad_shape.sum())
        df.loc[bad_shape, tpp_cols] = np.nan

    # 2. Essential implicit-undecided redistribution (matchup-agnostic).
    has_pair = df[tpp_cols].notna().sum(axis=1) == TPP_PAIR
    is_essential = df["Brand"].str.contains("Essential", case=False, na=False)
    sum_2pp = df[tpp_cols].sum(axis=1, skipna=True)
    needs_redist = has_pair & is_essential & sum_2pp.between(ESSENTIAL_REDIST_LOWER, ESSENTIAL_REDIST_UPPER)
    if needs_redist.any():
        logger.info("Redistributing implicit undecided in %d Essential 2pp row(s).", needs_redist.sum())
        for col in tpp_cols:
            df.loc[needs_redist, col] = df.loc[needs_redist, col] / sum_2pp[needs_redist] * 100

    # 3. Post-redistribution sum check: clear pairs outside [99, 101].
    sum_2pp = df[tpp_cols].sum(axis=1, skipna=True)
    has_pair = df[tpp_cols].notna().sum(axis=1) == TPP_PAIR
    bad_sum = has_pair & ~sum_2pp.between(TPP_SUM_LOWER, TPP_SUM_UPPER)
    if bad_sum.any():
        logger.warning(
            "Clearing 2pp on %d row(s) whose pair sums outside [%d, %d].",
            bad_sum.sum(),
            TPP_SUM_LOWER,
            TPP_SUM_UPPER,
        )
        df.loc[bad_sum, tpp_cols] = np.nan

    return df


def _add_minor_ind_primary_vote(df: pd.DataFrame) -> pd.DataFrame:
    """Sum the remaining primary-vote columns (IND, Others, older OTH, etc) into one column.

    The column is ``Minor & Ind Primary Vote``; idempotent. Wikipedia pollsters
    inconsistently break out IND: some lump independents into Others. The
    combined bucket sidesteps that ambiguity.
    """
    minor_cols = [c for c in df.columns if "Primary vote" in c and c not in MAJOR_PRIMARIES]
    if not minor_cols:
        return df
    df = df.copy()
    df[MINOR_IND_PRIMARY] = df[minor_cols].sum(axis=1, skipna=True)
    all_nan = df[minor_cols].isna().all(axis=1)
    df.loc[all_nan, MINOR_IND_PRIMARY] = np.nan
    return df


def add_derived_2pp(df: pd.DataFrame, variant: Variant) -> pd.DataFrame:
    """Add the variant's derived 2pp columns, built from poll primaries and its flow rates.

    The columns are ``2PP {variant['name']} ALP`` and ``2PP {variant['name']} {counter}``.
    A row gets a derived 2pp only when the four major-party primaries
    (ALP, L/NP, GRN, ONP) are all populated. Buckets not in the flow dict
    contribute nothing to the ALP share: typically ALP itself (100% by
    definition, added directly) and the counter party (0%, omitted).
    """
    df = df.copy()
    required = list(MAJOR_PRIMARIES)
    if not all(c in df.columns for c in required):
        return df
    have_all = df[required].notna().all(axis=1)

    synth_alp = df["Primary vote ALP"].copy()
    for key, rate in variant["flows"].items():
        col = MINOR_IND_PRIMARY if key == MINOR_IND else f"Primary vote {key}"
        synth_alp = synth_alp + df[col].fillna(0) * rate

    name = variant["name"]
    counter = variant["counter"]
    df[f"2PP {name} ALP"] = synth_alp.where(have_all)
    df[f"2PP {name} {counter}"] = (100 - synth_alp).where(have_all)
    return df


def latest_poll_file(kind: PollKind) -> Path:
    """Return today's capture of this kind if there is one, else the newest (with a warning)."""
    today = pd.Timestamp.now().strftime("%Y-%m-%d")
    today_file = paths.POLL_DATA / f"{kind}_next_{today}.csv"
    if today_file.exists():
        logger.info("Using today's %s data file: %s", kind, today_file)
        return today_file

    recent_files = list(paths.POLL_DATA.glob(f"{kind}_next_*.csv"))
    if not recent_files:
        raise FileNotFoundError(f"No {kind} data files found. Please run the scraper first.")
    most_recent = max(recent_files)  # the date suffix sorts by name
    logger.warning(
        "No %s data file found for today (%s); using the most recent: %s. "
        "Consider running the scraper first: python -m election.collect polls",
        kind,
        today,
        most_recent,
    )
    return most_recent


def _drop_dateless(df: pd.DataFrame, source: Path) -> pd.DataFrame:
    """Drop rows whose date failed to parse.

    These are non-poll artifacts the scraper picks up from the Wikipedia table:
    e.g. the phantom row pandas emits for the rowspan'd 2025 election-result
    cell, which lands as "31.8%" across the first columns with an empty parsed_date.
    """
    dateless = df[df["parsed_date"].isna()]
    if dateless.empty:
        return df
    logger.warning(
        "Dropping %d row(s) with no parsed_date from %s (likely Wikipedia table artifacts): %s",
        len(dateless),
        source,
        "; ".join(f"{row.get('Date', '?')} | {row.get('Brand', '?')}" for _, row in dateless.iterrows()),
    )
    return df[df["parsed_date"].notna()].copy()


def load_polling_data(kind: PollKind = "voting_intention", source: Path | None = None) -> pd.DataFrame:
    """Load the newest capture of this kind (or the given file), indexed by poll date.

    Rows represent (poll, 2pp-matchup) pairs, not polls: Wikipedia splits a
    single poll across multiple rows when more than one 2pp matchup is reported
    (classic ALP-vs-L/NP, ALP-vs-ONP, etc.). The scraper NaN's primary votes on
    non-classic rows, so per-column NaN filtering downstream is sufficient to
    de-duplicate primaries.
    """
    data_path = source if source is not None else latest_poll_file(kind)
    df = pd.read_csv(data_path)
    if "parsed_date" in df.columns:
        df = _drop_dateless(df, data_path)
        df.index = pd.PeriodIndex(df["parsed_date"], freq="D")

    df = df.dropna(axis=1, how="all")  # drop all NAN columns
    df = _normalise_brands(df)

    if kind == "voting_intention":
        df = _validate_and_normalise_2pp(df)
        df = _add_minor_ind_primary_vote(df)
        for variant in derived_2pp_variants():
            df = add_derived_2pp(df, variant)

    return df
