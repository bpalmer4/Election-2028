"""Check Wikipedia for new, updated or removed polls; save and email if any (formerly check_new_polls.py).

Run with `python -m election.collect poll-check`.
"""

import logging
from io import StringIO

import pandas as pd

from election import paths
from election.checks import ensure
from election.collect.notify import send_error_notification, send_success_notification
from election.collect.wikipedia import WikipediaPollingScaper

SCRAPER_NAME = "Wikipedia Polls Scraper"

logger = logging.getLogger(__name__)


def _load_latest_csv(pattern: str) -> pd.DataFrame:
    """Load the most recent poll-data CSV (by filename sort) matching a glob pattern, or an empty frame."""
    matches = sorted(paths.POLL_DATA.glob(pattern))
    return pd.read_csv(matches[-1]) if matches else pd.DataFrame()


def _as_saved(df: pd.DataFrame) -> pd.DataFrame:
    """Return the frame as it would read back from its CSV, so its types match a saved file's."""
    return pd.read_csv(StringIO(df.to_csv(index=False)))


def _keys(df: pd.DataFrame, key_cols: list[str]) -> pd.Series:
    """Return each row's key-column values as a tuple, on the frame's index."""
    return pd.Series(list(df[key_cols].itertuples(index=False, name=None)), index=df.index, dtype=object)


def get_poll_changes(
    new_df: pd.DataFrame, old_df: pd.DataFrame
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Get (pollster, date) tuples for new, updated and removed polls.

    `new_df` is a fresh scrape and `old_df` a saved file. Row order and the raw Date text are ignored.
    """
    new_df = _as_saved(new_df)
    if old_df.empty:
        new_items = [(row["Brand"], str(row["parsed_date"])) for _, row in new_df.iterrows()]
        return new_items, [], []

    key_cols = ["Brand", "parsed_date"]

    # Ensure parsed_date is string in both dataframes for comparison
    old_df = old_df.copy()
    new_df["parsed_date"] = new_df["parsed_date"].astype(str)
    old_df["parsed_date"] = old_df["parsed_date"].astype(str)

    # New polls: keys in new_df but not in old_df
    old_keys = set(_keys(old_df, key_cols))
    new_keys = set(_keys(new_df, key_cols))
    truly_new_keys = new_keys - old_keys
    new_polls = new_df[_keys(new_df, key_cols).isin(truly_new_keys)]
    new_items = [(row["Brand"], row["parsed_date"]) for _, row in new_polls.iterrows()]

    # Updated polls: same key exists in both, but row data differs
    common_keys = new_keys & old_keys

    # Only compare columns that aren't all lowercase (ignore metadata columns we add)
    # But keep key columns for filtering, and exclude Date (raw text, constantly reformatted)
    # A column in only one frame is blank for the other's rows, so it counts as a change where it has data
    new_compare, old_compare = (
        df[[col for col in df.columns if (not col.islower() or col in key_cols) and col != "Date"]]
        for df in (new_df, old_df)
    )

    all_changes = pd.concat([new_compare, old_compare]).drop_duplicates(keep=False)
    # Filter to only keys that exist in both dataframes
    changed_with_common_keys = all_changes[_keys(all_changes, key_cols).isin(common_keys)]
    # Get unique keys (avoid showing duplicates from both dataframes)
    updated_keys = set(_keys(changed_with_common_keys, key_cols))
    updated_items = sorted(updated_keys, key=str)

    # Removed polls: keys in old_df but not in new_df
    removed_items = sorted(old_keys - new_keys, key=str)

    return new_items, updated_items, removed_items


def _describe_changes(poll_type: str, new_df: pd.DataFrame, old_df: pd.DataFrame) -> str:
    """Return the email text listing one poll type's changes, or an empty string when there are none."""
    text = ""
    for label, items in zip(("new", "updated", "removed"), get_poll_changes(new_df, old_df), strict=True):
        if items:
            text += f"• {len(items)} {label} {poll_type} polls\n"
            text += "".join(f"  {brand} ({date})\n" for brand, date in items)
    return text


def get_previous_poll_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Get (voting intention, preferred PM) frames from the most recent saved files."""
    old_vi_df = _load_latest_csv("voting_intention_*.csv")
    old_pm_df = _load_latest_csv("preferred_pm_*.csv")

    return old_vi_df, old_pm_df


def main() -> int:
    """Compare a fresh scrape with the last saved one; save and email if any poll changed.

    Returns the exit code: 0, or 1 when the check failed (the failure is also emailed).
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    try:
        # Get previous poll data
        old_vi_df, old_pm_df = get_previous_poll_data()
        old_vi_count, old_pm_count = len(old_vi_df), len(old_pm_df)
        logger.info("Previous counts: VI=%d, PM=%d", old_vi_count, old_pm_count)

        # Get today's polls
        scraper = WikipediaPollingScaper("next")
        vi_df, pm_df = scraper.scrape_polls()

        new_vi_count = len(vi_df)
        new_pm_count = len(pm_df)
        logger.info("Current counts: VI=%d, PM=%d", new_vi_count, new_pm_count)

        # An empty scrape is a failure, not the removal of every poll
        ensure(new_vi_count > 0, "No voting intention polls scraped")
        ensure(new_pm_count > 0, "No preferred PM polls scraped")

        # Check for new, updated or removed polls
        changes = _describe_changes("voting intention", vi_df, old_vi_df)
        changes += _describe_changes("preferred PM", pm_df, old_pm_df)

        if changes:
            # Save new data
            scraper.save_data(vi_df, pm_df)

            # Send notification
            message = f"🗳️ POLL CHANGES FOUND!\n\n{changes}"
            message += f"\nTotal: {new_vi_count} VI polls, {new_pm_count} PM polls"

            logger.info("Sending notification...")
            send_success_notification(message, SCRAPER_NAME)
        else:
            logger.info("No poll changes found")

    except Exception as e:
        logger.exception("Poll check failed")
        send_error_notification(str(e), scraper_name=SCRAPER_NAME)
        return 1

    return 0
