"""Check Wikipedia for new polls; save and email them if any (formerly automated/check_new_polls.py).

Run with `python -m election.collect poll-check`.
"""

import logging

import pandas as pd

from election import paths
from election.collect.notify import send_error_notification, send_success_notification
from election.collect.wikipedia import WikipediaPollingScaper

SCRAPER_NAME = "Wikipedia Polls Scraper"

logger = logging.getLogger(__name__)


def _load_latest_csv(pattern: str) -> pd.DataFrame:
    """Load the most recent poll-data CSV (by filename sort) matching a glob pattern, or an empty frame."""
    matches = sorted(paths.POLL_DATA.glob(pattern))
    return pd.read_csv(matches[-1]) if matches else pd.DataFrame()


def _keys(df: pd.DataFrame, key_cols: list[str]) -> pd.Series:
    """Return each row's key-column values as a tuple, on the frame's index."""
    return pd.Series(list(df[key_cols].itertuples(index=False, name=None)), index=df.index, dtype=object)


def get_poll_changes(
    new_df: pd.DataFrame, old_df: pd.DataFrame
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Get (pollster, date) tuples for new and updated polls."""
    if old_df.empty:
        new_items = [(row["Brand"], str(row["parsed_date"])) for _, row in new_df.iterrows()]
        return new_items, []

    key_cols = ["Brand", "parsed_date"]

    # Ensure parsed_date is string in both dataframes for comparison
    new_df = new_df.copy()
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
    compare_cols = [col for col in new_df.columns if (not col.islower() or col in key_cols) and col != "Date"]
    common_compare_cols = [col for col in compare_cols if col in old_df.columns]

    # Compare only the data columns
    new_compare = new_df[common_compare_cols]
    old_compare = old_df[common_compare_cols]

    all_changes = pd.concat([new_compare, old_compare]).drop_duplicates(keep=False)
    # Filter to only keys that exist in both dataframes
    changed_with_common_keys = all_changes[_keys(all_changes, key_cols).isin(common_keys)]
    # Get unique keys (avoid showing duplicates from both dataframes)
    updated_keys = set(_keys(changed_with_common_keys, key_cols))
    updated_items = list(updated_keys)

    return new_items, updated_items


def get_previous_poll_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Get (voting intention, preferred PM) frames from the most recent saved files."""
    old_vi_df = _load_latest_csv("voting_intention_*.csv")
    old_pm_df = _load_latest_csv("preferred_pm_*.csv")

    return old_vi_df, old_pm_df


def main() -> int:
    """Compare a fresh scrape with the last saved one; save and email if polls were added.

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

        # Check for new polls
        new_vi = new_vi_count - old_vi_count
        new_pm = new_pm_count - old_pm_count

        if new_vi > 0 or new_pm > 0:
            # Save new data
            scraper.save_data(vi_df, pm_df)

            # Send notification
            message = "🗳️ NEW POLLS FOUND!\n\n"

            for poll_type, new_df, old_df, count in [
                ("voting intention", vi_df, old_vi_df, new_vi),
                ("preferred PM", pm_df, old_pm_df, new_pm),
            ]:
                if count > 0:
                    new_items, updated_items = get_poll_changes(new_df, old_df)
                    if new_items:
                        message += f"• {len(new_items)} new {poll_type} polls\n"
                        for brand, date in new_items:
                            message += f"  {brand} ({date})\n"
                    if updated_items:
                        message += f"• {len(updated_items)} updated {poll_type} polls\n"
                        for brand, date in updated_items:
                            message += f"  {brand} ({date})\n"

            message += f"\nTotal: {new_vi_count} VI polls, {new_pm_count} PM polls"

            logger.info("Sending notification...")
            send_success_notification(message, SCRAPER_NAME)
        else:
            logger.info("No new polls found")

    except Exception as e:
        logger.exception("Poll check failed")
        send_error_notification(str(e), scraper_name=SCRAPER_NAME)
        return 1

    return 0
