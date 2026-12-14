"""Scrape Australian federal election polling data from Wikipedia (formerly automated/scrape_wikipedia_polls.py).

Scrapes the Wikipedia opinion-polling pages for Australian federal elections:
voting intention from the main page, preferred PM and leader satisfaction from
the leadership-approval page. Run with `python -m election.collect polls`.
"""

import datetime as dt
import logging
import re
from collections import Counter
from dataclasses import dataclass
from io import StringIO
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from election import paths
from election.checks import ensure

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# Leader names for attitudinal polling (add new leaders here)
PM_LEADER = "Albanese"
OPPOSITION_LEADERS = ["Ley", "Taylor"]

logger = logging.getLogger(__name__)


# --- URL HANDLING FUNCTIONS ---


class URLHandler:
    """Class for handling URL requests and table extraction."""

    # HTTP configuration constants
    RETRY_ATTEMPTS = 3
    BACKOFF_FACTOR = 10  # urllib3 2.x sleeps 0, 20, 40 s between retries
    TIMEOUT_SECONDS = 15
    RETRY_STATUS_CODES = (429, 500, 502, 503, 504)

    # Unicode space chars Wikipedia editors sometimes use in place of plain
    # ASCII spaces (NBSP, narrow NBSP, thin/hair/figure/punctuation/medium-math,
    # ogham, ideographic). Normalised to a regular space so downstream
    # exact-match comparisons (e.g. groupbys on Brand) are stable.
    _SPACE_CHARS = (
        "\N{NO-BREAK SPACE}\N{FIGURE SPACE}\N{PUNCTUATION SPACE}\N{THIN SPACE}\N{HAIR SPACE}"
        "\N{NARROW NO-BREAK SPACE}\N{MEDIUM MATHEMATICAL SPACE}\N{OGHAM SPACE MARK}\N{IDEOGRAPHIC SPACE}"
    )
    # Invisible bidi/zero-width formatting marks (LRM/RLM, ZWSP/ZWNJ/ZWJ,
    # WJ, BOM, bidi embeds/isolates) that editors sometimes leave in cell
    # text. Stripped entirely so Brand strings stay stable.
    _INVISIBLE_CHARS = (
        "\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
    )
    _SPACE_TRANSLATION = str.maketrans(dict.fromkeys(_SPACE_CHARS, " ") | dict.fromkeys(_INVISIBLE_CHARS))

    @classmethod
    def _clean_str(cls, s: str) -> str:
        return s.translate(cls._SPACE_TRANSLATION).strip()

    @classmethod
    def _normalise_spaces(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Normalise non-ASCII spaces and strip invisible marks in column names and string cells."""
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = pd.MultiIndex.from_tuples(
                [tuple(cls._clean_str(c) if isinstance(c, str) else c for c in tup) for tup in df.columns]
            )
        else:
            df.columns = [cls._clean_str(c) if isinstance(c, str) else c for c in df.columns]
        for col in df.select_dtypes(include=["object", "str"]).columns:
            df[col] = df[col].map(lambda v: cls._clean_str(v) if isinstance(v, str) else v)
        return df

    def __init__(self) -> None:
        """Open a requests session with retries and a Wikimedia-compliant User-Agent."""
        self.session = self._create_session_with_retry()

    def _create_session_with_retry(self) -> requests.Session:
        """Create a requests session with retry logic."""
        session = requests.Session()

        # Configure retry strategy
        retry_strategy = Retry(
            total=self.RETRY_ATTEMPTS,
            backoff_factor=self.BACKOFF_FACTOR,
            status_forcelist=self.RETRY_STATUS_CODES,
            allowed_methods=["HEAD", "GET", "OPTIONS"],
            respect_retry_after_header=True,
        )

        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("http://", adapter)
        session.mount("https://", adapter)

        # Set default headers
        session.headers.update(
            {
                # Wikimedia User-Agent policy: identify the client and
                # give a contact point; spoofed browser strings are
                # throttled more aggressively.
                "User-Agent": "Election2028PollScraper/1.0 " + "(https://github.com/bpalmer4/Election-2028)",
            }
        )

        return session

    def get_url(self, url: str) -> str:
        """Get the text found at a URL."""
        timeout = self.TIMEOUT_SECONDS
        try:
            response = self.session.get(url, timeout=timeout)
        except requests.exceptions.RequestException:
            logger.exception("Failed to fetch URL %s", url)
            raise
        ensure(
            response.status_code in (200, 201, 202, 204),
            f"Failed to retrieve URL: {response.status_code}",
        )  # successful retrieval
        return response.text

    def get_table_list(self, url: str, header: list[int] | int | None = None) -> list[pd.DataFrame]:
        """Return a list of tables found at a URL. Tables are returned in pandas DataFrame format."""
        if header is None:
            header = [0, 1]
        html = self.get_url(url)
        # Filter to wikitable-class tables only to avoid parsing
        # navigation/notice tables that may have fewer header rows
        soup = BeautifulSoup(html, "html.parser")
        wikitables = soup.find_all("table", class_="wikitable")
        df_list: list[pd.DataFrame] = []
        self._table_years: dict[int, str] = {}
        for table in wikitables:
            # Sanitize colspan/rowspan: editors occasionally type "2;" etc.,
            # which makes pd.read_html raise "invalid literal for int()".
            for cell in table.find_all(["td", "th"]):
                for attr in ("colspan", "rowspan"):
                    if cell.has_attr(attr):
                        raw = cell[attr]
                        value = " ".join(raw) if isinstance(raw, list) else str(raw)
                        digits = re.sub(r"\D", "", value)
                        cell[attr] = digits or "1"
            idx = len(df_list)
            new_dfs = pd.read_html(StringIO(str(table)), header=header)
            df_list.extend(self._normalise_spaces(d) for d in new_dfs)
            # Extract year from preceding heading (e.g. "2026", "2025")
            prev_heading = table.find_previous(["h2", "h3", "h4"])
            if prev_heading:
                heading_text = prev_heading.get_text().strip()
                year_match = re.match(r"^(\d{4})$", heading_text)
                if year_match:
                    self._table_years[idx] = year_match.group(1)
        ensure(len(df_list) > 0, "No tables found at URL")  # check we have at least one table
        return df_list


# --- DATE PARSING FUNCTIONS ---


@dataclass
class StringDateItems:
    """Data class to hold string date components."""

    day: str
    month: str
    year: str


class DateParser:
    """Class for parsing date strings from Wikipedia polling data."""

    # Date parsing constants
    ENDASH = "\u2013"
    EMDASH = "\u2014"
    HYPHEN = "\u002d"
    MINUS = "\u2212"
    COMMA = "\u002c"
    SLASH = "\u002f"
    NON_BREAKING_SPACE = "\u00a0"

    # Date validation constants
    TWO_DIGIT_YEAR_THRESHOLD = 99
    CENTURY_CUTOFF = 30
    MIN_VALID_YEAR = 2025
    MAX_VALID_YEAR = 2028
    MONTHS_PER_YEAR = 12
    MAX_DAY = 31  # a number above this cannot be a day, so it is read as a year
    DAY_MONTH_YEAR = 3  # parts in a full date
    DAY_MONTH = 2  # parts in a date without its year
    MAX_RANGE_ENDS = 2  # "first - last"

    # Month info: (month_number, days_in_month)
    MONTH_INFO: ClassVar[dict[str, tuple[str, int]]] = {
        "jan": ("01", 31),
        "feb": ("02", 28),
        "mar": ("03", 31),
        "apr": ("04", 30),
        "may": ("05", 31),
        "jun": ("06", 30),
        "jul": ("07", 31),
        "aug": ("08", 31),
        "sep": ("09", 30),
        "oct": ("10", 31),
        "nov": ("11", 30),
        "dec": ("12", 31),
    }
    MONTHS: ClassVar[dict[str, str]] = {k: v[0] for k, v in MONTH_INFO.items()}

    @staticmethod
    def numericise(value: str) -> str:
        """Convert specific string values to rough numeric equivalents."""
        fixes = {"early": "5", "mid": "15", "late": "25"}
        return fixes.get(value, value)

    @classmethod
    def parse_date_component(cls, date: str, month: str = "", year: str = "") -> StringDateItems | None:
        """Parse a date string into StringDateItems."""
        if not date:
            return None

        components = date.split()
        if len(components) > cls.DAY_MONTH_YEAR or len(components) < 1:
            logger.debug("Date should be in the format 'day month year'.")
            return None

        components[0] = cls.numericise(components[0].strip())
        if len(components) == 1:
            components = [components[0], month, year]

        if len(components) == cls.DAY_MONTH and components[0].isalpha():
            components = [components[1], components[0], year]

        if len(components) == cls.DAY_MONTH:
            components = [components[0], components[1], year]

        if len(components) == cls.DAY_MONTH_YEAR and components[0].isalpha():
            components = [components[1], components[0], components[2]]

        if (
            len(components) == cls.DAY_MONTH_YEAR
            and components[0].isdigit()
            and int(components[0]) > cls.MAX_DAY
            and components[2].isdigit()
            and int(components[2]) <= cls.MAX_DAY
        ):
            components = [components[2], components[1], components[0]]

        components[0] = cls.numericise(components[0].strip())
        return StringDateItems(day=components[0], month=components[1], year=components[2])

    @classmethod
    def _is_leap_year(cls, year: int) -> bool:
        """Check if a year is a leap year."""
        return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)

    @classmethod
    def _valid_year(cls, year: str) -> int | None:
        """Return the four-digit year (two-digit years expanded), or None if out of range."""
        if not year or not year.isdigit():
            return None
        y = int(year)
        if y <= cls.TWO_DIGIT_YEAR_THRESHOLD:
            y = int(f"20{year}" if y < cls.CENTURY_CUTOFF else f"19{year}")
        return y if cls.MIN_VALID_YEAR <= y <= cls.MAX_VALID_YEAR else None

    @classmethod
    def _valid_month(cls, month: str) -> str | None:
        """Return the month as its three-letter key ("jan"), from a name or a number, or None."""
        if month.isdigit():
            m = int(month)
            if not 1 <= m <= cls.MONTHS_PER_YEAR:
                return None
            rmonths = {int(v[0]): k for k, v in cls.MONTH_INFO.items()}
            month = rmonths[m]
        key = month[:3].lower()
        return key if key in cls.MONTH_INFO else None

    @classmethod
    def _valid_day(cls, day: str, month: str, year: int) -> int | None:
        """Return the day if it exists in that month (leap years allowed for), or None."""
        if not day.isdigit():
            return None
        d = int(day)
        max_days = cls.MONTH_INFO[month][1]
        if month == "feb" and cls._is_leap_year(year):
            max_days = 29
        return d if 1 <= d <= max_days else None

    @classmethod
    def validate_date(cls, sd: StringDateItems) -> StringDateItems | None:
        """Validate the date components, returning them normalised or None."""
        try:
            y = cls._valid_year(sd.year)
            month = cls._valid_month(sd.month) if y is not None else None
            d = cls._valid_day(sd.day, month, y) if y is not None and month is not None else None
        except ValueError, KeyError, AttributeError:
            return None
        if y is None or month is None or d is None:
            return None
        return StringDateItems(day=f"{d:02d}", month=month, year=f"{y:04d}")

    @classmethod
    def _to_date(cls, sd: StringDateItems) -> dt.date | None:
        """Convert validated StringDateItems to datetime.date."""
        try:
            return dt.date(int(sd.year), int(cls.MONTHS[sd.month]), int(sd.day))
        except ValueError, KeyError:
            return None

    @classmethod
    def _parse_validate_convert(cls, date_str: str, month: str = "", year: str = "") -> dt.date | None:
        """Parse, validate, and convert a date string to datetime.date."""
        parsed = cls.parse_date_component(date_str, month, year)
        if parsed is None:
            return None
        validated = cls.validate_date(parsed)
        if validated is None:
            return None
        return cls._to_date(validated)

    @classmethod
    def parse_date_range(cls, date: str) -> dt.date | None:
        """Parse a date string into a date object using improved parsing."""
        if not date:
            return None

        date = date.strip().lower()

        # Strip "on or before/after" qualifiers Wikipedia uses when a firm
        # gives only a bound on the fieldwork date (e.g. "≤14 Dec 2025").
        # The bounding date itself is the best available estimate.
        date = re.sub(r"[≤≥<>]\s*", "", date)

        # Check for ISO date format and convert to D M Y format
        iso = r"(\d{4})-(\d{2})-(\d{2})"
        while groups := re.search(iso, date):
            year, month, day = groups.groups()
            date = re.sub(iso, f"{day} {month} {year}", date, count=1)

        # Normalize separators
        for char in (cls.COMMA, cls.SLASH, cls.NON_BREAKING_SPACE):
            date = date.replace(char, " ")
        for char in (cls.ENDASH, cls.EMDASH, cls.HYPHEN, cls.MINUS):
            date = date.replace(char, "-")

        date = date.replace("--", "-")
        date_list = date.split("-")
        if not 1 <= len(date_list) <= cls.MAX_RANGE_ENDS:
            return None

        # Parse and validate back date (end of range)
        back = cls.parse_date_component(date_list[-1])
        back = cls.validate_date(back) if back is not None else None
        last_dt = cls._to_date(back) if back is not None else None
        if back is None or last_dt is None:
            return None

        if len(date_list) == 1:
            return last_dt

        # Parse front date using back date's month/year as defaults
        first_dt = cls._parse_validate_convert(date_list[0], back.month, back.year)
        if first_dt is None or first_dt > last_dt:
            return None

        return first_dt + (last_dt - first_dt) / 2

    @classmethod
    def parse_series(cls, series: pd.Series) -> pd.Series:
        """Parse a pandas Series of date strings into datetime.date objects."""
        return series.apply(lambda x: cls.parse_date_range(x) if isinstance(x, str) else None)


class WikipediaPollingScaper:
    """Scraper for Australian federal election polling data from Wikipedia."""

    # Data validation thresholds
    PRIMARY_VOTE_LOWER = 98
    PRIMARY_VOTE_UPPER = 102
    TPP_VOTE_LOWER = 99
    TPP_VOTE_UPPER = 101
    ATTITUDINAL_VOTE_LOWER = 99
    ATTITUDINAL_VOTE_UPPER = 101
    MIN_HEADER_LEVELS = 2  # read_html is asked for two header rows
    # A mid-table annotation row ("Angus Taylor replaces Sussan Ley ...") repeats
    # one long text across most columns.
    MIN_ANNOTATION_LEN = 30
    MIN_REPEAT_COLS = 3
    SUBHEADER_LOOKAHEAD = 2  # sub-header rows that may follow an annotation row
    SUBHEADER_SCAN_ROWS = 4  # a satisfaction table's Pos./Neg. row is among its first rows
    META_COLS = 3  # Date, Firm, Sample size lead every table
    # Satisfaction-table sub-header labels (normalised: lowercase, no trailing ".")
    SATISFACTION_LABELS: ClassVar[dict[str, str]] = {
        "pos": "Satisfied",
        "neg": "Dissatisfied",
        "dk": "Don't know",
        "net": "Net",
        "satisfied": "Satisfied",
        "dissatisfied": "Dissatisfied",
        "don't know": "Don't know",
    }
    # Cell text that means "no value" in a satisfaction table
    MISSING_VALUES: ClassVar[frozenset[str]] = frozenset(
        {"", "\N{EM DASH}", "\N{EN DASH}", "-", "n/a", "\N{EM DASH}n/a", "\N{EN DASH}n/a", "nan", "tbd", "?"}
    )
    FOOTNOTE = re.compile(r"\[.+\]")

    @staticmethod
    def flatten_col_names(columns: pd.Index) -> list[str]:
        """Flatten the hierarchical column index.

        Joins the header levels per column, but first:
        - strips footnotes (``[a]``) from each level token,
        - drops pandas ``Unnamed: N_level_M`` placeholders, which appear when a
          header cell is empty/merged (common when a multi-row Wikipedia header
          gains extra spanned columns), and
        - de-duplicates repeated level labels, so a doubled header such as
          ``("Party leaders", "Party leaders")`` collapses to ``Party leaders``
          rather than ``Party leaders Party leaders``.

        Without this, a changed header layout scatters data into garbage-named
        columns like ``Unnamed: 8_level_0 Unnamed: 8_level_1``.
        """
        ensure(
            columns.nlevels >= WikipediaPollingScaper.MIN_HEADER_LEVELS,
            "Column index must have at least 2 levels",
        )
        footnote = re.compile(r"\[.+\]")
        unnamed = re.compile(r"^Unnamed: \d+_level_\d+$")
        flat = []
        for col in columns.to_numpy():
            parts: list[str] = []
            for raw in col:
                token = re.sub(footnote, "", str(raw)).strip()  # drop footnotes
                if not token or unnamed.match(token):
                    continue  # skip empty / pandas placeholder header cells
                if token not in parts:
                    parts.append(token)  # collapse repeated level labels
            flat.append(" ".join(parts))
        return flat

    @staticmethod
    def uppercase_vote_parties(columns: list[str]) -> list[str]:
        """Uppercase the party abbreviation in vote-column headers.

        Wikipedia editors change the case of party abbreviations from capture
        to capture (``Primary vote GRN`` / ``Primary vote Grn``, ``IND`` /
        ``Ind``). Downstream code uses uppercase names, so the party
        abbreviation of any ``Primary vote …`` or ``2PP vote …`` header is
        uppercased here. ``Others`` is a word, not an abbreviation, and is left
        as Wikipedia writes it. Other headers (``Date``, ``Brand``,
        preferred-PM surnames) are left unchanged.

        Two different-case headers in one table (``Grn`` and ``GRN``) become
        the same name after uppercasing. A repeated vote-column name is given a
        pandas-style ``.N`` suffix so that ``merge_duplicate_columns`` merges it
        into the first column. Other repeated names (such as the blank headers
        that the caller drops) are left as they are.
        """
        prefixes = ("Primary vote ", "2PP vote ")
        words = ("others",)  # party labels that are words, not abbreviations
        dedup_suffix = re.compile(r"\.\d+$")
        out: list[str] = []
        seen: dict[str, int] = {}
        for col in columns:
            name = col
            for prefix in prefixes:
                if col.lower().startswith(prefix.lower()):
                    party = col[len(prefix) :]
                    if dedup_suffix.sub("", party).lower() not in words:
                        party = party.upper()
                    name = prefix + party
                    if name in seen:
                        seen[name] += 1
                        name = f"{name}.{seen[name]}"
                    else:
                        seen[name] = 0
                    break
            out.append(name)
        return out

    @staticmethod
    def _clean_numeric(series: pd.Series) -> pd.Series:
        """Strip footnotes ("[ai]"), %, and whitespace, then convert to numeric."""
        return pd.to_numeric(
            series.astype(str)
            .str.replace(r"\[.*?\]", "", regex=True)
            .str.replace("%", "", regex=False)
            .str.strip(),
            errors="coerce",
        )

    @staticmethod
    def merge_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Merge columns that are pandas auto-deduplicated copies (e.g. 'X.1', 'X.2').

        This handles the case where Wikipedia splits a column into sub-columns
        (e.g. L/NP split into LIB, LNP, NAT). When parsed with pd.read_html,
        colspan causes identical values across sub-columns, while split values
        differ. This method sums the differing values and keeps the single value
        when they're identical, then drops the duplicate columns.
        """
        # Find columns with .N suffixes that have a base column
        suffix_pattern = re.compile(r"^(.+)\.\d+$")
        base_to_dupes: dict[str, list[str]] = {}
        for col in df.columns:
            m = suffix_pattern.match(col)
            if m:
                base = m.group(1)
                if base in df.columns:
                    base_to_dupes.setdefault(base, []).append(col)

        df = df.copy()

        if not base_to_dupes:
            return WikipediaPollingScaper._fix_colspan_ind_oth(df)

        cols_to_drop: list[str] = []
        for base, dupes in base_to_dupes.items():
            all_cols = [base, *dupes]
            logger.info("Merging duplicate columns: %s -> %s", all_cols, base)
            # Strip footnotes and % signs, then convert to numeric for comparison.
            # Footnotes must go: a Lib cell of "13% [ai]" otherwise coerces to NaN
            # and the merged L/NP silently becomes the Nat value alone.
            numeric_df = pd.DataFrame({c: WikipediaPollingScaper._clean_numeric(df[c]) for c in all_cols})

            # Colspan makes multiple sub-columns share the same value.
            # For each row, deduplicate identical values then sum the distinct ones.
            # e.g. LIB=21.5, LNP=21.5, NAT=4 -> unique values 21.5+4 = 25.5
            def _row_merge(row: pd.Series) -> float:
                non_nan = row.dropna().unique()
                return float(non_nan.sum()) if len(non_nan) > 0 else np.nan

            df[base] = numeric_df.apply(_row_merge, axis=1)
            cols_to_drop.extend(dupes)

        df = df.drop(columns=cols_to_drop)
        logger.info("Dropped duplicate columns: %s", cols_to_drop)
        return WikipediaPollingScaper._fix_colspan_ind_oth(df)

    @staticmethod
    def _fix_colspan_ind_oth(df: pd.DataFrame) -> pd.DataFrame:
        """Fix data-row colspans between IND/OTH columns.

        When a data cell has colspan=2, pd.read_html fills both columns
        with the same value. Detect this by checking if IND == OTH
        AND the primary sum exceeds 102%.
        """
        vote_cols = [c for c in df.columns if "primary vote" in c.lower()]
        ind_col = next((c for c in vote_cols if "ind" in c.lower()), None)
        oth_col = next((c for c in vote_cols if "oth" in c.lower()), None)
        if not (ind_col and oth_col):
            return df

        _clean_numeric = WikipediaPollingScaper._clean_numeric
        ind_num = _clean_numeric(df[ind_col])
        oth_num = _clean_numeric(df[oth_col])
        vote_numeric = pd.DataFrame({c: _clean_numeric(df[c]) for c in vote_cols})
        row_sum = vote_numeric.sum(axis=1, skipna=True)
        colspan_mask = (
            (ind_num == oth_num) & ind_num.notna() & (row_sum > WikipediaPollingScaper.PRIMARY_VOTE_UPPER)
        )
        if colspan_mask.any():
            logger.info(
                "Clearing %d OTH values duplicated from IND by colspan",
                colspan_mask.sum(),
            )
            df.loc[colspan_mask, oth_col] = np.nan

        return df

    @staticmethod
    def _is_annotation(values: list[str]) -> bool:
        """Return True if one long text repeats across several of these non-empty cell values."""
        if not values:
            return False
        top_val, top_count = Counter(values).most_common(1)[0]
        return (
            top_count >= WikipediaPollingScaper.MIN_REPEAT_COLS
            and len(top_val) >= WikipediaPollingScaper.MIN_ANNOTATION_LEN
        )

    @staticmethod
    def _annotation_rows(df: pd.DataFrame) -> list[int]:
        """Return the positions of annotation rows: one long text repeated across most columns."""
        rows = []
        for idx in range(len(df)):
            row = df.iloc[idx]
            str_vals = [str(v).strip() for v in row.to_numpy() if pd.notna(v) and str(v).strip()]
            if WikipediaPollingScaper._is_annotation(str_vals):
                rows.append(idx)
        return rows

    @staticmethod
    def _is_data_row(row: pd.Series) -> bool:
        """Return True if a row after an annotation holds poll data rather than a sub-header.

        A sub-header has an empty (or "Date") first cell; a row with a date is
        still a sub-header if its non-metadata cells are all short non-numeric text.
        """
        date_val = row.iloc[0] if len(row) > 0 else None
        if not (pd.notna(date_val) and str(date_val).strip() not in ("", "Date")):
            return False
        non_meta = row.iloc[WikipediaPollingScaper.META_COLS :]
        str_non_meta = [str(v).strip() for v in non_meta if pd.notna(v) and str(v).strip()]
        return not str_non_meta or any(
            v.replace("%", "").replace(".", "").replace("-", "").isdigit() for v in str_non_meta
        )

    @staticmethod
    def _subheader_renames(columns: pd.Index, sub_row: pd.Series) -> dict[str, str]:
        """Map each column a sub-header row redefines to its new name.

        The leader-name part is replaced: "Party leaders Taylor" -> "Party leaders Ley".
        """
        renames = {}
        for col_idx, col_name in enumerate(columns):
            val = sub_row.iloc[col_idx]
            if pd.notna(val):
                val_str = str(val).strip()
                if val_str and val_str != col_name and len(val_str) < WikipediaPollingScaper.MIN_ANNOTATION_LEN:
                    renames[col_name] = f"{col_name.rsplit(' ', 1)[0]} {val_str}" if " " in col_name else val_str
        return renames

    @staticmethod
    def fix_midtable_leader_change(df: pd.DataFrame) -> pd.DataFrame:
        """Handle mid-table leadership changes where Wikipedia redefines column names partway through.

        Detects annotation rows (where most columns contain the same long text,
        e.g. "Angus Taylor replaces Sussan Ley..."), followed by a sub-header
        row that redefines column names for the pre-transition section. Splits
        the table, renames columns in the pre-transition portion, drops the
        annotation/sub-header rows, and recombines.

        Works for any number of mid-table transitions in any table.
        """
        annotation_rows = WikipediaPollingScaper._annotation_rows(df)
        if not annotation_rows:
            return df

        rows_to_drop = set()
        # Process each annotation row
        for ann_idx in annotation_rows:
            rows_to_drop.add(ann_idx)

            # Look for sub-header row(s) immediately after the annotation
            # These rows redefine column names for the section below
            last = min(ann_idx + 1 + WikipediaPollingScaper.SUBHEADER_LOOKAHEAD, len(df))
            for sub_idx in range(ann_idx + 1, last):
                sub_row = df.iloc[sub_idx]
                if WikipediaPollingScaper._is_data_row(sub_row):
                    break  # This is actual data
                rows_to_drop.add(sub_idx)

                renames = WikipediaPollingScaper._subheader_renames(df.columns, sub_row)
                if renames:
                    # Apply renames to all rows AFTER the annotation.
                    # If renaming to a column that already exists, merge
                    # the data (fill NaNs) rather than creating duplicates.
                    post_section = df.iloc[sub_idx + 1 :].copy()
                    for old_col, new_col in renames.items():
                        if old_col not in post_section.columns:
                            continue
                        if new_col in post_section.columns and new_col != old_col:
                            # Merge: fill NaNs in existing column with data from old
                            post_section[new_col] = post_section[new_col].fillna(post_section[old_col])
                            post_section = post_section.drop(columns=[old_col])
                        else:
                            post_section = post_section.rename(columns={old_col: new_col})
                    pre_section = df.iloc[:ann_idx]
                    df = pd.concat([pre_section, post_section], ignore_index=True)
                    # Adjust rows_to_drop since we've restructured
                    rows_to_drop = set()  # already handled by the concat
                    logger.info(
                        "Fixed mid-table leader change: %s",
                        {k: v for k, v in renames.items() if k != v},
                    )
                    break

        # Drop any remaining annotation/sub-header rows
        if rows_to_drop:
            df = df.drop(index=list(rows_to_drop)).reset_index(drop=True)

        return df

    @staticmethod
    def _norm_label(value: object) -> str:
        """Normalise a sub-header cell for SATISFACTION_LABELS: no footnote, lowercase, no trailing "."."""
        return WikipediaPollingScaper.FOOTNOTE.sub("", str(value)).strip().lower().rstrip(".")

    @staticmethod
    def _leaders_from_index(raw_df: pd.DataFrame) -> list[str]:
        """Return the leader name for each data column of a two-level satisfaction header.

        The name lives in whichever level is not a pandas "Unnamed" placeholder;
        footnotes are stripped and the previous leader is carried forward across
        gaps (a colspan header only labels its first cell).
        """
        footnote = WikipediaPollingScaper.FOOTNOTE
        level_0 = raw_df.columns.get_level_values(0)
        level_1 = raw_df.columns.get_level_values(1)
        leaders: list[str] = []
        prev_leader = ""
        for i in range(WikipediaPollingScaper.META_COLS, len(raw_df.columns)):
            l0 = footnote.sub("", str(level_0[i])).strip()
            l1 = footnote.sub("", str(level_1[i])).strip()
            name = l1 if (not l0 or l0.lower().startswith("unnamed")) else l0
            if not name or name.lower().startswith("unnamed"):
                name = prev_leader
            leaders.append(name)
            prev_leader = name
        return leaders

    @staticmethod
    def _find_subheader(df: pd.DataFrame, data_cols: list[str]) -> tuple[int, list[str | None]]:
        """Return the position of the Pos./Neg./DK/Net sub-header row and each data column's label.

        Reading each column's own label replaces an old fixed 4-column cycle, which
        silently misaligned every column when a table used 3 sub-columns per leader
        (Pos./Neg./Net, no DK). The position is -1 when there is no such row.
        """
        labels_map = WikipediaPollingScaper.SATISFACTION_LABELS
        norm = WikipediaPollingScaper._norm_label
        sub_labels: list[str | None] = [None] * len(data_cols)
        for row_idx in range(len(df)):
            row = df.iloc[row_idx]
            vals = [norm(row[c]) if pd.notna(row[c]) else "" for c in data_cols]
            non_empty = [v for v in vals if v]
            if non_empty and all(v in labels_map for v in non_empty):
                for j, v in enumerate(vals):
                    if v in labels_map:
                        sub_labels[j] = labels_map[v]
                return row_idx, sub_labels
        return -1, sub_labels

    @staticmethod
    def _is_skipped_row(row: pd.Series, data_cols: list[str]) -> bool:
        """Return True for rows that are not polls: blank/repeated headers, annotations, repeated sub-headers."""
        if str(row["Date"]).strip() in ("Date", "", "nan"):
            return True  # duplicate / blank header row
        data_vals = [str(row[c]).strip() if pd.notna(row[c]) else "" for c in data_cols]
        non_empty = [v for v in data_vals if v]
        if WikipediaPollingScaper._is_annotation(non_empty):
            return True  # same long text repeated across several columns
        labels_map = WikipediaPollingScaper.SATISFACTION_LABELS
        norm = WikipediaPollingScaper._norm_label
        return bool(non_empty) and all(norm(v) in labels_map for v in non_empty)  # repeated sub-header

    @staticmethod
    def _row_record(row: pd.Series, data_cols: list[str], proper_names: list[str | None]) -> dict[str, object]:
        """Return one poll as {column name: value}, with "no value" markers as NaN."""
        record: dict[str, object] = {
            "Date": row["Date"],
            "Firm": row["Firm"],
            "Sample size": row["Sample size"],
        }
        for col_idx, col in enumerate(data_cols):
            label = proper_names[col_idx]
            if not label:
                continue
            value = row[col]
            if isinstance(value, str) and value.strip().lower() in WikipediaPollingScaper.MISSING_VALUES:
                value = np.nan
            record[label] = value
        return record

    @staticmethod
    def process_satisfaction_table(raw_df: pd.DataFrame) -> pd.DataFrame:
        """Turn a satisfaction table's raw two-level header form into single-level named columns.

        Handles:
        - Leader names in either MultiIndex level (level 0 or level 1)
        - Sub-header rows with Pos./Neg./DK/Net
        - Mid-table annotation rows (leadership changes) that redefine
          which leader the columns refer to
        - Duplicate/empty header rows

        Returns a DataFrame with columns like "Albanese Satisfied", "Ley Net", etc.
        """
        if not isinstance(raw_df.columns, pd.MultiIndex):
            return raw_df

        meta_cols = WikipediaPollingScaper.META_COLS
        n_data_cols = len(raw_df.columns) - meta_cols
        leaders_from_index = WikipediaPollingScaper._leaders_from_index(raw_df)

        # --- Flatten to positional column names ---
        flat_cols = ["Date", "Firm", "Sample size", *[f"_col_{i}" for i in range(n_data_cols)]]
        df = raw_df.copy()
        df.columns = flat_cols
        data_cols = flat_cols[meta_cols:]

        subheader_row, sub_labels = WikipediaPollingScaper._find_subheader(df, data_cols)
        if subheader_row < 0:
            logger.warning("No Pos/Neg/DK/Net sub-header row found; not a satisfaction table")
            return pd.DataFrame()

        # --- Proper column name per data column ---
        proper_names: list[str | None] = [
            f"{leaders_from_index[j]} {sub_labels[j]}" if sub_labels[j] else None for j in range(n_data_cols)
        ]

        # --- Emit data rows ---
        final_rows = [
            WikipediaPollingScaper._row_record(df.iloc[row_idx], data_cols, proper_names)
            for row_idx in range(len(df))
            if row_idx != subheader_row and not WikipediaPollingScaper._is_skipped_row(df.iloc[row_idx], data_cols)
        ]
        if not final_rows:
            return pd.DataFrame()

        # Rename Firm / Polling Firm -> Brand for consistency (case-insensitive)
        return WikipediaPollingScaper._firm_to_brand(pd.DataFrame(final_rows))

    @staticmethod
    def get_combined_table(
        df_list: list[pd.DataFrame],
        table_list: list[int] | None = None,
        verbose: bool = False,
        table_years: dict[int, str] | None = None,
    ) -> pd.DataFrame | None:
        """Return the tables selected by index in table_list, merged into one table."""
        # --- sanity check
        if table_list is None or not table_list:
            if verbose:
                logger.debug("No tables selected.")
            return None

        combined: pd.DataFrame | None = None
        for table_num in table_list:
            if table_num >= len(df_list):
                logger.warning(
                    "Table %d not found (only %d tables available)",
                    table_num,
                    len(df_list),
                )
                continue
            table = df_list[table_num].copy()
            if verbose:
                logger.debug("Table %d preview:\n%s", table_num, table.head())
            flat = WikipediaPollingScaper.flatten_col_names(table.columns)
            flat = WikipediaPollingScaper.uppercase_vote_parties(flat)
            table.columns = pd.Index(flat)
            # Drop empty-named columns left by merged/spanned header cells
            # (e.g. trailing blank columns in the preferred-PM table). Keeping
            # duplicate "" labels would break the later concat/reindex.
            keep = [i for i, c in enumerate(table.columns) if str(c).strip() != ""]
            table = table.iloc[:, keep]
            table = WikipediaPollingScaper.merge_duplicate_columns(table)

            # Drop leaked header rows (a repeated "Date …" header row left
            # mid-table, e.g. at a year-section boundary). These otherwise
            # pollute the data and trip the mid-table leader-change handler,
            # producing garbage columns like "Party leaders Party leaders".
            if "Date" in table.columns:
                date_str = table["Date"].astype(str).str.strip().str.lower()
                table = table[date_str != "date"].copy()

            # Append year to Date column if dates lack year info
            if table_years and table_num in table_years and "Date" in table.columns:
                table["Date"] = WikipediaPollingScaper._append_year(table["Date"], table_years[table_num])
            if combined is None:
                combined = table
            else:
                table_set = set(table.columns)
                combined_set = set(combined.columns)
                problematic = table_set.difference(combined_set)
                if problematic:
                    logger.warning(
                        "With table %d, %s not in combined table.",
                        table_num,
                        problematic,
                    )
                combined = pd.concat((combined, table), ignore_index=True)

        return combined

    def __init__(self, election_year: str = "next") -> None:
        """Set the page URLs for an election ("next", or a year such as "2025")."""
        self.url = (
            f"https://en.wikipedia.org/wiki/Opinion_polling_for_the_{election_year}_Australian_federal_election"
        )
        # Leadership approval / preferred-PM polling moved to its own Wikipedia
        # page in 2026; attitudinal scraping reads from here, not self.url.
        self.approval_url = f"https://en.wikipedia.org/wiki/Leadership_approval_opinion_polling_for_the_{election_year}_Australian_federal_election"
        self.election_year = election_year
        self.url_handler = URLHandler()

    def fetch_page(self) -> BeautifulSoup:
        """Fetch and parse the Wikipedia page."""
        try:
            html = self.url_handler.get_url(self.url)
            soup = BeautifulSoup(html, "html.parser")
        except Exception:
            logger.exception("Failed to fetch Wikipedia page")
            raise
        logger.info("Successfully fetched Wikipedia page for %s", self.election_year)
        return soup

    @staticmethod
    def _matches_patterns(df: pd.DataFrame, must_have: list[str] | None, any_of: list[str] | None) -> bool:
        """Return True if a table's header labels match the patterns.

        Polls have multi-level headers, so a single-level header never matches.
        any_of (OR) takes precedence over must_have (AND); patterns are matched as
        substrings of the lowercased labels at every header level.
        """
        if not isinstance(df.columns, pd.MultiIndex):
            return False
        all_levels: set[str] = set()
        for level in range(df.columns.nlevels):
            all_levels.update(df.columns.get_level_values(level).str.lower())
        if any_of is not None:
            return any(any(pattern in label for label in all_levels) for pattern in any_of)
        if must_have is not None:
            return all(any(check in label for label in all_levels) for check in must_have)
        return True

    def get_polling_table_indices(
        self,
        df_list: list[pd.DataFrame],
        must_have: list[str] | None = None,
        any_of: list[str] | None = None,
        contiguous: bool = True,
    ) -> list[int] | None:
        """Get indices of tables that are likely to contain polling data matching the specified patterns.

        Args:
            df_list: List of DataFrames from Wikipedia page
            must_have: List of patterns that must ALL be present in column names (AND logic)
            any_of: List of patterns where ANY can be present (OR logic) - used instead of must_have
            contiguous: If True, stop at the first non-matching table after finding matches
                (suitable for voting intention where tables are adjacent). If False, scan all
                tables on the page (suitable for attitudinal data split across year sections).

        Assumptions:
        - There may be some initial tables that are a prelude or introduction, and they should be skipped.
        - The next few tables are likely to be national polling data, and should be captured.
        - There will be subsequent tables that are state-specific or attitudinal polling, and should be skipped

        """
        table_indices: list[int] = []
        prelude = True
        if must_have is None and any_of is None:
            must_have = ["primary", "2pp"]
        for i, df in enumerate(df_list):
            # --- does this look like polling data?
            skip = not self._matches_patterns(df, must_have, any_of)
            if skip:
                if contiguous and not prelude:
                    break  # we have finished collecting contiguous tables
                continue

            # --- keep this table
            prelude = False
            table_indices.append(i)
            logger.info("Auto-selected table %d as a polling table", i)

        if not table_indices:
            logger.warning("Could not automatically identify any national voting intention polling tables")
            return None

        return table_indices

    def get_tables_simple(
        self,
        table_indices: list[int] | None = None,
        must_have: list[str] | None = None,
        any_of: list[str] | None = None,
        contiguous: bool = True,
        url: str | None = None,
    ) -> pd.DataFrame | None:
        """Get national polling tables using the simple approach with manual table selection."""
        try:
            df_list = self.url_handler.get_table_list(url or self.url)
            table_years = getattr(self.url_handler, "_table_years", {})
            logger.info("Found %d tables on Wikipedia page", len(df_list))
            table_indices = (
                self.get_polling_table_indices(df_list, must_have, any_of, contiguous=contiguous)
                if table_indices is None
                else table_indices
            )
            return self.get_combined_table(df_list, table_indices, verbose=True, table_years=table_years)

        except (
            requests.exceptions.RequestException,
            AssertionError,
            ValueError,
            KeyError,
            IndexError,
        ):
            logger.exception("Failed to get tables")
            return None

    @staticmethod
    def _get_pattern_columns(df: pd.DataFrame, pattern: str, exclude: str = "net") -> pd.Index:
        """Get columns matching pattern, excluding specified substring."""
        return pd.Index(c for c in df.columns if pattern.lower() in c.lower() and exclude.lower() not in c.lower())

    def check_completeness(self, pattern: str, lower: int, upper: int, df: pd.DataFrame) -> pd.DataFrame:
        """Check completeness of polling data in columns selected for matching pattern.

        Logs warnings about partial/incomplete data but keeps all data.
        """
        columns = self._get_pattern_columns(df, pattern)
        if len(columns) == 0:
            logger.warning("No columns found matching pattern '%s'", pattern)
            return df

        add_check = df[columns].sum(axis=1, skipna=True)

        # Only check completeness for rows that have actual data (not all NaN)
        has_data = df[columns].notna().any(axis=1)

        problematic = (add_check < lower) | (add_check > upper)
        # Only flag rows as problematic if they have data AND are outside range
        problematic = problematic & has_data

        if problematic.any():
            logger.warning(
                "Found %d rows with partial data (sum outside range [%d, %d]) for pattern '%s'",
                problematic.sum(),
                lower,
                upper,
                pattern,
            )
            logger.info("Keeping partial data for %d rows", problematic.sum())

        return df.copy()

    def distribute_undecideds(self, und_pattern: str, col_pattern: str, df: pd.DataFrame) -> pd.DataFrame:
        """Distribute undecided votes across vote columns.

        Note: the Undecideds column is only deleted if the values have been redistributed.

        IMPORTANT: This function works even when some party columns are missing (NaN).
        It redistributes undecideds proportionally across only the available columns.
        This is different from normalise_poll_data which requires ALL columns to have data.
        """
        und_cols = [c for c in df.columns if und_pattern.lower() in c.lower() and col_pattern.lower() in c.lower()]
        if len(und_cols) != 1:
            logger.warning(
                "No unique undecided columns found matching pattern '%s' and column pattern '%s'",
                und_pattern,
                col_pattern,
            )
            return df

        und_col = und_cols[0]
        und_rows = df[und_col].notna() & (df[und_col] != 0)  # Rows where undecided column is not NaN and not zero
        if not und_rows.any():
            logger.warning("No undecided votes found in column '%s'", und_col)
            return df
        columns = [c for c in df.columns if col_pattern.lower() in c.lower() and c != und_col]
        if not columns:
            logger.warning("No columns found matching pattern '%s'", col_pattern)
            return df

        row_sums = df[columns].sum(axis=1, skipna=True)
        und_rows = und_rows & (row_sums > 0)  # Avoid division by zero

        # redistribute - where appropriate
        for col in columns:
            df.loc[und_rows, col] += (df.loc[und_rows, col] / row_sums[und_rows]) * df.loc[und_rows, und_col]
        return df.drop(columns=und_col).copy()  # drop the undecided column

    def normalise_poll_data(self, df: pd.DataFrame, pattern: str, lower: int, upper: int) -> pd.DataFrame:
        """Normalise polling data by ensuring all columns matching the pattern sum to 100%.

        For rows where ALL columns have data and the sum is within
        [lower, upper]: normalize to 100%.

        Rows outside the range are left untouched here: flag_problematic_polls
        blanks them AND flags them problematic. Blanking here first would hide
        them from that flag, so a bad poll would look like one never reported.

        Rows with any missing values are skipped. This is different from distribute_undecideds
        which works with partial data.
        """
        columns = self._get_pattern_columns(df, pattern)
        if len(columns) == 0:
            logger.warning("No columns found matching pattern '%s'", pattern)
            return df

        row_sums = df[columns].sum(axis=1, skipna=True)

        # Only operate on rows where ALL columns have data (no NaN values)
        all_columns_have_data = df[columns].notna().all(axis=1)

        # Check if sum is within or outside acceptable range
        within_range = (row_sums >= lower) & (row_sums <= upper)

        # Normalize rows that are within range and have all data
        to_normalize = all_columns_have_data & within_range
        if to_normalize.any():
            logger.info(
                "Normalising %d rows to 100%% for pattern '%s'",
                to_normalize.sum(),
                pattern,
            )
            for col in columns:
                # Convert to float64 to avoid int-to-float cast errors (pandas 3.0+)
                if pd.api.types.is_integer_dtype(df[col]):
                    df[col] = df[col].astype("Float64")
                df.loc[to_normalize, col] = df.loc[to_normalize, col] / row_sums.loc[to_normalize] * 100

        return df.copy()

    @staticmethod
    def _firm_to_brand(df: pd.DataFrame) -> pd.DataFrame:
        """Rename the first "Firm" / "Polling firm" column (any case) to "Brand", if there is no "Brand"."""
        if "Brand" not in df.columns:
            for col in df.columns:
                if isinstance(col, str) and col.lower() in ("firm", "polling firm"):
                    return df.rename(columns={col: "Brand"})
        return df

    @staticmethod
    def _drop_non_poll_rows(raw_df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy without information/header rows and read_html phantom rows."""
        header_values_lower = {"polling firm", "firm", "brand", "date"}
        brand_lower = raw_df["Brand"].astype("string").str.lower()
        mask = raw_df["Brand"].notna() & ~brand_lower.isin(header_values_lower)
        # Drop phantom rows left by read_html when it unwinds the rowspan'd
        # election-result row at the foot of a table: the spill lands as a
        # bare percentage in Date/Brand (e.g. "31.8%") with no other data.
        # Every real polling firm's name contains a letter.
        mask = mask & brand_lower.str.contains("[a-z]", regex=True, na=False)
        if "Interview mode" in raw_df.columns:
            mask = mask & (raw_df["Brand"] != raw_df["Interview mode"])
        return raw_df[mask].copy()

    @staticmethod
    def _is_text_column(series: pd.Series) -> bool:
        """Return True if a column holds text (string or object dtype under pandas 3)."""
        return pd.api.types.is_string_dtype(series) or series.dtype == "object"

    @staticmethod
    def _clean_text_and_numbers(df: pd.DataFrame, numeric_col_filter: Callable[[str], bool]) -> pd.DataFrame:
        """Strip footnotes from text columns; make the filter-selected text columns numeric."""
        is_text = WikipediaPollingScaper._is_text_column
        # Strip square bracket footnotes from every string/object column
        for col in df.columns:
            if is_text(df[col]):
                # Convert to string Series for .str accessor (preserves NaN)
                as_str = df[col].astype("string")
                df[col] = as_str.str.replace(r"\[[a-z0-9]+\]", "", regex=True).str.strip()

        # Remove percents and convert to numeric for specified columns
        for col in df.columns:
            if numeric_col_filter(col) and is_text(df[col]):
                as_str = df[col].astype("string")
                # Wikipedia writes negatives with U+2212 (MINUS SIGN), which
                # to_numeric rejects; normalise it to an ASCII hyphen.
                df[col] = pd.to_numeric(
                    as_str.str.replace("%", "", regex=False)
                    .str.replace("\N{MINUS SIGN}", "-", regex=False)
                    .str.strip(),
                    errors="coerce",
                )
        return df

    @staticmethod
    def _coalesce_year_dates(df: pd.DataFrame) -> pd.DataFrame:
        """Coalesce year-suffixed Date columns (e.g. "Date 2026") into "Date".

        These arise when a table's date header spans two rows (Date over a
        <year> sub-header) and gets flattened to "Date <year>", as on the
        leadership-approval page's year-sectioned tables. Without this, the
        most recent (year-sectioned) rows keep their dates in a side column,
        parse to NaT, and silently drop out of date-sorted output.
        """
        year_date_cols = [c for c in df.columns if isinstance(c, str) and re.fullmatch(r"Date \d{4}", c)]
        if not year_date_cols:
            return df
        if "Date" not in df.columns:
            df["Date"] = pd.NA
        df["Date"] = df["Date"].astype("string")
        has_year = re.compile(r"\d{4}")
        for col in year_date_cols:
            year = col.split()[1]
            vals = df[col].astype("string")
            # Append the section year to values that lack one, then coalesce
            vals = vals.where(vals.isna() | vals.str.contains(has_year), vals + f" {year}")
            df["Date"] = df["Date"].fillna(vals)
        return df.drop(columns=year_date_cols)

    def _preprocess_table(
        self,
        raw_df: pd.DataFrame,
        numeric_col_filter: Callable[[str], bool],
    ) -> pd.DataFrame:
        """Apply the preprocessing every scraped table needs.

        Args:
            raw_df: Raw DataFrame from table extraction
            numeric_col_filter: Function that takes column name and returns True if
                               the column should be converted to numeric

        """
        if raw_df is None or raw_df.empty:
            return pd.DataFrame()

        raw_df = self._firm_to_brand(raw_df)  # inconsistent firm column names
        df = self._drop_non_poll_rows(raw_df)
        df = self._clean_text_and_numbers(df, numeric_col_filter)
        df = self._coalesce_year_dates(df)

        # Parse dates
        df["parsed_date"] = DateParser.parse_series(df["Date"])

        return df.reset_index(drop=True)

    CORRECTIONS_FILE = paths.POLL_CORRECTIONS

    def apply_corrections(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply hand-maintained cell corrections for polls Wikipedia mis-enters.

        Each correction row gives Date + Brand (as they appear after
        preprocessing), a "Primary vote ..." column and the absolute value
        that cell should hold. The target is the poll's primary-bearing row;
        alternative 2PP rows share Date + Brand but have primaries cleared.
        Corrections that match nothing, or are no longer needed, are logged
        so the file can be pruned.
        """
        if not self.CORRECTIONS_FILE.exists():
            return df
        corrections = pd.read_csv(self.CORRECTIONS_FILE)
        df = df.copy()
        primary_cols = [c for c in df.columns if c.startswith("Primary vote")]
        has_primary = df[primary_cols].notna().any(axis=1)

        for corr in corrections.itertuples(index=False):
            date, brand, col = str(corr.Date), str(corr.Brand), str(corr.Column)
            value = float(str(corr.Value))
            label = f"{date} {brand} {col}"
            if not col.startswith("Primary vote"):
                logger.error("Correction %s: only primary columns supported", label)
                continue
            if col not in df.columns:
                logger.warning("Correction %s: column not in scraped data", label)
                continue
            target = (df["Date"] == date) & (df["Brand"] == brand) & has_primary
            n_match = int(target.sum())
            if n_match != 1:
                logger.warning(
                    "Correction %s: matched %d rows (expected 1); skipped",
                    label,
                    n_match,
                )
                continue
            current = df.loc[target, col].iloc[0]
            if pd.notna(current) and float(current) == value:
                logger.info("Correction %s: already %s; can be removed", label, value)
                continue
            logger.info("Correction %s: %s -> %s", label, current, value)
            if pd.api.types.is_integer_dtype(df[col]):
                df[col] = df[col].astype("Float64")
            df.loc[target, col] = value

        return df

    def flag_problematic_polls(self, df: pd.DataFrame) -> pd.DataFrame:
        """Flag polls with incomplete data OR that don't sum to expected range.

        - Complete data outside sum range: NaN the values AND flag problematic
        - Incomplete data: Keep partial values AND flag problematic

        Treats missing IND (independents) values as 0 before checking completeness.
        """
        df = df.copy()

        def check_and_nan_bad_sums(pattern: str, lower: int, upper: int) -> pd.Series:
            cols = [c for c in df.columns if pattern in c.lower()]
            if not cols:
                return pd.Series(data=False, index=df.index)

            # Identify optional columns (not reported by all pollsters)
            df_check = df[cols].copy()
            opt = [c for c in cols if "ind" in c.lower() or "oth" in c.lower() or "onp" in c.lower()]

            # Check for any data BEFORE filling optional cols with 0
            has_any_data = df[cols].notna().any(axis=1)

            # Fill optional columns with 0 for sum/completeness checks
            if opt:
                df_check[opt] = df_check[opt].fillna(0)
            all_present = df_check.notna().all(axis=1)
            total = df_check.sum(axis=1)
            outside_range = (total < lower) | (total > upper)

            # Complete but outside range: NaN the values
            complete_bad_sum = all_present & outside_range
            if complete_bad_sum.any():
                logger.warning(
                    "Blanking %d problematic rows - %s sum outside [%d, %d]",
                    complete_bad_sum.sum(),
                    pattern,
                    lower,
                    upper,
                )
                df.loc[complete_bad_sum, cols] = np.nan

            # Problematic if: (has data but incomplete) OR (complete but outside range)
            incomplete = has_any_data & ~all_present
            return incomplete | complete_bad_sum

        # Only flag problems on rows that have the relevant data.
        # Alternative 2PP rows (ALP vs ONP) have primary cleared and no L/NP 2PP.
        # Computed BEFORE check_and_nan_bad_sums blanks bad rows; otherwise a
        # blanked row looks like it never had data and escapes the flag.
        primary_cols = [c for c in df.columns if "primary" in c.lower()]
        has_primary = (
            df[primary_cols].notna().any(axis=1) if primary_cols else pd.Series(data=False, index=df.index)
        )
        has_classic_2pp = (
            df.get("2PP vote ALP", pd.Series(dtype="float64")).notna()
            & df.get("2PP vote L/NP", pd.Series(dtype="float64")).notna()
        )

        primary_problem = check_and_nan_bad_sums("primary", self.PRIMARY_VOTE_LOWER, self.PRIMARY_VOTE_UPPER)
        tpp_problem = check_and_nan_bad_sums("2pp", self.TPP_VOTE_LOWER, self.TPP_VOTE_UPPER)

        df["problematic"] = (primary_problem & has_primary) | (tpp_problem & has_classic_2pp)
        return df

    def scrape_voting_intention_polls(self, table_indices: list[int] | None = None) -> pd.DataFrame:
        """Scrape polling data using the simple table extraction approach."""
        raw_extracted_df = self.get_tables_simple(table_indices)

        if raw_extracted_df is None or raw_extracted_df.empty:
            logger.warning("No data extracted from tables")
            return pd.DataFrame()

        # Preprocess: rename columns, filter rows, strip footnotes, convert numeric, parse dates
        processed_df = self._preprocess_table(
            raw_extracted_df,
            numeric_col_filter=lambda c: "vote" in c.lower() or "size" in c.lower(),
        )

        if processed_df.empty:
            return pd.DataFrame()

        # Handle duplicate rows from Wikipedia's split 2PP format.
        # Primary votes are only valid on rows with classic ALP vs L/NP 2PP
        # (avoids double-counting from duplicate rows for alternative 2PP matchups).
        # All 2PP columns are kept regardless.
        alp_col = "2PP vote ALP"
        lnp_col = "2PP vote L/NP"
        primary_cols = [c for c in processed_df.columns if "primary" in c.lower()]
        if alp_col in processed_df.columns and lnp_col in processed_df.columns and primary_cols:
            tpp_cols = [c for c in processed_df.columns if "2pp" in c.lower()]
            has_any_2pp = processed_df[tpp_cols].notna().any(axis=1)
            has_classic_2pp = processed_df[alp_col].notna() & processed_df[lnp_col].notna()
            # Only clear primary on rows that have SOME 2PP but not the classic pair
            # (these are alternative 2PP rows like ALP vs ONP)
            no_classic_2pp = has_any_2pp & ~has_classic_2pp
            n_cleared = no_classic_2pp.sum()
            if n_cleared:
                processed_df.loc[no_classic_2pp, primary_cols] = np.nan
                logger.info(
                    "Cleared primary vote data from %d rows without classic ALP vs L/NP 2PP",
                    n_cleared,
                )

        # Some polls (e.g. DemosAU with no 2PP reported) are split by Wikipedia
        # into identical rows. The 2PP-based clearing above can't catch these
        # because neither row carries a 2PP value, so both keep their primaries
        # and double-count. Drop byte-identical rows. Legitimate split rows
        # differ (distinct 2PP, and the alt-matchup row had primaries cleared
        # above), so they are unaffected.
        n_before = len(processed_df)
        processed_df = processed_df.drop_duplicates()
        n_dropped = n_before - len(processed_df)
        if n_dropped:
            logger.info("Dropped %d exact-duplicate poll row(s)", n_dropped)

        # Hand-maintained fixes for polls Wikipedia mis-enters (e.g. Qld LNP
        # share only in a footnote). Before the sum checks, which would
        # otherwise blank these rows.
        processed_df = self.apply_corrections(processed_df)

        # Check for completeness
        processed_df = self.check_completeness(
            pattern="Primary",
            lower=self.PRIMARY_VOTE_LOWER,
            upper=self.PRIMARY_VOTE_UPPER,
            df=processed_df,
        )
        processed_df = self.check_completeness(
            pattern="2PP",
            lower=self.TPP_VOTE_LOWER,
            upper=self.TPP_VOTE_UPPER,
            df=processed_df,
        )

        # - redistribute undecideds
        processed_df = self.distribute_undecideds(und_pattern="und", col_pattern="primary", df=processed_df)
        processed_df = self.distribute_undecideds(und_pattern="und", col_pattern="2pp", df=processed_df)

        # - normalise
        processed_df = self.normalise_poll_data(
            df=processed_df,
            pattern="primary",
            lower=self.PRIMARY_VOTE_LOWER,
            upper=self.PRIMARY_VOTE_UPPER,
        )
        processed_df = self.normalise_poll_data(
            df=processed_df,
            pattern="2pp",
            lower=self.TPP_VOTE_LOWER,
            upper=self.TPP_VOTE_UPPER,
        )

        # Essential publishes 2PP with an undecided share. Wiki editors
        # usually redistribute it but sometimes leave the raw ALP/L-NP pair
        # (sum ~93). Rescue those rows by renormalising to 100.
        if {"Brand", "2PP vote ALP", "2PP vote L/NP"}.issubset(processed_df.columns):
            alp = processed_df["2PP vote ALP"]
            lnp = processed_df["2PP vote L/NP"]
            tpp_sum = alp + lnp
            is_essential = processed_df["Brand"].str.contains("Essential", case=False, na=False)
            needs_redist = is_essential & alp.notna() & lnp.notna() & tpp_sum.between(85, 99)
            if needs_redist.any():
                logger.info(
                    "Redistributing implicit undecided in %d Essential 2PP rows",
                    needs_redist.sum(),
                )
                processed_df.loc[needs_redist, "2PP vote ALP"] = alp[needs_redist] / tpp_sum[needs_redist] * 100
                processed_df.loc[needs_redist, "2PP vote L/NP"] = lnp[needs_redist] / tpp_sum[needs_redist] * 100

        # - flag problematic polls that still don't sum to 100
        return self.flag_problematic_polls(df=processed_df)

    @staticmethod
    def _dedupe_satisfaction(df: pd.DataFrame, sat_cols: list[str], keys: list[str]) -> pd.DataFrame:
        """Keep each poll's satisfaction readings on one row only.

        Wikipedia splits a poll into several preferred-PM rows when the
        pollster asks more than one matchup (e.g. Albanese v Taylor and
        Albanese v Hanson), but the satisfaction table has one row per poll.
        The outer merge copies the satisfaction values onto every matchup
        row, which double-counts them in the satisfaction models. Keep them
        on the row with the Albanese v opposition-leader matchup (or the
        first row of the poll if there is none) and blank the rest.
        """
        if not sat_cols:
            return df
        opp_ppm_cols = [
            c
            for c in df.columns
            if isinstance(c, str)
            and c.startswith("Party leaders")
            and any(c.endswith(f" {ld}") for ld in OPPOSITION_LEADERS)
        ]
        third_ppm_cols = [
            c
            for c in df.columns
            if isinstance(c, str)
            and c.startswith("Party leaders")
            and c not in opp_ppm_cols
            and not c.endswith((f" {PM_LEADER}", " Unsure", " Don't know"))
        ]
        df = df.reset_index(drop=True)
        no_flags = pd.Series(data=False, index=df.index)
        has_opp = df[opp_ppm_cols].notna().any(axis=1) if opp_ppm_cols else no_flags
        has_third = df[third_ppm_cols].notna().any(axis=1) if third_ppm_cols else no_flags
        is_two_way = has_opp & ~has_third
        n_blanked = 0
        for _, group in df.groupby(keys, dropna=False, sort=False):
            if len(group) <= 1:
                continue
            two_way = group.index[is_two_way.loc[group.index]]
            with_opp = group.index[has_opp.loc[group.index]]
            if len(two_way):
                keep = two_way[0]
            elif len(with_opp):
                keep = with_opp[0]
            else:
                keep = group.index[0]
            drop = [i for i in group.index if i != keep]
            df.loc[drop, sat_cols] = np.nan
            n_blanked += len(drop)
        if n_blanked:
            logger.info(
                "Blanked duplicated satisfaction readings on %d split-matchup row(s)",
                n_blanked,
            )
        return df

    @staticmethod
    def _append_year(dates: pd.Series, year: str) -> pd.Series:
        """Append the section year to date strings that do not already contain a 4-digit year."""
        year_pattern = re.compile(r"\d{4}")
        return dates.apply(
            lambda d, y=year, p=year_pattern: f"{d} {y}" if isinstance(d, str) and not p.search(d) else d
        )

    @staticmethod
    def _has_satisfaction_subheader(raw: pd.DataFrame) -> bool:
        """Return True if one of a raw table's first rows is a Pos/Neg/DK/Net sub-header row."""
        footnote = WikipediaPollingScaper.FOOTNOTE
        data_cols = list(range(WikipediaPollingScaper.META_COLS, raw.shape[1]))  # skip Date/Firm/Sample size
        for r in range(min(WikipediaPollingScaper.SUBHEADER_SCAN_ROWS, len(raw))):
            vals = [footnote.sub("", str(raw.iloc[r, c])).strip().lower().rstrip(".") for c in data_cols]
            non_empty = [v for v in vals if v and v != "nan"]
            if non_empty and all(v in ("pos", "neg", "dk", "net") for v in non_empty):
                return True
        return False

    @staticmethod
    def _mentions_leader(raw: pd.DataFrame) -> bool:
        """Return True if any header label of a raw table names a modelled leader."""
        footnote = WikipediaPollingScaper.FOOTNOTE
        leaders_lower = [name.lower() for name in (PM_LEADER, *OPPOSITION_LEADERS)]
        tokens = [
            footnote.sub("", str(x)).strip().lower()
            for lvl in range(raw.columns.nlevels)
            for x in raw.columns.get_level_values(lvl)
        ]
        return any(ld in tok for ld in leaders_lower for tok in tokens)

    @staticmethod
    def _satisfaction_table_indices(df_list: list[pd.DataFrame]) -> list[int]:
        """Return the indices of the leader-satisfaction tables.

        The defining feature is a Pos./Neg./(DK)/Net sub-header row; this
        distinguishes them from the preferred-leader and net-favourability tables,
        which also mention leader names but have no such sub-header. The table must
        also reference one of the modelled leaders (so party-favourability tables,
        Labor/Liberal/..., are excluded).
        """
        return [
            i
            for i, raw in enumerate(df_list)
            if isinstance(raw.columns, pd.MultiIndex)
            and WikipediaPollingScaper._has_satisfaction_subheader(raw)
            and WikipediaPollingScaper._mentions_leader(raw)
        ]

    def _satisfaction_frame(
        self, df_list: list[pd.DataFrame], sat_indices: list[int]
    ) -> tuple[pd.DataFrame | None, list[str]]:
        """Process and stack the satisfaction tables; return the frame (or None) and its value columns."""
        table_years = getattr(self.url_handler, "_table_years", {})
        sat_tables: list[pd.DataFrame] = []
        for idx in sat_indices:
            t = self.process_satisfaction_table(df_list[idx])
            if t.empty:
                continue
            if idx in table_years and "Date" in t.columns:
                t["Date"] = self._append_year(t["Date"], table_years[idx])
            sat_tables.append(t)
        if not sat_tables:
            return None, []
        concatenated = pd.concat(sat_tables, ignore_index=True)
        sat_value_cols = [
            str(c)
            for c in concatenated.columns
            if str(c).lower() not in ("date", "brand", "firm", "polling firm") and str(c) != "Sample size"
        ]
        return concatenated, sat_value_cols

    def _merge_attitudinal(
        self,
        pm_df: pd.DataFrame | None,
        sat_df: pd.DataFrame | None,
        sat_value_cols: list[str],
        table_indices: list[int] | None,
    ) -> pd.DataFrame | None:
        """Merge preferred-PM and satisfaction polls on Date, Brand and Sample size, or use what exists."""
        if pm_df is not None and sat_df is not None and not sat_df.empty:
            # Ensure both have Brand column (case-insensitive)
            pm_df = self._firm_to_brand(pm_df)
            sat_df = self._firm_to_brand(sat_df)
            merge_keys = ["Date", "Brand", "Sample size"]
            merged = pm_df.merge(sat_df, on=merge_keys, how="outer")
            return self._dedupe_satisfaction(merged, sat_cols=sat_value_cols, keys=merge_keys)
        if pm_df is not None:
            return pm_df
        if sat_df is not None:
            return sat_df
        # Fall back to legacy format
        return self.get_tables_simple(table_indices, must_have=["prime minister"], url=self.approval_url)

    def scrape_attitudinal_polls(self, table_indices: list[int] | None = None) -> pd.DataFrame:
        """Scrape attitudinal and leadership polling data using the simple table extraction approach."""
        # Get Party leaders table (preferred PM) - scan all tables, not just contiguous.
        # Attitudinal data lives on the separate leadership-approval page.
        pm_df = self.get_tables_simple(
            table_indices,
            must_have=["party leaders"],
            contiguous=False,
            url=self.approval_url,
        )
        if pm_df is not None:
            pm_df = self.fix_midtable_leader_change(pm_df)

        # Get leader-satisfaction tables, each processed from its raw MultiIndex form
        df_list = self.url_handler.get_table_list(self.approval_url)
        sat_indices = self._satisfaction_table_indices(df_list)
        logger.info("Leader-satisfaction table indices: %s", sat_indices)
        sat_df, sat_value_cols = self._satisfaction_frame(df_list, sat_indices)

        raw_extracted_df = self._merge_attitudinal(pm_df, sat_df, sat_value_cols, table_indices)
        if raw_extracted_df is None or raw_extracted_df.empty:
            logger.warning("No attitudinal polling data extracted from tables")
            return pd.DataFrame()

        # Rename "Party leaders" columns to "Preferred prime minister" for backward compatibility
        col_renames = {
            c: c.replace("Party leaders", "Preferred prime minister")
            for c in raw_extracted_df.columns
            if "Party leaders" in c
        }
        if col_renames:
            raw_extracted_df = raw_extracted_df.rename(columns=col_renames)

        # Define filter for attitudinal columns
        all_leaders = [PM_LEADER, *OPPOSITION_LEADERS]

        def is_attitudinal_col(col: str) -> bool:
            col_lower = col.lower()
            return (
                any(leader.lower() in col_lower for leader in all_leaders)
                or "prime minister" in col_lower
                or "party leaders" in col_lower
            )

        # Preprocess: rename columns, filter rows, strip footnotes, convert numeric, parse dates
        processed_df = self._preprocess_table(
            raw_extracted_df,
            numeric_col_filter=is_attitudinal_col,
        )

        if processed_df.empty:
            return pd.DataFrame()

        # Define the groups with specific patterns for completeness checking
        groups = ["Preferred prime minister", *[f"{name} " for name in all_leaders]]

        # Check completeness for attitudinal polling
        for group in groups:
            processed_df = self.check_completeness(
                pattern=group,
                lower=self.ATTITUDINAL_VOTE_LOWER,
                upper=self.ATTITUDINAL_VOTE_UPPER,
                df=processed_df,
            )

        # No undecided redistribution needed for attitudinal polls

        # - normalise only the preferred-PM group, whose components (the leader
        #   shares + Unsure) sum to ~100. Per-leader satisfaction series
        #   (Pos./Neg.) are modelled independently and do NOT sum to 100 — the
        #   page no longer reports a Don't-know column, so Pos.+Neg. is well
        #   below 100. Normalising them would wrongly discard every reading.
        return self.normalise_poll_data(
            df=processed_df,
            pattern="Preferred prime minister",
            lower=self.ATTITUDINAL_VOTE_LOWER,
            upper=self.ATTITUDINAL_VOTE_UPPER,
        )

    def scrape_polls(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Scrape all polling data and return separate DataFrames for each type."""
        # Use the simple pandas-based approach
        logger.info("\n--- About to scrape voting intention data ---")
        vi_df = self.scrape_voting_intention_polls()
        logger.info("\n--- About to scrape attitudinal data ---")
        pm_df = self.scrape_attitudinal_polls()

        logger.info(
            "\n--- Successfully scraped %d voting intention and %d attitudinal entries ---",
            len(vi_df),
            len(pm_df),
        )

        return vi_df, pm_df

    def _save_df(self, df: pd.DataFrame, prefix: str, today: str, data_dir: Path) -> None:
        """Save a DataFrame to CSV if not empty."""
        if df.empty:
            return
        filepath = data_dir / f"{prefix}_{self.election_year}_{today}.csv"
        df.to_csv(filepath, index=False)
        logger.info("Saved %s data to %s", prefix, filepath)

    def save_data(self, vi_df: pd.DataFrame, pm_df: pd.DataFrame) -> None:
        """Save polling data to CSV files with today's date in filename."""
        data_dir = paths.POLL_DATA
        data_dir.mkdir(exist_ok=True)
        today = dt.datetime.now().astimezone().strftime("%Y-%m-%d")

        self._save_df(vi_df, "voting_intention", today, data_dir)
        self._save_df(pm_df, "preferred_pm", today, data_dir)


# --- MAIN ---
def main() -> int:
    """Scrape the 'next' election pages and save them to poll-data/; return the exit code.

    Returns 1 when nothing was scraped; an unexpected error is logged and re-raised.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    found_nothing = False
    try:
        # Scrape only next election data
        elections = ["next"]

        for election in elections:
            logger.info("\n=== Scraping %s election data ===", election)
            scraper = WikipediaPollingScaper(election)
            logger.info("URL: %s", scraper.url)
            vi_df, pm_df = scraper.scrape_polls()

            if not vi_df.empty or not pm_df.empty:
                scraper.save_data(vi_df, pm_df)

                # Print summary
                if not vi_df.empty:
                    logger.info("Voting Intention - Total polls: %d", len(vi_df))
                    logger.info(
                        "Date range: %s to %s",
                        vi_df["parsed_date"].dropna().min().strftime("%Y-%m-%d"),
                        vi_df["parsed_date"].dropna().max().strftime("%Y-%m-%d"),
                    )
                    logger.info("Polling firms: %d", vi_df["Brand"].nunique())

                if not pm_df.empty:
                    logger.info("Attitudinal - Total polls: %d", len(pm_df))
                    logger.info(
                        "Date range: %s to %s",
                        pm_df["parsed_date"].dropna().min().strftime("%Y-%m-%d"),
                        pm_df["parsed_date"].dropna().max().strftime("%Y-%m-%d"),
                    )
            else:
                logger.error("No polling data found for %s", election)
                found_nothing = True

    except Exception:
        logger.exception("Script failed")
        raise

    return 1 if found_nothing else 0
