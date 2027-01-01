"""Sportsbet election-winner betting scraper (formerly automated/robust_scraper.py).

Run with `python -m election.collect winner`.
"""

import logging
import time
import traceback

import pandas as pd
from bs4 import BeautifulSoup, Tag
from selenium import webdriver
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.chrome.service import Service as ChromeService
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions
from selenium.webdriver.support.ui import WebDriverWait
from webdriver_manager.chrome import ChromeDriverManager

from election import paths
from election.collect.notify import send_error_notification, send_success_notification
from election.collect.settings import get_float, get_int, get_str

LOG_FILE = paths.AUTOMATED / "scraper.log"
OUTPUT_CSV = paths.BETTING_DATA / "sportsbet-2028-election-winner.csv"
SCRAPER_NAME = "Election Betting Scraper"
MIN_CSV_COLUMNS = 3  # Datetime, Party, Odds: fewer means the file lacks the current header
NO_PRICE = "N/A"  # shown on an outcome that cannot be backed, such as a market note listed as an outcome

logger = logging.getLogger(__name__)


class ScrapeError(Exception):
    """A step of the scrape failed; run() reports it and returns False."""


class RobustScraper:
    """Robust scraper with fallback mechanisms and error handling.

    This scraper uses a two-step process:
    1. Load the base Sportsbet politics page and scan for election market links
    2. Extract the current market URL and scrape betting odds from that specific page

    This approach makes the scraper resilient to market ID changes that occur
    every few months when Sportsbet creates new betting markets.
    """

    def __init__(self) -> None:
        """Read settings (automated/.env overrides the defaults) and set the selector fallbacks."""
        # Chrome WebDriver instance - initialized later in setup_driver()
        self.driver: webdriver.Chrome | None = None

        # Base URL containing links to all political betting markets
        self.base_url = get_str(
            "SCRAPER_BASE_URL",
            "https://www.sportsbet.com.au/betting/politics/australian-federal-politics./",
        )

        # Search text to find the specific election market link (case-insensitive)
        self.market_search_text = get_str("SCRAPER_MARKET_SEARCH", "49th parliament of australia")

        # Maximum seconds to wait for page elements to load
        self.timeout = get_int("SCRAPER_TIMEOUT", 20)

        # Number of retry attempts when page loading fails
        self.retry_attempts = get_int("SCRAPER_RETRY_ATTEMPTS", 3)

        # Seconds to wait between retry attempts
        self.retry_delay = get_float("SCRAPER_RETRY_DELAY", 5.0)

        # Cached URL of the current election market (discovered during scraping)
        self.market_url: str | None = None

        # Multi-tier fallback CSS selectors for scraping Sportsbet HTML
        # These are ordered from most specific/reliable to most general
        # If Sportsbet updates their CSS classes, the scraper tries each selector until one works
        # Selectors for the main content area containing all betting markets
        self.content_selectors = [
            'div[data-automation-id="content-background"]',  # Primary: automation ID (most stable)
            'div[data-automation-id="content"]',  # Alternative automation ID
            "div.content-background",  # Fallback: semantic class name
            "div.background_fja218n",  # Last resort: generated class (fragile)
        ]

        # Selectors for individual betting outcome containers
        # Each container holds one political party/coalition and their odds
        self.outcome_selectors = [
            "div.outcomeContainer_f18v2vnr",  # Primary: specific outcome container
            "div.outcomeCardItems_f4kk892",  # Alternative: card items container
            'div[class*="outcome"]',  # Fallback: any div with "outcome" in class
            'div[class*="card"]',  # Last resort: any div with "card" in class
        ]

        # Selectors for political party/coalition names within each outcome
        self.name_selectors = [
            "div.nameWrapper_fddsvlq",  # Primary: specific name wrapper
            'div[class*="name"]',  # Fallback: any div with "name" in class
            'div[class*="competitor"]',  # Alternative: competitor containers
            'span[class*="name"]',  # Last resort: span elements with "name"
        ]

        # Selectors for betting odds/prices within each outcome
        self.price_selectors = [
            'span[class*="ButtonOddsStandardText"]',  # New selector for odds text in button
            'button[class*="ButtonOddsStandard"]',  # Button containing odds
            "div.defaultOddsMargin_f1kcyemd",  # Specific div with odds
            "div.priceText_f71sibe",  # Legacy: specific price text element
            'div[class*="price"]',  # Fallback: any div with "price" in class
            'span[class*="price"]',  # Alternative: span elements with "price"
            'div[class*="odds"]',  # Last resort: any div with "odds" in class
        ]

    def setup_driver(self) -> bool:
        """Initialize Chrome WebDriver with headless configuration and error handling.

        Returns:
            bool: True if driver setup successful, False otherwise

        """
        try:
            # Install and configure ChromeDriver automatically
            service = ChromeService(ChromeDriverManager().install())
            options = webdriver.ChromeOptions()

            # Chrome options for reliable headless operation
            options.add_argument("--ignore-certificate-errors")  # Handle SSL issues
            options.add_argument("--incognito")  # Private browsing mode
            options.add_argument("--headless")  # Run without GUI (server-friendly)
            options.add_argument("--no-sandbox")  # Required for some server environments
            options.add_argument("--disable-dev-shm-usage")  # Overcome limited resource problems
            options.add_argument("--disable-gpu")  # Disable GPU acceleration

            # Create Chrome driver instance with configured options
            self.driver = webdriver.Chrome(service=service, options=options)

            # Set global timeout for element finding
            self.driver.implicitly_wait(self.timeout)

        except Exception:
            logger.exception("Failed to setup driver")
            return False
        else:
            logger.info("Chrome driver setup successful")
            return True

    def load_page_with_retry(self, url: str, page_description: str) -> BeautifulSoup | None:
        """Load a web page with automatic retry on failure.

        Args:
            url: The URL to load
            page_description: Human-readable description for logging

        Returns:
            BeautifulSoup object of page content, or None if all attempts failed

        """
        for attempt in range(self.retry_attempts):
            try:
                logger.info(
                    "Attempting to load %s (attempt %d/%d)", page_description, attempt + 1, self.retry_attempts
                )

                if self.driver is None:
                    raise RuntimeError("Driver not initialized")

                self.driver.get(url)

                # Wait for basic page structure to load
                wait = WebDriverWait(self.driver, self.timeout)
                wait.until(expected_conditions.presence_of_element_located((By.TAG_NAME, "body")))

                # Additional wait for JavaScript-rendered content (betting odds are dynamic)
                time.sleep(2)

                # Parse the fully-loaded page HTML
                soup = BeautifulSoup(self.driver.page_source, "lxml")

            except (WebDriverException, TimeoutException) as e:
                logger.warning("Attempt %d failed: %s", attempt + 1, e)
                if attempt < self.retry_attempts - 1:
                    time.sleep(self.retry_delay)
                else:
                    logger.exception("All attempts to load %s failed", page_description)
                    return None
            else:
                logger.info("%s loaded successfully", page_description)
                return soup

        return None

    def find_market_url(self) -> str | None:
        """Scan the base politics page to find the current election market URL.

        This method loads the main Sportsbet politics page and searches for a link
        containing the market search text (e.g., "49th parliament of australia").
        This approach makes the scraper resilient to market ID changes.

        Returns:
            str: Full URL to the election market page, or None if not found

        """
        soup = self.load_page_with_retry(str(self.base_url), "base politics page")
        if not soup:
            return None

        # Search through all links on the page for the election market
        links = soup.find_all("a", href=True)

        for link in links:
            if not isinstance(link, Tag):
                continue
            href = link.get("href")
            if not href or not isinstance(href, str):
                continue

            text = link.get_text(strip=True)
            if not isinstance(text, str):
                continue
            text_lower = text.lower()

            # Check if link text contains our search term (case-insensitive)
            if href and str(self.market_search_text).lower() in text_lower:
                # Convert relative URLs to absolute URLs
                if href.startswith("/"):
                    # Relative path: prepend domain
                    full_url = f"https://www.sportsbet.com.au{href}"
                elif href.startswith("http"):
                    # Already absolute URL
                    full_url = href
                else:
                    # Relative to current directory: append to base URL
                    full_url = f"{str(self.base_url).rstrip('/')}/{href}"

                logger.info("Found market link: %s -> %s", text, full_url)
                return full_url

        logger.error("No market link found containing '%s'", self.market_search_text)
        return None

    def get_market_content(self) -> BeautifulSoup | None:
        """Get the HTML content of the specific election market page.

        This method first finds the market URL (if not already cached) then loads
        that specific page containing the betting odds.

        Returns:
            BeautifulSoup object of the market page, or None if failed

        """
        # Find the market URL if we haven't already
        if not self.market_url:
            self.market_url = self.find_market_url()

        # Abort if we couldn't find the market URL
        if not self.market_url:
            logger.error("Could not find market URL")
            return None

        # Load the specific market page
        return self.load_page_with_retry(self.market_url, "election market page")

    def find_element_with_fallbacks(
        self,
        soup: BeautifulSoup | Tag,
        selectors: list[str],
        context: str = "",
    ) -> Tag | list[Tag] | None:
        """Try multiple CSS selectors in order until one finds elements.

        This is the core resilience mechanism - if Sportsbet changes their CSS,
        the scraper automatically falls back to more general selectors.

        Args:
            soup: BeautifulSoup object or Tag to search within
            selectors: List of CSS selectors to try, in order of preference
            context: Description for logging (e.g., "content area", "price")

        Returns:
            Single Tag, list of Tags, or None if no selector worked

        """
        # Try each selector in order until one works
        for selector in selectors:
            try:
                if selector.startswith("div["):
                    # Modern CSS selector (preferred method)
                    css_elements = soup.select(selector)
                    if css_elements:
                        logger.info("Found %s using CSS selector: %s", context, selector)
                        return css_elements[0] if len(css_elements) == 1 else css_elements
                else:
                    # Legacy class-based search (fallback method)
                    if "data-automation-id" in selector:
                        # Extract automation ID from selector string
                        attr_val = selector.split('"')[1]
                        found = soup.find_all("div", {"data-automation-id": attr_val})
                    else:
                        # Convert CSS class selector to BeautifulSoup format
                        class_name = selector.replace("div.", "").replace(".", " ")
                        found = soup.find_all("div", {"class": class_name})
                    find_elements = [element for element in found if isinstance(element, Tag)]

                    if find_elements:
                        logger.info("Found %s using fallback selector: %s", context, selector)
                        return find_elements[0] if len(find_elements) == 1 else find_elements

            except Exception:
                logger.debug("Selector %s failed for %s", selector, context, exc_info=True)
                continue

        logger.warning("No working selector found for %s", context)
        return None

    def _read_outcome(self, container: Tag) -> tuple[str, str]:
        """Return the name and price text in one outcome container, both empty if either is not found."""
        name_element = self.find_element_with_fallbacks(container, self.name_selectors, "name")
        price_element = self.find_element_with_fallbacks(container, self.price_selectors, "price")
        if not (name_element and price_element):
            return "", ""

        # Handle cases where selectors return single elements or lists
        name_tag = name_element[0] if isinstance(name_element, list) else name_element
        price_tag = price_element[0] if isinstance(price_element, list) else price_element
        return name_tag.get_text(strip=True), price_tag.get_text(strip=True)

    def extract_odds_data(self, soup: BeautifulSoup) -> dict[str, str] | None:
        """Extract betting odds data from the market page HTML.

        This method uses the fallback selector system to find:
        1. The main content area containing all betting markets
        2. Individual outcome containers (one per political party)
        3. Party names and their corresponding odds within each container

        Returns:
            Dict mapping party names to their decimal odds, or None if extraction failed

        """
        try:
            # Step 1: Find the main content area containing all betting markets
            content_div = self.find_element_with_fallbacks(soup, self.content_selectors, "content area")

            if not content_div:
                logger.error("Could not find main content area")
                return None

            # Step 2: Find individual outcome containers within the content area
            # Handle the case where content_div might be a single element or list
            content_for_search = content_div[0] if isinstance(content_div, list) else content_div
            outcome_containers = self.find_element_with_fallbacks(
                content_for_search,
                self.outcome_selectors,
                "outcome containers",
            )

            if not outcome_containers:
                logger.error("Could not find outcome containers")
                return None

            # Ensure we have a list of containers to iterate over
            if not isinstance(outcome_containers, list):
                outcome_containers = [outcome_containers]

            # Step 3: Extract party name and odds from each outcome container
            results: dict[str, str] = {}
            for container in outcome_containers:
                try:
                    name, price = self._read_outcome(container)

                    # Store the party -> odds mapping, leaving out anything without a price
                    if price == NO_PRICE:
                        logger.info("Skipped, no price: %s", name)
                    elif name and price:
                        results[name] = price
                        logger.info("Extracted: %s -> %s", name, price)

                except Exception:
                    logger.warning("Failed to extract from container", exc_info=True)
                    continue

        except Exception:
            logger.exception("Error extracting odds data")
            return None

        if not results:
            logger.error("No odds data extracted")
            return None

        logger.info("Successfully extracted %d odds entries", len(results))
        return results

    def save_data(self, data: dict[str, str]) -> bool:
        """Save extracted odds data to CSV file with timestamped format.

        The data is saved in the format expected by election.data.betting:
        - Index: datetime timestamp of when data was captured
        - Columns: Party name and decimal odds

        Args:
            data: Dictionary mapping party names to their decimal odds

        Returns:
            bool: True if save successful, False otherwise

        """
        try:
            # Convert dictionary to DataFrame with standardized column names
            # Transpose to get parties as rows, Party/Odds as columns
            df = pd.DataFrame([data.keys(), data.values()], index=["Party", "Odds"]).T

            # Add timestamp index - same timestamp for all parties (single scrape)
            df.index = pd.DatetimeIndex([pd.Timestamp.now()] * len(df))
            df.index.name = "Datetime"

            # Ensure the betting-data directory exists (create if needed)
            file_path = OUTPUT_CSV
            file_path.parent.mkdir(parents=True, exist_ok=True)

            # Determine if we need to write CSV headers
            file_exists = file_path.exists()
            write_header = not file_exists

            if file_exists:
                # Check if existing file has correct format (headers)
                try:
                    existing_df = pd.read_csv(file_path, nrows=1)
                    if len(existing_df.columns) < MIN_CSV_COLUMNS or "Party" not in existing_df.columns:
                        write_header = True  # File exists but has wrong format
                except Exception:
                    logger.warning("Cannot read the header of %s; writing a new one", file_path, exc_info=True)
                    write_header = True  # File exists but can't be read

            # Append new data to CSV file
            df.to_csv(file_path, mode="a", index=True, header=write_header)

        except Exception:
            logger.exception("Failed to save data")
            return False
        else:
            logger.info("Data saved to %s", file_path)
            return True

    def cleanup(self) -> None:
        """Clean up Chrome WebDriver resources.

        This method should always be called to prevent memory leaks and
        zombie Chrome processes.
        """
        if self.driver:
            try:
                # Properly close Chrome browser and clean up WebDriver
                self.driver.quit()
                logger.info("Chrome WebDriver cleaned up successfully")
            except Exception:
                logger.warning("Error during WebDriver cleanup", exc_info=True)

    def _scrape(self) -> dict[str, str]:
        """Set up the driver, load the market, extract and save the odds; raise ScrapeError on failure."""
        # Step 1: Initialize Chrome WebDriver
        if not self.setup_driver():
            raise ScrapeError("Failed to setup Chrome driver")

        # Step 2: Load election market page (two-step URL discovery process)
        soup = self.get_market_content()
        if not soup:
            raise ScrapeError("Failed to load market page content")

        # Step 3: Extract betting odds from HTML
        odds_data = self.extract_odds_data(soup)
        if not odds_data:
            raise ScrapeError("Failed to extract odds data")

        # Step 4: Save timestamped data to CSV file
        if not self.save_data(odds_data):
            raise ScrapeError("Failed to save data")

        return odds_data

    def run(self) -> bool:
        """Execute the complete scraping workflow.

        Scrape and save (see _scrape), email a summary on success or the error on
        any failure, and always release the WebDriver.

        Returns:
            bool: True if entire process successful, False if any step failed

        """
        logger.info("Starting complete scraper workflow")
        try:
            odds_data = self._scrape()

            # Step 5: Send success notification with scraped data summary
            summary = "\n".join([f"{name}: {price}" for name, price in odds_data.items()])
            send_success_notification(summary, SCRAPER_NAME)

        except Exception as e:
            # Handle any errors that occurred during scraping
            logger.exception("Scraper workflow failed")
            send_error_notification(str(e), traceback.format_exc(), SCRAPER_NAME)
            return False

        else:
            logger.info("Scraper run completed successfully")
            return True

        finally:
            # Always clean up WebDriver resources, even if scraping failed
            self.cleanup()


def main() -> int:
    """Log to automated/scraper.log and the console, run the scraper, return the exit code."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
    )
    return 0 if RobustScraper().run() else 1
