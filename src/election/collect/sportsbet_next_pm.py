"""Next PM betting scraper (formerly automated/next_pm_scraper.py).

Scrapes the Sportsbet "Prime Minister after the next federal election"
market, which lists candidates (rather than parties) and their odds.
Run with `python -m election.collect next-pm`.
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
from election.collect.settings import get_float, get_int

LOG_FILE = paths.AUTOMATED / "next-pm-scraper.log"
MIN_CSV_COLUMNS = 3  # Datetime, Party, Odds: fewer means the file lacks the current header

logger = logging.getLogger(__name__)

# Direct URL to the "Prime Minister after the next federal election" market
MARKET_URL = (
    "https://www.sportsbet.com.au/betting/politics/australian-federal-politics/"
    "prime-minister-after-the-next-federal-election-10180041"
)

# Substring expected to remain in the URL while the market is live. If the page
# redirects away (market closed/replaced), this fragment disappears and we treat
# the market as unavailable.
MARKET_URL_FRAGMENT = "prime-minister"

OUTPUT_CSV = paths.BETTING_DATA / "sportsbet-2028-next-pm.csv"

# Notification context
SCRAPER_NAME = "Next PM Scraper"


class ScrapeError(Exception):
    """A step of the scrape failed; run() reports it and returns False."""


class MarketUnavailableError(ScrapeError):
    """Raised when the betting market is not currently available on Sportsbet."""


class NextPmScraper:
    """Scraper for "next Prime Minister" betting odds.

    Simplified version of RobustScraper that goes directly to a known
    market URL rather than using two-step URL discovery.
    """

    def __init__(self) -> None:
        """Read settings (automated/.env overrides the defaults) and set the selector fallbacks."""
        self.driver: webdriver.Chrome | None = None

        self.market_url = MARKET_URL
        self.timeout = get_int("SCRAPER_TIMEOUT", 20)
        self.retry_attempts = get_int("SCRAPER_RETRY_ATTEMPTS", 3)
        self.retry_delay = get_float("SCRAPER_RETRY_DELAY", 5.0)

        # Multi-tier fallback CSS selectors for scraping Sportsbet HTML
        self.content_selectors = [
            'div[data-automation-id="content-background"]',
            'div[data-automation-id="content"]',
            "div.content-background",
            "div.background_fja218n",
        ]

        self.outcome_selectors = [
            "div.outcomeContainer_f18v2vnr",
            "div.outcomeCardItems_f4kk892",
            'div[class*="outcome"]',
            'div[class*="card"]',
        ]

        self.name_selectors = [
            "div.nameWrapper_fddsvlq",
            'div[class*="name"]',
            'div[class*="competitor"]',
            'span[class*="name"]',
        ]

        self.price_selectors = [
            'span[class*="ButtonOddsStandardText"]',
            'button[class*="ButtonOddsStandard"]',
            "div.defaultOddsMargin_f1kcyemd",
            "div.priceText_f71sibe",
            'div[class*="price"]',
            'span[class*="price"]',
            'div[class*="odds"]',
        ]

    def setup_driver(self) -> bool:
        """Initialize Chrome WebDriver with headless configuration."""
        try:
            service = ChromeService(ChromeDriverManager().install())
            options = webdriver.ChromeOptions()
            options.add_argument("--ignore-certificate-errors")
            options.add_argument("--incognito")
            options.add_argument("--headless")
            options.add_argument("--no-sandbox")
            options.add_argument("--disable-dev-shm-usage")
            options.add_argument("--disable-gpu")
            self.driver = webdriver.Chrome(service=service, options=options)
            self.driver.implicitly_wait(self.timeout)
        except Exception:
            logger.exception("Failed to setup driver")
            return False
        else:
            logger.info("Chrome driver setup successful")
            return True

    def load_page_with_retry(self) -> BeautifulSoup | None:
        """Load the market page with automatic retry on failure."""
        for attempt in range(self.retry_attempts):
            try:
                logger.info("Attempting to load next PM page (attempt %d/%d)", attempt + 1, self.retry_attempts)
                if self.driver is None:
                    raise RuntimeError("Driver not initialized")

                self.driver.get(self.market_url)
                wait = WebDriverWait(self.driver, self.timeout)
                wait.until(expected_conditions.presence_of_element_located((By.TAG_NAME, "body")))
                time.sleep(2)

                # Check if we were redirected away from the market page
                current_url = self.driver.current_url
                if MARKET_URL_FRAGMENT not in current_url.lower():
                    raise MarketUnavailableError(f"Market not currently available (redirected to {current_url})")

                soup = BeautifulSoup(self.driver.page_source, "lxml")

            except (WebDriverException, TimeoutException) as e:
                logger.warning("Attempt %d failed: %s", attempt + 1, e)
                if attempt < self.retry_attempts - 1:
                    time.sleep(self.retry_delay)
                else:
                    logger.exception("All attempts to load next PM page failed")
                    return None
            else:
                logger.info("Next PM page loaded successfully")
                return soup

        return None

    def find_element_with_fallbacks(
        self,
        soup: BeautifulSoup | Tag,
        selectors: list[str],
        context: str = "",
    ) -> Tag | list[Tag] | None:
        """Try multiple CSS selectors in order until one finds elements."""
        for selector in selectors:
            try:
                if selector.startswith("div["):
                    css_elements = soup.select(selector)
                    if css_elements:
                        logger.info("Found %s using CSS selector: %s", context, selector)
                        return css_elements[0] if len(css_elements) == 1 else css_elements
                else:
                    if "data-automation-id" in selector:
                        attr_val = selector.split('"')[1]
                        found = soup.find_all("div", {"data-automation-id": attr_val})
                    else:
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

    def extract_odds_data(self, soup: BeautifulSoup) -> dict[str, str] | None:
        """Extract betting odds data from the market page HTML."""
        try:
            content_div = self.find_element_with_fallbacks(soup, self.content_selectors, "content area")
            if not content_div:
                logger.error("Could not find main content area")
                return None

            content_for_search = content_div[0] if isinstance(content_div, list) else content_div
            outcome_containers = self.find_element_with_fallbacks(
                content_for_search,
                self.outcome_selectors,
                "outcome containers",
            )
            if not outcome_containers:
                logger.error("Could not find outcome containers")
                return None

            if not isinstance(outcome_containers, list):
                outcome_containers = [outcome_containers]

            results: dict[str, str] = {}
            for container in outcome_containers:
                try:
                    name_element = self.find_element_with_fallbacks(container, self.name_selectors, "name")
                    price_element = self.find_element_with_fallbacks(container, self.price_selectors, "price")

                    if name_element and price_element:
                        name_tag = name_element[0] if isinstance(name_element, list) else name_element
                        price_tag = price_element[0] if isinstance(price_element, list) else price_element
                        name = name_tag.get_text(strip=True)
                        price = price_tag.get_text(strip=True)

                        if name and price:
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
        """Save extracted odds data to CSV file.

        Note: the "Party" column holds candidate names for this market, but the
        column name is kept consistent with the other betting-data CSVs so the
        loaders in election.data.betting can read every file the same way.
        """
        try:
            df = pd.DataFrame([data.keys(), data.values()], index=["Party", "Odds"]).T
            df.index = pd.DatetimeIndex([pd.Timestamp.now()] * len(df))
            df.index.name = "Datetime"

            file_path = OUTPUT_CSV
            file_path.parent.mkdir(parents=True, exist_ok=True)

            file_exists = file_path.exists()
            write_header = not file_exists

            if file_exists:
                try:
                    existing_df = pd.read_csv(file_path, nrows=1)
                    if len(existing_df.columns) < MIN_CSV_COLUMNS or "Party" not in existing_df.columns:
                        write_header = True
                except Exception:
                    logger.warning("Cannot read the header of %s; writing a new one", file_path, exc_info=True)
                    write_header = True

            df.to_csv(file_path, mode="a", index=True, header=write_header)

        except Exception:
            logger.exception("Failed to save data")
            return False
        else:
            logger.info("Data saved to %s", file_path)
            return True

    def cleanup(self) -> None:
        """Clean up Chrome WebDriver resources."""
        if self.driver:
            try:
                self.driver.quit()
                logger.info("Chrome WebDriver cleaned up successfully")
            except Exception:
                logger.warning("Error during WebDriver cleanup", exc_info=True)

    def _scrape(self) -> dict[str, str]:
        """Set up the driver, load the market, extract and save the odds; raise ScrapeError on failure.

        A closed market raises MarketUnavailableError (a ScrapeError) from load_page_with_retry.
        """
        if not self.setup_driver():
            raise ScrapeError("Failed to setup Chrome driver")

        soup = self.load_page_with_retry()
        if not soup:
            raise ScrapeError("Failed to load market page content")

        odds_data = self.extract_odds_data(soup)
        if not odds_data:
            raise ScrapeError("Failed to extract odds data")

        if not self.save_data(odds_data):
            raise ScrapeError("Failed to save data")

        return odds_data

    def run(self) -> bool:
        """Execute the complete scraping workflow: scrape, email the outcome, release the WebDriver."""
        logger.info("Starting next PM scraper workflow")
        try:
            odds_data = self._scrape()
            summary = "\n".join([f"{name}: {price}" for name, price in odds_data.items()])
            send_success_notification(summary, SCRAPER_NAME)

        except Exception as e:
            logger.exception("Scraper workflow failed")
            send_error_notification(str(e), traceback.format_exc(), SCRAPER_NAME)
            return False

        else:
            logger.info("Next PM scraper completed successfully")
            return True

        finally:
            self.cleanup()


def main() -> int:
    """Log to automated/next-pm-scraper.log and the console, run the scraper, return the exit code."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
    )
    return 0 if NextPmScraper().run() else 1
