# Election-2028

Polling and betting analysis for the next Australian Federal Election, which must be held before the middle of 2028.

## Overview

- **Betting odds** from Sportsbet: the election-winner and next-prime-minister markets, captured daily
- **Polling data** from Wikipedia: voting intention and attitudinal (preferred PM, leader satisfaction), checked three times a day
- **Analysis**: implied probabilities from betting odds, LOESS poll trends, and a Bayesian Gaussian-random-walk poll aggregation with pollster house effects (PyMC)
- **Context**: federal election results from 1946 to 2025
- Email notifications for new polls and scraper failures

## Directory Structure

```
Election-2028/
├── src/election/        # the package
│   ├── collect/         # data capture (Sportsbet, Wikipedia, poll check, email)
│   ├── data/            # loaders for the captured and historic data
│   ├── analysis/        # pure calculations (probabilities, LOESS, voting blocs)
│   ├── charts/          # chart sets drawn by run.py
│   └── models/grw/      # Bayesian GRW poll aggregation
├── run.py               # draw the chart sets
├── lint.sh              # ruff + mypy
├── automated/           # scheduled-job wrappers, .env, logs
├── betting-data/        # captured betting odds (CSV)
├── poll-data/           # dated polling snapshots (CSV)
├── historic-data/       # election results and preference flows
├── charts/              # generated charts (gitignored)
├── model_outputs/       # saved model traces (gitignored)
└── archive/             # retired code, kept for reference (gitignored)
```

## Requirements

- Python >= 3.15
- [uv](https://github.com/astral-sh/uv)
- Chrome (Selenium drives it to scrape Sportsbet)

## Setup

```bash
git clone <repository-url>
cd Election-2028
uv sync
./test-mgplot.sh                              # install the local mgplot plotting library

cp automated/.env.example automated/.env      # email settings for notifications (optional)
```

## Usage

### Data capture

```bash
uv run python -m election.collect winner      # Sportsbet election-winner odds
uv run python -m election.collect next-pm     # Sportsbet next-PM odds
uv run python -m election.collect polls       # scrape the Wikipedia polling tables
uv run python -m election.collect poll-check  # check for new polls; save and email any found
```

### Charts

```bash
uv run run.py --list            # the chart sets: winner, next-pm, loess, history, farrer
uv run run.py winner loess      # draw some
uv run run.py --all             # draw every active set
```

### Bayesian poll aggregation

```bash
uv run python -m election.models.grw                  # estimate, then chart, both series
uv run python -m election.models.grw --series vi      # voting intention only (or: attitudinal)
uv run python -m election.models.grw --analyse-only   # redraw the charts from saved traces
uv run python -m election.models.grw --help           # all options
```

Estimation samples 5000 draws × 4 chains per fit, so it takes a while. Each fit's trace is saved under `model_outputs/grw/`, so the charts can be redrawn without sampling again.

### Code quality

```bash
./lint.sh                       # ruff format, ruff check --fix, mypy strict on src/ and run.py
```

## Scheduled Jobs

launchd jobs (`~/Library/LaunchAgents/com.bryanpalmer.*.plist`) run the wrappers in `automated/`:

| Wrapper | Time | Purpose |
|---|---|---|
| `betting-market-check.sh` | 06:32 daily | capture election-winner odds; commit and push the CSV |
| `next-pm-check.sh` | 06:42 daily | capture next-PM odds; commit and push the CSV |
| `poll-check.sh` | 06:58, 12:58, 18:58 | check Wikipedia for new polls |

## Data Formats

### Betting data
```csv
Datetime,Party,Odds
2025-05-07 16:22:45,Labor,1.33
2025-05-07 16:22:45,Coalition,3.35
```

### Polling data (voting intention)
```csv
Date,Brand,Sample size,Primary vote ALP,Primary vote L/NP,2PP vote ALP,...
```

### Polling data (preferred PM)
```csv
Date,Brand,Sample size,Preferred prime minister Albanese,Preferred prime minister Taylor,...
```

## Key Dependencies

- **Data science**: pandas, numpy, scipy, matplotlib, statsmodels, xarray
- **Web scraping**: selenium, beautifulsoup4, lxml, webdriver_manager, requests
- **Bayesian**: pymc, pytensor, arviz, jax, numpyro, netCDF4
- **Own libraries**: mgplot (charts), readabs
- **Utilities**: python-decouple

## License

Private project - all rights reserved.
