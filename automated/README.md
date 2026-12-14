# automated/

The scheduled data-capture jobs. Each shell wrapper activates the project's `.venv` and runs one job of the `election.collect` package. The Python code lives in `src/election/collect/`; nothing here is Python.

## Contents

| File | Purpose |
|---|---|
| `betting-market-check.sh` | `python -m election.collect winner`; on success, commits and pushes `betting-data/sportsbet-2028-election-winner.csv` |
| `next-pm-check.sh` | `python -m election.collect next-pm`; on success, commits and pushes `betting-data/sportsbet-2028-next-pm.csv` |
| `poll-check.sh` | `python -m election.collect poll-check`: checks Wikipedia for new polls, saves and emails any found |
| `.env` / `.env.example` | email and scraper settings (see below) |
| `voting_intention_corrections.csv` | hand corrections applied to scraped voting-intention polls |
| `*.log` | job output |

## Schedule

The jobs run under launchd, from `~/Library/LaunchAgents/com.bryanpalmer.{betting-market-check,next-pm-check,poll-check}.plist`:

| Job | Time |
|---|---|
| betting-market-check | 06:32 daily |
| next-pm-check | 06:42 daily |
| poll-check | 06:58, 12:58, 18:58 |

## Settings (`.env`)

```bash
cp .env.example .env
```

| Key | Default | Use |
|---|---|---|
| `SMTP_SERVER` | `smtp.gmail.com` | outgoing mail server |
| `SMTP_PORT` | `587` | |
| `SENDER_EMAIL` | | notifications are skipped if unset |
| `SENDER_PASSWORD` | | for Gmail, an app password (needs 2-factor auth; https://myaccount.google.com/apppasswords) |
| `RECIPIENT_EMAIL` | | |
| `SCRAPER_RETRY_ATTEMPTS` | `3` | Sportsbet page-load attempts |
| `SCRAPER_RETRY_DELAY` | `5.0` | seconds between attempts |

## Running a job by hand

From anywhere in the project:

```bash
uv run python -m election.collect winner      # or: next-pm, polls, poll-check
```

## Troubleshooting

If a Sportsbet scrape fails repeatedly:

1. Check the market page by hand: the layout or the market URL may have changed.
2. Update the selectors in `src/election/collect/sportsbet_winner.py` or `sportsbet_next_pm.py`.
3. Check the Chrome / ChromeDriver versions.

If the Wikipedia scrape breaks, the page structure has usually changed. The fix-ups are in `src/election/collect/wikipedia.py`.
