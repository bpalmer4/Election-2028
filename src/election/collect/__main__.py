"""Run one data-collection job: `python -m election.collect <job>`.

The exit code is 0 on success and 1 on failure; the shell wrappers in automated/
commit the CSV only on 0.
"""

import argparse

from election.collect import poll_check, sportsbet_next_pm, sportsbet_winner, wikipedia

JOBS = {  # job name -> its main(), which returns the exit code
    "winner": sportsbet_winner.main,  # Sportsbet: winner of the next federal election
    "next-pm": sportsbet_next_pm.main,  # Sportsbet: PM after the next federal election
    "polls": wikipedia.main,  # Wikipedia: scrape and save today's polls unconditionally
    "poll-check": poll_check.main,  # Wikipedia: save and email only if polls were added
}


def main() -> int:
    """Parse the job name and run it."""
    parser = argparse.ArgumentParser(prog="python -m election.collect", description=__doc__)
    parser.add_argument("job", choices=sorted(JOBS), help="the collection job to run")
    args = parser.parse_args()
    job = args.job
    if not isinstance(job, str):
        raise TypeError(f"job: expected a string, got {type(job).__name__}")
    return JOBS[job]()


if __name__ == "__main__":
    raise SystemExit(main())
