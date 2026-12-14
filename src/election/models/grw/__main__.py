"""Command line for the GRW models: python -m election.models.grw [options].

Examples:
    python -m election.models.grw                      # both series; each fit charted as soon as it is fitted
    python -m election.models.grw --series vi          # voting intention only
    python -m election.models.grw --analyse-only       # redraw the charts from saved traces
    python -m election.models.grw --estimate-only --only "Primary vote ONP"
    python -m election.models.grw --draws 500 --tune 300 --seed 1   # a quick test run

"""

import argparse
import logging
import sys
from dataclasses import replace

import matplotlib as mpl

from election.models.grw import attitudinal, voting_intention

SERIES = {"vi": voting_intention, "attitudinal": attitudinal}


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m election.models.grw", description="Fit the GRW poll models and draw their charts."
    )
    parser.add_argument("--series", choices=[*SERIES, "all"], default="all", help="which series (default: all)")
    step = parser.add_mutually_exclusive_group()
    step.add_argument("--estimate-only", action="store_true", help="sample and save the traces; no charts")
    step.add_argument("--analyse-only", action="store_true", help="draw the charts from the saved traces")
    parser.add_argument("--only", help="estimate only the fits whose title contains this text (case ignored)")
    parser.add_argument("--draws", type=int, help="draws per chain (default 5000)")
    parser.add_argument("--tune", type=int, help="tuning steps per chain (default 1000)")
    parser.add_argument("--seed", type=int, help="random seed, for a reproducible run (default: random)")
    parser.add_argument("--no-progress", action="store_true", help="hide the sampler progress bar")
    parser.add_argument("--show", action="store_true", help="also display each chart")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the requested steps; return the process exit code."""
    args = build_parser().parse_args(argv)
    if args.only and args.analyse_only:
        build_parser().error("--only applies to estimation, not to --analyse-only")
    if args.only and args.series == "all":
        build_parser().error("--only needs --series")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if not args.show:
        mpl.use("Agg")

    chosen = SERIES.values() if args.series == "all" else [SERIES[args.series]]
    for module in chosen:
        if args.analyse_only:
            module.analyse(show=args.show)
            continue
        overrides = {
            k: v for k, v in {"draws": args.draws, "tune": args.tune, "seed": args.seed}.items() if v is not None
        }
        sampler = replace(module.SAMPLER, progressbar=not args.no_progress, **overrides)
        if args.estimate_only:
            module.estimate(sampler, only=args.only)
        elif args.only:
            # the combined charts need every fit: re-estimate the chosen ones, redraw all from disk
            module.estimate(sampler, only=args.only)
            module.analyse(show=args.show)
        else:
            module.run(sampler, show=args.show)  # chart each fit as soon as it is fitted
    return 0


if __name__ == "__main__":
    sys.exit(main())
