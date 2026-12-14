"""Draw chart sets by name (`uv run run.py --help`).

Each set's charts go to charts/<FOLDER>/, which is emptied of images first.
Charts are saved without being shown unless --show is given.
"""

import argparse
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt
import mgplot as mg

from election import paths
from election.charts import election_winner, farrer, loess_trend, next_pm, previous_elections

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChartSet:
    """A chart module, by the name run.py knows it."""

    name: str
    title: str
    folder: str
    run: Callable[[bool], None]


CHART_SETS = {
    s.name: s
    for s in (
        ChartSet("winner", election_winner.TITLE, election_winner.FOLDER, election_winner.run),
        ChartSet("next-pm", next_pm.TITLE, next_pm.FOLDER, next_pm.run),
        ChartSet("loess", loess_trend.TITLE, loess_trend.FOLDER, loess_trend.run),
        ChartSet("history", previous_elections.TITLE, previous_elections.FOLDER, previous_elections.run),
        ChartSet("farrer", farrer.TITLE, farrer.FOLDER, farrer.run),
    )
}
ARCHIVED = frozenset({"farrer"})  # left out of --all: the market has closed


def draw(chart_set: ChartSet, show: bool) -> bool:
    """Empty the set's chart folder and draw its charts; return False if it failed."""
    folder = paths.CHARTS / chart_set.folder
    folder.mkdir(parents=True, exist_ok=True)
    mg.set_chart_dir(str(folder))
    mg.clear_chart_dir()
    print(f"--- {chart_set.name}: {chart_set.title} -> {folder}")
    try:
        chart_set.run(show)
    except Exception:
        logger.exception("Chart set %s failed", chart_set.name)
        return False
    finally:
        plt.close("all")
    print(f"    {len(list(folder.glob('*.png')))} charts")
    return True


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, draw the chosen chart sets, return the exit code."""
    parser = argparse.ArgumentParser(prog="run.py", description=__doc__)
    parser.add_argument("sets", nargs="*", metavar="SET", help=f"chart sets to draw: {', '.join(CHART_SETS)}")
    parser.add_argument("--all", action="store_true", help=f"every set except {', '.join(sorted(ARCHIVED))}")
    parser.add_argument("--list", action="store_true", help="list the chart sets and exit")
    parser.add_argument("--show", action="store_true", help="show each chart as well as saving it")
    args = parser.parse_args(argv)
    unknown = [s for s in args.sets if s not in CHART_SETS]
    if unknown:
        parser.error(f"unknown chart set(s) {', '.join(unknown)}; choose from {', '.join(CHART_SETS)}")

    if args.list or not (args.sets or args.all):
        for s in CHART_SETS.values():
            note = " (archived; not in --all)" if s.name in ARCHIVED else ""
            print(f"{s.name:8} {s.title} -> charts/{s.folder}/{note}")
        return 0

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    show = bool(args.show)
    if not show:
        mpl.use("Agg")  # save only: no windows

    names = [n for n in CHART_SETS if n not in ARCHIVED] if args.all else list(dict.fromkeys(args.sets))
    failed = [n for n in names if not draw(CHART_SETS[n], show)]
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        return 1
    return 0
