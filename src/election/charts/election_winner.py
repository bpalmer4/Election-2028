"""Sportsbet odds and probabilities on which party wins the next federal election."""

from typing import TYPE_CHECKING

import mgplot as mg

from election.analysis.odds import to_probabilities
from election.charts.common import BETTING_LFOOTER, PROBABILITY_LFOOTER, enough_for_time_series
from election.constants import RFOOTER
from election.data.betting import load_winner_odds

if TYPE_CHECKING:
    import pandas as pd

FOLDER = "election-winner"
TITLE = "Election winner betting"

ANY_OTHER = "Any Other Result"


def plot_party_odds(odds: pd.DataFrame, show: bool) -> None:
    """Plot the odds for each party: once with every outcome, once without Any Other Result."""
    if not enough_for_time_series(odds, "party odds"):
        return
    for run in range(2):
        mg.multi_start(
            odds,
            function=mg.line_plot_finalise,
            starts=(0,),
            color=mg.colorise_list(odds.columns),
            title="Odds to win the next Australian Federal election",
            xlabel=None,
            ylabel="Decimal Odds ($)",
            legend=True,
            width=3,
            annotate=True,
            rounding=2,
            dropna=False,
            lfooter=BETTING_LFOOTER,
            rfooter=RFOOTER,
            tag=str(run),
            show=show,
        )
        if ANY_OTHER in odds.columns:
            odds = odds.drop(columns=[ANY_OTHER])


def plot_probabilities(probs: pd.DataFrame, show: bool) -> None:
    """Plot the adjusted probability of each party winning the next election."""
    if not enough_for_time_series(probs, "probabilities"):
        return
    mg.multi_start(
        probs,
        function=mg.line_plot_finalise,
        starts=(0,),
        color=mg.colorise_list(probs.columns),
        title="Probability to win the next Australian Federal election",
        xlabel=None,
        ylabel="Probability (%)",
        legend=True,
        width=3,
        annotate=True,
        rounding=1,
        dropna=False,
        lfooter=PROBABILITY_LFOOTER,
        rfooter=RFOOTER,
        show=show,
    )


def run(show: bool = False) -> None:
    """Draw the election-winner charts."""
    odds = load_winner_odds()
    probs = to_probabilities(odds)
    observed = probs.dropna(how="all")
    if not observed.empty:
        latest = observed.iloc[-1].dropna().round(1).sort_values(ascending=False)
        print(f"Latest win probabilities ({observed.index[-1]}): {latest.to_dict()}")
    plot_party_odds(odds, show)
    plot_probabilities(probs, show)
