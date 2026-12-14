"""Bayesian Gaussian-random-walk poll aggregation with house effects (`python -m election.models.grw`).

Two series: voting intention (primaries and 2pp) and attitudinal (preferred PM
and leader satisfaction). Estimation samples each fit and saves its trace under
model_outputs/grw/<series>/; analysis reloads the traces and draws the charts,
so charts can be redrawn without sampling again (--analyse-only).
"""
