"""Chart sets: each module loads its data and saves its charts (run them with `run.py`).

A chart module defines FOLDER (its sub-folder of charts/), TITLE, and
run(show), which draws every chart in the set into the current mgplot chart
directory. election.runner sets and clears that directory before calling run.
"""
