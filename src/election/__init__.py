"""Polling and betting analysis for the 2028 Australian federal election.

Two halves that meet only at the CSV files on disk:
- `election.collect` fetches from the web and writes betting-data/ and poll-data/;
- `election.data`, `election.analysis`, `election.models` and `election.charts`
  read those files and never touch the network.
Neither half imports the other. Both may import `paths`, `constants` and `checks`.
"""
