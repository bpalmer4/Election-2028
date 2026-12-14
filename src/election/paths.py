"""Every filesystem location, anchored to the project root rather than the working directory.

The scripts this replaces found their files with paths like "../poll-data", so
they worked only when started from one particular directory.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# --- data captured by election.collect (committed)
BETTING_DATA = ROOT / "betting-data"
POLL_DATA = ROOT / "poll-data"

# --- reference data (committed, edited by hand)
HISTORIC_DATA = ROOT / "historic-data"
PREFERENCES = HISTORIC_DATA / "preferences"

# --- the scheduled-job folder: shell wrappers, .env, logs, poll corrections
AUTOMATED = ROOT / "automated"
ENV_FILE = AUTOMATED / ".env"
POLL_CORRECTIONS = AUTOMATED / "voting_intention_corrections.csv"

# --- outputs written by the chart and model runs
CHARTS = ROOT / "charts"
MODEL_OUTPUTS = ROOT / "model_outputs"
