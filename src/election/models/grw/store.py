"""Save and load fitted traces, and the manifest recording how each was made.

Layout: model_outputs/grw/<series>/manifest.json and <slug>.nc (one per fit).
The manifest records, per fit, the poll file it was fitted to and the model
settings, so analysis can rebuild the exact model inputs.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Final

import xarray as xr

from election import paths

if TYPE_CHECKING:
    from pathlib import Path

ENGINE: Final = "netcdf4"
MANIFEST = "manifest.json"


@dataclass(frozen=True)
class FitRecord:
    """How one fit was made."""

    slug: str
    title: str
    column: str
    source: str  # poll-data file name
    estimated: str  # ISO timestamp
    model: dict[str, object]
    sampler: dict[str, object]


def series_dir(series: str) -> Path:
    """Return the folder holding a series' traces and manifest."""
    return paths.MODEL_OUTPUTS / "grw" / series


def read_manifest(series: str) -> dict[str, FitRecord]:
    """Return the fit records for a series, by slug (empty if never estimated)."""
    path = series_dir(series) / MANIFEST
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise TypeError(f"{path} does not hold a JSON object")
    return {slug: FitRecord(**rec) for slug, rec in raw.items()}


def write_manifest(series: str, records: dict[str, FitRecord]) -> None:
    """Write the fit records for a series."""
    folder = series_dir(series)
    folder.mkdir(parents=True, exist_ok=True)
    payload = {slug: rec.__dict__ for slug, rec in sorted(records.items())}
    (folder / MANIFEST).write_text(json.dumps(payload, indent=2) + "\n")


def save_trace(series: str, slug: str, trace: xr.DataTree) -> Path:
    """Save one fit's trace; return its path."""
    folder = series_dir(series)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{slug}.nc"
    trace.to_netcdf(path, engine=ENGINE)
    return path


def load_trace(series: str, slug: str) -> xr.DataTree:
    """Load one fit's trace fully into memory (the file is closed afterwards)."""
    path = series_dir(series) / f"{slug}.nc"
    if not path.exists():
        raise FileNotFoundError(f"No saved trace {path}: run the estimate step first")
    with xr.open_datatree(path, engine=ENGINE) as tree:
        return tree.load()


def now() -> str:
    """Return the current local time as an ISO string, for the manifest."""
    return datetime.now().astimezone().isoformat(timespec="seconds")
