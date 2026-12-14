"""Sampler and model settings shared by the GRW series."""

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from election.models.grw.model import Constraint, Likelihood


@dataclass(frozen=True)
class SamplerSettings:
    """How to sample each fit (numpyro NUTS)."""

    draws: int = 5000
    tune: int = 1000
    cores: int = 4  # also the number of chains
    target_accept: float = 0.80
    max_tree_depth: int = 13
    seed: int | None = None  # None: a fresh random seed each run
    progressbar: bool = True

    def as_dict(self) -> dict[str, object]:
        """Return the settings as a plain dict, for the run manifest."""
        return asdict(self)


@dataclass(frozen=True)
class ModelSettings:
    """How to model each column of a series."""

    innovation: float  # SD of the daily random-walk step (pp)
    likelihood: Likelihood = "StudentT"  # StudentT for robustness to outlying polls
    constraint: Constraint = "zero_median"  # see model.house_effects_model
    min_polls: int = 5  # zero_sum only: pollsters with fewer polls are excluded from the sum
    era_break: str | None = None  # zero_median only: house-effect break date
    min_fit_polls: int = 0  # skip a fit with fewer polls than this

    def as_dict(self) -> dict[str, object]:
        """Return the settings as a plain dict, for the run manifest."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> ModelSettings:
        """Rebuild settings from a manifest dict, checking each field's type."""
        innovation, likelihood, constraint = raw["innovation"], raw["likelihood"], raw["constraint"]
        min_polls, era_break, min_fit_polls = raw["min_polls"], raw["era_break"], raw["min_fit_polls"]
        if not isinstance(innovation, (int, float)) or not isinstance(min_polls, int):
            raise TypeError(f"Bad numeric model settings in manifest: {raw}")
        if not isinstance(min_fit_polls, int) or not (era_break is None or isinstance(era_break, str)):
            raise TypeError(f"Bad model settings in manifest: {raw}")
        if likelihood not in {"Normal", "StudentT"}:
            raise ValueError(f"Unknown likelihood in manifest: {likelihood}")
        if constraint not in {"zero_median", "zero_sum", "none"}:
            raise ValueError(f"Unknown constraint in manifest: {constraint}")
        return cls(
            innovation=float(innovation),
            likelihood="Normal" if likelihood == "Normal" else "StudentT",
            constraint="zero_median"
            if constraint == "zero_median"
            else "zero_sum"
            if constraint == "zero_sum"
            else "none",
            min_polls=min_polls,
            era_break=era_break,
            min_fit_polls=min_fit_polls,
        )
