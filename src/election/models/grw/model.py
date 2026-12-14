"""The Gaussian-random-walk poll aggregation model: data preparation and the PyMC model.

The model: a daily hidden voting intention follows a Gaussian random walk; each
poll observes that day's value plus its pollster's house effect plus noise
(Normal or Student-t). Polls are zero-centred on the series mean before
fitting; analysis adds the mean back (centre_offset).
"""

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from pytensor.tensor.sort import sort
from pytensor.tensor.variable import TensorVariable

from election.checks import ensure
from election.constants import MIDDLE_DATE

type Tensor = TensorVariable[Any, Any]

Constraint = Literal["zero_median", "zero_sum", "none"]
Likelihood = Literal["Normal", "StudentT"]

ERA_LABELS = ("pre", "post")  # house-effect periods either side of era_break
MIN_POLLSTERS_PER_ERA = 2  # a per-era zero-median needs at least two houses
MIN_HOUSES = 2  # house-effect constraints need at least two pollsters
HOUSE_EFFECT_SIGMA = 5.0  # Normal prior SD (pp) for raw house effects
ERA_SHIFT_SD_PRIOR = 2.0  # HalfNormal sigma (pp) for pre->post house-effect shifts
INIT_GUESS_SIGMA = 5.0  # SD for the random walk's starting point
START_GUESS_POLLS = 10  # the starting point is guessed from this many first polls


@dataclass
class GrwInputs:
    """One column's polls, prepared for the model (from prepare_data_for_analysis).

    House effects are estimated per unit: a pollster, or with an era break a
    (pollster, era) pair. firm_list / firm_map / poll_firm_number are per unit.
    """

    column: str
    df: pd.DataFrame  # the polls used, sorted by date, with a fresh RangeIndex
    y: pd.Series
    centre_offset: float  # added to y to centre it; subtract from the fit to undo
    zero_centered_y: pd.Series
    n_polls: int
    left_anchor: tuple[pd.Period, float] | None
    right_anchor: tuple[pd.Period, float] | None
    day_zero: pd.Period
    last_day: pd.Period
    poll_date: pd.Series
    poll_day: pd.Series  # days since day_zero, per poll
    n_days: int
    he_sum_exclusions: list[str]
    he_sum_inclusions: list[str]
    firm_list: list[str]
    n_firms: int
    firm_map: dict[str, int]
    back_firm_map: dict[int, str]
    poll_firm_number: pd.Series
    poll_counts: dict[str, int] = field(default_factory=dict)  # polls per house-effect unit
    # --- set only with an era break
    era_break: pd.Timestamp | None = None
    brand_list: list[str] = field(default_factory=list)
    n_brands: int = 0
    unit_brand: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    unit_era: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))


def _check_he_constraints(box: GrwInputs) -> None:
    """Check the house-effect constraints: included pollsters first, excluded ones last."""
    for check in (box.he_sum_exclusions, box.he_sum_inclusions, box.firm_list):
        ensure(
            isinstance(check, list) and all(isinstance(e, str) for e in check),
            "House effect constraints must be lists of strings.",
        )
    ensure(len(box.he_sum_inclusions) >= MIN_HOUSES, f"Need at least {MIN_HOUSES} firm for house effects.")
    ensure(
        set(box.he_sum_inclusions) == set(box.firm_list[: len(box.he_sum_inclusions)]),
        "The house-effect-constrained pollsters should be first in the 'firm-list'.",
    )
    if box.he_sum_exclusions:
        ensure(
            set(box.he_sum_exclusions) == set(box.firm_list[-len(box.he_sum_exclusions) :]),
            "The unconstrained pollsters should be last in the 'firm-list'.",
        )


def _apply_era_break(box: GrwInputs, era_break: pd.Timestamp) -> None:
    """Re-key house effects from pollster to pollster-era units.

    Polls with a middle date before era_break are era 0 ("pre"), the rest
    era 1 ("post"). Each (pollster, era) pair with polls becomes one house
    effect unit. The unit list replaces firm_list / firm_map /
    poll_firm_number, so downstream consumers (residual checks, bar charts)
    work on units unchanged. unit_brand / unit_era let the model pool each
    pollster's post-break effect towards its pre-break one.
    """
    ensure(not box.he_sum_exclusions, "era_break does not support he_sum_exclusions.")
    df = box.df
    brand_list = box.firm_list
    poll_era = (pd.to_datetime(df[MIDDLE_DATE]) >= era_break).astype(int)
    poll_pairs = list(zip(df["Brand"].map(box.firm_map), poll_era, strict=True))
    pairs = sorted(set(poll_pairs), key=lambda p: (p[1], p[0]))
    for era, label in enumerate(ERA_LABELS):
        ensure(
            sum(1 for _, e in pairs if e == era) >= MIN_POLLSTERS_PER_ERA,
            f"era_break leaves fewer than {MIN_POLLSTERS_PER_ERA} pollsters in the {label} era.",
        )
    unit_map = {pair: i for i, pair in enumerate(pairs)}
    labels = [f"{brand_list[b]} ({ERA_LABELS[e]})" for b, e in pairs]

    box.era_break = era_break
    box.brand_list = brand_list
    box.n_brands = len(brand_list)
    box.unit_brand = np.array([b for b, _ in pairs])
    box.unit_era = np.array([e for _, e in pairs])
    box.firm_list = labels
    box.he_sum_inclusions = labels
    box.n_firms = len(labels)
    box.firm_map = {label: i for i, label in enumerate(labels)}
    box.back_firm_map = dict(enumerate(labels))
    box.poll_firm_number = pd.Series([unit_map[pair] for pair in poll_pairs], index=df.index)


def prepare_data_for_analysis(
    df: pd.DataFrame,
    column: str,
    *,
    he_sum_exclusions: list[str] | None = None,
    era_break: str | pd.Timestamp | None = None,
    tail_centred: int = 0,
    left_anchor: tuple[pd.Period, float] | None = None,
    right_anchor: tuple[pd.Period, float] | None = None,
) -> GrwInputs:
    """Prepare one column of polls for the model.

    Args:
        df: polls with MIDDLE_DATE, Brand and the column (percentage points).
        column: the series to model; rows where it is missing are dropped.
        he_sum_exclusions: pollsters left out of a zero_sum constraint.
        era_break: give each pollster separate house effects before/after this date.
        tail_centred: centre on the mean of the last n polls instead of all of them.
        left_anchor: (date, value) fixing the walk before the first poll.
        right_anchor: (date, value) fixing the walk after the last poll.

    """
    ensure(column in df.columns, "Column not found in DataFrame.")
    df = df.copy().loc[df[column].notna()]
    df = df.sort_values(MIDDLE_DATE).reset_index(drop=True)

    y = df[column]
    centre_offset = -y.iloc[-tail_centred:].mean() if tail_centred else -y.mean()
    zero_centered_y = y + centre_offset

    day_zero = pd.Period(left_anchor[0] if left_anchor is not None else df[MIDDLE_DATE].min(), freq="D")
    last_day = pd.Period(right_anchor[0] if right_anchor is not None else df[MIDDLE_DATE].max(), freq="D")
    poll_date = pd.Series([pd.Period(x, freq="D") for x in df[MIDDLE_DATE]], index=df.index)
    poll_day = pd.Series([(x - day_zero).n for x in poll_date], index=df.index)

    # anchors must be before or after the polling data
    ensure(
        (left_anchor is not None and day_zero < df[MIDDLE_DATE].min())
        or (right_anchor is not None and last_day > df[MIDDLE_DATE].max())
        or (left_anchor is None and right_anchor is None),
        "Anchors must be outside of the range of polling dates.",
    )

    # house effects: the constrained pollsters first, the excluded ones last
    brands = list(df["Brand"].unique())
    exclusions = list(he_sum_exclusions or [])
    if missing := [e for e in exclusions if e not in brands]:
        exclusions = sorted(set(exclusions) - set(missing))
    inclusions = [e for e in brands if e not in exclusions]
    firm_list = inclusions + exclusions
    ensure(len(firm_list) == len(set(firm_list)), "Remove duplicate pollsters in the firm_list.")
    ensure(len(firm_list) > len(exclusions), "Number of exclusions == number of firms.")
    firm_map = {firm: code for code, firm in enumerate(firm_list)}

    box = GrwInputs(
        column=column,
        df=df,
        y=y,
        centre_offset=centre_offset,
        zero_centered_y=zero_centered_y,
        n_polls=len(zero_centered_y),
        left_anchor=left_anchor,
        right_anchor=right_anchor,
        day_zero=day_zero,
        last_day=last_day,
        poll_date=poll_date,
        poll_day=poll_day,
        n_days=int(poll_day.max()) + 1,
        he_sum_exclusions=exclusions,
        he_sum_inclusions=inclusions,
        firm_list=firm_list,
        n_firms=len(firm_list),
        firm_map=firm_map,
        back_firm_map={v: k for k, v in firm_map.items()},
        poll_firm_number=pd.Series([firm_map[b] for b in df["Brand"]], index=df.index),
    )
    if era_break is not None:
        _apply_era_break(box, pd.Timestamp(era_break))

    box.poll_counts = {
        label: int((box.poll_firm_number == unit).sum()) for unit, label in box.back_firm_map.items()
    }
    _check_he_constraints(box)
    return box


# --- model components
def _guess_start(inputs: GrwInputs, n: int = START_GUESS_POLLS) -> float:
    """Guess a starting point for the random walk from the first n polls."""
    if n > (m := len(inputs.zero_centered_y)):
        n = m
        print(f"Caution: Input data series is only {n} observations long.")
    return float(inputs.zero_centered_y.iloc[:n].mean())


def temporal_model(inputs: GrwInputs, model: pm.Model, innovation: float | None) -> Tensor:
    """Add the hidden daily voting intention: a Gaussian random walk without drift.

    Setting the innovation through a prior (innovation=None) often gives a
    model that needs many samples to overcome poor traversal of the posterior.
    """
    with model:
        sigma: float | Tensor
        if innovation is None:
            beta_hint = {"alpha": 3, "beta": 0.5}
            print(f"innovation InverseGamma prior: {beta_hint}")
            sigma = pm.InverseGamma("innovation", **beta_hint)
        else:
            sigma = innovation
        start_dist = pm.Normal.dist(mu=_guess_start(inputs), sigma=INIT_GUESS_SIGMA)
        voting_intention: Tensor = pm.GaussianRandomWalk(
            "voting_intention",
            mu=0,
            sigma=sigma,
            init_dist=start_dist,
            steps=inputs.n_days,
        )
    return voting_intention


def _zero_median_transform(values: Tensor) -> Tensor:
    """Shift values so their median is zero (mean of the middle two for even n)."""
    n = values.shape[0]
    sorted_values = sort(values)
    mid = n // 2
    median = pt.switch(
        pt.eq(n % 2, 0),
        (sorted_values[mid - 1] + sorted_values[mid]) / 2,
        sorted_values[mid],
    )
    centred: Tensor = values - median
    return centred


def _era_house_effects(inputs: GrwInputs, model: pm.Model, constraint: Constraint) -> Tensor:
    """House effects with a structural break (see _apply_era_break).

    - pre-break effect per pollster: raw_he ~ Normal(0, HOUSE_EFFECT_SIGMA)
    - post-break effect: raw_he + era_shift_sd * era_shift_z (non-centred),
      i.e. partially pooled towards the pre-break effect. era_shift_sd is
      learned: how much pollster practice moved across the break.
    - zero median within each era, so a common shift of every pollster at the
      break is absorbed by the trend rather than by the house effects.
    Only (pollster, era) units with polls are returned, in unit order.
    """
    ensure(constraint == "zero_median", "era_break requires the zero_median constraint.")
    ensure(
        inputs.right_anchor is None and inputs.left_anchor is None,
        "era_break does not support anchored models.",
    )
    n_brands = inputs.n_brands
    with model:
        raw_he = pm.Normal("raw_he", sigma=HOUSE_EFFECT_SIGMA, shape=n_brands)
        era_shift_sd = pm.HalfNormal("era_shift_sd", sigma=ERA_SHIFT_SD_PRIOR)
        era_shift_z = pm.Normal("era_shift_z", sigma=1.0, shape=n_brands)
        # flat [pre..., post...] vector; unit k reads era*n_brands + brand
        raw_by_era = pt.concatenate([raw_he, raw_he + era_shift_sd * era_shift_z])
        unit_raw = raw_by_era[inputs.unit_era * n_brands + inputs.unit_brand]
        centred = unit_raw
        for era in range(len(ERA_LABELS)):
            idx = np.flatnonzero(inputs.unit_era == era)
            centred = pt.set_subtensor(centred[idx], _zero_median_transform(unit_raw[idx]))
        house_effects: Tensor = pm.Deterministic("house_effects", centred)
    return house_effects


def house_effects_model(inputs: GrwInputs, model: pm.Model, constraint: Constraint = "zero_median") -> Tensor:
    """Add the house effects: one per pollster (or pollster-era), constrained so the model is identified.

    Constraints: "zero_median" (median of all house effects is zero), "zero_sum"
    (included pollsters sum to zero, excluded ones free), or "none". Anchored
    models leave every house effect free.
    """
    if inputs.era_break is not None:
        return _era_house_effects(inputs, model, constraint)
    house_effects: Tensor
    with model:
        if inputs.right_anchor is not None or inputs.left_anchor is not None:
            house_effects = pm.Normal("house_effects", sigma=HOUSE_EFFECT_SIGMA, shape=inputs.n_firms)
        elif constraint == "zero_median":
            raw_he = pm.Normal("raw_he", sigma=HOUSE_EFFECT_SIGMA, shape=inputs.n_firms)
            house_effects = pm.Deterministic("house_effects", _zero_median_transform(raw_he))
        elif constraint == "zero_sum":
            if inputs.he_sum_exclusions:
                zero_sum_he = pm.ZeroSumNormal(
                    "zero_sum_he", sigma=HOUSE_EFFECT_SIGMA, shape=len(inputs.he_sum_inclusions)
                )
                unconstrained_he = pm.Normal(
                    "unconstrained_he", sigma=HOUSE_EFFECT_SIGMA, shape=len(inputs.he_sum_exclusions)
                )
                house_effects = pm.Deterministic(
                    "house_effects", var=pm.math.concatenate([zero_sum_he, unconstrained_he])
                )
            else:
                house_effects = pm.ZeroSumNormal("house_effects", sigma=HOUSE_EFFECT_SIGMA, shape=inputs.n_firms)
        else:
            house_effects = pm.Normal("house_effects", sigma=HOUSE_EFFECT_SIGMA, shape=inputs.n_firms)
    return house_effects


def core_likelihood(
    inputs: GrwInputs,
    model: pm.Model,
    voting_intention: Tensor,
    house_effects: Tensor,
    likelihood: Likelihood,
) -> None:
    """Add the observation model: each poll = that day's intention + its house effect + noise."""
    with model:
        sigma_obs_hint = {"sigma": 5}
        print(f"sigma_obs HalfNormal prior: {sigma_obs_hint}")
        sigma_obs = pm.HalfNormal("sigma_obs", **sigma_obs_hint)
        mu = voting_intention[inputs.poll_day.to_numpy()] + house_effects[inputs.poll_firm_number.to_numpy()]
        observed = inputs.zero_centered_y
        match likelihood:
            case "Normal":
                pm.Normal("observed_polls", mu=mu, sigma=sigma_obs, observed=observed)
            case "StudentT":
                nu_hint = {"alpha": 2, "beta": 0.1}
                print(f"nu Gamma prior: {nu_hint}")
                nu = pm.Gamma("nu", **nu_hint) + 1
                pm.StudentT("observed_polls", mu=mu, sigma=sigma_obs, observed=observed, nu=nu)


def grw_model(
    inputs: GrwInputs,
    innovation: float | None,
    likelihood: Likelihood = "StudentT",
    constraint: Constraint = "zero_median",
) -> pm.Model:
    """Build the PyMC model for one prepared column (see the module docstring)."""
    model = pm.Model()
    voting_intention = temporal_model(inputs, model, innovation)
    house_effects = house_effects_model(inputs, model, constraint)
    core_likelihood(inputs, model, voting_intention, house_effects, likelihood)
    return model
