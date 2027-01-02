"""The random levels at which a printed formula is compared with the block's equation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from equilibria.equations.named import DescribingModel
from equilibria.family.recorder import RecordingModel


def random_levels(
    model: Any, never_zero: tuple[str, ...] = (), never_one: tuple[str, ...] = ()
) -> tuple[RecordingModel, DescribingModel]:
    """The model with random numbers, for the block's own equation (plain numbers) and for
    the formula (numbers with a name). ``model`` is not changed.

    The variables are the benchmark times 0.5 to 1.5 and the parameters times 0.5 to 1, so
    an absent flow stays absent. A name of ``never_zero`` that is 0 in the data gets a
    number, because at 0 the formula would hide a mistake. So does a name of ``never_one``
    that is 1, as two scales equal to 1 would look the same."""
    rng = np.random.default_rng(0)
    plain = RecordingModel.from_model(model)
    params = {}
    for n, (domains, value, mutable) in plain._params.items():
        if n in plain._vars:  # the solver sees the variable, which is written last
            continue
        value = np.asarray(value, float)
        # a share stays between 0 and 1, and a share of 0 or 1 stays: its nest has one input
        lower = value * rng.uniform(0.5, 1.0, value.shape)
        if n in never_zero:
            lower = np.where(value == 0.0, rng.uniform(0.2, 0.9, value.shape), lower)
        stays = (value == 1.0) & (n not in never_one)
        params[n] = (domains, np.where(stays, value, lower), mutable)
    levels = {}
    for n, (domains, value) in plain._vars.items():
        value = np.asarray(value, float)
        if n in never_zero:
            value = np.where(value == 0.0, 1.0, value)
        levels[n] = (domains, value * rng.uniform(0.5, 1.5, value.shape))
    named = DescribingModel(
        plain._sets, {n: (d, v) for n, (d, v, _) in params.items()}, levels
    )
    return RecordingModel(plain._sets, params, levels), named


def gap(left: float, right: float, truth: float) -> float:
    """How far ``left - right`` is from ``truth``, relative to the larger side, or absolute
    if both are below 1."""
    d = abs(left - right - truth) / max(1.0, abs(left), abs(right))
    return d if math.isfinite(d) else math.inf
