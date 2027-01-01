"""The random levels at which a printed formula is compared with the block's equation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from equilibria.equations.named import DescribingModel
from equilibria.family.recorder import RecordingModel


def random_levels(model: Any) -> tuple[RecordingModel, DescribingModel]:
    """The model with random numbers, for the block's own equation (plain numbers) and for
    the formula (numbers with a name). ``model`` is not changed.

    The variables are the benchmark times 0.5 to 1.5 and the parameters times 0.5 to 1, so
    an absent flow stays absent."""
    rng = np.random.default_rng(0)
    plain = RecordingModel.from_model(model)
    params = {}
    for n, (domains, value, mutable) in plain._params.items():
        value = np.asarray(value, float)
        # a share stays between 0 and 1, and a share of 0 or 1 stays: its nest has one input
        lower = value * rng.uniform(0.5, 1.0, value.shape)
        params[n] = (domains, np.where(value == 1.0, value, lower), mutable)
    levels = {}
    for n, (domains, value) in plain._vars.items():
        value = np.asarray(value, float)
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
