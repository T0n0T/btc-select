"""Policies consume only a forecast, trailing risk and inherited state."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .replay import COST, drawdown, replay

QUANTILES = (0.50, 0.75, 0.90)


@dataclass(frozen=True)
class Band:
    enter: float
    exit: float
    reverse: float

    def __post_init__(self):
        if not 0 <= self.exit < self.enter <= self.reverse or not np.isfinite(self.reverse):
            raise ValueError("Require 0 <= exit < enter <= reverse < infinity")


def hysteresis(score, band: Band, previous=0, *, memory=True) -> np.ndarray:
    if previous not in (-1, 0, 1) or not np.isfinite(score).all():
        raise ValueError("Invalid state or score")
    states = np.empty(len(score), dtype=np.int8)
    for i, value in enumerate(np.asarray(score)):
        if not memory or previous == 0:
            previous = 1 if value > band.enter else -1 if value < -band.enter else 0
        elif previous * value < -band.reverse:
            previous = -previous
        elif previous * value < band.exit:
            previous = 0
        states[i] = previous
    return states


def select_band(score: np.ndarray, market: pd.Series) -> tuple[Band, list[dict]]:
    """Use only inner walk-forward predictions and fully settled next-open returns."""
    trials = []
    for q in QUANTILES:
        enter = max(float(np.quantile(np.abs(score), q)), 1e-12)
        band = Band(enter, 0.25 * enter, 1.5 * enter)
        path = replay(market, hysteresis(score, band))
        objective = np.log1p(path.net).sum() + 0.5 * drawdown(path.net)
        trials.append({"quantile": q, "enter": enter, "objective": objective})
    best = max(trials, key=lambda trial: trial["objective"])
    enter = best["enter"]
    return Band(enter, 0.25 * enter, 1.5 * enter), trials


def utility(expected_return, volatility, previous=0, *, penalty=5.0, cost=COST) -> np.ndarray:
    """4h gross return units only. The cost here affects choice, never the replay ledger."""
    mu, sigma = np.asarray(expected_return), np.asarray(volatility)
    if (
        previous not in (-1, 0, 1)
        or mu.shape != sigma.shape
        or mu.ndim != 1
        or (sigma < 0).any()
        or not np.isfinite([*mu, *sigma, penalty, cost]).all()
        or min(penalty, cost) < 0
    ):
        raise ValueError("Invalid single-step inputs")
    states = np.empty(len(mu), dtype=np.int8)
    for i, (mean, risk) in enumerate(zip(mu, penalty * sigma**2, strict=True)):
        # Keep the old state on ties, then prefer FLAT.
        previous = max(
            (previous, 0, 1, -1),
            key=lambda a: a * mean - cost * abs(a - previous) - risk * a**2,  # noqa: B023
        )
        states[i] = previous
    return states
