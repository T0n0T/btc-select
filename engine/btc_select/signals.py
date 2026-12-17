"""Outcome labels, direction gates and alert-level evaluation shared by replay and live use."""

from math import sqrt

import numpy as np
import pandas as pd

from .candles import STEP

TIERS = (60, 65, 70, 75, 80)
DIRECTIONS = {"B": "down", "S": "up"}
LABEL_VERSION = "six-4h-from-signal-v1"


def with_labels(analyzed: pd.DataFrame) -> pd.DataFrame:
    """A row becomes observable only after 96 subsequent contiguous 15-minute closes."""
    frame = analyzed.copy()
    price = frame.close
    atr = frame.atr_4h
    continuity = frame.date.diff().ne(STEP).cumsum()
    complete = continuity.eq(continuity.shift(-96)) & atr.gt(0)
    future = pd.concat([price.shift(-k) for k in range(16, 97, 16)], axis=1)
    complete &= future.notna().all(axis=1) & price.notna()
    for side, sign in (("B", 1), ("S", -1)):
        moves = future.sub(price, axis=0) * sign
        success = moves.gt(0).sum(axis=1).ge(4) & moves.iloc[:, -1].ge(atr * 0.5)
        frame["label_" + side] = success.astype(float).where(complete)
    return frame


def metric(hits: int, total: int, tier: int) -> dict:
    low = high = rate = 0.0
    if total:
        rate = hits / total
        z = 1.959963984540054
        mid = (hits + z * z / 2) / (total + z * z)
        half = z * sqrt(total * rate * (1 - rate) + z * z / 4) / (total + z * z)
        low, high = max(0.0, mid - half), min(1.0, mid + half)
    return dict(
        hits=hits,
        total=total,
        rate=rate,
        low=low,
        high=high,
        passed=total >= 30 and rate >= tier / 100 and low >= 0.5,
    )


def first_alerts(frame: pd.DataFrame, side: str, threshold, already_sent=False) -> pd.Series:
    """Keep only the first qualified candidate in each continuous source trend."""
    trend = frame.trend.eq(DIRECTIONS[side])
    runs = (~trend).cumsum()
    score = frame["prob_" + side]
    qualified = trend & score.ge(threshold) & score.le(1)
    column = "enter_long" if side == "B" else "enter_short"
    if column in frame:
        qualified &= frame[column].eq(1)
    if already_sent:
        qualified &= runs.gt(0)
    return qualified & (qualified.groupby(runs, sort=False).cumsum() == 1)


def evaluate(scored: pd.DataFrame) -> dict:
    result = {}
    for side in DIRECTIONS:
        labels = scored["label_" + side]
        result[side] = {}
        for tier in TIERS:
            selected = first_alerts(scored, side, tier / 100)
            outcomes = labels[selected].dropna()
            result[side][str(tier)] = metric(int(outcomes.sum()), int(outcomes.size), tier)
    return result


def alert_thresholds(metrics, tiers: pd.Series, side: str) -> pd.Series:
    eligible = {tier: tier / 100 if metrics[side][str(tier)]["passed"] else np.inf for tier in TIERS}
    return tiers.map(eligible)
