"""Nested time splits and continuous policy state across quarterly retraining."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from .data import BAR
from .features import HORIZONS, labels
from .policy import hysteresis, select_band, utility
from .replay import open_returns, quarters
from .training import CALIBRATION, CLASSES, predict_block

INNER = pd.Timedelta(days=60)
QUARTER = pd.offsets.QuarterBegin(startingMonth=1)
MAX_HORIZON = pd.Timedelta(hours=max(HORIZONS))


def outer_index(x: pd.DataFrame, boundary: pd.Timestamp) -> pd.DatetimeIndex:
    # Allow one year of *usable* training rows even in the earliest inner block.
    earliest = x.index[0] + pd.Timedelta(days=365) + MAX_HORIZON + CALIBRATION + 2 * INNER + BAR
    start = QUARTER.rollforward(earliest.ceil("D"))
    index = x.index[(x.index >= start) & (x.index + BAR < boundary)]
    if len(index) < 2 * (MAX_HORIZON // BAR):
        raise ValueError("Insufficient history for nested rolling validation")
    return index


def inner_blocks(start: pd.Timestamp):
    end = start - BAR
    return [
        pd.date_range(t, t + INNER, freq=BAR, inclusive="left", name="decision")
        for t in (end - 2 * INNER, end - INNER)
    ]


def decide_block(
    inner: pd.DataFrame, outer: pd.DataFrame, inner_market: pd.Series, previous: dict, hours: int | None
) -> tuple[pd.DataFrame, dict]:
    """No outer targets or execution returns are arguments to this function."""
    if not inner.index.equals(inner_market.index) or inner.index[-1] + BAR >= outer.index[0]:
        raise ValueError("Inner replay must finish before the forecast origin")
    states = pd.DataFrame(index=outer.index)
    selection = {}

    def add_band(name, column):
        band, trials = select_band(inner[column].to_numpy(), inner_market)
        selection[name] = {"thresholds": asdict(band), "trials": trials}
        states[name] = hysteresis(outer[column], band, previous.get(name, 0))
        states[f"{name}_static"] = hysteresis(outer[column], band, memory=False)

    if hours is None:
        states["Long"] = 1
        states["Flat"] = 0
        states["E0"] = np.sign(outer["%-ma24_96_atr"])
        add_band("E1", "%-ma24_96_atr")
    else:
        probs = outer[[f"p_{name}" for name in CLASSES]].to_numpy()
        # A non-unique maximum has no preferred direction.
        best = np.argmax(probs, axis=1) - 1
        states["E2"] = np.where((probs == probs.max(axis=1, keepdims=True)).sum(axis=1) == 1, best, 0)
        add_band("E3", "direction_score")
        states["E4"] = np.sign(outer.predicted_y)
        add_band("E5H", "predicted_y")
        if hours == 4:
            for name, penalty in (("E5", 5.0), ("E5_cost", 0.0)):
                states[name] = utility(
                    outer.expected_return, outer.volatility, previous.get(name, 0), penalty=penalty
                )
    return states.astype("int8"), selection


def walk_forward(
    raw,
    x,
    boundary,
    horizons=HORIZONS,
    *,
    sampling_mode="S0_full",
    sampling_events=None,
    sampling_seed=42,
):
    if sampling_mode != "S0_full":
        if sampling_events is None or not sampling_events.index.equals(x.index):
            raise ValueError("Sampling events must use the complete feature index")
    index = outer_index(x, boundary)
    folds = quarters(index)
    forecasts = {h: [] for h in horizons}
    targets = {h: labels(raw, x, h) for h in horizons}
    choices, audit, prior_states = [], [], {}
    for fold_number, quarter in enumerate(np.unique(folds)):
        outer = index[folds == quarter]
        blocks = inner_blocks(outer[0])
        inner = blocks[0].append(blocks[1])
        inner_market = open_returns(raw, inner)
        states, ma_selection = decide_block(
            x.loc[inner], x.loc[outer], inner_market, prior_states.get(None, {}), None
        )
        prior_states[None] = states.iloc[-1].to_dict()
        info = {
            "quarter": quarter,
            "start": outer[0],
            "end_exclusive": outer[-1] + BAR,
            "steps": len(outer),
            "inner_start": inner[0],
            "inner_settlement": inner[-1] + BAR,
            "ma": ma_selection,
            "models": {},
        }
        for hours, target in targets.items():
            fitted = [
                predict_block(
                    x,
                    target,
                    section,
                    sampling_mode=sampling_mode,
                    sampling_events=sampling_events,
                    sampling_seed=sampling_seed + fold_number * 10 + part_number,
                )
                for part_number, section in enumerate([*blocks, outer])
            ]
            prediction = fitted[-1][0]
            prediction["volatility"] = x.loc[outer, "%-volatility_48"]
            inner_pred = pd.concat([result[0] for result in fitted[:-1]])
            decisions, selection = decide_block(
                inner_pred, prediction, inner_market, prior_states.get(hours, {}), hours
            )
            prior_states[hours] = decisions.iloc[-1].to_dict()
            states = states.join(decisions.add_suffix(f"_{hours}h"))
            info["models"][hours] = {
                "sampling_mode": sampling_mode,
                "fits": [item[1] for item in fitted],
                "selection": selection,
            }
            # Strictly common diagnostic observations. No gaps in the tradable state path.
            valid = outer[outer + MAX_HORIZON < info["end_exclusive"]]
            forecasts[hours].append(prediction.join(target.loc[valid].add_prefix("actual_")))
        choices.append(states)
        audit.append(info)
    return pd.concat(choices), {h: pd.concat(parts) for h, parts in forecasts.items()}, audit
