"""Display-only direction from completed UTC candles. Never used for strategy eligibility."""

from dataclasses import dataclass
from math import fsum

import numpy as np
import pandas as pd

from .candles import PERIOD_MS, STEP_MS

MAX_LENGTH = 250
DEFAULT_RULE = {"mode": "strategy", "period": "4h", "fast": 24, "slow": 48, "neutralBps": 10}
CloseWindows = dict[str, tuple[int, tuple[float, ...]]]


@dataclass(frozen=True)
class ClosedBars:
    end: int
    open: tuple[float, ...]
    high: tuple[float, ...]
    low: tuple[float, ...]
    close: tuple[float, ...]
    volume: tuple[float, ...]


BarsWindows = dict[str, ClosedBars]


def validate_rule(value: dict) -> dict:
    if not isinstance(value, dict) or value.keys() != DEFAULT_RULE.keys():
        raise ValueError("行情方向设置字段不完整或包含未知选项")
    if value["mode"] not in ("strategy", "ma", "macd_engulf", "hidden") or value["period"] not in tuple(
        PERIOD_MS
    ):
        raise ValueError("请选择有效的行情方向规则和周期")
    fast, slow, band = value["fast"], value["slow"], value["neutralBps"]
    if any(type(v) is not int for v in (fast, slow, band)):
        raise ValueError("均线长度和中性区宽度须为整数")
    if not 1 <= fast < slow <= MAX_LENGTH or not 0 <= band <= 1000:
        raise ValueError("均线应满足 1 ≤ 短线 < 长线 ≤ 250，中性区宽度应在 0 至 1000 bp 之间")
    return value.copy()


def _closed_blocks(frame: pd.DataFrame, now: int) -> dict[str, tuple[int, np.ndarray]]:
    """Return the recent contiguous closed 15m blocks per UTC period.

    History.read returns sorted, UTC-aligned, unique 15m bars. Keep only the last contiguous
    run, including all constituent bars of the oldest average sample and a partial UTC day.
    """
    if frame.empty:
        return {}
    frame = frame.loc[frame.date < pd.Timestamp(now // STEP_MS * STEP_MS, unit="ms", tz="UTC")]
    recent = frame.tail((MAX_LENGTH + 1) * (PERIOD_MS["1d"] // STEP_MS))
    ends = recent.date.dt.as_unit("ms").astype("int64").to_numpy() + STEP_MS
    values = recent[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
    gaps = np.flatnonzero(np.diff(ends) != STEP_MS)
    start = int(gaps[-1]) + 1 if gaps.size else 0
    blocks: dict[str, tuple[int, np.ndarray]] = {}
    for period, duration in PERIOD_MS.items():
        end = now // duration * duration
        stop = int(ends.searchsorted(end, side="right"))
        stride = duration // STEP_MS
        count = min(MAX_LENGTH, (stop - start) // stride)
        if count > 0 and ends[stop - 1] == end:
            blocks[period] = end, values[stop - count * stride : stop].reshape(count, stride, 5)
    return blocks


def closed_windows(frame: pd.DataFrame, now: int) -> CloseWindows:
    """Cache only the recent completed closes per period, without another history read."""
    return {
        period: (end, tuple(block[:, -1, 3].tolist()))
        for period, (end, block) in _closed_blocks(frame, now).items()
    }


def closed_bars(frame: pd.DataFrame, now: int) -> BarsWindows:
    """Cache completed UTC period OHLCV for the state-machine display rule."""
    windows: BarsWindows = {}
    for period, (end, block) in _closed_blocks(frame, now).items():
        windows[period] = ClosedBars(
            end=end,
            open=tuple(block[:, 0, 0].tolist()),
            high=tuple(block[:, :, 1].max(axis=1).tolist()),
            low=tuple(block[:, :, 2].min(axis=1).tolist()),
            close=tuple(block[:, -1, 3].tolist()),
            volume=tuple(block[:, :, 4].sum(axis=1).tolist()),
        )
    return windows


def ma_direction(windows: CloseWindows, rule: dict, now: int) -> str | None:
    """Require the latest complete UTC period. Missing data has no direction."""
    period = rule["period"]
    end, values = windows.get(period, (0, ()))
    slow, fast = rule["slow"], rule["fast"]
    if end != now // PERIOD_MS[period] * PERIOD_MS[period] or len(values) < slow:
        return None
    sample = values[-slow:]
    if not all(0 < x < float("inf") for x in sample):
        return None
    short_ma = fsum(sample[-fast:]) / fast
    long_ma = fsum(sample) / slow
    band = rule["neutralBps"]
    if short_ma * 10_000 > long_ma * (10_000 + band):
        return "up"
    if short_ma * 10_000 < long_ma * (10_000 - band):
        return "down"
    return "flat"
