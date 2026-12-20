"""Closed-4h price/SMA and SMA/SMA crossings with separate entry configuration."""

from __future__ import annotations

from itertools import combinations
from typing import ClassVar

import numpy as np
import pandas as pd
import talib
from freqtrade.strategy import IStrategy, IntParameter

from .price_action_strategies import _four_hour, _map_completed_bars

MA_PERIODS = (48, 96, 144, 200)
CROSSINGS = tuple((f"price_ma{n}", 0, n) for n in MA_PERIODS) + tuple(
    (f"ma{fast}_ma{slow}", fast, slow) for fast, slow in combinations(MA_PERIODS, 2)
)


def crossing_events(spread: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Equality alone does not cross. A subsequent strict crossing does."""
    previous = spread.shift()
    return (spread.gt(0) & previous.le(0), spread.lt(0) & previous.ge(0))


def ma_context(bars: pd.DataFrame) -> pd.DataFrame:
    """One uninterrupted 4h segment. All rolling windows include only closed bars."""
    out = bars.copy()
    close = out.close
    atr = pd.Series(
        talib.ATR(out.high.to_numpy(float), out.low.to_numpy(float), close.to_numpy(float), timeperiod=14),
        index=out.index,
    )
    averages = {n: close.rolling(n, min_periods=n).mean() for n in MA_PERIODS}
    features = {}
    for n, average in averages.items():
        features[f"%-distance_ma{n}_4h"] = close / average - 1
        features[f"%-slope_ma{n}_4h"] = average / average.shift(6) - 1
    for name, fast, slow in CROSSINGS:
        left = averages[fast] if fast else close
        features[f"%-spread_{name}_4h"] = (left - averages[slow]) / close
    features.update({
        "%-atr_pct_4h": atr / close,
        "%-return_4h": close.pct_change(),
        "%-return_24h": close.pct_change(6),
        "%-return_7d_4h": close.pct_change(42),
        "%-body_atr_4h": (close - out.open) / atr.replace(0, np.nan),
        "%-rsi_4h": pd.Series(talib.RSI(close.to_numpy(float), timeperiod=14), index=out.index) / 100,
        "%-volume_ratio_4h": out.volume / out.volume.shift().rolling(20).mean().replace(0, np.nan),
    })
    return pd.concat([out, pd.DataFrame(features, index=out.index)], axis=1)


class MaCross4h(IStrategy):
    """crossing_id 0..3 selects price/MA48,96,144,200, 4..9 selects ascending MA pairs.

    Exits and leveraged return targets belong to the separate research simulator.
    Desktop training retains its shared direction label and manual acceptance.
    """

    INTERFACE_VERSION: int = 3
    timeframe: str = "15m"
    can_short: bool = True
    minimal_roi: ClassVar[dict[str, float]] = {"0": 0.10}
    stoploss: float = -0.10
    use_exit_signal: bool = False
    startup_candle_count: int = 3296
    btc_select_label_mode: str = "six-4h-from-signal-v1"
    btc_select_alert_trends: ClassVar[dict[str, str]] = {"B": "up", "S": "down"}
    crossing_id = IntParameter(0, len(CROSSINGS) - 1, default=0, space="buy", optimize=True)

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        out = dataframe.copy()
        out["enter_long"], out["enter_short"], out["trend"] = 0, 0, "flat"
        bars = _four_hour(out)
        if bars.empty:
            return out
        pieces = []
        name = CROSSINGS[int(self.crossing_id.value)][0]
        for _, segment in bars.groupby("segment", sort=False):
            part = ma_context(segment.reset_index(drop=True))
            spread = part[f"%-spread_{name}_4h"]
            part["sig_B"], part["sig_S"] = crossing_events(spread)
            part["state"] = np.select([spread.gt(0), spread.lt(0)], ["up", "down"], default="flat")
            pieces.append(part)
        bars = pd.concat(pieces, ignore_index=True)
        loc, valid, exact = _map_completed_bars(out, bars)
        out.iloc[np.flatnonzero(valid), out.columns.get_loc("trend")] = bars.state.to_numpy()[loc[valid]]
        for side, column in (("B", "enter_long"), ("S", "enter_short")):
            out.iloc[np.flatnonzero(exact), out.columns.get_loc(column)] = bars[f"sig_{side}"].to_numpy()[loc[exact]].astype(int)
        features = {}
        for column in bars:
            if column.startswith("%-"):
                values = np.full(len(out), np.nan)
                values[valid] = bars[column].to_numpy(float)[loc[valid]]
                features[column] = values
        return pd.concat([out, pd.DataFrame(features, index=out.index)], axis=1)

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        return dataframe

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        return dataframe
