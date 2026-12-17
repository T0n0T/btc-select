"""Example compatible Freqtrade v3 strategy plugin for BTC Select.

Demonstrates:
- Standard Freqtrade IStrategy INTERFACE_VERSION = 3 with IntParameters
- Causal multi-timeframe feature computation via self.dp.get_pair_dataframe('4h')
- FreqAI-compatible %-prefixed numeric feature columns
- Custom 'trend' ('up' / 'down' / 'flat') and 'enter_long' / 'enter_short' reversal candidates
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import talib.abstract as ta
from freqtrade.strategy import IStrategy, IntParameter, merge_informative_pair
from pandas import DataFrame


class ExampleStrategy(IStrategy):
    """Causal Bollinger + RSI + 4h momentum strategy compatible with BTC Select."""

    INTERFACE_VERSION: int = 3
    timeframe: str = "15m"
    can_short: bool = True
    minimal_roi: dict[str, float] = {"0": 0.08}
    stoploss: float = -0.08
    use_exit_signal: bool = False
    startup_candle_count: int = 30

    bb_period = IntParameter(14, 30, default=20, space="buy", optimize=True)
    rsi_buy_level = IntParameter(20, 48, default=38, space="buy", optimize=True)
    rsi_sell_level = IntParameter(52, 80, default=62, space="sell", optimize=True)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        df = dataframe.copy()
        n = len(df)
        if n == 0:
            return df

        bb_p = int(self.bb_period.value)
        if n >= bb_p:
            bb = ta.BBANDS(df, timeperiod=bb_p, nbdevup=2.0, nbdevdn=2.0)
            df["bb_upper"] = bb["upperband"]
            df["bb_mid"] = bb["middleband"]
            df["bb_lower"] = bb["lowerband"]
            span = (df["bb_upper"] - df["bb_lower"]).replace(0.0, np.nan)
            df["%-ex_bb_pct"] = (df["close"] - df["bb_lower"]) / span
            df["%-ex_bb_pct"] = df["%-ex_bb_pct"].fillna(0.5).where(df["bb_upper"].notna(), np.nan)
        else:
            df["bb_upper"] = np.nan
            df["bb_mid"] = np.nan
            df["bb_lower"] = np.nan
            df["%-ex_bb_pct"] = np.nan

        if n >= 15:
            df["%-ex_rsi_15m"] = ta.RSI(df, timeperiod=14)
        else:
            df["%-ex_rsi_15m"] = np.nan

        if n >= 21:
            df["ema_9"] = ta.EMA(df, timeperiod=9)
            df["ema_21"] = ta.EMA(df, timeperiod=21)
            df["%-ex_ema_ratio"] = (df["ema_9"] - df["ema_21"]) / df["ema_21"]
        else:
            df["ema_9"] = np.nan
            df["ema_21"] = np.nan
            df["%-ex_ema_ratio"] = np.nan

        # Causal 4h background context via DataProvider (closed 4h bars only).
        inf_4h = self.dp.get_pair_dataframe(pair=metadata["pair"], timeframe="4h")
        if not inf_4h.empty and len(inf_4h) >= 15:
            inf_4h = inf_4h.copy()
            inf_4h["ex_rsi_4h"] = ta.RSI(inf_4h, timeperiod=14)
            merged = merge_informative_pair(
                df[["date", "open", "high", "low", "close", "volume"]],
                inf_4h[["date", "ex_rsi_4h"]],
                self.timeframe,
                "4h",
                ffill=True,
            )
            df["%-ex_rsi_4h"] = merged["ex_rsi_4h_4h"].to_numpy(dtype=np.float64)
        else:
            df["%-ex_rsi_4h"] = np.nan

        return df

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        df = dataframe.copy()
        n = len(df)
        if n == 0:
            df["trend"] = pd.Series(dtype=object)
            df["enter_long"] = pd.Series(dtype=np.int64)
            df["enter_short"] = pd.Series(dtype=np.int64)
            return df

        ema21 = df["ema_21"]
        ratio = df["%-ex_ema_ratio"]

        up_mask = ratio.notna() & (ratio > 0.0005) & (df["close"] > ema21)
        down_mask = ratio.notna() & (ratio < -0.0005) & (df["close"] < ema21)
        df["trend"] = np.where(up_mask, "up", np.where(down_mask, "down", "flat"))

        rsi = df["%-ex_rsi_15m"]
        bb_pct = df["%-ex_bb_pct"]

        long_mask = (
            (df["trend"] == "down")
            & rsi.notna()
            & bb_pct.notna()
            & (rsi <= float(self.rsi_buy_level.value))
            & (bb_pct <= 0.25)
            & (df["close"] > df["open"])
        )
        short_mask = (
            (df["trend"] == "up")
            & rsi.notna()
            & bb_pct.notna()
            & (rsi >= float(self.rsi_sell_level.value))
            & (bb_pct >= 0.75)
            & (df["close"] < df["open"])
        )

        df["enter_long"] = np.where(long_mask, 1, 0).astype(np.int64)
        df["enter_short"] = np.where(short_mask, 1, 0).astype(np.int64)
        return df

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe
