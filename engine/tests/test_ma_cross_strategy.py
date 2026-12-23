"""Causal closed-bar contracts for the four requested 4h SMA anchors."""

import numpy as np
import pandas as pd

from btc_select.ml.experiment_config import resolve_config
from btc_select.strategies.ma_cross import CROSSINGS, crossing_events
from btc_select.strategies.loader import analyze


def fixture(n=8000):
    rng = np.random.default_rng(48)
    close = 30000 * np.exp(np.cumsum(rng.normal(0, .002, n)))
    opens = np.r_[close[0], close[:-1]]
    return pd.DataFrame(dict(
        date=pd.date_range("2022-01-01", periods=n, freq="15min", tz="UTC"),
        open=opens, close=close, high=np.maximum(opens, close) * 1.002,
        low=np.minimum(opens, close) * .998, volume=rng.uniform(10, 100, n),
    ))


def test_cross_requires_a_strict_move_and_an_observed_previous_bar():
    values = pd.Series([np.nan, 1, 0, 0, 1, 1, -1, 0, -1, np.nan, -1])
    up, down = crossing_events(values)
    assert np.flatnonzero(up).tolist() == [4]
    assert np.flatnonzero(down).tolist() == [6, 8]
    assert len(CROSSINGS) == 10 and len(set(CROSSINGS)) == 10


def test_registered_strategy_and_all_crossing_definitions_match_closed_smas():
    frame = fixture()
    candles = frame.iloc[15::16].copy()
    means = {n: candles.close.rolling(n).mean() for n in (48, 96, 144, 200)}
    for i, (_, fast, slow) in enumerate(CROSSINGS):
        result = analyze(frame, "BTC", "MaCross4h", params={"crossing_id": i}, use_czsc=False)
        spread = (means[fast] if fast else candles.close) - means[slow]
        up, down = crossing_events(spread)
        np.testing.assert_array_equal(result.loc[candles.index, "enter_long"], up.astype(int))
        np.testing.assert_array_equal(result.loc[candles.index, "enter_short"], down.astype(int))
        signals = result.enter_long.eq(1) | result.enter_short.eq(1)
        assert (result.loc[signals, "date"] + pd.Timedelta(minutes=15)).dt.floor("4h").equals(
            result.loc[signals, "date"] + pd.Timedelta(minutes=15)
        )
        assert result.alert_eligible_B.equals(result.trend.eq("up"))
        assert result.alert_eligible_S.equals(result.trend.eq("down"))
        config = resolve_config({"strategy_params": {"crossing_id": i}}, strategy="MaCross4h")
        assert config["strategy_params"]["crossing_id"] == i


def test_prefix_and_missing_candles_never_repaint_or_bridge_a_gap():
    frame = fixture()
    result = analyze(frame, "BTC", "MaCross4h", use_czsc=False)
    columns = ["trend", "enter_long", "enter_short"] + [c for c in result if c.startswith("%-")]
    prefix = analyze(frame.iloc[:6501].copy(), "BTC", "MaCross4h", use_czsc=False)
    pd.testing.assert_frame_equal(result.iloc[:6501][columns], prefix[columns])
    broken = frame.drop(index=4001).reset_index(drop=True)
    out = analyze(broken, "BTC", "MaCross4h", use_czsc=False)
    start = frame.date.iloc[4016]
    tail = analyze(broken.loc[broken.date >= start].reset_index(drop=True), "BTC", "MaCross4h", use_czsc=False)
    pd.testing.assert_frame_equal(out.loc[out.date >= start, columns].reset_index(drop=True), tail[columns])
    assert out.loc[out.date.between(frame.date.iloc[4002], start, inclusive="left"), "trend"].eq("flat").all()
