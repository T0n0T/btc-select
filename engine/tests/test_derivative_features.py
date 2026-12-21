"""Causal alignment and quality semantics for offline derivative features."""

import numpy as np
import pandas as pd
import pytest

from btc_select.derivative_features import build_factor_table


def ohlcv(days=4):
    date = pd.date_range("2026-01-01", periods=days * 96, freq="15min", tz="UTC")
    close = 100 + np.arange(len(date)) * 0.02
    return pd.DataFrame({
        "date": date, "open": close - 0.01, "high": close + 0.2,
        "low": close - 0.2, "close": close, "volume": 10 + np.arange(len(date)) % 7,
    })


def oi_observations(times, values, delay="15min", quality=None):
    times = pd.DatetimeIndex(times)
    result = pd.DataFrame({
        "observation_time": times, "available_time": times + pd.Timedelta(delay),
        "oi_btc": values,
    })
    if quality is not None:
        result["quality_status"] = quality
    return result


def taker_observations(times, buy=None, sell=None, delay="15min", quality=None):
    times = pd.DatetimeIndex(times)
    size = len(times)
    result = pd.DataFrame({
        "observation_time": times, "available_time": times + pd.Timedelta(delay),
        "taker_buy_btc": buy if buy is not None else np.full(size, 60.0),
        "taker_sell_btc": sell if sell is not None else np.full(size, 40.0),
    })
    if quality is not None:
        result["quality_status"] = quality
    return result


def test_oi_respects_first_availability_and_uses_latest_usable_observation():
    frame = ohlcv(1)
    closes = pd.date_range("2026-01-01T04:00Z", periods=4, freq="4h")
    oi = oi_observations(closes, [100, 110, 121, 133.1])
    result = build_factor_table(frame, oi=oi, oi_interval="4h", oi_max_age="8h")

    assert result.loc[0, "decision_time"] == pd.Timestamp("2026-01-01T04:00Z")
    assert pd.isna(result.loc[0, "oi_btc"])
    assert result.loc[1, "oi_btc"] == pytest.approx(100)
    assert result.loc[2, "oi_btc"] == pytest.approx(110)
    assert result.loc[2, "oi_change_4h"] == pytest.approx(0.10)


def test_daily_oi_supports_24h_and_30d_rank_but_never_invents_4h_change():
    frame = ohlcv(40)
    closes = pd.date_range("2026-01-02T16:00Z", periods=40, freq="1D")
    oi = oi_observations(closes, np.linspace(100, 139, len(closes)), delay="1h")
    result = build_factor_table(
        frame, oi=oi, oi_interval="1D", oi_max_age="30h", percentile_min_observations=20,
    )
    late = result.iloc[-1]
    assert pd.isna(late.oi_change_4h)
    assert np.isfinite(late.oi_change_24h)
    assert np.isfinite(late.oi_percentile_30d)


def test_taker_windows_require_complete_source_supported_buckets():
    frame = ohlcv(3)
    closes = pd.date_range("2026-01-01T04:00Z", periods=18, freq="4h")
    taker = taker_observations(closes)
    result = build_factor_table(frame, taker=taker, taker_interval="4h", taker_max_age="8h")
    assert result.loc[7, "taker_4h_status"] == "ok"
    assert result.loc[7, "taker_imbalance_4h"] == pytest.approx(0.2)
    assert result.loc[7, "taker_24h_status"] == "ok"
    assert result.loc[7, "taker_cvd_change_btc_24h"] == pytest.approx(120)
    assert result.loc[7, "price_taker_disagreement_24h"] == 0

    daily = taker_observations(pd.date_range("2026-01-01T00:00Z", periods=3, freq="1D"))
    daily_result = build_factor_table(frame, taker=daily, taker_interval="1D", taker_max_age="30h")
    assert daily_result.taker_imbalance_4h.isna().all()
    assert daily_result.taker_4h_status.eq("insufficient_or_invalid_window").all()


def test_late_observation_does_not_rewrite_decisions_before_publication():
    frame = ohlcv(1)
    closes = pd.date_range("2026-01-01T04:00Z", periods=4, freq="4h")
    taker = taker_observations(closes, delay="30min")
    before = build_factor_table(frame, taker=taker, taker_interval="4h", taker_max_age="8h")
    taker.loc[2, "taker_buy_btc"] = 10_000
    after = build_factor_table(frame, taker=taker, taker_interval="4h", taker_max_age="8h")
    assert np.isfinite(before.loc[2, "taker_imbalance_4h"])
    assert before.loc[2, "taker_imbalance_4h"] == after.loc[2, "taker_imbalance_4h"]


def test_zero_padding_and_explicit_bad_quality_never_become_flow_or_oi_values():
    frame = ohlcv(2)
    times = pd.date_range("2026-01-01T04:00Z", periods=12, freq="4h")
    oi = oi_observations(times, [100] * 10 + [0, 100])
    taker = taker_observations(times, quality=["ok"] * 10 + ["late", "ok"])
    result = build_factor_table(frame, oi=oi, taker=taker, oi_interval="4h", taker_interval="4h")
    assert result.iloc[-1].oi_status == "zero_padded"
    assert pd.isna(result.iloc[-1].oi_btc)
    assert result.iloc[-1].taker_status == "late"
    assert pd.isna(result.iloc[-1].taker_imbalance_4h)


def test_ohlcv_is_backward_only_and_proxy_is_distinct_from_real_flow():
    frame = ohlcv(60)
    changed = frame.copy()
    changed.loc[16 * 50:, ["open", "high", "low", "close"]] += 500
    first = build_factor_table(frame)
    second = build_factor_table(changed)
    pd.testing.assert_frame_equal(first.iloc[:50], second.iloc[:50])
    assert "ohlcv_signed_volume_proxy_24h" in first
    assert "taker_imbalance_24h" in first and first.taker_status.eq("absent").all()


def test_duplicate_and_before_close_availability_are_rejected():
    frame = ohlcv(2)
    times = pd.date_range("2026-01-01T04:00Z", periods=2, freq="4h")
    duplicate = oi_observations(times, [100, 101])
    duplicate.loc[1, "observation_time"] = duplicate.loc[0, "observation_time"]
    with pytest.raises(ValueError, match="duplicate"):
        build_factor_table(frame, oi=duplicate)

    invalid = oi_observations(times, [100, 101])
    invalid.loc[1, "available_time"] = invalid.loc[1, "observation_time"] - pd.Timedelta(minutes=1)
    with pytest.raises(ValueError, match="before its observation"):
        build_factor_table(frame, oi=invalid)


def test_incomplete_ohlcv_4h_bucket_is_rejected():
    with pytest.raises(ValueError, match="complete uninterrupted"):
        build_factor_table(ohlcv(2).iloc[:-1])
