"""Offline tests. All prices are synthetic and no desktop paths are used."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from btc_select_studies.trend_state.data import load_research, validate_history
from btc_select_studies.trend_state.features import features, labels
from btc_select_studies.trend_state.policy import Band, hysteresis, utility
from btc_select_studies.trend_state.replay import (
    COST,
    episodes,
    growth,
    matched,
    open_returns,
    quarters,
    replay,
    runs,
    shuffled_paths,
    turnover,
)


def history(days=60):
    rng = np.random.default_rng(102)
    dates = pd.date_range("2022-01-01", periods=days * 96, freq="15min", tz="UTC")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, len(dates))))
    opening = np.r_[100, close[:-1]]
    return pd.DataFrame(
        {
            "date": dates,
            "open": opening,
            "high": np.maximum(opening, close) + 0.1,
            "low": np.minimum(opening, close) - 0.1,
            "close": close,
            "volume": rng.uniform(1, 20, len(dates)),
        }
    )


def test_boundary_metadata_is_checked_before_loading(tmp_path):
    meta = {
        "research_start": "2022-01-01T00:00Z",
        "raw_end": "2024-01-01T00:00Z",
        "sealed_start_utc": "2023-01-03T00:00Z",
    }
    (tmp_path / "input_boundary.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="365-day"):
        load_research(tmp_path)


def test_incomplete_history_fails_closed():
    raw = history()
    with pytest.raises(ValueError, match="boundary"):
        features(raw, raw.date.iloc[-1])
    end = raw.date.iloc[-1] + pd.Timedelta(minutes=15)
    with pytest.raises(ValueError, match="Missing"):
        features(raw.drop(index=3500), end)
    with pytest.raises(ValueError, match="duplicate"):
        validate_history(pd.concat([raw, raw.tail(1)]), end)
    with pytest.raises(ValueError, match="OHLC"):
        validate_history(raw.assign(high=1), end)
    with pytest.raises(ValueError, match="206"):
        features(raw.head(96), end)


@pytest.mark.parametrize("hour", [0, 12, 20])
def test_prefix_and_disturbed_future_are_bit_identical(hour):
    raw = history()
    end = pd.Timestamp("2022-03-02", tz="UTC")
    t = pd.Timestamp("2022-02-18", tz="UTC") + pd.Timedelta(hours=hour)
    base = features(raw, end)
    assert 30 <= len(base.filter(regex="^%-").columns) <= 60
    changed = raw.copy()
    changed.loc[changed.date >= t, ["open", "close", "low", "high", "volume"]] *= 1.85
    prefix = features(raw[raw.date < t], t)
    assert prefix.index[-1] == t
    for other in (prefix, features(changed, end).loc[:t]):
        pd.testing.assert_frame_equal(base.loc[:t], other, check_exact=True)
        band = Band(0.4, 0.1, 0.6)
        np.testing.assert_array_equal(
            hysteresis(base.loc[:t, "%-ma24_96_atr"], band),
            hysteresis(other["%-ma24_96_atr"], band),
        )
    mid = t.normalize()
    assert base.loc[t, "%-ret_1_1d"] == base.loc[mid, "%-ret_1_1d"]
    assert base.loc[t, "%-ret_1h"] == pytest.approx(raw.loc[raw.date < t, "close"].pct_change(4).iloc[-1])


def test_labels_are_gross_and_strictly_timed():
    raw = history(3)
    times = pd.DatetimeIndex(raw.date.iloc[[16, 32, 48, 64, 280]])
    x = pd.DataFrame({"close": 100.0, "atr": 2.0}, index=times)
    raw.loc[[19, 35, 51, 67], "close"] = [101, 99, 102, 98]
    one = labels(raw, x, 1)
    assert one["class"].tolist()[:4] == [1, 1, 2, 0]
    np.testing.assert_allclose(one["y"][:4], [0.5, -0.5, 1, -1])
    assert (one["end"] == times + pd.Timedelta(hours=1)).all()
    for h in (4, 24, 48):
        y = labels(raw, x, h)
        assert y["class"].isna().iloc[-1]
        assert y["return"].iloc[0] == pytest.approx(raw.close.iloc[16 + 4 * h - 1] / 100 - 1)


def test_next_open_reversal_terminal_and_no_double_counting():
    idx = pd.date_range("2024-03-31 16:00", periods=5, freq="4h", tz="UTC")
    raw = pd.DataFrame({"date": idx, "open": [100, 110, 99, 90, 93], "close": 9999})
    r = open_returns(raw, idx[:-1])
    s = [1, 1, -1, -1]  # Reversal at a fold boundary.
    path = replay(r, s)
    np.testing.assert_allclose(path.gross, [0.1, -0.1, 9 / 99, -3 / 90])
    np.testing.assert_allclose(path.cost, [0.0007, 0, 0.0014, 0.0007])
    assert path.alert.tolist() == [True, False, True, False]
    expected = (1.1 - COST) * 0.9 * (1 + 9 / 99 - 2 * COST) * (1 - 3 / 90 - COST) - 1
    assert growth(path.net) == pytest.approx(expected)
    legs = episodes(path)
    assert legs.hours.tolist() == [8, 8]
    assert growth(legs.net) == pytest.approx(expected)
    fund = pd.Series([0, 0.0001, 0, 0.0002], index=r.index)
    np.testing.assert_allclose(replay(r, s, funding=fund).funding, [0, 0.0001, 0, -0.0002])
    with pytest.raises(ValueError, match="Funding"):
        replay(r, s, funding=fund[:-1])
    with pytest.raises(ValueError, match="Unavailable"):
        open_returns(raw.iloc[:-1], idx[:-1])
    with pytest.raises(ValueError, match="consecutive"):
        open_returns(raw, idx.delete(2))


def test_flat_hold_and_terminal_single_bar():
    idx = pd.date_range("2024-01-01", periods=5, freq="4h", tz="UTC")
    r = pd.Series(0.0, index=idx)
    path = replay(r, [0, -1, -1, 0, 1])
    np.testing.assert_allclose(path.cost, [0, COST, 0, COST, 2 * COST])
    assert growth(episodes(path).net) == pytest.approx(growth(path.net))
    assert episodes(replay(r, [0] * 5)).empty
    assert growth(replay(r, [1] * 5).net) == pytest.approx((1 - COST) ** 2 - 1)


def test_hysteresis_boundaries_and_model_rollover():
    band = Band(0.5, 0.2, 0.8)
    score = np.array([0.5, 0.6, 0.2, 0.3, -0.9, -0.2, -0.1, -0.6, 0.8, 0.9])
    expected = [0, 1, 1, 1, -1, -1, 0, -1, 0, 1]
    assert hysteresis(score, band).tolist() == expected
    assert hysteresis(score[3:], band, expected[2]).tolist() == expected[3:]
    assert hysteresis(-score, band).tolist() == [-v for v in expected]
    with pytest.raises(ValueError):
        Band(0.1, 0.1, 0.8)
    assert utility([COST, 0.001, -0.0002, -0.002], [0] * 4).tolist() == [0, 1, 1, -1]
    assert utility([0.001], [0.02]).tolist() == [0]


def test_e6_preserves_direction_durations_quarter_exposure_and_turnover():
    states = np.tile([0, 1, 1, -1, 0, 0, -1, -1, 1, 0, 1, -1, -1, -1, 1], 12)
    idx = pd.date_range("2024-03-18", periods=len(states), freq="4h", tz="UTC")
    q = quarters(idx)
    controls = shuffled_paths(states, q, 32, 42)
    assert (controls != states).any()
    for alt in controls:
        assert sorted(zip(*runs(alt)[1:], strict=True)) == sorted(zip(*runs(states)[1:], strict=True))
        for group in np.unique(q):
            mask = q == group
            np.testing.assert_array_equal(np.sort(alt[mask]), np.sort(states[mask]))
            assert turnover(alt)[mask].sum() == turnover(states)[mask].sum()
    path = replay(pd.Series(0.0, index=idx), states)
    assert matched(path, 32)["excess"] == pytest.approx(0)
    constant = replay(pd.Series(np.sin(np.arange(len(idx))) / 100, index=idx), np.ones(len(idx)))
    control = matched(constant)
    assert control["positive_quarters"] == 0
    assert control["mean_excess_bp"] == control["excess"] == 0


def test_learning_and_decisions_do_not_see_future_prices():
    from btc_select_studies.trend_state.training import predict_block
    from btc_select_studies.trend_state.validation import decide_block, inner_blocks

    raw = history(300)
    end = raw.date.iloc[-1] + pd.Timedelta(minutes=15)
    t = end - pd.Timedelta(days=4)
    start = t - pd.Timedelta(days=7)
    broken = raw.copy()
    broken.loc[raw.date >= t, ["open", "high", "low", "close", "volume"]] *= 1.85
    blocks = inner_blocks(start)
    results = []
    for frame, cutoff in [(raw, end), (broken, end), (raw[raw.date < t], t)]:
        x = features(frame, cutoff)
        target = labels(frame, x, 24)
        fits = [predict_block(x, target, ix) for ix in [*blocks, x.loc[start:].index]]
        for forecast, meta in fits:
            assert meta["fit"]["last_end"] < forecast.index[0] - pd.Timedelta(days=90)
            assert meta["calibration"]["last_end"] < forecast.index[0]
            assert meta["calibration"]["first"] == forecast.index[0] - pd.Timedelta(days=90)
            np.testing.assert_allclose(forecast.filter(regex="^p_").sum(axis=1), 1.0)
        inner = pd.concat([f[0] for f in fits[:2]])
        outer = fits[-1][0]
        states, choices = decide_block(inner, outer, open_returns(frame, inner.index), {}, 24)
        assert "E5" not in states and "E5H" in states
        results.append((outer.loc[:t], states.loc[:t], choices))
    for forecast, states, choices in results[1:]:
        pd.testing.assert_frame_equal(results[0][0], forecast, check_exact=True)
        pd.testing.assert_frame_equal(results[0][1], states, check_exact=True)
        assert choices == results[0][2]


def test_funding_old_position_and_missing_settlement(tmp_path):
    from btc_select_studies.trend_state.data import funding_prefix

    root = tmp_path / "archive"
    root.mkdir()
    file = root / "BTC-USDT-SWAP-fundingrates-2024-01.zip"
    index = pd.date_range("2024-01-01", periods=8, freq="4h", tz="UTC")
    data = pd.DataFrame(
        {
            "instrument_name": "BTC-USDT-SWAP",
            "funding_time": index[[0, 2, 4, 6]].as_unit("ms").asi8,
            "funding_rate": [0.02, 0.01, -0.001, 0.002],
        }
    )
    data.to_csv(file, index=False)
    # The month containing the sealed boundary cannot be opened.
    (root / "BTC-USDT-SWAP-fundingrates-2024-02.zip").write_bytes(b"forbidden")
    boundary = pd.Timestamp("2024-02-15", tz="UTC")
    rates, files = funding_prefix(tmp_path, "BTC-USDT-SWAP", index, boundary)
    assert list(files) == [file.name]
    assert rates.tolist() == [0, 0.01, 0, -0.001, 0, 0.002]
    data.drop(index=1).to_csv(file, index=False)
    with pytest.raises(ValueError, match="Missing"):
        funding_prefix(tmp_path, "BTC-USDT-SWAP", index, boundary)


def test_manifest_rejects_renamed_full_history_before_decode(tmp_path, monkeypatch):
    raw = history(1)
    path = tmp_path / "research_only_before_sealed_start.feather"
    meta = {
        "raw_start": "2022-01-01T00:00Z",
        "raw_end": "2023-01-01T23:45Z",
        "research_start": "2022-01-01T00:00Z",
        "research_end": "2022-01-01T23:45Z",
        "sealed_start_utc": "2022-01-02T00:00Z",
        "sealed_bars_not_written": 35040,
        "research_bars": 96,
        "raw_bars": 35136,
        "research_input": str(path),
    }
    (tmp_path / "input_boundary.json").write_text(json.dumps(meta))
    raw.to_feather(path)
    assert len(load_research(tmp_path)[0]) == 96
    history(2).to_feather(path)
    monkeypatch.setattr(pd, "read_feather", lambda _: pytest.fail("decoded a mismatched file"))
    with pytest.raises(ValueError, match="row range"):
        load_research(tmp_path)


def test_predictions_loss_decomposition_and_unavailable_labels():
    from btc_select_studies.trend_state.prediction_metrics import prediction_summary

    idx = pd.date_range("2024-03-15", periods=220, freq="4h", tz="UTC")
    y = np.arange(len(idx)) % 3
    frame = pd.DataFrame(index=idx)
    for i, label in enumerate(("down", "flat", "up")):
        frame[f"prior_{label}"] = 1 / 3
        frame[f"p_{label}"] = frame[f"raw_{label}"] = np.where(y == i, 0.8, 0.1)
    frame["actual_class"] = y
    frame["actual_y"] = frame["predicted_y"] = frame["direction_score"] = (y - 1).astype(float)
    frame["prior_y"] = 0
    frame["actual_return"] = frame["expected_return"] = (y - 1) / 100
    frame.loc[idx[-12:], "actual_y"] = np.nan
    stats = prediction_summary(frame, frame.actual_return, 48)
    assert stats["n"] == 208
    assert stats["class_score"]["rank_ic"] == pytest.approx(1)
    c = stats["classification"]
    assert c["log_loss_vs_prior"]["improvement"] == pytest.approx(
        c["movement_vs_prior"]["improvement"]
        + c["direction_n"] / 208 * c["direction_vs_prior"]["improvement"]
    )


def test_side_attribution_and_alerts_exclude_terminal_close():
    from btc_select_studies.trend_state.metrics import decision_summary
    from btc_select_studies.trend_state.replay import alerts

    idx = pd.date_range("2024-03-30", periods=60, freq="4h", tz="UTC", name="decision")
    s = np.resize([1, -1, -1, 0, 1, 1], len(idx))
    r = pd.Series(np.sin(np.arange(len(idx))) * 0.01, index=idx)
    with pytest.raises(ValueError, match="Misaligned"):
        replay(r, pd.Series(s, index=idx[::-1]))
    path = replay(r, s)
    stats, legs = decision_summary(path, pd.Series(0.03, index=idx), pd.Series(dtype=float), draws=8)
    long = replay(r, np.maximum(s, 0))
    short = replay(r, np.minimum(s, 0))
    np.testing.assert_allclose(long.net + short.net, path.net, atol=1e-14)
    assert stats["net"] == pytest.approx(growth(legs.net))
    assert stats["sides"]["B"]["net"] == pytest.approx(growth(long.net))
    changes = alerts(path)
    assert len(changes) == stats["alerts"]
    assert changes.iloc[0].to_dict() == {"prev": "FLAT", "state": "UP"}
    assert changes.iloc[1].to_dict() == {"prev": "UP", "state": "DOWN"}
    assert changes.iloc[-1].state == "UP"
