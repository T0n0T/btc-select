"""Synthetic-only contracts for deep-reversal feature and gate comparisons."""

import numpy as np
import pandas as pd
import pytest

from btc_select.ml.signals import WAVE_LABEL_VERSION, with_labels
from btc_select.runtime.candles import STEP, aggregate
from btc_select_studies import deep_engulf as study
from btc_select_studies.deep_engulf_metrics import executions, matched_events, single_position
from btc_select_studies.trend_state.data import BAR
from btc_select_studies.trend_state.replay import COST
from test_macd_deep_reversal_strategy import _synthetic_15m


def test_r4_prefix_and_perturbation_including_continuous_factors():
    raw = _synthetic_15m()
    boundary = raw.date.iloc[-1] + STEP
    full, base = study.prepare(raw, boundary)
    assert len(base) == 33 and "%-macd_dea_rank180_4h" in base
    assert "%-macd_peak_ratio_prev1_4h" in base and not set(study.MARGINS).intersection(base)
    assert not full.enter_short.any()
    assert (full.index.floor("4h") == full.index).all()
    t = full.index[full.enter_long.eq(1)][-1]
    prefix, _ = study.prepare(raw.loc[raw.date < t], t)
    changed = raw.copy()
    changed.loc[changed.date >= t, ["open", "high", "low", "close", "volume"]] *= 1.85
    perturbed, _ = study.prepare(changed, boundary)
    pd.testing.assert_frame_equal(full.loc[:t], prefix, check_exact=True)
    pd.testing.assert_frame_equal(full.loc[:t], perturbed.loc[:t], check_exact=True)
    with pytest.raises(ValueError, match="Missing 15m"):
        study.prepare(raw.drop(index=5001), boundary)
    with pytest.raises(ValueError, match="boundary"):
        study.prepare(raw, t)


def test_each_json_event_uses_closed_bars_in_the_left_open_window():
    raw = _synthetic_15m(2500)
    x = study.engulf_flags(raw)
    for tf, col in study.YANG.items():
        bars = aggregate(raw, tf)
        closes = bars.date + pd.Timedelta(tf)
        flag = (
            (bars.close > bars.open.shift())
            & (bars.close.shift() < bars.open.shift())
            & (bars.volume > 0.9 * bars.volume.rolling(20).mean())
            & (bars.volume > bars.volume.shift())
        )
        selected = closes[flag]
        expected = [((selected > t - BAR) & (selected <= t)).any() for t in x.index]
        assert any(expected) and not all(expected)
        np.testing.assert_array_equal(x[col], expected)
    np.testing.assert_array_equal(x[study.MARGINS].gt(0).all(axis=1), x[study.YANG["4h"]])


def test_training_rows_purge_final_settlement_and_honor_lower_bound():
    t = pd.Timestamp("2025-01-01", tz="UTC")
    index = pd.date_range(t, periods=5, freq="4h")
    x = pd.DataFrame({"date": index - STEP, "label_B": [1, 0, np.nan, 1, 0]}, index=index)
    train = study.training_rows(x, t, index[-2] + study.HORIZON)
    assert train.date.tolist() == [index[1] - STEP]


def test_filter_before_or_after_deduplication_never_uses_outcomes():
    x = pd.DataFrame(
        {
            "alert_eligible_B": [True, True, False, True, True],
            "enter_long": [1, 1, 0, 1, 1],
            "p_base": [0.5, 0.7, np.nan, 0.6, 0.9],
            "label_B": [np.nan, 1, np.nan, 0, 1],
            "fold": [0, 1, 1, 1, 1],
        }
    )
    for name in ("control", "control4", *study.FEATURES):
        x[f"p_{name}"] = x.p_base
    for col in study.YANG.values():
        x[col] = [0, 1, 0, 1, 1]
    masks = study.alert_masks(x, 50)
    assert masks["base"].tolist() == [True, False, False, True, False]
    assert masks["gate_4h"].tolist() == [False, True, False, True, False]
    assert masks["post_4h"].tolist() == [False, False, False, True, False]
    unseen = study.alert_masks(x.drop(columns="label_B"), 50)
    for name in masks:
        pd.testing.assert_series_equal(masks[name], unseen[name])


def market():
    dates = pd.date_range("2025-01-01", periods=400, freq="15min", tz="UTC")
    raw = pd.DataFrame(
        {"date": dates, "open": 100.0, "close": 100.0, "low": 99.9, "high": 100.1, "volume": 1.0}
    )
    return raw, pd.DataFrame({"atr_4h": 1.0, "label_B": 1.0}, index=dates[[16]])


def test_next_open_is_independent_of_signal_close_and_same_candle_stop_wins():
    raw, x = market()
    raw.loc[15, ["close", "low"]] = 99.0
    raw.loc[16, ["high", "low"]] = [103, 98]
    label = with_labels(raw.assign(atr_4h=1.0), label_mode=WAVE_LABEL_VERSION)
    assert label.ret_B.iloc[15] == pytest.approx(2.5 / 99 - 0.001)
    trade = executions(raw, x, pd.Series(dtype=float)).iloc[0]
    assert trade.entry == 100 and trade.reason == "stop" and trade.exit == 98
    assert trade.end == raw.date.iloc[17]
    assert trade.net == pytest.approx(-0.02 - 2 * COST)
    assert np.isnan(trade.funding)


def test_timeout_no_double_charge_and_funding_covers_entry_exclusive_exit_inclusive():
    raw, x = market()
    raw.loc[16 + 287, ["close", "high"]] = 101.0
    raw.loc[16 + 288, "high"] = 200.0
    grid = pd.date_range(raw.date.iloc[0], periods=20, freq="4h")
    rates = pd.Series(0.0, index=grid)
    rates.iloc[[0, 1, 18, 19]] = [0.01, 0.0001, -0.0002, 0.02]
    trade = executions(raw, x, rates).iloc[0]
    assert trade.reason == "timeout" and trade.end == x.index[0] + study.HORIZON
    assert trade.net == pytest.approx(0.01 - 2 * COST)
    assert trade.funding == pytest.approx(-0.0001)
    assert pd.isna(executions(raw, x, rates.iloc[:17]).funding.iloc[0])


def test_one_position_keeps_previous_exit_across_fold_boundaries():
    times = pd.date_range("2025-03-31 20:00", periods=4, freq="4h", tz="UTC")
    x = pd.DataFrame({"end": times + 2 * BAR}, index=times)
    assert single_position(x).index.tolist() == [times[0], times[2]]
    with pytest.raises(ValueError, match="ordered"):
        single_position(x.iloc[::-1])


def test_random_control_weights_by_selected_counts_and_hours():
    dates = pd.to_datetime(
        ["2024-02-01T00Z", "2024-02-01T04Z", "2024-02-02T00Z", "2024-05-01T00Z", "2024-05-02T00Z"], utc=True
    )
    pool = pd.Series([0.01, -0.4, 0.05, 0.03, 0.09], index=dates)
    m = matched_events(pool.iloc[[0, 2, 3]], pool, match_hour=True)
    assert m["expected_bp"] == pytest.approx(400)
    assert m["excess_bp"] == pytest.approx(-100)
    assert matched_events(pool.iloc[:0], pool, match_hour=True) is None


def test_auc_compares_within_each_fold_and_treats_ties_as_half():
    index = pd.date_range("2022-01-01", periods=5, freq="90D", tz="UTC")
    scores = [0.2, 0.1, 0.9, 0.9, 0.5]
    x = pd.DataFrame(
        {
            "enter_long": 1,
            "label_B": [1.0, 0.0, 1.0, 0.0, 1.0],
            "p_base": scores,
            "p_control": scores,
            "p_4h": scores,
            "prior": 0.5,
            "fold": [0, 0, 1, 1, 2],
        },
        index=index,
    )
    result = study.predictions(x)
    assert result["base"]["auc_by_fold"] == {0: 1.0, 1: 0.5}
    assert result["base"]["mean_fold_auc"] == 0.75
    assert result["4h"]["delta_control"] == 0
