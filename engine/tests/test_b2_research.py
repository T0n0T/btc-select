import numpy as np
import pandas as pd

from btc_select.b2_research import (
    B2Params,
    compute_b2_features,
    deduplicate_j_cycles,
    generate_ablation_grid,
    previous_bar_cooldown,
    simulate_signals,
    trade_metrics,
    SimulationResult,
)


def test_lt_r_averages_the_configured_simple_averages():
    bars = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="4h", tz="UTC"),
            "open": np.arange(10.0, 16.0),
            "high": np.arange(11.0, 17.0),
            "low": np.arange(9.0, 15.0),
            "close": np.arange(10.0, 16.0),
            "volume": np.ones(6),
        }
    )
    features = compute_b2_features(bars, B2Params(lt_r_windows=(2, 3, 4, 5), st_len=2))

    assert np.isnan(features.loc[3, "lt_r"])
    assert features.loc[4, "lt_r"] == 12.75
    assert features.loc[5, "lt_r"] == 13.75


def test_st_l_is_the_recursive_double_ema_from_the_first_close():
    close = np.array([10.0, 20.0, 15.0, 25.0, 30.0])
    bars = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=len(close), freq="4h", tz="UTC"),
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.ones(len(close)),
        }
    )

    features = compute_b2_features(bars, B2Params(lt_r_windows=(2, 2, 2, 2), st_len=3))

    np.testing.assert_allclose(
        features.st_l.to_numpy(),
        np.array([10.0, 12.5, 13.75, 16.875, 20.9375]),
        rtol=0.0,
        atol=1e-12,
    )


def test_kdj_starts_from_fifty_and_follows_the_specified_recurrence():
    bars = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=3, freq="4h", tz="UTC"),
            "open": [5.0, 9.0, 3.0],
            "high": [11.0, 11.0, 11.0],
            "low": [1.0, 1.0, 1.0],
            "close": [5.0, 9.0, 3.0],
            "volume": [1.0, 1.0, 1.0],
        }
    )
    features = compute_b2_features(bars, B2Params(kdj_n=2, lt_r_windows=(2, 2, 2, 2), st_len=2))

    assert np.isclose(features.loc[1, "rsv"], 80.0)
    assert np.isclose(features.loc[1, "k"], 60.0)
    assert np.isclose(features.loc[1, "d"], 160.0 / 3.0)
    assert np.isclose(features.loc[1, "j"], 220.0 / 3.0)
    assert np.isclose(features.loc[2, "k"], 140.0 / 3.0)
    assert np.isclose(features.loc[2, "d"], 460.0 / 9.0)
    assert np.isclose(features.loc[2, "j"], 340.0 / 9.0)


def test_only_first_raw_signal_in_each_j_up_cycle_is_kept():
    j_values = np.array([50.0, 60.0, 65.0, 70.0, 68.0, 69.0, 73.0])
    raw = np.array([False, True, True, True, True, True, True])

    kept, j_turn_up = deduplicate_j_cycles(raw, j_values)

    assert np.flatnonzero(j_turn_up).tolist() == [1, 5]
    assert np.flatnonzero(kept).tolist() == [1, 5]


def test_previous_move_uses_current_bar_threshold_for_adaptive_cooldown():
    pct = np.array([3.0, 0.5, 2.0])
    current_threshold = np.array([1.0, 4.0, 1.5])

    assert previous_bar_cooldown(pct, current_threshold).tolist() == [False, True, True]


def test_full_factorial_grid_contains_all_seventy_two_requested_combinations():
    grid = generate_ablation_grid()

    assert len(grid) == 72
    assert len({item.study_id for item in grid}) == 72
    assert {item.lt_r_windows for item in grid} == {
        (24, 48, 96, 192),
        (25, 50, 100, 200),
        (48, 96, 144, 200),
    }
    assert {item.volume_mode for item in grid} == {"ma6", "same_slot_6", "previous_1"}
    assert {item.pct_mode for item in grid} == {"fixed", "atr"}
    assert {item.pct_th for item in grid if item.pct_mode == "fixed"} == {1.5, 2.0, 2.5}
    assert {item.daily_filter for item in grid} == {False, True}


def test_signals_enter_next_open_exit_after_fixed_bars_and_pay_both_side_costs():
    bars = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, freq="4h", tz="UTC"),
            "open": np.arange(100.0, 110.0),
            "high": np.arange(101.0, 111.0),
            "low": np.arange(99.0, 109.0),
            "close": np.arange(100.5, 110.5),
            "volume": np.ones(10),
        }
    )
    signals = np.zeros(10, dtype=bool)
    signals[1] = True

    result = simulate_signals(bars, signals, hold_bars=2, fee_rate=0.0005, slippage=0.001)
    trade = result.trades[0]

    assert trade["entry_time"] == bars.loc[2, "date"]
    assert trade["decision_time"] == bars.loc[1, "date"] + pd.Timedelta(hours=4)
    assert trade["exit_time"] == bars.loc[4, "date"]
    assert trade["entry_raw_price"] == 102.0
    assert trade["exit_raw_price"] == 104.0
    assert np.isclose(trade["net_return"], 0.016553602495925634, rtol=0.0, atol=1e-15)
    assert trade["status"] == "executed_closed"


def test_sharpe_uses_percentage_returns_from_the_equity_curve():
    equity = np.array([1.0, 0.5, 0.55, 0.5, 0.6, 0.52])
    simulation = SimulationResult([], equity, pd.Series(pd.date_range("2024-01-01", periods=6, freq="4h", tz="UTC")))

    metrics = trade_metrics(simulation)

    assert np.isclose(metrics["sharpe_4h_annualized"], -13.603150365622088)


def test_last_confirmed_signal_uses_the_boundary_open_and_stays_censored():
    bars = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4, freq="4h", tz="UTC"),
            "open": [100.0, 101.0, 102.0, 103.0],
            "high": [101.0, 102.0, 103.0, 104.0],
            "low": [99.0, 100.0, 101.0, 102.0],
            "close": [100.5, 101.5, 102.5, 103.5],
            "volume": [1.0, 1.0, 1.0, 1.0],
        }
    )
    signals = np.array([False, False, False, True])

    result = simulate_signals(
        bars,
        signals,
        hold_bars=2,
        next_open={"date": bars.date.iloc[-1] + pd.Timedelta(hours=4), "open": 104.0},
    )

    assert len(result.trades) == 1
    assert result.trades[0]["entry_time"] == bars.date.iloc[-1] + pd.Timedelta(hours=4)
    assert result.trades[0]["entry_raw_price"] == 104.0
    assert result.trades[0]["status"] == "executed_right_censored"
    assert np.isnan(result.trades[0]["net_return"])
    assert result.trades[0]["mark_return"] < 0.0


def test_monthly_and_daily_features_are_point_in_time_as_of_each_four_hour_close():
    dates = pd.date_range("2020-01-01", "2023-01-01", freq="4h", inclusive="left", tz="UTC")
    close = 100.0 * np.exp(np.arange(len(dates)) * 0.00002 + 0.06 * np.sin(np.arange(len(dates)) / 90))
    bars = pd.DataFrame(
        {
            "date": dates,
            "open": close * 0.999,
            "high": close * 1.002,
            "low": close * 0.998,
            "close": close,
            "volume": 100.0 + (np.arange(len(dates)) % 24),
        }
    )
    cutoff = int(np.flatnonzero(dates >= pd.Timestamp("2022-11-15T12:00:00Z"))[0])
    base = compute_b2_features(bars, B2Params())
    revised_future = bars.copy()
    revised_future.loc[cutoff + 1 :, ["open", "high", "low", "close"]] *= 1.7
    revised = compute_b2_features(revised_future, B2Params())

    columns = ["daily_ma60", "monthly_dea", "lt_r", "st_l", "j"]
    np.testing.assert_allclose(
        base.loc[:cutoff, columns].to_numpy(),
        revised.loc[:cutoff, columns].to_numpy(),
        equal_nan=True,
        rtol=0,
        atol=0,
    )
    current_bar_time = dates[cutoff]
    month_key = current_bar_time.tz_localize(None).to_period("M")
    monthly_prefix = bars.loc[:cutoff].groupby(bars.loc[:cutoff, "date"].dt.tz_localize(None).dt.to_period("M")).close.last()
    direct_fast = monthly_prefix.ewm(span=12, adjust=False).mean()
    direct_slow = monthly_prefix.ewm(span=26, adjust=False).mean()
    direct_dea = (direct_fast - direct_slow).ewm(span=9, adjust=False).mean().loc[month_key]
    assert np.isclose(base.loc[cutoff, "monthly_dea"], direct_dea, rtol=0.0, atol=1e-12)

    day_key = current_bar_time.floor("D")
    completed_daily = bars.loc[:cutoff].groupby(bars.loc[:cutoff, "date"].dt.floor("D")).close.last()
    preceding_close = completed_daily.loc[completed_daily.index < day_key].tail(59)
    direct_daily_ma60 = (preceding_close.sum() + bars.close.iloc[cutoff]) / 60.0
    assert np.isclose(base.loc[cutoff, "daily_ma60"], direct_daily_ma60, rtol=0.0, atol=1e-12)

