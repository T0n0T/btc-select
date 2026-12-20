import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from btc_select.candles import STEP
from btc_select.hourly_exit import HOUR, HourlyExitMarket, HourlyExitPolicy
from btc_select.rule_exit import ExitPolicy
from btc_select.rule_exit_research import (
    ExitPolicyProfiles,
    compare,
    funding_costs,
    parse_exit_policy,
    resolve_exit_policy,
    serialize_exit_policy,
)

ENTRY = pd.Timestamp("2026-02-11 13:00", tz="UTC")


def candles(*closes, entry=100.0, warm_price=100.0):
    warm_price = float(warm_price)
    dates = pd.date_range(ENTRY - 48 * HOUR, periods=(48 + len(closes)) * 4, freq=STEP)
    frame = pd.DataFrame(
        dict(date=dates, open=warm_price, high=130.0, low=70.0, close=warm_price, volume=1.0)
    )
    frame.loc[frame.date.eq(ENTRY), "open"] = entry
    for i, price in enumerate(closes, 1):
        frame.loc[frame.date.eq(ENTRY + i * HOUR - STEP), "close"] = price
    return frame


def outcome(frame, side="B", policy=HourlyExitPolicy()):
    market = HourlyExitMarket(frame, policy)
    return market.labels(pd.Series([ENTRY - STEP], index=[92]), side).loc[92]


def test_default_example_is_hourly_and_historical_config_is_distinct():
    examples = Path(__file__).resolve().parents[2] / "examples"
    assert parse_exit_policy(json.loads((examples / "rule-exit.json").read_text())) == HourlyExitPolicy()
    assert parse_exit_policy(json.loads((examples / "rule-exit-daily.json").read_text())) == ExitPolicy()
    with pytest.raises(TypeError):
        parse_exit_policy(dict(timeframe="1h", timeout_days=3))
    assert parse_exit_policy(
        dict(timeframe="1h", ma_hours=48, momentum_hours=None, momentum_return_pct=None)
    ) == HourlyExitPolicy(ma_hours=48, momentum_hours=None, momentum_return_pct=None)
    assert parse_exit_policy(
        dict(
            timeframe="1h", ma_hours=48, momentum_hours=3, momentum_return_pct=None, momentum_atr_multiple=1.0
        )
    ) == HourlyExitPolicy(ma_hours=48, momentum_hours=3, momentum_return_pct=None, momentum_atr_multiple=1.0)


def test_profiled_exit_policy_resolves_strategy_and_side_with_default_fallback():
    raw = {
        "default": {
            "timeframe": "1h",
            "ma_hours": 48,
            "momentum_hours": None,
            "momentum_return_pct": None,
            "momentum_atr_multiple": None,
        },
        "profiles": {
            "SqueezeExpansion": {
                "B": {
                    "timeframe": "1h",
                    "ma_hours": 72,
                    "momentum_hours": None,
                    "momentum_return_pct": None,
                    "momentum_atr_multiple": None,
                },
            }
        },
    }
    policy = parse_exit_policy(raw)
    assert isinstance(policy, ExitPolicyProfiles)
    assert resolve_exit_policy(policy, "SqueezeExpansion", "B").ma_hours == 72
    assert resolve_exit_policy(policy, "SqueezeExpansion", "S").ma_hours == 48
    assert resolve_exit_policy(policy, "Unknown", "B").ma_hours == 48
    assert parse_exit_policy(serialize_exit_policy(policy)) == policy
    with pytest.raises(ValueError, match="default and profiles"):
        parse_exit_policy({"default": raw["default"], "profiles": raw["profiles"], "extra": 1})


@pytest.mark.parametrize(
    "fields",
    [
        {"timeframe": "15m"},
        {"ma_hours": 1},
        {"ma_hours": 48.0},
        {"momentum_hours": 0},
        {"momentum_hours": True},
        {"momentum_return_pct": -1},
        {"momentum_return_pct": 100},
        {"momentum_return_pct": np.nan},
        {"momentum_return_pct": True},
        {"momentum_return_pct": None},
        {"momentum_return_pct": 1, "momentum_atr_multiple": 1},
    ],
)
def test_invalid_hourly_parameters(fields):
    with pytest.raises(ValueError):
        HourlyExitPolicy(**fields)


@pytest.mark.parametrize("side,sign", [("B", 1), ("S", -1)])
def test_no_daily_lock_first_hour_ma_exit_is_strict_and_uses_the_current_close(side, sign):
    frame = candles(100, 100 - sign, 100 + 4 * sign)
    row = outcome(frame, side)
    assert row.entry_time == ENTRY
    assert row.signal_ma == 100.0
    assert row.holding_hours == 2 and row.exit_time == ENTRY + 2 * HOUR
    assert row.exit_ma == pytest.approx(100 - sign / 48)
    assert row.exit_reason == ("below_ma48" if side == "B" else "above_ma48")
    row = outcome(candles(100 - sign, 100 + 4 * sign), side)
    assert row.exit_time == ENTRY + HOUR and row.holding_hours == 1
    assert row.exit_net_return == pytest.approx(-0.011)


@pytest.mark.parametrize("side,sign", [("B", 1), ("S", -1)])
def test_best_of_three_is_relative_to_real_entry_and_exact_two_percent_fails(side, sign):
    # All three hours have favorable excursions intrabar, but no close exceeds the threshold.
    frame = candles(100 + 2 * sign, 100 + sign, 100 + 1.5 * sign, 100 + 8 * sign, warm_price=100 - sign)
    frame.loc[frame.date.eq(ENTRY + STEP), "close"] = 100 + 7 * sign
    row = outcome(frame, side)
    assert row.entry_price == 100 and row.exit_time == ENTRY + 3 * HOUR
    assert row.exit_reasons == ["initial_momentum_timeout"]
    assert row.exit_price == 100 + 1.5 * sign
    assert row.best_initial_return == pytest.approx(0.02)
    assert row.exit_net_return == pytest.approx(0.014)


@pytest.mark.parametrize("side,sign", [("B", 1), ("S", -1)])
@pytest.mark.parametrize("when", [0, 1, 2])
def test_single_favorable_close_passes_permanently_even_if_profit_fades(side, sign, when):
    # 2.01% before fees is sufficient. A later three-hour lull cannot reactivate the test.
    closes = [100 + sign] * 7 + [100 - sign]
    closes[when] = 100 + 2.01 * sign
    row = outcome(candles(*closes), side)
    assert row.exit_time == ENTRY + 8 * HOUR
    assert row.best_initial_return == pytest.approx(0.0201)
    assert row.exit_reasons == ["below_ma48" if sign == 1 else "above_ma48"]


def test_configurable_window_and_same_hour_priority():
    row = outcome(
        candles(101, 99, 103), policy=HourlyExitPolicy(ma_hours=4, momentum_hours=2, momentum_return_pct=1.0)
    )
    assert row.exit_reasons == ["below_ma4", "initial_momentum_timeout"]
    assert row.exit_reason == "below_ma4" and row.holding_hours == 2
    assert outcome(candles(101, 101, 99)).exit_reasons == ["below_ma48", "initial_momentum_timeout"]


def test_incomplete_or_missing_hours_do_not_create_prices_or_extend_the_initial_window():
    frame = candles(101, 101, 101, 106)
    assert outcome(frame[frame.date.lt(ENTRY)]).status == "no_entry_session"
    assert outcome(frame[frame.date.ne(ENTRY)]).status == "untradable_entry"
    assert outcome(frame.iloc[1:]).status == "missing_warmup"
    gap = outcome(frame[frame.date.ne(ENTRY + HOUR + STEP)])
    assert gap.status == "data_gap" and pd.isna(gap.exit_price) and pd.isna(gap.exit_net_return)
    partial = outcome(frame[frame.date.lt(ENTRY + 3 * HOUR - STEP)])
    assert partial.status == "right_censored" and partial.mark_time == ENTRY + 3 * HOUR - STEP
    assert pd.isna(partial.exit_price) and pd.isna(partial.exit_net_return) and partial.exit_reasons == []
    row = outcome(frame[frame.date.le(ENTRY)])
    assert row.status == "right_censored" and row.entry_price == 100
    assert outcome(frame).exit_time == ENTRY + 3 * HOUR


def test_warmup_after_a_gap_and_fixed_return_are_independent_of_live_exit():
    frame = candles(99, *([104] * 22), 105, 101)
    row = outcome(frame)
    assert row.exit_time == ENTRY + HOUR and row.next_open_24h_net == pytest.approx(0.049)
    gap = outcome(frame[frame.date.ne(ENTRY + 3 * HOUR)])
    assert gap.exit_net_return == row.exit_net_return and pd.isna(gap.next_open_24h_net)
    assert outcome(frame[frame.date.ne(ENTRY - 40 * HOUR)]).status == "missing_warmup"


def test_first_hourly_open_at_or_after_decision_and_signal_date_validation():
    frame = candles(101, 101, 101, 104, 103)
    frame.loc[frame.date.eq(ENTRY + HOUR), "open"] = 102
    market = HourlyExitMarket(frame, HourlyExitPolicy())
    times = pd.Series([ENTRY - STEP, ENTRY, ENTRY + HOUR - STEP], index=[7, 8, 9])
    labels = market.labels(times, "B")
    assert labels.index.tolist() == [7, 8, 9]
    assert labels.entry_time.tolist() == [ENTRY, ENTRY + HOUR, ENTRY + HOUR]
    assert labels.entry_price.tolist() == [100, 102, 102]
    assert market.labels(times.iloc[:0], "B").empty
    with pytest.raises(ValueError, match="closed"):
        market.labels(pd.Series([frame.date.iloc[-1] + STEP]), "B")


def test_hourly_funding_uses_real_utc_rollovers_even_when_first_entry_is_off_cycle():
    t = pd.Timestamp("2026-01-01 06:00", tz="UTC")
    dates = pd.date_range(t + 2 * HOUR, periods=3, freq="8h")
    frame = pd.DataFrame(dict(date=dates - STEP, close=[110.0, 105.0, 100.0]))
    rates = pd.Series([0.01, -0.02, 0.05], index=dates)
    pool = pd.DataFrame(
        {
            "status": ["closed"] * 4 + ["right_censored"],
            "entry_time": [t, t + HOUR, t + 2 * HOUR, t + 3 * HOUR, t],
            "exit_time": [t + HOUR, t + 3 * HOUR, t + 10 * HOUR, t + 12 * HOUR, pd.NaT],
            "entry_price": 100.0,
        }
    )
    cost = funding_costs(pool, "B", frame, rates)
    np.testing.assert_allclose(cost, [0.0, 0.011, 0.0, -0.021, np.nan])
    np.testing.assert_allclose(funding_costs(pool, "S", frame, rates), -cost)
    assert funding_costs(pool.iloc[:1], "B", frame, rates.iloc[:0]).iloc[0] == 0.0
    with pytest.raises(ValueError, match="settlements"):
        funding_costs(pool, "B", frame, rates.iloc[1:])


def test_hourly_summary_reports_frequencies_and_never_counts_unrealized_marks():
    frame = candles(101, 101, 101, 104)
    market = HourlyExitMarket(frame, HourlyExitPolicy())
    pool = market.labels(pd.Series([ENTRY - STEP, ENTRY + 3 * HOUR - STEP]), "B")
    pool = pool.assign(fold=1, leg=[1, 2], rule=True, signal_24h_net=np.nan)
    result = compare(pool, "rule", draws=20, seed=0, tests=1)
    assert result["entry_days"] == 1 and result["closed"] == 1 and result["alerts"] == 2
    assert result["mean_holding_hours"] == 3 and result["holding_hours_counts"] == {"3": 1}
    assert result["mean"] == pytest.approx(0.009)
