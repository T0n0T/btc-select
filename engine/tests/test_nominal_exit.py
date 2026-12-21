import numpy as np
import pandas as pd
import pytest

from btc_select.candles import STEP
from btc_select.nominal_exit import (
    FOUR_HOURS,
    RESULT_COLUMNS,
    NominalCosts,
    NominalExitPolicy,
    NominalMarket,
)

BASE = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
DECISION = BASE + FOUR_HOURS


def make_frame(bars=64, base=BASE, price=100.0):
    dates = pd.date_range(base, periods=bars, freq="15min")
    return pd.DataFrame(
        {
            "date": dates,
            "open": price,
            "high": price,
            "low": price,
            "close": price,
            "volume": 1.0,
        }
    )


def set_bar(frame, when, *, open=None, high=None, low=None, close=None):
    out = frame.copy()
    mask = out.date.eq(when)
    assert mask.sum() == 1
    for name, value in (("open", open), ("high", high), ("low", low), ("close", close)):
        if value is not None:
            out.loc[mask, name] = value
    return out


def labels(frame, policy, *, side="B", decision=DECISION, atr=1.0, costs=NominalCosts()):
    decisions = pd.Series([decision], index=[17])
    atr_series = pd.Series([atr], index=[17])
    return NominalMarket(frame, policy, costs).labels(decisions, side, atr_series)


def quiet_policy(**overrides):
    values = dict(ma=999, hard_stop=False, atr_multiple=1.5, stop_cap=0.025)
    values.update(overrides)
    return NominalExitPolicy(**values)


def test_defaults_and_parameter_validation():
    costs = NominalCosts()
    assert costs.taker_fee == 0.0005 and costs.slippage == 0.0002
    policy = NominalExitPolicy()
    assert (
        policy.ma == 48
        and policy.hard_stop is False
        and policy.atr_multiple == 1.5
        and policy.stop_cap == 0.025
        and policy.breakeven_r is None
        and policy.stagnation_bars is None
        and policy.min_move_pct is None
        and policy.max_holding_bars is None
        and policy.close_execution is False
    )
    invalid_policies = [
        {"ma": 1},
        {"ma": 2.0},
        {"ma": True},
        {"hard_stop": 1},
        {"close_execution": "yes"},
        {"atr_multiple": 0},
        {"atr_multiple": -1.0},
        {"atr_multiple": np.nan},
        {"atr_multiple": np.inf},
        {"stop_cap": 0},
        {"stop_cap": 1.0},
        {"stop_cap": np.nan},
        {"breakeven_r": 0},
        {"breakeven_r": -1.5},
        {"breakeven_r": np.inf},
        {"stagnation_bars": 4},
        {"min_move_pct": 1.0},
        {"stagnation_bars": 0, "min_move_pct": 1.0},
        {"stagnation_bars": 4, "min_move_pct": -0.1},
        {"stagnation_bars": 4, "min_move_pct": 100.0},
        {"stagnation_bars": 4, "min_move_pct": np.nan},
        {"max_holding_bars": 0},
        {"max_holding_bars": 2.5},
        {"max_holding_bars": False},
    ]
    for kwargs in invalid_policies:
        with pytest.raises(ValueError):
            NominalExitPolicy(**kwargs)
    for kwargs in (
        {"taker_fee": -0.0001},
        {"taker_fee": 1.0},
        {"taker_fee": np.nan},
        {"taker_fee": True},
        {"slippage": -0.0001},
        {"slippage": np.inf},
    ):
        with pytest.raises(ValueError):
            NominalCosts(**kwargs)


def test_frame_validation_rejects_discontinuous_and_invalid_ohlc():
    frame = make_frame(32)
    NominalMarket(frame)
    dropped = frame.drop(index=10).reset_index(drop=True)
    with pytest.raises(ValueError):  # gap in 15m dates
        NominalMarket(dropped)
    swapped = frame.copy()
    swapped.iloc[[3, 4]] = swapped.iloc[[4, 3]].to_numpy()
    with pytest.raises(ValueError):  # unsorted / duplicate
        NominalMarket(swapped)
    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        NominalMarket(duplicate)
    naive = frame.assign(date=frame.date.dt.tz_localize(None))
    with pytest.raises(ValueError):
        NominalMarket(naive)
    off_grid = frame.assign(date=frame.date + pd.Timedelta(minutes=1))
    with pytest.raises(ValueError):
        NominalMarket(off_grid)
    with pytest.raises(ValueError):  # empty frame
        NominalMarket(frame.iloc[0:0])
    with pytest.raises(ValueError):
        NominalMarket(frame.drop(columns=["volume"]))
    bad_high = frame.copy()
    bad_high.loc[5, "high"] = 99.0
    with pytest.raises(ValueError):
        NominalMarket(bad_high)
    bad_low = frame.copy()
    bad_low.loc[5, "low"] = 101.0
    with pytest.raises(ValueError):
        NominalMarket(bad_low)
    for column, value in (
        ("open", 0.0),
        ("high", -1.0),
        ("low", np.nan),
        ("close", np.inf),
        ("volume", -1.0),
    ):
        bad = frame.copy()
        bad.loc[7, column] = value
        with pytest.raises(ValueError):
            NominalMarket(bad)


@pytest.mark.parametrize("side,sign", [("B", 1), ("S", -1)])
def test_hard_stop_both_sides_and_reference_only_arm(side, sign):
    policy = quiet_policy(hard_stop=True)
    frame = make_frame()
    if sign == 1:
        frame = set_bar(frame, DECISION + STEP, open=100, high=100, low=90, close=100)
    else:
        frame = set_bar(frame, DECISION + STEP, open=100, high=110, low=100, close=100)
    row = labels(frame, policy, side=side).loc[17]
    entry_raw = 100.0
    slippage = NominalCosts().slippage
    entry_price = entry_raw * (1 + sign * slippage)
    risk = min(1.5, 0.025 * entry_price)
    expected_stop = entry_price - sign * risk
    assert row.status == "closed"
    assert row.exit_reason == "hard_stop"
    assert not row.gap_stop
    assert row.entry_time == DECISION
    assert row.entry_raw_price == entry_raw
    assert row.entry_price == pytest.approx(entry_price)
    assert row.initial_risk_price == pytest.approx(risk)
    assert row.initial_risk_fraction == pytest.approx(risk / entry_price)
    assert row.initial_stop_price == pytest.approx(expected_stop)
    assert bool(row.initial_risk_reference_only) is False
    assert row.exit_raw_price == pytest.approx(expected_stop)
    assert row.exit_price == pytest.approx(expected_stop * (1 - sign * slippage))
    assert row.exit_time == DECISION + STEP + STEP  # bar end, conservative
    assert row.label_available_time == DECISION + STEP + STEP
    assert row.trigger_time == DECISION + STEP
    assert row.holding_hours == pytest.approx(0.5)
    net = (
        sign * (row.exit_price - entry_price) - NominalCosts().taker_fee * (entry_price + row.exit_price)
    ) / entry_price
    assert row.exit_net_return == pytest.approx(net)
    assert row.r_return == pytest.approx(net / (risk / entry_price))
    reference = labels(frame, quiet_policy(hard_stop=False), side=side).loc[17]
    assert reference.status == "right_censored"
    assert bool(reference.initial_risk_reference_only) is True
    assert reference.initial_stop_price == pytest.approx(expected_stop)


def test_open_gap_fills_raw_open_and_excludes_exit_bar_range():
    policy = quiet_policy(hard_stop=True)
    frame = make_frame()
    frame = set_bar(frame, DECISION + STEP, open=95, high=97, low=94, close=96)
    row = labels(frame, policy).loc[17]
    entry_price = 100.0 * (1 + 0.0002)
    expected_stop = entry_price - min(1.5, 0.025 * entry_price)
    assert row.status == "closed" and row.exit_reason == "hard_stop"
    assert bool(row.gap_stop) is True
    assert row.exit_raw_price == 95.0
    exit_price = 95.0 * (1 - 0.0002)
    assert row.exit_price == pytest.approx(exit_price)
    assert row.exit_time == DECISION + STEP
    assert row.label_available_time == DECISION + STEP
    assert row.holding_hours == pytest.approx(0.25)
    assert row.exit_raw_price < expected_stop
    # Conservative excursion includes the fill but not the exit bar's low=94.
    assert row.mae_return == pytest.approx((entry_price - exit_price) / entry_price)
    assert row.mfe_return == pytest.approx(0.0)


def test_hard_stop_gap_has_priority_over_pending_ma_exit():
    # 4h closes: flat 100 then 99 at 12:00 signals MA exit; the next bar (12:00)
    # gaps through the stop, which must win over the pending open exit.
    base = pd.Timestamp("2024-12-31 00:00:00", tz="UTC")
    frame = make_frame(bars=96, base=base)
    decision = base + pd.Timedelta(hours=8)
    # MA(2) = 99.5 at the 12:00 close, so 99 is an opposite-side close.
    frame = set_bar(frame, base + pd.Timedelta(hours=12) - STEP, open=100, high=100, low=99, close=99)
    entry_price = 100.0 * (1 + 0.0002)
    stop = entry_price - min(1.5, 0.025 * entry_price)
    gap_open = stop - 1.0
    frame = set_bar(frame, base + pd.Timedelta(hours=12), open=gap_open, high=gap_open, low=gap_open, close=gap_open)
    row = labels(
        frame,
        NominalExitPolicy(ma=2, hard_stop=True, atr_multiple=1.5, stop_cap=0.025),
        decision=decision,
    ).loc[17]
    assert row.exit_reason == "hard_stop"
    assert bool(row.gap_stop) is True
    assert row.exit_raw_price == pytest.approx(gap_open)
    assert row.exit_time == base + pd.Timedelta(hours=12)


def test_same_bar_ambiguity_and_delayed_breakeven_activation():
    policy = quiet_policy(hard_stop=True, breakeven_r=1.5)
    frame = make_frame()
    # Activation bar reaches +1.5R (high 105) and also trades through the
    # protective BE threshold (low 100) in the same 15m bar.
    frame = set_bar(frame, DECISION + STEP, open=101, high=105, low=100, close=102)
    # Next bar trades down to the now-active BE stop.
    frame = set_bar(frame, DECISION + 2 * STEP, open=101, high=102, low=99, close=100)
    row = labels(frame, policy).loc[17]
    entry_price = 100.0 * (1 + 0.0002)
    risk = min(1.5, 0.025 * entry_price)
    be_raw = entry_price * (1 + 0.0005) / ((1 - 0.0005) * (1 - 0.0002))
    assert row.status == "closed"
    assert row.exit_reason == "breakeven"
    assert bool(row.breakeven_armed) is True
    assert row.breakeven_time == DECISION + STEP + STEP
    assert row.ambiguous_bars == 1
    assert not row.gap_stop
    assert row.exit_raw_price == pytest.approx(be_raw)
    # Activation did not retroactively stop the activation bar.
    assert row.trigger_time == DECISION + 2 * STEP
    assert row.exit_time == DECISION + 2 * STEP + STEP
    assert row.label_available_time == DECISION + 2 * STEP + STEP
    assert row.exit_net_return == pytest.approx(0.0, abs=1e-12)
    assert row.r_return == pytest.approx(0.0, abs=1e-12)
    assert row.initial_risk_price == pytest.approx(risk)
    assert row.mfe_r >= 1.5
    # Old stop is evaluated first: a bar that also touches the old hard stop
    # exits there instead of arming breakeven.
    old_stop_first = set_bar(frame, DECISION + STEP, open=101, high=105, low=98, close=99)
    other = labels(old_stop_first, policy).loc[17]
    assert other.exit_reason == "hard_stop"
    assert bool(other.breakeven_armed) is False
    assert other.ambiguous_bars == 0


@pytest.mark.parametrize("side,sign", [("B", 1), ("S", -1)])
def test_breakeven_stop_covers_fees_and_slippage_exact(side, sign):
    costs = NominalCosts(taker_fee=0.001, slippage=0.0005)
    policy = quiet_policy(hard_stop=False, breakeven_r=1.5)
    frame = make_frame()
    entry_price = 100.0 * (1 + sign * costs.slippage)
    risk = min(1.5, 0.025 * entry_price)
    trigger = entry_price + sign * 1.5 * risk
    be_raw = entry_price * (sign + costs.taker_fee) / (
        (sign - costs.taker_fee) * (1 - sign * costs.slippage)
    )
    if sign == 1:
        frame = set_bar(frame, DECISION + STEP, open=99, high=105, low=95, close=104)
        activation_high = frame.loc[frame.date.eq(DECISION + STEP), "high"].iloc[0]
        assert activation_high >= trigger
        frame = set_bar(
            frame,
            DECISION + 2 * STEP,
            open=be_raw + 0.5,
            high=be_raw + 0.7,
            low=be_raw - 0.5,
            close=be_raw + 0.2,
        )
    else:
        frame = set_bar(frame, DECISION + STEP, open=100, high=100, low=95, close=96)
        activation_low = frame.loc[frame.date.eq(DECISION + STEP), "low"].iloc[0]
        assert activation_low <= trigger
        frame = set_bar(
            frame,
            DECISION + 2 * STEP,
            open=be_raw - 0.5,
            high=be_raw + 0.5,
            low=be_raw - 0.7,
            close=be_raw - 0.2,
        )
    row = labels(frame, policy, side=side, costs=costs).loc[17]
    assert row.status == "closed" and row.exit_reason == "breakeven"
    assert not row.gap_stop
    assert row.exit_raw_price == pytest.approx(be_raw)
    exit_price = be_raw * (1 - sign * costs.slippage)
    assert row.exit_price == pytest.approx(exit_price)
    assert row.exit_net_return == pytest.approx(0.0, abs=1e-12)
    assert row.gross_return > 0
    assert row.fee_return > 0
    assert row.gross_return == pytest.approx(sign * (exit_price - entry_price) / entry_price)
    assert row.fee_return == pytest.approx(costs.taker_fee * (entry_price + exit_price) / entry_price)


@pytest.mark.parametrize("side,sign", [("B", 1), ("S", -1)])
def test_ma_opposite_close_exits_at_next_15m_open_no_lookahead(side, sign):
    base = pd.Timestamp("2024-12-31 00:00:00", tz="UTC")
    frame = make_frame(bars=96, base=base)
    decision = base + pd.Timedelta(hours=8)
    # Complete 4h candle 08:00-12:00 closes at 99 (long) / 101 (short) on its
    # last 15m bar. MA(2) over closes 100 and 99/101 is 99.5/100.5.
    close_value = 100 - sign
    frame = set_bar(
        frame,
        base + pd.Timedelta(hours=12) - STEP,
        open=100,
        high=max(100, close_value),
        low=min(100, close_value),
        close=close_value,
    )
    next_open = base + pd.Timedelta(hours=12)
    frame = set_bar(frame, next_open, open=90, high=90, low=90, close=90)
    policy = quiet_policy(ma=2)
    row = labels(frame, policy, side=side, decision=decision).loc[17]
    assert row.status == "closed"
    assert row.exit_reason == "ma"
    assert row.trigger_time == next_open
    assert row.exit_time == next_open
    assert row.label_available_time == next_open
    assert row.exit_raw_price == 90.0
    assert row.exit_price == pytest.approx(90.0 * (1 - sign * 0.0002))
    assert row.holding_hours == pytest.approx(4.0)
    assert not row.gap_stop


def test_close_execution_legacy_uses_observed_close():
    base = pd.Timestamp("2024-12-31 00:00:00", tz="UTC")
    frame = make_frame(bars=96, base=base)
    decision = base + pd.Timedelta(hours=8)
    close_time = base + pd.Timedelta(hours=12)
    frame = set_bar(frame, close_time - STEP, open=100, high=100, low=99, close=99)
    frame = set_bar(frame, close_time, open=90, high=90, low=90, close=90)
    policy = quiet_policy(ma=2, close_execution=True)
    row = labels(frame, policy, decision=decision).loc[17]
    assert row.status == "closed" and row.exit_reason == "ma"
    assert row.exit_raw_price == 99.0
    assert row.exit_time == close_time
    assert row.label_available_time == close_time
    assert row.trigger_time == close_time


def test_censored_vs_unfilled_and_empty_labels_and_index_preservation():
    frame = make_frame(bars=32)
    cutoff = frame.date.iloc[-1] + STEP
    decisions = pd.Series([DECISION, cutoff], index=[10, 20])
    atr = pd.Series([1.0, 1.0], index=[10, 20])
    out = NominalMarket(frame, quiet_policy()).labels(decisions, "B", atr)
    assert out.index.tolist() == [10, 20]
    assert list(out.columns) == list(RESULT_COLUMNS)
    censored = out.loc[10]
    unfilled = out.loc[20]
    entry_price = 100.0 * (1 + 0.0002)
    assert censored.status == "right_censored"
    assert censored.entry_time == DECISION
    assert censored.entry_price == pytest.approx(entry_price)
    assert pd.isna(censored.exit_time)
    assert pd.isna(censored.label_available_time)
    assert pd.isna(censored.exit_price)
    assert pd.isna(censored.exit_raw_price)
    assert pd.isna(censored.exit_reason)
    assert pd.isna(censored.trigger_time)
    assert pd.isna(censored.holding_hours)
    assert censored.observed_holding_hours == pytest.approx((cutoff - DECISION) / pd.Timedelta(hours=1))
    assert pd.isna(censored.exit_net_return)
    assert pd.isna(censored.gross_return)
    assert pd.isna(censored.fee_return)
    assert pd.isna(censored.r_return)
    assert censored.mark_time == cutoff
    assert censored.mark_price == 100.0
    assert censored.unrealized_return == pytest.approx((100.0 - entry_price) / entry_price)
    assert np.isfinite(censored.mae_return) and np.isfinite(censored.mfe_return)
    assert np.isfinite(censored.mae_r) and np.isfinite(censored.mfe_r)
    assert unfilled.status == "unfilled"
    assert unfilled.decision_time == cutoff
    assert pd.isna(unfilled.entry_time)
    assert pd.isna(unfilled.entry_price)
    assert pd.isna(unfilled.initial_risk_price)
    assert pd.isna(unfilled.mark_time)
    for column in ("decision_time", "entry_time", "exit_time", "label_available_time", "trigger_time"):
        assert str(out[column].dt.tz) == "UTC"
    empty_decisions = pd.Series([], index=pd.Index([], dtype="int64"), dtype="datetime64[ns, UTC]")
    empty_atr = pd.Series([], dtype=float)
    empty = NominalMarket(frame, quiet_policy()).labels(empty_decisions, "S", empty_atr)
    assert empty.empty and list(empty.columns) == list(RESULT_COLUMNS)
    for column in ("decision_time", "entry_time", "exit_time", "label_available_time", "trigger_time"):
        assert str(empty[column].dt.tz) == "UTC"
    # Duplicate input indices are preserved in order.
    dup_decisions = pd.Series([DECISION, cutoff], index=[5, 5])
    dup_atr = pd.Series([1.0, 1.0], index=[5, 5])
    dup = NominalMarket(frame, quiet_policy()).labels(dup_decisions, "B", dup_atr)
    assert dup.index.tolist() == [5, 5]
    assert dup.status.tolist() == ["right_censored", "unfilled"]


def test_fixed_initial_risk_and_parameter_errors_at_labels():
    # stop_cap binds: ATR 10 * 1.5 = 15 is capped at 2.5% of entry fill.
    frame = make_frame()
    frame = set_bar(frame, DECISION + STEP, open=100, high=100, low=90, close=100)
    policy = quiet_policy(hard_stop=True, atr_multiple=1.5, stop_cap=0.025)
    row = labels(frame, policy, atr=10.0).loc[17]
    entry_price = 100.0 * (1 + 0.0002)
    risk = 0.025 * entry_price
    assert row.initial_risk_price == pytest.approx(risk)
    assert row.initial_risk_fraction == pytest.approx(0.025)
    assert row.r_return == pytest.approx(row.exit_net_return / 0.025)
    assert row.mae_r == pytest.approx(row.mae_return / 0.025)
    assert row.mfe_r == pytest.approx(row.mfe_return / 0.025)
    # Also capped/uncapped D is the same denominator for a profitable MA exit.
    base = pd.Timestamp("2024-12-31 00:00:00", tz="UTC")
    ma_frame = make_frame(bars=96, base=base)
    decision = base + pd.Timedelta(hours=8)
    close_time = base + pd.Timedelta(hours=12)
    ma_frame = set_bar(ma_frame, close_time - STEP, open=100, high=100, low=99, close=99)
    ma_frame = set_bar(ma_frame, close_time, open=90, high=90, low=90, close=90)
    ma_row = labels(ma_frame, quiet_policy(ma=2), decision=decision, atr=0.5).loc[17]
    ma_entry = 100.0 * (1 + 0.0002)
    ma_risk = 1.5 * 0.5
    assert ma_row.initial_risk_price == pytest.approx(ma_risk)
    assert ma_row.r_return == pytest.approx(ma_row.exit_net_return * ma_entry / ma_risk)
    # Invalid labels arguments.
    market = NominalMarket(frame, policy)
    with pytest.raises(ValueError):
        market.labels(pd.Series([DECISION], index=[0]), "X", pd.Series([1.0], index=[0]))
    naive = pd.Series([pd.Timestamp("2025-01-01 04:00:00")], index=[0])
    with pytest.raises(ValueError):
        market.labels(naive, "B", pd.Series([1.0], index=[0]))
    off_boundary = pd.Series([DECISION + STEP], index=[0])
    with pytest.raises(ValueError):
        market.labels(off_boundary, "B", pd.Series([1.0], index=[0]))
    with pytest.raises(ValueError):
        market.labels(pd.Series([market.cutoff + FOUR_HOURS], index=[0]), "B", pd.Series([1.0], index=[0]))
    for bad_atr in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            labels(frame, policy, atr=bad_atr)


def test_stagnation_and_max_holding_schedule_next_open_exit():
    base = pd.Timestamp("2024-12-31 00:00:00", tz="UTC")
    frame = make_frame(bars=128, base=base)
    decision = base + pd.Timedelta(hours=4)
    # 4h closes post entry: first close at 08:00 (100), second at 12:00 (100).
    # Entry fill is 100.0002, so close 100 is a small adverse move <= 0.1%.
    policy = quiet_policy(stagnation_bars=1, min_move_pct=0.1)
    row = labels(frame, policy, decision=decision).loc[17]
    assert row.status == "closed" and row.exit_reason == "stagnation"
    assert row.trigger_time == base + pd.Timedelta(hours=8)
    assert row.exit_time == base + pd.Timedelta(hours=8)
    assert row.label_available_time == base + pd.Timedelta(hours=8)
    assert row.exit_raw_price == 100.0
    assert row.holding_hours == pytest.approx(4.0)
    held = quiet_policy(max_holding_bars=2)
    row = labels(frame, held, decision=decision).loc[17]
    assert row.status == "closed" and row.exit_reason == "max_holding"
    assert row.trigger_time == base + pd.Timedelta(hours=12)
    assert row.exit_time == base + pd.Timedelta(hours=12)
    assert row.exit_raw_price == 100.0
    assert row.holding_hours == pytest.approx(8.0)
