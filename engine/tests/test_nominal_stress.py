"""Funding uncertainty and separate isolated stress on fixed nominal paths."""

import numpy as np
import pandas as pd
import pytest

from btc_select.nominal_stress import fixed_risk_account, stress_outcome


def inputs():
    times = pd.date_range("2025-01-01", periods=96, freq="15min", tz="UTC")
    frame = pd.DataFrame(dict(date=times, open=100.0, high=100.0, low=100.0, close=100.0, volume=1.0))
    row = dict(side="B", status="closed", entry_time=times[0], exit_time=times[64], entry_price=100.0,
               exit_price=102.0, exit_raw_price=102.0, exit_reason="ma", gap_stop=False,
               exit_net_return=0.01899, initial_risk_price=2.0, mae_return=0.01)
    rates = pd.Series([0.001, 0.001], index=times[[32, 64]])
    return row, frame, frame.copy(), rates


def test_funding_only_excludes_the_normal_exit_and_entry_boundary():
    row, frame, marks, rates = inputs()
    rates.loc[frame.date[0]] = 0.1
    result = stress_outcome(row, frame, marks, rates.sort_index())
    assert result["funding_cost"] == pytest.approx(0.001)
    assert result["net_after_funding"] == pytest.approx(0.01799)


def test_missing_and_irregular_funding_stay_unknown():
    row, frame, marks, rates = inputs()
    result = stress_outcome(row, frame, marks, rates.iloc[1:])
    assert result["status"] == "missing_funding" and np.isnan(result["net_after_funding"])
    rates.loc[frame.date[16] + pd.Timedelta(seconds=1)] = 0.0
    result = stress_outcome(row, frame, marks, rates.sort_index())
    assert result["status"] == "missing_funding"


def test_dynamic_liquidation_uses_funding_but_does_not_deduct_it_twice():
    row, frame, marks, rates = inputs()
    marks.loc[33, "low"] = 95.5  # Above original 95.4294 line, below fee-raised line.
    result = stress_outcome(row, frame, marks, rates, leverage=20)
    assert result["liquidated"]
    assert result["exit_time"] == frame.date[34]
    assert result["net_after_funding"] == pytest.approx(-0.0505)
    assert result["funding_cost"] == pytest.approx(0.001)


def test_mark_extreme_on_normal_open_exit_cannot_liquidate_earlier_position():
    row, frame, marks, rates = inputs()
    marks.loc[64, "low"] = 1
    assert not stress_outcome(row, frame, marks, rates, leverage=20)["liquidated"]


def test_unresolved_nominal_trade_cannot_become_a_closed_stress_sample():
    row, frame, marks, rates = inputs()
    row["status"] = "right_censored"
    assert stress_outcome(row, frame, marks, rates, leverage=20)["status"] == "right_censored"


def test_censored_nominal_trade_still_checks_known_liquidation_path():
    row, frame, marks, rates = inputs()
    row["status"] = "right_censored"
    marks.loc[33, "low"] = 94
    result = stress_outcome(row, frame, marks, rates, leverage=20)
    assert result["status"] == "closed" and result["liquidated"]


def test_exit_open_gap_uses_opening_mark_and_no_future_extrema():
    row, frame, marks, rates = inputs()
    marks.loc[64, "open"] = 94
    assert stress_outcome(row, frame, marks, rates, leverage=20)["liquidated"]


def test_gap_stop_delay_reaches_the_following_open():
    row, frame, marks, rates = inputs()
    row.update(exit_reason="hard_stop", gap_stop=True)
    frame.loc[65, "open"] = 90.0
    result = stress_outcome(row, frame, marks, rates, delay_stop=True, stop_slippage=0.0)
    assert result["exit_time"] == frame.date[65]
    assert result["exit_price"] == 90.0


def test_gap_stop_checks_the_opening_liquidation_price_only():
    row, frame, marks, rates = inputs()
    row.update(exit_reason="hard_stop", gap_stop=True)
    marks.loc[64, "low"] = 1.0
    assert not stress_outcome(row, frame, marks, rates, leverage=20)["liquidated"]
    marks.loc[64, "open"] = 94.0
    result = stress_outcome(row, frame, marks, rates, leverage=20)
    assert result["liquidated"]
    assert result["exit_time"] == frame.date[64]
    assert result["ambiguous_liquidation_stop"] == 1


def test_one_position_account_keeps_fixed_risk_and_cash_reservation():
    row, _, _, _ = inputs()
    other = dict(row, entry_time=row["entry_time"] + pd.Timedelta(hours=4))
    late = dict(row, entry_time=row["exit_time"], exit_time=row["exit_time"] + pd.Timedelta(hours=4))
    report = fixed_risk_account(pd.DataFrame([row, other, late]))
    assert report["accepted"] == 2 and report["skipped_overlap_or_cash"] == 1
    assert report["max_planned_loss"] <= 250.000001
    assert report["rows"][0]["notional"] == report["rows"][1]["notional"]
    assert report["rows"][0]["notional"] <= 25000
