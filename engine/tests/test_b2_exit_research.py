import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

from btc_select.b2_exit_research import B2ExitMarket, B2ExitPolicy, declared_exit_policies, exit_metrics
from btc_select.b2_exit_validation import audit_replay, funding_result, quarter_block_interval, random_comparison


def market(n=8, overrides=()):
    dates = pd.date_range("2024-01-01", periods=n * 16, freq="15min", tz="UTC")
    bars = pd.DataFrame(dict(date=dates, open=100.0, high=101.0, low=99.0, close=100.0, volume=1.0))
    for index, op, high, low, close in overrides:
        bars.loc[index, ["open", "high", "low", "close"]] = [op, high, low, close]
    data = B2ExitMarket(bars)
    data.atr = np.full(n, 2.0)  # The tests inject indicator state so price paths can remain small.
    return data


def run(data, policy, signal=0):
    return data.path(signal, policy, end=len(data.dates))


def test_declared_budget_and_baseline():
    policies = declared_exit_policies()
    assert len({policy.name for policy in policies}) == len(policies) == 10
    assert policies[0] == B2ExitPolicy("hold_6_baseline", 6)


def test_fixed_hold_exits_at_open_and_does_not_use_that_candles_extrema():
    data = market(overrides=[(64, 106, 500, 10, 106)])
    row = run(data, B2ExitPolicy("time", 3))
    assert row["entry_time"] == data.dates[16]
    assert row["exit_time"] == data.dates[64]
    assert row["holding_hours_upper"] == 12
    assert row["initial_risk_price"] == 3.0
    assert row["initial_risk_reference_only"]
    assert row["net_return"] == pytest.approx(0.0585170382215411, abs=1e-14)
    assert row["r_return"] == pytest.approx(row["net_return"] / row["initial_risk_fraction"])
    assert row["mfe_best_return"] < 0.06
    assert row["mae_worst_return"] > -0.02


def test_stop_first_when_both_barriers_are_touched_in_one_15m_bar():
    data = market(overrides=[(18, 100, 114, 82, 100)])
    row = run(data, B2ExitPolicy("bracket", 3, hard_stop=True, target_r=2))
    assert row["status"] == "closed"
    assert row["exit_reason"] == "hard_stop"
    assert row["exit_raw_price"] == pytest.approx(97.02)
    assert row["ambiguous_bars"] == 1
    assert row["initial_risk_reference_only"] is False
    assert row["label_available_time"] == data.dates[19]
    assert row["mae_worst_return"] < row["mae_return"]
    assert row["mfe_best_return"] > row["mfe_return"]
    assert row["r_return"] < -1


def test_earlier_target_wins_when_the_stop_is_in_a_later_15m_bar_of_same_4h():
    data = market(overrides=[(18, 100, 108, 99, 100), (29, 100, 101, 80, 100)])
    row = run(data, B2ExitPolicy("bracket", 3, hard_stop=True, target_r=2))
    assert row["exit_reason"] == "take_profit"
    assert row["exit_time"] == data.dates[18]
    assert row["ambiguous_bars"] == 0
    assert 1.9 < row["r_return"] < 2


def test_trailing_high_cannot_move_a_stop_until_the_4h_bar_has_closed():
    data = market(overrides=[(17, 100, 120, 99, 100), (32, 118, 120, 114, 118)])
    row = run(data, B2ExitPolicy("trail", 4, trail_atr=2.5))
    assert row["exit_reason"] == "trailing_stop"
    assert row["exit_time"] == data.dates[32]
    assert row["exit_raw_price"] == 115
    assert row["initial_stop_price"] == pytest.approx(95.02)


def test_gap_beyond_stop_uses_lower_open_with_no_later_extrema():
    data = market(overrides=[(21, 90, 140, 1, 100)])
    row = run(data, B2ExitPolicy("hard", 3, hard_stop=True))
    assert row["gap_stop"] is True
    assert row["exit_raw_price"] == 90
    assert row["exit_time"] == row["label_available_time"] == data.dates[21]
    assert row["mae_worst_return"] > -0.11
    assert row["mfe_best_return"] < 0.02


def test_structure_close_exits_at_the_next_open_and_allows_reentry():
    data = market(overrides=[(31, 100, 101, 94, 95), (32, 96, 101, 95, 100)])
    data.features["st_l"] = 98.0
    rows = data.replay([0, 1], B2ExitPolicy("structure", 3, close_below="st_l"), end=data.cutoff)
    assert rows[0]["exit_reason"] == "st_l_close"
    assert rows[0]["exit_raw_price"] == 96
    assert rows[0]["exit_time"] == rows[1]["entry_time"] == data.dates[32]


def test_suppressed_entries_never_contribute_a_fill():
    data = market()
    rows = data.replay([0, 1, 3], B2ExitPolicy("time", 3), end=data.cutoff)
    assert [row["status"] for row in rows] == ["closed", "overlap_suppressed", "closed"]
    assert pd.isna(rows[1]["net_return"])
    assert pd.isna(rows[1]["entry_time"])
    assert exit_metrics(rows)["closed"] == 2


def test_exact_boundary_intrabar_settlement_is_purged_and_open_fill_is_never_read():
    data = market(overrides=[(31, 100, 101, 90, 100), (32, 500, 501, 499, 500)])
    end = data.dates[32]
    stopped = data.replay([0], B2ExitPolicy("stop", 2, hard_stop=True), end=end, purge_boundary=True)[0]
    timed = data.replay([0, 1], B2ExitPolicy("time", 1), end=end, purge_boundary=True)
    assert stopped["label_available_time"] == end
    assert stopped["period_purged"]
    assert [r["status"] for r in timed] == ["right_censored", "unfilled"]
    assert all(row["period_purged"] for row in timed)
    assert timed[0]["pending_exit_reason"] == "time_cap"
    assert pd.isna(timed[0]["exit_raw_price"])
    assert timed[0]["mae_worst_return"] > -0.11


def test_loader_rejects_gaps_and_partial_periods():
    data = market()
    with pytest.raises(ValueError, match="Continuous"):
        B2ExitMarket(data.execution.drop(index=20))
    incomplete = pd.concat([data.execution.iloc[:16], data.execution.iloc[32:]])
    with pytest.raises(ValueError, match="Continuous"):
        B2ExitMarket(incomplete)


@pytest.mark.parametrize("policy", declared_exit_policies(), ids=lambda policy: policy.name)
def test_independent_audit_agrees_on_paths_with_open_gaps_and_ambiguous_fills(policy):
    data = market(
        n=20, overrides=[(18, 101, 110, 90, 100), (32, 115, 116, 114, 115), (48, 91, 93, 90, 92)],
    )
    data.features["st_l"] = 99.0
    data.features["lt_r"] = 98.0
    indices = [0, 1, 3, 19]
    rows = data.replay(indices, policy, end=data.cutoff)
    assert audit_replay(data, policy, indices, rows, end=data.cutoff) < 1e-12
    broken = [{**row} for row in rows]
    closed = next(row for row in broken if row["status"] == "closed")
    closed["net_return"] += 0.01
    with pytest.raises(AssertionError, match="net_return"):
        audit_replay(data, policy, indices, broken, end=data.cutoff)


def test_funding_counts_interior_and_bounds_ambiguous_open_settlements():
    datetimes = pd.date_range("2024-01-01", periods=3, freq="8h", tz="UTC")
    row = dict(status="closed", entry_time=datetimes[0], exit_time=datetimes[2], exit_timing="open",
               net_return=0.01, entry_fill_price=100.0)
    rates = pd.Series([0.001, -0.002, -0.003], index=datetimes)
    marks = pd.Series(100.0, index=datetimes)
    result = funding_result(row, rates, marks, fee=0)
    assert result["funding_events"] == 1
    assert result["net_after_funding"] == pytest.approx(0.012)
    assert result["net_after_funding_low"] == pytest.approx(0.011)
    assert result["net_after_funding_high"] == pytest.approx(0.015)
    assert np.isnan(funding_result(row, rates.drop(datetimes[1]), marks, fee=0)["net_after_funding"])
    assert np.isnan(funding_result(row, rates.iloc[:0], marks, fee=0)["net_after_funding"])


def test_quarter_bootstrap_keeps_empty_quarters_and_never_treats_them_as_trades():
    start = pd.Timestamp("2025-01-01T00:00:00Z")
    end = pd.Timestamp("2026-01-01T00:00:00Z")
    result = quarter_block_interval([start], [0.02], start, end)
    assert result["quarters"] == 4 and result["active"] == 1
    assert 0 < result["empty_draws"] < 10_000
    assert result["low"] == result["high"] == 0.02


def test_random_benchmark_audits_individual_paths_even_if_the_pool_overlaps():
    data = market(overrides=[(64, 102, 102, 99, 100), (80, 95, 101, 94, 100)])
    policy = B2ExitPolicy("time", 3)
    rows = data.replay([2], policy, end=data.cutoff)
    result = random_comparison(data, policy, rows, np.array([[0], [1]]), start=data.dates[0], end=data.cutoff)
    assert result["paths"] == result["draws"] == 2
    assert result["random_mean"] == pytest.approx(-0.0163780352375301, abs=1e-12)
    assert result["audit_error"] < 1e-12


def test_paper_replay_excludes_exact_freeze_time_and_rejects_changed_history(tmp_path):
    runner = run_path(str(Path(__file__).resolve().parents[2] / "scripts/research-b2-exits.py"))
    data = market(n=20)
    data.features.loc[[2, 3, 4], "cur_b2"] = True
    data.features["st_l"] = 100.5  # Candidate can close on the next 4h open.
    baseline, _, _, _, candidate, *_ = declared_exit_policies()
    prefix = data.execution.iloc[:3 * 16]
    freeze = {
        "version": 1, "instrument": "BTC-USDT-SWAP", "source_sha256": runner["source_hashes"](),
        "entry": runner["json"].loads(runner["json"].dumps(runner["asdict"](runner["B2Params"]()))),
        "frozen_at": data.dates[4 * 16].isoformat(), "data_cutoff": data.dates[3 * 16].isoformat(),
        "data_sha256": runner["market_digest"](prefix), "baseline": runner["asdict"](baseline),
        "candidate": runner["asdict"](candidate), "fee_rate": data.fee, "slippage": data.slippage,
        "initial_risk_atr": runner["INITIAL_RISK_ATR"],
    }
    output = tmp_path / "paper.csv"
    args = SimpleNamespace(trades=output)
    missing = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    runner["paper"](args, data, freeze, missing, missing)
    rows = pd.read_csv(output, parse_dates=["decision_time"])
    assert len(rows) == 2
    assert set(rows.decision_time) == {data.dates[5 * 16]}
    assert rows.net_after_funding.isna().all()
    assert rows.freeze_id.nunique() == 1
    altered = data.execution.copy()
    altered.loc[0, "volume"] = 2
    with pytest.raises(ValueError, match="history prefix"):
        runner["paper"](args, B2ExitMarket(altered), freeze, missing, missing)
