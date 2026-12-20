"""Guard the offline SqueezeExpansion study's timing and randomization assumptions."""

import runpy
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

diagnostics = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "analyze-squeeze-ma48.py"))


def test_phase_uses_last_complete_utc_day_including_exact_midnight():
    grid = pd.date_range("2022-01-01", periods=400 * 96, freq="15min", tz="UTC")
    frame = pd.DataFrame({"date": grid, "open": 1, "high": 1, "low": 1, "close": 1.0, "volume": 1})
    midnight = grid[-96]
    decisions = pd.Series([midnight - pd.Timedelta(hours=4), midnight, midnight + pd.Timedelta(hours=8)])
    frame.loc[frame.date.eq(midnight - pd.Timedelta(minutes=15)), "close"] = 10
    frame.loc[frame.date.ge(midnight), "close"] = 0.1
    actual = diagnostics["phases"](frame, decisions)
    assert actual.phase.tolist() == ["mixed", "up", "up"]
    assert actual.daily_close.tolist() == [1, 10, 10]
    pd.testing.assert_frame_equal(actual, diagnostics["phases"](frame[frame.date < midnight], decisions))


def test_breakout_uses_prior_high_and_only_first_trigger_per_leg():
    prices = np.repeat([100, 100, 100, 101, 102, 105], 16)
    grid = pd.date_range("2024-01-01", periods=len(prices), freq="15min", tz="UTC")
    frame = pd.DataFrame(
        {"date": grid, "open": prices, "high": prices, "low": prices, "close": prices, "volume": 1}
    )
    pool = pd.DataFrame(
        {
            "decision_time": grid[32::16].append(pd.DatetimeIndex([grid[-1] + pd.Timedelta(minutes=15)])),
            "leg": [0, 0, 0, 0, 1],
        }
    )
    mask = diagnostics["first_breakouts"](frame, pool, {"range_lookback": 2, "breakout_bps": 0})
    assert mask.tolist() == [False, False, True, False, True]


def test_exact_marginals_match_enumeration_with_shared_legs_and_forced_choices():
    options = [(1, 2, 3), (2, 3), (1, 4, 5), (4,), (6, 7), (5, 6, 8)]
    valid = [x for x in product(*options) if len(set(x)) == len(options)]
    weights = diagnostics["assignment_weights"](options)
    for i, marginal in enumerate(weights):
        counts = Counter(x[i] for x in valid)
        assert marginal == pytest.approx({key: count / len(valid) for key, count in counts.items()})
    with pytest.raises(ValueError, match="distinct"):
        diagnostics["assignment_weights"]([(1,), (1,)])


def test_random_weights_legs_equally_before_times_and_excludes_wrong_context():
    pool = pd.DataFrame(
        {
            "rule": [True] + [False] * 6,
            "leg": [1, 1, 2, 1, 1, 1, 1],
            "fold": [0, 0, 0, 1, 0, 0, 0],
            "age": ["0-24"] * 4 + ["72+", "0-24", "0-24"],
            "above_ma": [True] * 5 + [False, True],
            "phase": ["up"] * 6 + ["down"],
            "exit_net_return": [0.01, -0.03, 0.07, 1.0, 1.0, 1.0, 1.0],
            "holding_hours": 12,
            "net_after_funding": 0,
            "with_timeout": 0,
            "next_open_24h_net": 0,
        }
    )
    row = diagnostics["match"](pool, "rule").iloc[0]
    assert row.times == 2 and row.possible_legs == 2
    assert row.timing_random == pytest.approx(-0.01)
    assert row.phase_random == pytest.approx(0.03)
    assert row.timing_excess == pytest.approx(0.02)


def test_paired_bootstrap_weights_each_alert_and_never_assigns_zero_to_empty_periods(monkeypatch):
    sampler = diagnostics["block_intervals"]
    monkeypatch.setitem(sampler.__globals__, "DRAWS", 1000)
    data = pd.DataFrame({"fold": [0, 0, 2], "exit_net_return": [0.01, 0.01, 0.04]})
    for key in [
        "broad_excess",
        "phase_excess",
        "timing_excess",
        "net_after_funding",
        "funded_excess",
        "timeout_delta",
        "timeout_excess_delta",
        "fixed_delta",
        "breakout_delta",
    ]:
        data[key] = -0.005
    out = sampler(data, 3, 1)
    np.testing.assert_allclose(out["timing_excess"], [-0.005, -0.005])
    np.testing.assert_allclose(out["exit_net_return"], [0.01, 0.04])
    # A block as long as the entire calendar contains all three alerts, once each.
    np.testing.assert_allclose(sampler(data, 3, 3)["exit_net_return"], [0.02, 0.02])
