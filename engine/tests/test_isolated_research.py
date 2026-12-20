"""Contract checks for the offline runner with no external feeds or model fits."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

study = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/research-isolated-trend.py"))


def test_offline_range_trims_before_analyzing_and_keeps_latest_folds(tmp_path):
    args = SimpleNamespace(
        data=tmp_path / "bars.feather", marks=tmp_path / "m.feather", funding=tmp_path / "rates.csv"
    )
    end = pd.Timestamp("2026-12-20", tz="UTC")
    dates = pd.date_range(end=end, periods=1100 * 96 + 2, freq="15min")
    bars = pd.DataFrame({"date": dates, "close": 10.0})
    bars.to_feather(args.data)
    bars.to_feather(args.marks)
    args.funding.write_text("instrument_name,funding_time,funding_rate\nBTC-USDT-SWAP,0,0.0001\n")
    plan = {"end_exclusive": end.isoformat(), "fit_window": "1y", "history_days": 1095}
    frame, marks, _, full_folds = study["load_inputs"](args, plan)
    assert len(frame) == len(marks) == 1095 * 96
    assert len(full_folds) == 8 and full_folds[0]["val_start"] == end - pd.Timedelta(days=730)
    short = dict(plan, history_days=900)
    frame, marks, _, folds = study["load_inputs"](args, short)
    assert len(frame) == len(marks) == 900 * 96
    assert frame.date.iloc[0] == end - pd.Timedelta(days=900)
    assert frame.date.iloc[-1] == end - pd.Timedelta(minutes=15)
    assert len(folds) == 5
    for x, y in zip(folds, full_folds[-5:], strict=True):
        assert (x["val_start"], x["val_end"]) == (y["val_start"], y["val_end"])
    assert folds[-1]["val_end"] == end - pd.Timedelta(days=10)
    with pytest.raises(ValueError, match="Not enough"):
        study["load_inputs"](args, dict(short, fit_window="3y"))
    bars.drop(index=len(bars) - 10).to_feather(args.marks)
    with pytest.raises(ValueError, match="cover"):
        study["load_inputs"](args, short)


def test_both_benchmarks_keep_empty_periods_and_require_complete_follow_up():
    pool = pd.DataFrame(
        {
            "leg": [1, 1, 2, 2],
            "fold": [0, 0, 1, 1],
            "rule": [True, False, False, True],
            "status": "closed",
            "liquidated": [False, False, False, True],
            "exit_reason": ["ma", "ma", "ma", "liquidation"],
            "holding_hours": 4.0,
            "exit_net_return": [0.08, 0, 0.0105, -0.0505],
            "matched_count": 2,
            "matched_mean": [0.04, 0.04, -0.02, -0.02],
        }
    )
    cfg = dict(seed=9, random_draws=10000)
    result = study["summarize"](pool, "rule", 3, cfg)
    assert result["alerts"] == result["closed"] == 2 and result["liquidations"] == 1
    assert result["mean"] == pytest.approx((0.08 - 0.0505) / 2)
    assert result["same_leg"] == pytest.approx(0.01)
    assert result["random_mean"] == pytest.approx(0.01, abs=0.001)
    assert result["beats_same_leg"] == result["positive_folds"] == 1
    assert result["folds"][2]["alerts"] == 0 and np.isnan(result["folds"][2]["mean"])
    pool.loc[1, "status"] = "right_censored"
    assert study["summarize"](pool, "rule", 3, cfg)["control_status"] == "incomplete_follow_up"
    pool.loc[1, "rule"] = True
    with pytest.raises(ValueError, match="Repeated"):
        study["summarize"](pool, "rule", 3, cfg)
