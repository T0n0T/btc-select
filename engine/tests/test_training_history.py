"""Exercise the trailing limit before fold construction and after a frozen evaluation permit."""

import json
import pandas as pd
import pytest

from btc_select.ml.experiment_config import capabilities, resolve_config
from btc_select.research.reports import project_report
from btc_select.research.snapshots import create_snapshot, load_snapshot
from btc_select.ml.training import _apply_data_cutoff, train
from btc_select.ml.validation import STEP, split_research_and_sealed, training_history
from test_training import _install_fast_mock_strategy, _make_structured_ohlcv


def test_history_resolution_and_projection():
    assert resolve_config({})["history_days"] == capabilities()["history_days"]["default"] == 1095
    base = resolve_config({"history_days": "full"})
    assert resolve_config({}, baseline=base)["history_days"] == "full"
    assert resolve_config({"history_days": 900}, baseline=base)["history_days"] == 900
    assert project_report({}, base)["config"]["history_days"] == "full"
    for bad in (False, None, 0, -1, 819, 830.0, "1095", {}, []):
        with pytest.raises(ValueError, match="history_days"):
            resolve_config({"history_days": bad})


def test_snapshot_and_checkpoint_use_selected_days_without_moving_end(tmp_path):
    frame = _make_structured_ohlcv(days=1400, start="2020-01-01")
    original = frame.copy()
    selected = training_history(frame, 1095)
    assert len(selected) == 1095 * 96
    cp = {}
    _apply_data_cutoff(selected, cp)
    pd.testing.assert_frame_equal(selected, _apply_data_cutoff(frame, cp))
    saved = create_snapshot(tmp_path, frame.drop(index=1), "BTC")
    assert saved["research_bars"] == 730 * 96
    assert saved["sealed_bars"] == 365 * 96
    assert pd.Timestamp(saved["start"]) == selected.date.iloc[0]
    assert pd.Timestamp(saved["end_exclusive"]) == frame.date.iloc[-1] + STEP
    narrow = training_history(
        load_snapshot(tmp_path, saved["snapshot_id"]),
        820,
        research_boundary=pd.Timestamp(saved["sealed_start"]),
    )
    assert len(narrow) == 455 * 96
    assert narrow.date.iloc[0] == frame.date.iloc[-820 * 96]
    assert len(training_history(frame, "full")) == len(original)
    pd.testing.assert_frame_equal(frame, original)
    with pytest.raises(ValueError, match="连续"):
        create_snapshot(tmp_path, frame.drop(index=len(frame) - 100), "BTC")


def test_manual_and_research_ranges_match_through_deferred_evaluation(tmp_path, monkeypatch):
    _install_fast_mock_strategy(monkeypatch, sparse_s=False, czsc_helps=True)
    frame = _make_structured_ohlcv(days=1190)
    split = split_research_and_sealed(frame)
    opts = dict(symbol="BTC", strategy="Baseline", trials=1, threads=1, progress=lambda *_: None)
    config = {"history_days": 910, "features": {"czsc": False}, "windows": ["1y"]}
    r = train(
        split["research"],
        output=tmp_path / "r",
        research_only=True,
        config=config,
        research_boundary=split["sealed_start"],
        **opts,
    )
    assert r["data_range"]["research_bars"] == 545 * 96 and r["data_range"]["sealed_bars"] == 0
    f = train(
        split["research"],
        output=tmp_path / "f",
        config=config,
        research_boundary=split["sealed_start"],
        before_sealed=lambda: frame,
        frozen_selection=r["selection"],
        **opts,
    )
    m = train(frame, output=tmp_path / "m", config=config, frozen_selection=r["selection"], **opts)
    assert m["data_range"] == f["data_range"]
    assert m["metrics"] == f["metrics"]
    assert m["data_range"]["total_bars"] == 910 * 96
    assert m["data_range"]["sealed_bars"] == 365 * 96
    assert pd.Timestamp(m["data_range"]["start"]) == frame.date.iloc[-910 * 96]
    assert json.loads((tmp_path / "f/manifest.json").read_text())["config"]["history_days"] == 910


def test_cannot_change_range_when_resuming(tmp_path):
    (tmp_path / "checkpoint.json").write_text('{"history_days":1095,"stage":"init"}')
    with pytest.raises(ValueError, match="断点"):
        train(
            _make_structured_ohlcv(days=100),
            "BTC",
            "Baseline",
            tmp_path,
            1,
            1,
            lambda *_: None,
            history_days=890,
        )
