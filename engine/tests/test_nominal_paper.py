"""Prospective observations preserve the frozen prefix and ledger identity."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def paper(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[2] / "scripts/paper-ma-risk.py"
    spec = importlib.util.spec_from_file_location("nominal_paper", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    frame = pd.DataFrame(dict(
        date=pd.date_range("2025-01-01", periods=64, freq="15min", tz="UTC"),
        open=100.0, high=101.0, low=99.0, close=100.0, volume=1.0,
    ))

    def context(bars):
        return bars.assign(**{
            "%-spread_price_ma144_4h": np.resize([-1.0, 1.0], len(bars)),
            "%-atr_pct_4h": 0.02,
        })

    monkeypatch.setattr(module, "ma_context", context)
    frozen = dict(
        frozen_at_utc="2025-01-01T04:00Z", source_sha256={},
        data_prefix=dict(rows=len(frame), content_sha256=module.frame_checksum(frame)),
        config=dict(start_inclusive="2025-01-01T00:00Z",
                    policies=dict(hard_stop_ma48=dict(ma=2, hard_stop=True)),
                    costs=dict(taker_fee=0.0005, slippage=0.0002)),
    )
    args = SimpleNamespace(freeze=tmp_path / "freeze.json", data=tmp_path / "data.feather",
                           ledger=tmp_path / "ledger.jsonl", as_of="2025-01-03T00:00Z")
    args.freeze.write_text(json.dumps(frozen))
    frame.to_feather(args.data)
    return module, args, frozen, frame


def test_paper_is_post_freeze_only_idempotent_and_keeps_unfilled(paper):
    module, args, _, _ = paper
    first = module.observe(args)
    assert first["eligible_signals"] == 3 and first["appended_events"] == 3
    events = [json.loads(line) for line in args.ledger.read_text().splitlines()]
    assert min(pd.Timestamp(event["observation"]["decision_time"]) for event in events) > pd.Timestamp("2025-01-01T04:00Z")
    assert any(event["observation"]["status"] == "unfilled" for event in events)
    assert all(event["data_sha256"] == module.checksum(args.data) for event in events)
    assert module.observe(args)["appended_events"] == 0


def test_paper_rejects_modified_history_and_a_missing_prefix(paper):
    module, args, _, frame = paper
    frame.loc[0, "volume"] = 2.0
    frame.to_feather(args.data)
    with pytest.raises(ValueError, match="historical data prefix"):
        module.observe(args)
    frame.iloc[16:].reset_index(drop=True).to_feather(args.data)
    with pytest.raises(ValueError, match="frozen start"):
        module.observe(args)


def test_paper_observes_closed_15m_bars_after_newest_4h_signal(paper):
    module, args, _, frame = paper
    tail = frame.iloc[:8].copy()
    tail["date"] += pd.Timedelta(hours=16)
    pd.concat([frame, tail], ignore_index=True).to_feather(args.data)
    # The 17:45 candle has not closed at this observation time.
    args.as_of = "2025-01-01T17:59Z"
    module.observe(args)
    events = [json.loads(line) for line in args.ledger.read_text().splitlines()]
    newest = max(events, key=lambda event: event["observation"]["decision_time"])
    assert newest["observation"]["status"] == "right_censored"
    assert pd.Timestamp(newest["data_end_exclusive"]) == pd.Timestamp("2025-01-01T17:45Z")


def test_paper_ledger_cannot_mix_freezes_or_move_backwards(paper):
    module, args, frozen, _ = paper
    module.observe(args)
    args.as_of = "2025-01-02T00:00Z"
    with pytest.raises(ValueError, match="backwards"):
        module.observe(args)
    args.as_of = "2025-01-03T00:00Z"
    frozen["note"] = "different freeze"
    args.freeze.write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="different freeze"):
        module.observe(args)


def test_paper_rejects_undated_future_and_prefreeze_observations(paper):
    module, args, _, _ = paper
    for value, message in (("2025-01-03", "timezone-aware"),
                           ("2099-01-01T00:00Z", "future"),
                           ("2025-01-01T00:00Z", "precedes")):
        args.as_of = value
        with pytest.raises(ValueError, match=message):
            module.observe(args)


def test_paper_verifies_frozen_sources_before_creating_a_ledger(paper):
    module, args, frozen, _ = paper
    source = args.freeze.parent / "frozen-source.py"
    source.write_text("original\n")
    frozen["source_sha256"] = {str(source): module.checksum(source)}
    args.freeze.write_text(json.dumps(frozen))
    source.write_text("changed\n")
    with pytest.raises(ValueError, match="Frozen source changed"):
        module.observe(args)
    assert not args.ledger.exists()
