import pandas as pd
import pytest
from btc_select.research.snapshots import create_snapshot, load_snapshot


def frame():
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=96 * 821, freq="15min", tz="UTC"),
            "open": 100.0,
            "high": 102.0,
            "low": 98.0,
            "close": 101.0,
            "volume": 2.0,
        }
    )


def test_snapshot_freezes_content_and_separates_research(tmp_path):
    original = frame()
    saved = create_snapshot(tmp_path, original, "BTC")
    research = load_snapshot(tmp_path, saved["snapshot_id"])
    assert len(research) == 96 * 456
    assert research.date.max() < pd.Timestamp(saved["sealed_start"])
    original.loc[10, "close"] = 103
    other = create_snapshot(tmp_path, original, "BTC")
    assert other["snapshot_id"] != saved["snapshot_id"]
    assert load_snapshot(tmp_path, saved["snapshot_id"]).close.iloc[10] == 101
    assert len(load_snapshot(tmp_path, saved["snapshot_id"], sealed=True)) == len(original)


def test_snapshot_rejects_gaps_and_detects_tamper(tmp_path):
    data = frame()
    with pytest.raises(ValueError, match="连续"):
        create_snapshot(tmp_path, data.drop(index=100), "BTC")
    saved = create_snapshot(tmp_path, data, "BTC")
    path = tmp_path / "research" / "snapshots" / saved["snapshot_id"] / "research.feather"
    modified = pd.read_feather(path)
    modified.loc[0, "close"] = 0
    modified.to_feather(path)
    with pytest.raises(ValueError, match="内容"):
        load_snapshot(tmp_path, saved["snapshot_id"])
