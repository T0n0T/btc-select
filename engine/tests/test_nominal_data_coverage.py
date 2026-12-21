"""Funding refresh coverage exposes gaps without substituting zero rates."""

import importlib.util
from pathlib import Path

import pandas as pd


def test_funding_coverage_keeps_missing_and_irregular_timestamps():
    path = Path(__file__).resolve().parents[2] / "scripts/prepare-ma-risk-data.py"
    spec = importlib.util.spec_from_file_location("nominal_prepare", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    times = pd.to_datetime(["2025-01-01T08:00Z", "2025-01-01T12:00Z"], utc=True)
    rates = pd.DataFrame(dict(instrument_name="BTC-USDT-SWAP", funding_time=times.as_unit("ms").asi8, funding_rate=0.0))
    report = module.funding_coverage(rates, pd.Timestamp("2025-01-01T00:00Z"), pd.Timestamp("2025-01-02T00:00Z"))
    assert report["expected_interior_8h_times"] == 2
    assert report["missing_count"] == 1 and report["irregular_count"] == 1
    assert report["missing_standard_8h_utc"] == ["2025-01-01T16:00:00+00:00"]
    assert len(report["warnings"]) == 2
