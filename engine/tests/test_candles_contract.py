"""Contract tests for canonical symbol, Feather naming, and 15m OHLCV normalization."""

from __future__ import annotations

import pandas as pd
import pytest

from btc_select.cli import _load_ohlcv
from btc_select.runtime.candles import (
    feather_filename,
    normalize_ohlcv_frame,
    normalize_symbol,
    to_freqai_pair,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("btc", "BTC"),
        ("BTC/USDT:USDT", "BTC"),
        ("ETH-USDT-SWAP", "ETH"),
        ("SOL_USDT_USDT", "SOL"),
        ("DOGE-USDT", "DOGE"),
    ],
)
def test_normalize_symbol_variants(raw: str, expected: str) -> None:
    assert normalize_symbol(raw) == expected
    assert feather_filename(raw) == f"{expected}_USDT_USDT-15m-futures.feather"


@pytest.mark.parametrize("raw", ["", "   ", "-USDT-SWAP", "_USDT_USDT"])
def test_normalize_symbol_rejects_empty(raw: str) -> None:
    with pytest.raises(ValueError):
        normalize_symbol(raw)


def test_to_freqai_pair() -> None:
    assert to_freqai_pair("BTC/USDT:USDT") == "BTC/USDT:USDT"
    assert to_freqai_pair("BTC-USDT") == "BTC/USDT"
    assert to_freqai_pair("BTC_USDT") == "BTC/USDT"
    assert to_freqai_pair("ETHUSDT") == "ETH/USDT"
    assert to_freqai_pair("SOL") == "SOL/USDT"


def test_normalize_ohlcv_frame_and_cli_share_keep_last_and_alignment(tmp_path) -> None:
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2025-01-01T00:00:00Z",
                    "2025-01-01T00:00:00Z",
                    "2025-01-01T00:07:00Z",
                    "2025-01-01T00:15:00Z",
                    "2025-01-01T00:30:00Z",
                ],
                utc=True,
            ),
            "open": [1.0, 2.0, 9.0, 3.0, 4.0],
            "high": [1.0, 2.0, 9.0, 3.0, 4.0],
            "low": [1.0, 2.0, 9.0, 3.0, 4.0],
            "close": [10.0, 20.0, 99.0, 30.0, 40.0],
            "volume": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    feather = tmp_path / feather_filename("BTC")
    raw.to_feather(feather)

    normalized = normalize_ohlcv_frame(raw)
    cli_loaded, _ = _load_ohlcv(feather)

    pd.testing.assert_frame_equal(cli_loaded, normalized)
    assert str(normalized["date"].dtype) == "datetime64[ns, UTC]"
    assert normalized["close"].tolist() == [20.0, 30.0, 40.0]

    cutoff_ms = int(pd.Timestamp("2025-01-01T00:15:00Z").value // 1_000_000)
    capped = normalize_ohlcv_frame(raw, max_open_ms=cutoff_ms)
    assert capped["close"].tolist() == [20.0, 30.0]
