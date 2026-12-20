"""Generate deterministic synthetic OHLCV for the installed-package workflow."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def make_history(destination: Path):
    # 840 days allow one 90-day research fold, one year of training and one sealed year.
    index = np.arange(840 * 96)
    rng = np.random.default_rng(42)
    close = (
        30_000.0
        + 2_000.0 * np.sin(index * 2 * np.pi / (96 * 18))
        + 600.0 * np.sin(index * 2 * np.pi / (96 * 2.5))
        + 120.0 * np.sin(index * 2 * np.pi / 24)
        + rng.normal(0.0, 25.0, size=len(index))
    )
    opened = np.r_[close[0], close[:-1]]
    margin = (np.abs(close - opened) + 35.0) * 0.4
    history = pd.DataFrame({
        "date": pd.date_range("2022-01-01", periods=len(index), freq="15min", tz="UTC"),
        "open": opened,
        "high": np.maximum(opened, close) + margin,
        "low": np.minimum(opened, close) - margin,
        "close": close,
        "volume": 150.0 + 60.0 * np.abs(np.sin(index * 0.13)) + rng.uniform(0, 40, len(index)),
    })
    with destination.open("xb") as target:
        history.to_feather(target)


if __name__ == "__main__":
    make_history(Path(sys.argv[1]))
