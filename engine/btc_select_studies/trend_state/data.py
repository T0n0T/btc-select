"""Read an already split, single-contract archive. Never open its full-history source."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from btc_select.ml.features import validate_ohlcv_frame
from btc_select.ml.validation import ONE_YEAR
from btc_select.runtime.candles import STEP

BAR = pd.Timedelta(hours=4)


def isolated(path: Path) -> Path:
    path = path.expanduser().resolve()
    if any(part.casefold() == "io.btcselect.desktop" for part in path.parts):
        raise ValueError("Desktop data directories are excluded")
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_history(raw: pd.DataFrame, boundary: pd.Timestamp) -> pd.DataFrame:
    """Reject missing observations instead of bridging a gap with indicators or a position."""
    if raw.empty or raw.date.iloc[-1] + STEP > boundary:
        raise ValueError("Empty history or data beyond the research boundary")
    frame = validate_ohlcv_frame(raw)
    if not frame.date.diff().iloc[1:].eq(STEP).all():
        raise ValueError("Missing 15m candle")
    if (
        (frame.low <= 0).any()
        or (frame.low > frame[["open", "close"]].min(axis=1)).any()
        or (frame.high < frame[["open", "close"]].max(axis=1)).any()
    ):
        raise ValueError("Inconsistent OHLC prices")
    return frame


def load_research(directory: Path) -> tuple[pd.DataFrame, dict]:
    """Only the stage-1 export is supported. Its manifest identifies a separate research file."""
    meta = json.loads(isolated(directory / "input_boundary.json").read_text(encoding="utf-8"))
    start = pd.Timestamp(meta["research_start"])
    stop = pd.Timestamp(meta["sealed_start_utc"])
    end = pd.Timestamp(meta["raw_end"]) + STEP
    if (
        end > pd.Timestamp.now(tz="UTC")
        or end - stop != ONE_YEAR
        or meta["sealed_bars_not_written"] != ONE_YEAR // STEP
        or meta["raw_bars"] != meta["research_bars"] + ONE_YEAR // STEP
        or pd.Timestamp(meta["research_end"]) + STEP != stop
        or stop - start != meta["research_bars"] * STEP
        or start != pd.Timestamp(meta["raw_start"])
    ):
        raise ValueError("Inconsistent 365-day split manifest")
    path = isolated(directory / "research_only_before_sealed_start.feather")
    if (
        path.name != Path(meta["research_input"]).name
        or path.name != "research_only_before_sealed_start.feather"
    ):
        raise ValueError("Expected a physically separated research file")
    # The stage-1 export stores its RangeIndex in the Arrow footer. Reject a renamed
    # full-history Feather before decoding a single record batch.
    with pa.memory_map(str(path), "r") as source:
        metadata = pa.ipc.open_file(source).schema.pandas_metadata
    indices = (metadata or {}).get("index_columns", [])
    if (
        len(indices) != 1
        or not isinstance(indices[0], dict)
        or any(
            indices[0].get(k) != v
            for k, v in {
                "kind": "range",
                "start": 0,
                "stop": meta["research_bars"],
                "step": 1,
            }.items()
        )
    ):
        raise ValueError("Unexpected research file row range")
    frame = validate_history(pd.read_feather(path), stop)
    if (
        len(frame) != meta["research_bars"]
        or frame.date.iloc[0] != start
        or frame.date.iloc[-1] + STEP != stop
    ):
        raise ValueError("Manifest and research input disagree")
    return frame, {"start": start, "sealed_start": stop, "bars": len(frame), "sha256": sha256(path)}


def funding_prefix(root: Path, symbol: str, index: pd.DatetimeIndex, boundary: pd.Timestamp):
    """Use only full archive months before the seal. Charge the old position at an 8h boundary."""
    frames, hashes = [], {}
    # OKX monthly archive filenames use UTC+8. Avoid the month containing the seal altogether.
    months = pd.date_range(index[0].replace(day=1).normalize(), boundary.normalize(), freq="MS")
    root = isolated(root)
    for month in months:
        if month + pd.offsets.MonthBegin(1) > boundary:
            break
        name = f"{symbol}-fundingrates-{month:%Y-%m}.zip"
        paths = sorted(root.glob(f"*/{name}"))
        if not paths:
            break
        path = isolated(paths[0])
        hashes[name] = sha256(path)
        part = pd.read_csv(path)
        if not part.instrument_name.eq(symbol).all():
            raise ValueError("Wrong funding instrument")
        frames.append(part)
    if not frames:
        return pd.Series(dtype=float), hashes
    data = pd.concat(frames)
    dates = pd.to_datetime(data.funding_time, unit="ms", utc=True)
    rates = pd.Series(data.funding_rate.to_numpy(float), index=dates).sort_index()
    if rates.index.has_duplicates or not np.isfinite(rates).all() or (dates >= boundary).any():
        raise ValueError("Invalid funding archive")
    ends = index + BAR
    ends = ends[ends <= rates.index[-1]]
    expected = ends[ends.hour % 8 == 0]
    actual = rates.loc[(rates.index > index[0]) & (rates.index <= ends[-1])] if len(ends) else rates.iloc[:0]
    if not actual.index.as_unit("ns").equals(expected.as_unit("ns")):
        raise ValueError("Missing or irregular settlement in funding period")
    return pd.Series(rates.reindex(ends, fill_value=0).to_numpy(), index=index[: len(ends)]), hashes
