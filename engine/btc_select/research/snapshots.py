"""Immutable OHLCV snapshots with physically separate research and holdout inputs."""

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..ml.validation import (
    DEFAULT_HISTORY_DAYS, ONE_YEAR, STEP, THREE_MONTHS, history_start, normalize_ohlcv_frame,
    split_research_and_sealed,
)

VALUE_COLUMNS = ["open", "high", "low", "close", "volume"]


def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def write_json(path: Path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def content_hash(frame):
    h = hashlib.sha256()
    h.update(frame.date.astype("datetime64[ns, UTC]").astype("int64").to_numpy(dtype="<i8").tobytes())
    h.update(frame[VALUE_COLUMNS].to_numpy(dtype="<f8").tobytes())
    return h.hexdigest()


def engine_hash():
    base = Path(__file__).resolve().parents[1]
    names = (
        "ml/training.py",
        "ml/training_models.py",
        "ml/training_reports.py",
        "ml/features.py",
        "ml/signals.py",
        "ml/validation.py",
        "ml/experiment_config.py",
        "ml/portable_model.py",
        "strategies/loader.py",
        "strategies/utils.py",
        "strategies/ma144.py",
        "strategies/ma_cross.py",
        "strategies/macd_deep_reversal.py",
        "strategies/price_action.py",
        "runtime/candles.py",
        "research/snapshots.py",
    )
    return digest(
        {
            name: hashlib.sha256((base / name).read_bytes()).hexdigest()
            for name in names
            if (base / name).is_file()
        }
    )


def model_digest(directory):
    files = {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(directory.glob("side_*/*"))
        if p.is_file()
    }
    if not files:
        return digest({"status": "no_trained_directions"})
    return digest(files)


def create_snapshot(root: Path, frame: pd.DataFrame, symbol: str, *, history_days=DEFAULT_HISTORY_DAYS) -> dict:
    if not frame.empty:
        start = history_start(frame.date.min(), frame.date.max() + STEP, history_days)
        frame = frame.loc[frame.date >= start]
    clean = normalize_ohlcv_frame(frame)
    if (
        len(clean) != len(frame)
        or clean.empty
        or not clean.date.diff().iloc[1:].eq(STEP).all()
        or not np.isfinite(clean[VALUE_COLUMNS].to_numpy()).all()
    ):
        raise ValueError("研究需要连续、有效且无重复的 15 分钟行情，请先补齐数据")
    if len(clean) < (2 * ONE_YEAR + THREE_MONTHS) // STEP:
        raise ValueError(f"历史不足，至少需要 820 天连续行情，当前 {len(clean) / 96:.1f} 天")
    if clean.date.iloc[-1] + STEP > pd.Timestamp.now(tz="UTC"):
        raise ValueError("研究快照不能包含未收盘的行情")
    split = split_research_and_sealed(clean)
    manifest = {
        "schema_version": 1,
        "symbol": symbol,
        "period": "15m",
        "timezone": "UTC",
        "start": split["data_start"].isoformat(),
        "sealed_start": split["sealed_start"].isoformat(),
        "end_exclusive": (split["data_end"] + STEP).isoformat(),
        "research_bars": len(split["research"]),
        "sealed_bars": len(split["sealed"]),
        "research_hash": content_hash(split["research"]),
        "sealed_hash": content_hash(split["sealed"]),
    }
    snapshot_id = digest(manifest)
    location = root / "research" / "snapshots" / snapshot_id
    location.parent.mkdir(parents=True, exist_ok=True)
    if not location.exists():
        staging = Path(tempfile.mkdtemp(dir=location.parent))
        try:
            split["research"].to_feather(staging / "research.feather")
            split["sealed"].to_feather(staging / "holdout.feather")
            write_json(staging / "manifest.json", manifest)
            try:
                staging.rename(location)
            except OSError:
                if not location.exists():
                    raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    else:
        load_snapshot(root, snapshot_id, sealed=True)
    return {**manifest, "snapshot_id": snapshot_id}


def load_snapshot(root: Path, snapshot_id: str, *, sealed=False):
    if not re.fullmatch(r"[a-f0-9]{64}", snapshot_id):
        raise ValueError("无效的行情快照编号")
    folder = root / "research" / "snapshots" / snapshot_id
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if digest(manifest) != snapshot_id:
        raise ValueError("快照清单内容已变更")
    research = pd.read_feather(folder / "research.feather")
    if content_hash(research) != manifest["research_hash"]:
        raise ValueError("研究数据内容已变更，不能续训")
    if not sealed:
        return research
    holdout = pd.read_feather(folder / "holdout.feather")
    if content_hash(holdout) != manifest["sealed_hash"]:
        raise ValueError("封存数据内容已变更，不能验收")
    return pd.concat([research, holdout], ignore_index=True)
