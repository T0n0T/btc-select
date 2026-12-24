"""Offline CLI for BTC Select strategy checks, causal training, and model packaging.

Invoked directly (`python -m btc_select.cli ...`) or via the Rust `btc-select-ctl model ...`
entrypoint. Writes a single JSON envelope to stdout while redirecting third-party logs to stderr.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

from . import BUILTIN_STRATEGIES
from .ml.experiment_config import resolve_config
from .ml.model_packages import (
    export_model_package,
    prepare_model_package_import,
    validate_model_inference,
)
from .ml.portable_model import portable_side_layout
from .ml.signals import TIERS, first_alerts
from .ml.training import predict, train
from .ml.validation import DEFAULT_HISTORY_DAYS, validate_history_days
from .runtime.candles import STEP
from .runtime.jobs import protocol_stream
from .strategies.loader import analyze, strategy_meta, validate_strategy

APP_IDENTIFIER = "io.btcselect.desktop"
REQUIRED_OHLCV_COLS = ("date", "open", "high", "low", "close", "volume")


class CliError(Exception):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_desktop_data_dir() -> Path:
    override = os.environ.get("BTC_SELECT_DATA", "").strip()
    if override:
        return Path(override).expanduser()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA", "").strip()
        if not base:
            raise CliError("invalid_request", "无法确定默认数据目录，请通过 --data-dir 指定")
        return Path(base) / APP_IDENTIFIER
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_IDENTIFIER
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg and Path(xdg).is_absolute():
        return Path(xdg) / APP_IDENTIFIER
    return Path.home() / ".local" / "share" / APP_IDENTIFIER


def _normalize_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper()
    for suffix in ("-USDT-SWAP", "/USDT:USDT", "_USDT_USDT", "-USDT"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
            break
    if not cleaned:
        raise CliError("invalid_request", "合约代码不能为空")
    return cleaned


def _locate_feather(path: Path, symbol: str | None = None) -> Path:
    target = path.expanduser().resolve()
    if target.is_file():
        return target
    if not target.is_dir():
        raise CliError("not_found", f"输入路径不存在：{target}")
    candidates: list[Path] = []
    pre_sealed = target / "research_only_before_sealed_start.feather"
    if pre_sealed.is_file():
        candidates.append(pre_sealed)
    if symbol:
        sym = _normalize_symbol(symbol)
        fname = f"{sym}_USDT_USDT-15m-futures.feather"
        for rel in (Path("data") / "futures" / fname, Path("futures") / fname, Path(fname)):
            cand = target / rel
            if cand.is_file():
                candidates.append(cand)
    if candidates:
        return candidates[0]
    feathers = sorted(p for p in target.glob("*.feather") if p.is_file())
    if len(feathers) == 1:
        return feathers[0]
    futures_dir = target / "futures"
    if futures_dir.is_dir():
        nested = sorted(p for p in futures_dir.glob("*.feather") if p.is_file())
        if len(nested) == 1:
            return nested[0]
    raise CliError("not_found", f"在 {target} 中找不到匹配的 15m Feather 行情文件")


def _load_ohlcv(input_path: Path, symbol: str | None = None) -> tuple[pd.DataFrame, Path]:
    feather = _locate_feather(input_path, symbol)
    frame = pd.read_feather(feather)
    missing = [c for c in REQUIRED_OHLCV_COLS if c not in frame.columns]
    if missing:
        raise CliError("invalid_request", f"行情文件缺少列：{', '.join(missing)}")
    df = frame.loc[:, list(REQUIRED_OHLCV_COLS)].copy()
    df["date"] = pd.to_datetime(df["date"], utc=True)
    for col in REQUIRED_OHLCV_COLS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=list(REQUIRED_OHLCV_COLS)).sort_values("date").drop_duplicates("date")
    df = df.reset_index(drop=True)
    if df.empty:
        raise CliError("invalid_request", f"行情文件为空：{feather}")
    return df, feather


def _resolve_strategy_ref(raw: str) -> tuple[str, str, bool]:
    """Return (strategy_ref_for_loader, display_name, is_custom_file)."""
    text = raw.strip()
    if text in BUILTIN_STRATEGIES:
        return text, text, False
    path = Path(text).expanduser().resolve()
    if not path.is_file():
        raise CliError("not_found", f"策略不存在（既非内置策略，也未找到文件）：{raw}")
    if path.suffix.lower() != ".py":
        raise CliError("invalid_request", f"自定义策略必须是 .py 文件：{path}")
    return str(path), path.stem, True


def _synthetic_15m_frame(bars: int = 3600) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01 00:00:00+00:00", periods=bars, freq="15min")
    t = np.arange(bars, dtype=np.float64)
    wave = 0.0012 * np.sin(t / 72.0) + 0.0006 * np.cos(t / 29.0)
    ret = wave + rng.normal(0.0, 0.0045, size=bars)
    close = 50_000.0 * np.exp(np.cumsum(ret))
    open_ = np.empty_like(close)
    open_[0] = 50_000.0
    open_[1:] = close[:-1]
    spread = np.abs(rng.normal(0.002, 0.0015, size=bars)) * close
    high = np.maximum(open_, close) + spread
    low = np.maximum(1.0, np.minimum(open_, close) - spread)
    vol = 100.0 + 40.0 * np.abs(rng.standard_normal(size=bars))
    return pd.DataFrame(
        {"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": vol}
    )


def _cmd_snapshot(args: argparse.Namespace) -> dict[str, Any]:
    symbol = _normalize_symbol(args.symbol)
    source_root = Path(args.data_dir).expanduser() if args.data_dir else _default_desktop_data_dir()
    out_dir = Path(args.out).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        raise CliError("conflict", f"输出目录已存在且非空（使用 --force 覆盖）：{out_dir}")
    sealed_days = int(args.sealed_days)
    if sealed_days < 0 or sealed_days > 3650:
        raise CliError("invalid_request", "--sealed-days 必须在 0 到 3650 之间")

    df, source_feather = _load_ohlcv(source_root, symbol)
    last_close = pd.Timestamp(df["date"].iloc[-1]) + STEP
    if sealed_days > 0:
        sealed_start = last_close - pd.Timedelta(days=sealed_days)
        sliced = df.loc[(df["date"] + STEP) <= sealed_start].reset_index(drop=True)
        if sliced.empty:
            raise CliError("invalid_request", "扣除封存天数后没有剩余可用历史数据")
        filename = "research_only_before_sealed_start.feather"
        research_only = True
    else:
        sealed_start = last_close
        sliced = df
        filename = f"{symbol}_USDT_USDT-15m-futures.feather"
        research_only = False

    out_dir.mkdir(parents=True, exist_ok=True)
    dest_feather = out_dir / filename
    sliced.to_feather(dest_feather)
    sha256 = _sha256_file(dest_feather)
    manifest = {
        "schema_version": 1,
        "symbol": symbol,
        "research_only": research_only,
        "sealed_days": sealed_days,
        "sealed_start_utc": sealed_start.isoformat(),
        "source_rows": int(len(df)),
        "rows": int(len(sliced)),
        "start_utc": pd.Timestamp(sliced["date"].iloc[0]).isoformat(),
        "last_bar_open_utc": pd.Timestamp(sliced["date"].iloc[-1]).isoformat(),
        "end_exclusive_utc": (pd.Timestamp(sliced["date"].iloc[-1]) + STEP).isoformat(),
        "file": filename,
        "sha256": sha256,
        "source_file": str(source_feather),
    }
    (out_dir / "snapshot.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {"output_dir": str(out_dir), "feather": str(dest_feather), **manifest}


def _cmd_strategies(args: argparse.Namespace) -> dict[str, Any]:
    if args.strategy:
        ref, name, is_custom = _resolve_strategy_ref(args.strategy)
        if is_custom:
            validate_strategy(ref)
        meta = strategy_meta(ref, display_name=name)
        return {"builtin": not is_custom, "source": ref, **meta}
    items = [strategy_meta(name, display_name=name) for name in BUILTIN_STRATEGIES]
    return {"builtin_strategies": list(BUILTIN_STRATEGIES), "strategies": items}


def _values_equal(left: Any, right: Any) -> bool:
    if isinstance(left, (float, np.floating)) or isinstance(right, (float, np.floating)):
        lf, rf = float(left), float(right)
        if np.isnan(lf) and np.isnan(rf):
            return True
        return lf == rf
    return bool(left == right)


def _cmd_check_causality(args: argparse.Namespace) -> dict[str, Any]:
    ref, name, is_custom = _resolve_strategy_ref(args.strategy)
    if is_custom:
        validate_strategy(ref)
    symbol = _normalize_symbol(args.symbol)
    params = json.loads(args.params) if args.params else None
    if params is not None and not isinstance(params, dict):
        raise CliError("invalid_request", "--params 必须是 JSON 对象")
    if args.input:
        df, source = _load_ohlcv(Path(args.input), symbol)
        if len(df) > 6000:
            df = df.tail(6000).reset_index(drop=True)
        source_label = str(source)
    else:
        df = _synthetic_15m_frame(3600)
        source_label = "synthetic_15m_3600"
    if len(df) < 400:
        raise CliError("invalid_request", f"因果检查至少需要 400 根 15m K 线，当前仅 {len(df)} 根")

    closes = df["date"] + STEP
    four_h = np.flatnonzero(closes.eq(closes.dt.floor("4h")).to_numpy())
    lo = int(len(df) * 0.65)
    hi = len(df) - 96
    candidates = [int(idx) for idx in four_h if lo <= int(idx) <= hi]
    if not candidates:
        candidates = [hi]
    n_checks = max(1, min(int(args.checks), len(candidates)))
    pick_pos = np.linspace(0, len(candidates) - 1, n_checks, dtype=int)
    check_indices = sorted({candidates[p] for p in pick_pos})

    full = analyze(df.copy(), symbol, ref, use_czsc=bool(args.czsc), params=params)
    feature_cols = [c for c in full.columns if c.startswith("%-")]
    check_cols = [*feature_cols, "trend", "enter_long", "enter_short"]
    mismatches: list[dict[str, Any]] = []

    for idx in check_indices:
        trunc = analyze(
            df.iloc[: idx + 1].copy().reset_index(drop=True),
            symbol,
            ref,
            use_czsc=bool(args.czsc),
            params=params,
        )
        perturbed_in = df.copy()
        for col in ("open", "high", "low", "close"):
            perturbed_in.loc[idx + 1 :, col] = perturbed_in.loc[idx + 1 :, col] * 1.85
        perturbed_in.loc[idx + 1 :, "volume"] = perturbed_in.loc[idx + 1 :, "volume"] * 3.2
        pert = analyze(perturbed_in, symbol, ref, use_czsc=bool(args.czsc), params=params)

        bar_ts = (pd.Timestamp(df["date"].iloc[idx]) + STEP).isoformat()
        for mode_label, other in (("truncation", trunc), ("future_perturbation_1.85x", pert)):
            for col in check_cols:
                v_full = full.at[idx, col]
                v_other = other.at[idx, col]
                if not _values_equal(v_full, v_other):
                    mismatches.append(
                        {
                            "bar_index": idx,
                            "decision_utc": bar_ts,
                            "check": mode_label,
                            "column": col,
                            "full": None if pd.isna(v_full) else str(v_full),
                            "other": None if pd.isna(v_other) else str(v_other),
                        }
                    )
                    if len(mismatches) >= 20:
                        break
            if len(mismatches) >= 20:
                break

    result = {
        "passed": len(mismatches) == 0,
        "strategy": name,
        "symbol": symbol,
        "source": source_label,
        "use_czsc": bool(args.czsc),
        "total_bars": int(len(df)),
        "checked_bars": [
            {"bar_index": i, "decision_utc": (pd.Timestamp(df["date"].iloc[i]) + STEP).isoformat()}
            for i in check_indices
        ],
        "feature_count": len(feature_cols),
        "mismatches": mismatches,
    }
    if not result["passed"]:
        raise CliError("causality_failed", f"策略 {name} 未通过点时因果性检查", details=result)
    return result


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise CliError("not_found", f"{label}不存在：{path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CliError("invalid_config", f"{label}不是有效 JSON：{exc}") from exc
    if not isinstance(value, dict):
        raise CliError("invalid_config", f"{label}顶层必须是 JSON 对象")
    return value


def _cmd_validate(args: argparse.Namespace) -> dict[str, Any]:
    raw_cfg = _load_json_object(Path(args.config).expanduser().resolve(), "配置文件")
    strategy_raw = args.strategy or raw_cfg.get("strategy")
    if not isinstance(strategy_raw, str) or not strategy_raw.strip():
        raise CliError("invalid_config", "配置缺少 strategy 字段，或通过 --strategy 指定")
    ref, name, is_custom = _resolve_strategy_ref(strategy_raw)
    if is_custom:
        validate_strategy(ref)
    cfg_input = {**raw_cfg, "strategy": ref}
    resolved = resolve_config(cfg_input, strategy=ref)
    resolved["strategy"] = name
    return {"valid": True, "strategy": name, "builtin": not is_custom, "resolved_config": resolved}


def _export_model_dir(
    model_dir: Path,
    out_path: Path,
    *,
    symbol: str | None = None,
    version: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    src = model_dir.expanduser().resolve()
    if not src.is_dir():
        raise CliError("not_found", f"模型目录不存在：{src}")
    dest = out_path.expanduser().resolve()
    if dest.suffix.lower() != ".zip":
        raise CliError("invalid_request", "模型包输出路径必须以 .btcmodel.zip 或 .zip 结尾")
    if dest.exists() and not force:
        raise CliError("conflict", f"输出模型包已存在（使用 --force 覆盖）：{dest}")

    manifest = validate_model_inference(src)
    report_path = src / "report.json"
    if not report_path.is_file():
        raise CliError("invalid_request", f"模型目录缺少 report.json：{src}")
    report = _load_json_object(report_path, "report.json")

    actual_symbol = _normalize_symbol(str(manifest.get("symbol") or symbol or ""))
    if symbol and _normalize_symbol(symbol) != actual_symbol:
        raise CliError("invalid_request", f"模型合约为 {actual_symbol}，与 --symbol {symbol} 不一致")
    actual_version = str(version or manifest.get("model_version") or src.name).strip()
    strategy = str(manifest.get("strategy") or report.get("strategy") or "").strip()
    if not strategy:
        raise CliError("invalid_request", "manifest.json 缺少 strategy 字段")

    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="btc-select-cli-export-") as temp:
        root = Path(temp)
        staged = root / "models" / actual_version
        staged.mkdir(parents=True, exist_ok=True)
        for side in ("B", "S"):
            side_meta = (manifest.get("sides") or {}).get(side)
            if isinstance(side_meta, dict) and side_meta.get("status") == "trained":
                side_src = src / f"side_{side}"
                _, files = portable_side_layout(side_src)
                side_dst = staged / f"side_{side}"
                side_dst.mkdir(parents=True, exist_ok=True)
                for fname in files:
                    shutil.copy2(side_src / fname, side_dst / fname)
        if strategy not in BUILTIN_STRATEGIES:
            strat_src = src / "strategy.py"
            if not strat_src.is_file():
                raise CliError("invalid_request", f"自定义策略模型目录缺少 strategy.py：{src}")
            shutil.copy2(strat_src, staged / "strategy.py")
        manifest_out = {**manifest, "symbol": actual_symbol, "model_version": actual_version}
        report_out = {**report, "symbol": actual_symbol, "model_version": actual_version}
        (staged / "manifest.json").write_text(
            json.dumps(manifest_out, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (staged / "report.json").write_text(
            json.dumps(report_out, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        created = int(report_out.get("created") or (time.time_ns() // 1_000_000))
        exported = export_model_package(
            root=root,
            symbol=actual_symbol,
            version=actual_version,
            record={"strategy": strategy, "created": created},
            destination=dest,
        )
    return {
        **exported,
        "symbol": actual_symbol,
        "version": actual_version,
        "strategy": strategy,
        "sha256": _sha256_file(dest),
    }


def _cmd_train(args: argparse.Namespace) -> dict[str, Any]:
    if args.research_only and args.frozen_from:
        raise CliError("invalid_request", "--research-only 与 --frozen-from 不能同时使用")
    if args.research_only and args.package:
        raise CliError("invalid_request", "--research-only 不会生成可导出模型，请移除 --package")

    symbol = _normalize_symbol(args.symbol)
    out_dir = Path(args.output).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        raise CliError("conflict", f"训练输出目录已存在且非空（使用 --force 覆盖）：{out_dir}")
    if args.force and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_cfg: dict[str, Any] | None = None
    if args.config:
        raw_cfg = _load_json_object(Path(args.config).expanduser().resolve(), "训练配置")

    strategy_raw = args.strategy or (raw_cfg.get("strategy") if raw_cfg else None) or "Baseline"
    ref, strategy_name, is_custom = _resolve_strategy_ref(str(strategy_raw))
    if is_custom:
        validate_strategy(ref)

    frozen_selection: dict[str, Any] | None = None
    if args.frozen_from:
        stage1 = _load_json_object(Path(args.frozen_from).expanduser().resolve(), "Stage 1 报告")
        sel = stage1.get("selection")
        if not isinstance(sel, dict) or not sel:
            raise CliError("invalid_config", "Stage 1 报告缺少有效的 selection 字段")
        frozen_selection = sel

    threads = int(args.threads) if args.threads is not None else 1
    if threads < 1 or threads > 64:
        raise CliError("invalid_request", "--threads 必须在 1 到 64 之间")
    trials = int(args.trials) if args.trials is not None else 20
    history_days: int | str | None = None
    if args.history_days is not None:
        raw_days = args.history_days.strip()
        history_days = validate_history_days(raw_days if raw_days == "full" else int(raw_days))
    elif raw_cfg is None:
        history_days = DEFAULT_HISTORY_DAYS

    cfg_to_pass: dict[str, Any] | None = None
    if raw_cfg is not None:
        resources = raw_cfg.get("resources") if isinstance(raw_cfg.get("resources"), dict) else {}
        cfg_to_pass = {
            **raw_cfg,
            "strategy": ref,
            "resources": {**resources, "threads": threads},
        }
        if history_days is not None:
            cfg_to_pass["history_days"] = history_days

    df, source_feather = _load_ohlcv(Path(args.input), symbol)

    def progress(value: float, message: str) -> None:
        print(f"[{round(float(value) * 100, 1):5.1f}%] {message}", file=sys.stderr, flush=True)

    report = train(
        df,
        symbol,
        ref,
        out_dir,
        trials=trials,
        threads=threads,
        progress=progress,
        config=cfg_to_pass,
        research_only=bool(args.research_only),
        frozen_selection=frozen_selection,
        history_days=history_days,
    )

    version = str(args.version or out_dir.name).strip()
    if is_custom:
        shutil.copy2(Path(ref), out_dir / "strategy.py")
    for fname in ("manifest.json", "report.json"):
        fpath = out_dir / fname
        if fpath.is_file():
            doc = json.loads(fpath.read_text(encoding="utf-8"))
            doc["strategy"] = strategy_name
            doc["model_version"] = version
            fpath.write_text(
                json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    report["strategy"] = strategy_name
    report["model_version"] = version

    result: dict[str, Any] = {
        "symbol": symbol,
        "strategy": strategy_name,
        "version": version,
        "research_only": bool(args.research_only),
        "frozen_mode": frozen_selection is not None,
        "source_file": str(source_feather),
        "output_dir": str(out_dir),
        "report_path": str(out_dir / "report.json"),
        "manifest_path": str(out_dir / "manifest.json") if (out_dir / "manifest.json").is_file() else None,
        "label_version": report.get("label_version"),
        "feature_count": len(report.get("feature_columns") or []),
        "metrics": report.get("metrics"),
    }
    if args.package:
        result["package"] = _export_model_dir(
            out_dir,
            Path(args.package),
            symbol=symbol,
            version=version,
            force=bool(args.force),
        )
    return result


def _cmd_export(args: argparse.Namespace) -> dict[str, Any]:
    return _export_model_dir(
        Path(args.model_dir),
        Path(args.out),
        symbol=args.symbol,
        version=args.version,
        force=bool(args.force),
    )


def _cmd_verify(args: argparse.Namespace) -> dict[str, Any]:
    package_path = Path(args.package).expanduser().resolve()
    tier = int(args.tier)
    if tier not in TIERS:
        raise CliError("invalid_request", f"--tier 必须是 {list(TIERS)} 之一")
    with TemporaryDirectory(prefix="btc-select-cli-verify-") as temp:
        staged = Path(temp)
        info = prepare_model_package_import(package_path, staged)
        model_dir = staged / "model"
        manifest = validate_model_inference(model_dir)
        trained_sides = [
            side
            for side in ("B", "S")
            if isinstance((manifest.get("sides") or {}).get(side), dict)
            and manifest["sides"][side].get("status") == "trained"
        ]
        result: dict[str, Any] = {
            "verified": True,
            "package": str(package_path),
            "sha256": _sha256_file(package_path),
            "symbol": info["symbol"],
            "version": info["version"],
            "strategy": info["strategy"],
            "trained_sides": trained_sides,
            "feature_count": len(info["report"].get("feature_columns") or []),
            "warnings": list(info["warnings"]),
        }
        if args.input:
            df, source_feather = _load_ohlcv(Path(args.input), info["symbol"])
            strategy_ref = (
                info["strategy"]
                if info["strategy"] in BUILTIN_STRATEGIES
                else str(model_dir / "strategy.py")
            )
            scored = predict(df, info["symbol"], strategy_ref, model_dir)
            closes = scored["date"] + STEP
            threshold = tier / 100.0
            replay_sides: dict[str, Any] = {}
            export_cols: dict[str, Any] = {
                "decision_utc": closes,
                "close": scored["close"],
                "trend": scored["trend"],
            }
            for side in trained_sides:
                prob_col = f"prob_{side}"
                alerts_mask = first_alerts(scored, side, threshold)
                export_cols[prob_col] = scored[prob_col]
                export_cols[f"alert_{side}"] = alerts_mask
                hits_df = scored.loc[alerts_mask]
                replay_sides[side] = {
                    "scored_candidates": int(scored[prob_col].notna().sum()),
                    "alerts": int(alerts_mask.sum()),
                    "recent_alerts": [
                        {
                            "decision_utc": (pd.Timestamp(row.date) + STEP).isoformat(),
                            "probability": float(getattr(row, prob_col)),
                            "close": float(row.close),
                        }
                        for row in hits_df.tail(10).itertuples(index=False)
                    ],
                }
            if args.replay_out:
                csv_out = Path(args.replay_out).expanduser().resolve()
                csv_out.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(export_cols).to_csv(csv_out, index=False)
                result["replay_csv"] = str(csv_out)
            result["replay"] = {
                "source_file": str(source_feather),
                "bars": int(len(scored)),
                "tier": tier,
                "sides": replay_sides,
            }
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="btc-select-ctl model", add_help=True)
    sub = parser.add_subparsers(dest="command", required=True)

    p_snap = sub.add_parser("snapshot", help="导出物理隔离的研究行情快照")
    p_snap.add_argument("--symbol", required=True)
    p_snap.add_argument("--out", required=True)
    p_snap.add_argument("--data-dir")
    p_snap.add_argument("--sealed-days", type=int, default=365)
    p_snap.add_argument("--force", action="store_true")
    p_snap.add_argument("--json", action="store_true")

    p_strat = sub.add_parser("strategies", help="列出内置策略或校验自定义策略")
    p_strat.add_argument("--strategy")
    p_strat.add_argument("--json", action="store_true")

    p_causal = sub.add_parser("check-causality", help="运行策略点时因果性测试（截断 + 1.85x 扰动）")
    p_causal.add_argument("--strategy", required=True)
    p_causal.add_argument("--input")
    p_causal.add_argument("--symbol", default="BTC")
    p_causal.add_argument("--czsc", action="store_true", default=False)
    p_causal.add_argument("--no-czsc", dest="czsc", action="store_false")
    p_causal.add_argument("--params")
    p_causal.add_argument("--checks", type=int, default=3)
    p_causal.add_argument("--json", action="store_true")

    p_val = sub.add_parser("validate", help="校验离线训练配置")
    p_val.add_argument("--config", required=True)
    p_val.add_argument("--strategy")
    p_val.add_argument("--json", action="store_true")

    p_train = sub.add_parser("train", help="执行严格因果离线训练，并可选导出 .btcmodel.zip")
    p_train.add_argument("--symbol", required=True)
    p_train.add_argument("--input", required=True)
    p_train.add_argument("--output", required=True)
    p_train.add_argument("--config")
    p_train.add_argument("--strategy")
    p_train.add_argument("--version")
    p_train.add_argument("--research-only", action="store_true")
    p_train.add_argument("--frozen-from")
    p_train.add_argument("--package")
    p_train.add_argument("--threads", type=int)
    p_train.add_argument("--trials", type=int)
    p_train.add_argument("--history-days")
    p_train.add_argument("--force", action="store_true")
    p_train.add_argument("--json", action="store_true")

    p_exp = sub.add_parser("export", help="将模型目录打包为桌面可导入的 .btcmodel.zip")
    p_exp.add_argument("--model-dir", required=True)
    p_exp.add_argument("--out", required=True)
    p_exp.add_argument("--symbol")
    p_exp.add_argument("--version")
    p_exp.add_argument("--force", action="store_true")
    p_exp.add_argument("--json", action="store_true")

    p_ver = sub.add_parser("verify", help="校验模型包完整性、探针一致性及可选历史回放")
    p_ver.add_argument("--package", required=True)
    p_ver.add_argument("--input")
    p_ver.add_argument("--replay-out")
    p_ver.add_argument("--tier", type=int, default=55)
    p_ver.add_argument("--json", action="store_true")

    return parser


def run_cli(argv: list[str] | None = None) -> tuple[int, dict[str, Any]]:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = int(exc.code) if isinstance(exc.code, int) else 2
        if code == 0:
            raise
        return code, {
            "protocol_version": 1,
            "ok": False,
            "error": {"code": "invalid_request", "message": "命令行参数无效，请使用 --help 查看用法"},
        }
    handlers = {
        "snapshot": _cmd_snapshot,
        "strategies": _cmd_strategies,
        "check-causality": _cmd_check_causality,
        "validate": _cmd_validate,
        "train": _cmd_train,
        "export": _cmd_export,
        "verify": _cmd_verify,
    }
    try:
        result = handlers[args.command](args)
        return 0, {"protocol_version": 1, "ok": True, "result": result}
    except CliError as exc:
        err: dict[str, Any] = {"code": exc.code, "message": exc.message}
        if exc.details is not None:
            err["details"] = exc.details
        return 1, {"protocol_version": 1, "ok": False, "error": err}
    except ValueError as exc:
        return 1, {
            "protocol_version": 1,
            "ok": False,
            "error": {"code": "invalid_request", "message": str(exc)},
        }
    except Exception as exc:
        return 1, {
            "protocol_version": 1,
            "ok": False,
            "error": {"code": "internal", "message": str(exc) or type(exc).__name__},
        }


def main(argv: list[str] | None = None) -> int:
    stream = protocol_stream()
    try:
        code, payload = run_cli(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 0
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False), file=stream)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
