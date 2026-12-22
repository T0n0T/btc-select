"""Freqtrade IStrategy baseline, local causal adapter, strategy loader, and validator."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import talib
from freqtrade.data.dataprovider import DataProvider
from freqtrade.enums import CandleType, RunMode
from freqtrade.strategy import IStrategy, IntParameter
from freqtrade.strategy.parameters import BaseParameter

from . import BUILTIN_STRATEGIES
from .candles import aggregate
from .features import (
    STEP_1D,
    STEP_4H,
    STEP_15M,
    _merge_htf_by_available_time,
    _safe_div,
    build_multi_timeframe_features,
    compute_czsc_timeframe_features,
    validate_ohlcv_frame,
)
from .ma144_strategy import Ma144MacdReversal
from .ma_cross_strategy import MaCross4h
from .macd_deep_reversal_strategy import Macd4hDeepReversal
from .price_action_strategies import SqueezeExpansion, SqueezeExpansionRetest, SqueezeTrend4h, SwingBreakoutRetest
from .signals import DIRECTIONS, LABEL_SPECS, LABEL_VERSION, resolve_label_spec

VALID_TRENDS: frozenset[str] = frozenset({"up", "down", "flat"})
_DEFAULT_PAIR_QUOTE = "USDT"


def _normalize_pair(symbol: str) -> str:
    """Convert a symbol like 'BTC' or 'BTC/USDT' into Freqtrade's 'BASE/QUOTE' pair string."""
    s = str(symbol).strip()
    if not s:
        raise ValueError("symbol must be a non-empty string")
    if "/" in s:
        return s
    for sep in ("-", "_"):
        if sep in s:
            left, right = s.split(sep, 1)
            return f"{left}/{right}"
    if s.endswith(_DEFAULT_PAIR_QUOTE) and len(s) > len(_DEFAULT_PAIR_QUOTE):
        return f"{s[:-4]}/{_DEFAULT_PAIR_QUOTE}"
    return f"{s}/{_DEFAULT_PAIR_QUOTE}"


def _symbol_from_metadata(metadata: dict[str, Any] | None) -> str:
    pair = str((metadata or {}).get("pair") or "BTC/USDT")
    return pair.split("/", 1)[0]


def _default_freqtrade_config(pair: str) -> dict[str, Any]:
    """Minimal offline Freqtrade configuration (no exchange or secrets required)."""
    return {
        "timeframe": "15m",
        "runmode": RunMode.BACKTEST,
        "candle_type_def": CandleType.FUTURES,
        "stake_currency": _DEFAULT_PAIR_QUOTE,
        "exchange": {"name": "okx", "pair_whitelist": [pair]},
        "freqai": {
            "enabled": False,
            "feature_parameters": {
                "include_timeframes": ["15m"],
                "indicator_periods_candles": [10, 20],
                "include_shifted_candles": 0,
                "include_corr_pairlist": [],
            },
        },
        "reduce_df_footprint": False,
        "disable_dataframe_checks": True,
    }


class _LocalDataProvider(DataProvider):
    """Offline causal DataProvider serving closed 15m/4h/1d dataframes to imported strategies."""

    def __init__(self, config: dict[str, Any], frames: dict[str, pd.DataFrame]) -> None:
        super().__init__(config, exchange=None)
        self._frames = frames

    def market(self, pair: str) -> dict[str, Any]:
        if "/" in pair:
            base, quote = pair.split("/", 1)
        else:
            base, quote = pair, _DEFAULT_PAIR_QUOTE
        return {"symbol": pair, "base": base, "quote": quote}

    def get_pair_dataframe(
        self, pair: str, timeframe: str | None = None, candle_type: str = ""
    ) -> pd.DataFrame:
        tf = timeframe or self._config.get("timeframe", "15m")
        if tf in self._frames:
            return self._frames[tf].copy()
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"]).astype(
            {"date": "datetime64[ns, UTC]"}
        )

    def historic_ohlcv(self, pair: str, timeframe: str, candle_type: str = "") -> pd.DataFrame:
        return self.get_pair_dataframe(pair, timeframe, candle_type)

    def ohlcv(
        self,
        pair: str,
        timeframe: str | None = None,
        copy: bool = True,
        candle_type: str = "",
    ) -> pd.DataFrame:
        df = self.get_pair_dataframe(pair, timeframe, candle_type)
        return df.copy() if copy else df


def _run_feature_engineering_hooks(
    strategy_obj: IStrategy,
    dataframe: pd.DataFrame,
    metadata: dict[str, Any],
    frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Invoke FreqAI feature_engineering_* methods causally without triggering model training."""
    pair = str(metadata.get("pair") or "BTC/USDT")
    cls = type(strategy_obj)

    has_all = cls.feature_engineering_expand_all is not IStrategy.feature_engineering_expand_all
    has_basic = cls.feature_engineering_expand_basic is not IStrategy.feature_engineering_expand_basic
    has_std = cls.feature_engineering_standard is not IStrategy.feature_engineering_standard

    if not (has_all or has_basic or has_std):
        return dataframe

    freqai_cfg = getattr(strategy_obj, "freqai_info", None) or strategy_obj.config.get("freqai", {})
    feat_params = freqai_cfg.get("feature_parameters", {}) if isinstance(freqai_cfg, dict) else {}
    include_tfs = list(feat_params.get("include_timeframes") or ["15m"])
    periods = list(feat_params.get("indicator_periods_candles") or [10, 20])

    out = dataframe.copy()
    decision_times = pd.to_datetime(out["date"], utc=True).dt.as_unit("ns") + STEP_15M

    for tf in include_tfs:
        tf_df = frames.get(tf)
        if tf_df is None or tf_df.empty:
            continue
        tf_meta = {"pair": pair, "tf": tf}
        work_tf = tf_df.copy()
        new_cols: dict[str, pd.Series] = {}

        if has_all:
            for period in periods:
                expanded = strategy_obj.feature_engineering_expand_all(
                    work_tf.copy(), int(period), metadata=tf_meta
                )
                for col in expanded.columns:
                    if col.startswith("%") and not col.startswith("%%"):
                        col_name = f"{col}_{tf}_{period}" if tf != "15m" or len(periods) > 1 else col
                        if col_name == col and col in new_cols:
                            col_name = f"{col}_{period}"
                        new_cols[col_name] = expanded[col].reset_index(drop=True)

        if has_basic:
            basic = strategy_obj.feature_engineering_expand_basic(work_tf.copy(), metadata=tf_meta)
            for col in basic.columns:
                if col.startswith("%") and not col.startswith("%%"):
                    col_name = f"{col}_{tf}" if tf != "15m" else col
                    new_cols[col_name] = basic[col].reset_index(drop=True)

        if not new_cols:
            continue

        tf_feat_df = pd.DataFrame(new_cols)
        if tf == "15m":
            out = pd.concat(
                [
                    out.drop(columns=[c for c in tf_feat_df.columns if c in out.columns]),
                    tf_feat_df.set_axis(out.index),
                ],
                axis=1,
            )
        else:
            delta = STEP_4H if tf == "4h" else STEP_1D if tf == "1d" else None
            if delta is None:
                continue
            merged = _merge_htf_by_available_time(decision_times, tf_feat_df, work_tf["date"], delta)
            out = pd.concat(
                [
                    out.drop(columns=[c for c in merged.columns if c in out.columns]),
                    merged.set_axis(out.index),
                ],
                axis=1,
            )

    if has_std:
        std_df = strategy_obj.feature_engineering_standard(out.copy(), metadata={"pair": pair})
        std_updates = {
            col: std_df[col].to_numpy()
            for col in std_df.columns
            if col not in out.columns or col.startswith("%")
        }
        if std_updates:
            upd_df = pd.DataFrame(std_updates, index=out.index)
            out = pd.concat(
                [out.drop(columns=[c for c in upd_df.columns if c in out.columns]), upd_df],
                axis=1,
            )

    return out


class _LocalFreqAIShim:
    """Stub for self.freqai.start(...) so imported FreqAI strategies run feature hooks offline."""

    def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
        self._frames = frames
        self.called = False

    def start(
        self,
        dataframe: pd.DataFrame,
        metadata: dict[str, Any],
        strategy: IStrategy,
        **kwargs: Any,
    ) -> pd.DataFrame:
        self.called = True
        out = _run_feature_engineering_hooks(strategy, dataframe, metadata, self._frames)
        if "do_predict" not in out.columns:
            out["do_predict"] = np.ones(len(out), dtype=np.int64)
        return out

    def shutdown(self) -> None:
        pass


class Baseline(IStrategy):
    """Built-in causal multi-timeframe Freqtrade IStrategy with tunable reversal parameters."""

    INTERFACE_VERSION: int = 3
    timeframe: str = "15m"
    can_short: bool = True
    minimal_roi: dict[str, float] = {"0": 0.10}
    stoploss: float = -0.10
    use_exit_signal: bool = False
    startup_candle_count: int = 48

    ema_fast = IntParameter(8, 28, default=16, space="buy", optimize=True)
    ema_slow = IntParameter(32, 96, default=48, space="buy", optimize=True)
    rsi_period = IntParameter(7, 21, default=14, space="buy", optimize=True)
    rsi_oversold = IntParameter(20, 45, default=35, space="buy", optimize=True)
    rsi_overbought = IntParameter(55, 80, default=65, space="sell", optimize=True)
    trend_band_bps = IntParameter(5, 40, default=12, space="buy", optimize=True)

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict[str, Any]) -> pd.DataFrame:
        if "atr_4h" in dataframe.columns and "_ema_fast_15m" in dataframe.columns:
            return dataframe

        use_czsc = bool(getattr(self, "_btc_select_use_czsc", True))
        symbol = _symbol_from_metadata(metadata)
        feats = build_multi_timeframe_features(
            dataframe,
            symbol,
            use_czsc=use_czsc,
            fast_period=int(self.ema_fast.value),
            slow_period=int(self.ema_slow.value),
            rsi_period=int(self.rsi_period.value),
        )
        feats.index = dataframe.index
        base = dataframe.drop(columns=[c for c in feats.columns if c in dataframe.columns])
        return pd.concat([base, feats], axis=1)

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict[str, Any]) -> pd.DataFrame:
        out = dataframe.copy()
        n = len(out)
        if n == 0:
            out["trend"] = pd.Series(dtype=object)
            out["enter_long"] = pd.Series(dtype=np.int64)
            out["enter_short"] = pd.Series(dtype=np.int64)
            return out

        close = out["close"].to_numpy(dtype=np.float64)
        open_p = out["open"].to_numpy(dtype=np.float64)
        ema_fast = out["_ema_fast_15m"].to_numpy(dtype=np.float64)
        ema_slow = out["_ema_slow_15m"].to_numpy(dtype=np.float64)
        rsi = out["_rsi_15m"]
        rsi_prev = rsi.shift(1)
        gap_15m = out["%-gap_15m"].to_numpy(dtype=np.float64)

        spread = _safe_div(ema_fast - ema_slow, ema_slow)
        band = float(self.trend_band_bps.value) / 10_000.0
        is_up = np.isfinite(spread) & (spread > band) & (close > ema_slow)
        is_down = np.isfinite(spread) & (spread < -band) & (close < ema_slow)
        trend_arr = np.where(is_up, "up", np.where(is_down, "down", "flat"))

        no_gap = gap_15m == 0.0
        valid_rsi = rsi.notna().to_numpy(dtype=bool) & rsi_prev.notna().to_numpy(dtype=bool)
        rsi_v = rsi.to_numpy(dtype=np.float64)
        rsi_p = rsi_prev.to_numpy(dtype=np.float64)

        oversold = (rsi_v <= float(self.rsi_oversold.value)) | (rsi_p <= float(self.rsi_oversold.value))
        overbought = (rsi_v >= float(self.rsi_overbought.value)) | (rsi_p >= float(self.rsi_overbought.value))

        bull_turn = (close > open_p) & (rsi_v > rsi_p)
        bear_turn = (close < open_p) & (rsi_v < rsi_p)

        enter_long = np.where(is_down & no_gap & valid_rsi & oversold & bull_turn, 1, 0).astype(np.int64)
        enter_short = np.where(is_up & no_gap & valid_rsi & overbought & bear_turn, 1, 0).astype(np.int64)

        out["trend"] = pd.Series(trend_arr, index=out.index, dtype=object)
        out["enter_long"] = enter_long
        out["enter_short"] = enter_short
        return out

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict[str, Any]) -> pd.DataFrame:
        return dataframe


BUILTIN_STRATEGY_CLASSES: dict[str, type[IStrategy]] = {
    "Baseline": Baseline,
    "Ma144MacdReversal": Ma144MacdReversal,
    "SwingBreakoutRetest": SwingBreakoutRetest,
    "SqueezeExpansion": SqueezeExpansion,
    "SqueezeExpansionRetest": SqueezeExpansionRetest,
    "SqueezeTrend4h": SqueezeTrend4h,
    "MaCross4h": MaCross4h,
    "Macd4hDeepReversal": Macd4hDeepReversal,
}
assert set(BUILTIN_STRATEGY_CLASSES) == set(BUILTIN_STRATEGIES)


def _load_strategy_class(path: str) -> type[IStrategy]:
    """Load and validate an IStrategy v3 class from an absolute .py file path."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Strategy path must be a non-empty string")
    file_path = Path(path)
    if not file_path.is_absolute():
        raise ValueError(f"Strategy path must be an absolute path: {path!r}")
    if file_path.suffix != ".py":
        raise ValueError(f"Strategy file must have .py extension: {path!r}")
    if not file_path.is_file():
        raise ValueError(f"Strategy file does not exist: {path!r}")

    digest = hashlib.sha256(file_path.read_bytes()).hexdigest()[:16]
    module_name = f"_btc_select_ext_strategy_{digest}"

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load strategy module spec from: {path!r}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(module_name, None)
        raise ValueError(f"Failed to import strategy {path!r}: {exc}") from exc

    candidates: list[type[IStrategy]] = []
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if (
            obj.__module__ == module_name
            and issubclass(obj, IStrategy)
            and obj is not IStrategy
            and not inspect.isabstract(obj)
        ):
            candidates.append(obj)

    if len(candidates) > 1:
        # Prefer leaf subclass if file defines a base + concrete child.
        bases = {base for cls in candidates for base in cls.__mro__[1:]}
        leaves = [cls for cls in candidates if cls not in bases]
        candidates = leaves

    if len(candidates) != 1:
        raise ValueError(
            f"Strategy file {path!r} must define exactly 1 concrete IStrategy subclass (found {len(candidates)})"
        )

    cls = candidates[0]
    if getattr(cls, "INTERFACE_VERSION", None) != 3:
        raise ValueError(
            f"Strategy {cls.__name__} must use INTERFACE_VERSION = 3 (got {getattr(cls, 'INTERFACE_VERSION', None)!r})"
        )
    if cls.populate_indicators is IStrategy.populate_indicators:
        raise ValueError(f"Strategy {cls.__name__} must implement populate_indicators()")
    if cls.populate_entry_trend is IStrategy.populate_entry_trend:
        raise ValueError(f"Strategy {cls.__name__} must implement populate_entry_trend() (IStrategy v3)")

    return cls


def _instantiate_strategy(
    cls: type[IStrategy],
    pair: str,
    frames: dict[str, pd.DataFrame],
    params: dict[str, Any] | None = None,
) -> tuple[IStrategy, _LocalFreqAIShim]:
    """Instantiate a Freqtrade strategy offline with local DataProvider, FreqAI shim, and parameter overrides."""
    config = _default_freqtrade_config(pair)
    try:
        strat = cls(config)
    except Exception as exc:
        raise ValueError(f"Failed to instantiate strategy {cls.__name__}: {exc}") from exc

    strat.dp = _LocalDataProvider(config, frames)
    shim = _LocalFreqAIShim(frames)
    strat.freqai = shim  # type: ignore[assignment]
    strat.ft_load_hyper_params(False)

    if params:
        for key, raw_val in params.items():
            attr = getattr(strat, key, None)
            if isinstance(attr, BaseParameter):
                if isinstance(attr, IntParameter):
                    val = int(raw_val)
                    if val < int(attr.low) or val > int(attr.high):
                        raise ValueError(f"Parameter {key!r}={val} out of range [{attr.low}, {attr.high}]")
                    attr.value = val
                else:
                    attr.value = raw_val
            elif hasattr(strat, key):
                setattr(strat, key, raw_val)
            else:
                raise ValueError(f"Unknown strategy parameter {key!r} for {cls.__name__}")

    return strat, shim


def _derive_causal_trend(work_15m: pd.DataFrame) -> pd.Series:
    """Fallback causal trend ('up'/'down'/'flat') when an external Freqtrade strategy omits 'trend'."""
    n = len(work_15m)
    if n == 0:
        return pd.Series(dtype=object)
    close = np.ascontiguousarray(work_15m["close"].to_numpy(dtype=np.float64))
    if n < 48:
        return pd.Series(["flat"] * n, index=work_15m.index, dtype=object)
    ema_fast = np.asarray(talib.EMA(close, timeperiod=16), dtype=np.float64)
    ema_slow = np.asarray(talib.EMA(close, timeperiod=48), dtype=np.float64)
    spread = _safe_div(ema_fast - ema_slow, ema_slow)
    is_up = np.isfinite(spread) & (spread > 0.0012) & (close > ema_slow)
    is_down = np.isfinite(spread) & (spread < -0.0012) & (close < ema_slow)
    return pd.Series(
        np.where(is_up, "up", np.where(is_down, "down", "flat")), index=work_15m.index, dtype=object
    )


def _coerce_signal_column(series: pd.Series | None, length: int, name: str) -> np.ndarray:
    """Convert enter_long / enter_short column into clean 0/1 int64 array, validating types."""
    if series is None:
        return np.zeros(length, dtype=np.int64)
    if series.dtype == bool:
        return series.to_numpy(dtype=np.int64)
    try:
        numeric = pd.to_numeric(series, errors="raise").fillna(0.0).to_numpy(dtype=np.float64)
    except Exception as exc:
        raise ValueError(
            f"Strategy signal column {name!r} must contain numeric/boolean values: {exc}"
        ) from exc
    if not np.isin(numeric, (0.0, 1.0)).all():
        bad = numeric[~np.isin(numeric, (0.0, 1.0))][:5].tolist()
        raise ValueError(f"Strategy signal column {name!r} must contain only 0/1 (found {bad})")
    return numeric.astype(np.int64)


def _extract_param_space(cls: type[IStrategy]) -> dict[str, tuple[int, int]]:
    """Return {param_name: (low, high)} for all optimizable IntParameters on a strategy class."""
    space: dict[str, tuple[int, int]] = {}
    for attr_name in dir(cls):
        if attr_name.startswith("__"):
            continue
        attr = getattr(cls, attr_name, None)
        if isinstance(attr, IntParameter) and getattr(attr, "optimize", True):
            space[attr_name] = (int(attr.low), int(attr.high))
    return space


def _resolve_strategy_class(strategy: str) -> type[IStrategy]:
    if strategy in BUILTIN_STRATEGY_CLASSES:
        return BUILTIN_STRATEGY_CLASSES[strategy]
    return _load_strategy_class(strategy)


def strategy_alert_trends(strategy: str) -> dict[str, str]:
    """Return independent B/S source trends declared by a strategy."""
    return _alert_trends(_resolve_strategy_class(strategy))


def _alert_trends(cls: type[IStrategy]) -> dict[str, str]:
    value = getattr(cls, "btc_select_alert_trends", DIRECTIONS)
    if not isinstance(value, dict) or set(value) != {"B", "S"} or set(value.values()) != {"up", "down"}:
        raise ValueError("btc_select_alert_trends must assign distinct up/down trends to B and S")
    return dict(value)


def declared_int_params(strategy: str) -> dict[str, dict[str, Any]]:
    """Return declared IntParameter definitions for a built-in strategy or validated strategy file."""
    cls = _resolve_strategy_class(strategy)
    definitions: dict[str, dict[str, Any]] = {}
    for attr_name in dir(cls):
        if attr_name.startswith("__"):
            continue
        attr = getattr(cls, attr_name, None)
        if isinstance(attr, IntParameter):
            definitions[attr_name] = {
                "kind": "int",
                "low": int(attr.low),
                "high": int(attr.high),
                "default": int(attr.value),
                "optimize": bool(getattr(attr, "optimize", True)),
            }
    return definitions


def param_space(strategy: str) -> dict[str, tuple[int, int]]:
    """Return Optuna integer hyperparameter bounds for a built-in strategy or validated strategy file."""
    return _extract_param_space(_resolve_strategy_class(strategy))


def default_params(strategy: str) -> dict[str, int]:
    """Return default values for all optimizable IntParameters on a strategy class."""
    cls = _resolve_strategy_class(strategy)
    defaults: dict[str, int] = {}
    for attr_name in dir(cls):
        if attr_name.startswith("__"):
            continue
        attr = getattr(cls, attr_name, None)
        if isinstance(attr, IntParameter) and getattr(attr, "optimize", True):
            defaults[attr_name] = int(attr.value)
    return defaults


def strategy_label_mode(strategy: str) -> str:
    """Return validated label mode declared by a strategy class (defaults to standard 24h label)."""
    try:
        cls = _resolve_strategy_class(strategy)
    except ValueError:
        return LABEL_VERSION
    mode = getattr(cls, "btc_select_label_mode", LABEL_VERSION)
    return str(mode) if isinstance(mode, str) and mode in LABEL_SPECS else LABEL_VERSION


def validate_strategy(path: str) -> None:
    """Validate a local Freqtrade v3 Python strategy file; raise ValueError if incompatible."""
    cls = _load_strategy_class(path)
    _alert_trends(cls)

    n_bars = 384  # 4 days of 15m data -> covers 15m, 4h (24 bars), and 1d (4 bars)
    dates = pd.date_range("2026-01-01", periods=n_bars, freq="15min", tz="UTC")
    x = np.linspace(0.0, 6.0 * np.pi, n_bars)
    close = 50_000.0 + 1_500.0 * np.sin(x)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    synthetic = pd.DataFrame(
        {
            "date": dates,
            "open": open_p,
            "high": np.maximum(open_p, close) + 60.0,
            "low": np.minimum(open_p, close) - 60.0,
            "close": close,
            "volume": np.full(n_bars, 150.0, dtype=np.float64),
        }
    )

    work = validate_ohlcv_frame(synthetic)
    frames = {
        "15m": work,
        "4h": aggregate(work, "4h"),
        "1d": aggregate(work, "1d"),
    }
    base_mtf = build_multi_timeframe_features(work, "BTC", use_czsc=True)
    cz_cols = {"atr_4h": base_mtf["atr_4h"].to_numpy()}
    for col in base_mtf.columns:
        if col.startswith("%-czsc_"):
            cz_cols[col] = base_mtf[col].to_numpy()
    dry_input = pd.concat([work, pd.DataFrame(cz_cols, index=work.index)], axis=1)

    pair = "BTC/USDT"
    strat, shim = _instantiate_strategy(cls, pair, frames)
    metadata = {"pair": pair}

    try:
        df = strat.advise_indicators(dry_input, metadata)
        if not shim.called:
            df = _run_feature_engineering_hooks(strat, df, metadata, frames)
        df = strat.advise_entry(df, metadata)
    except Exception as exc:
        raise ValueError(f"Strategy {cls.__name__} failed dry-run execution: {exc}") from exc

    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"Strategy {cls.__name__} did not return a DataFrame")
    if len(df) != len(work):
        raise ValueError(f"Strategy {cls.__name__} altered dataframe length ({len(df)} != {len(work)})")
    if "date" not in df.columns or not bool((df["date"].reset_index(drop=True) == work["date"]).all()):
        raise ValueError(f"Strategy {cls.__name__} altered 'date' column")

    feature_cols = [
        c
        for c in df.columns
        if isinstance(c, str) and c.startswith("%") and not c.startswith("%%") and not c.startswith("%-czsc_")
    ]
    if not feature_cols:
        raise ValueError(
            f"Strategy {cls.__name__} must produce at least one '%'-prefixed FreqAI feature column"
        )
    for col in feature_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(
                f"Strategy {cls.__name__} feature column {col!r} must be numeric (got {df[col].dtype})"
            )

    if "enter_long" not in df.columns and "enter_short" not in df.columns:
        raise ValueError(f"Strategy {cls.__name__} must populate 'enter_long' and/or 'enter_short'")
    _coerce_signal_column(df["enter_long"] if "enter_long" in df.columns else None, len(df), "enter_long")
    _coerce_signal_column(df["enter_short"] if "enter_short" in df.columns else None, len(df), "enter_short")

    if "trend" in df.columns:
        trend_vals = df["trend"]
        if trend_vals.isna().any():
            raise ValueError(f"Strategy {cls.__name__} 'trend' column must not contain missing values")
        bad_trends = set(trend_vals.astype(str)) - VALID_TRENDS
        if bad_trends:
            raise ValueError(
                f"Strategy {cls.__name__} 'trend' contains invalid values {sorted(bad_trends)}; "
                f"allowed: {sorted(VALID_TRENDS)}"
            )


def analyze(
    frame: pd.DataFrame,
    symbol: str,
    strategy: str = "Baseline",
    *,
    use_czsc: bool = True,
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Run causal multi-timeframe feature extraction and strategy evaluation on closed 15m bars."""
    work = validate_ohlcv_frame(frame)
    pair = _normalize_pair(symbol)
    metadata = {"pair": pair}

    if strategy in BUILTIN_STRATEGY_CLASSES:
        cls: type[IStrategy] = BUILTIN_STRATEGY_CLASSES[strategy]
    else:
        cls = _load_strategy_class(strategy)

    df_4h = aggregate(work, "4h")
    df_1d = aggregate(work, "1d")
    frames = {"15m": work, "4h": df_4h, "1d": df_1d}

    strat, shim = _instantiate_strategy(cls, pair, frames, params=params)

    if work.empty:
        extra: dict[str, pd.Series] = {}
        if cls is Baseline:
            feats = build_multi_timeframe_features(work, symbol, use_czsc=use_czsc)
            for col in feats.columns:
                if not col.startswith("_") and col not in frame.columns:
                    extra[col] = pd.Series(dtype=feats[col].dtype, index=frame.index)
        else:
            extra["atr_4h"] = pd.Series(dtype=np.float64, index=frame.index)
            if use_czsc:
                for tf in ("15m", "4h", "1d"):
                    cz_empty = compute_czsc_timeframe_features(work, symbol, tf)
                    for col in cz_empty.columns:
                        if col.startswith("%"):
                            extra[col] = pd.Series(dtype=np.float64, index=frame.index)
                    if tf in ("4h", "1d"):
                        extra[f"%-czsc_{tf}_close15_zs_pos"] = pd.Series(dtype=np.float64, index=frame.index)
        extra["trend"] = pd.Series(dtype=object, index=frame.index)
        extra["enter_long"] = pd.Series(dtype=np.int64, index=frame.index)
        extra["enter_short"] = pd.Series(dtype=np.int64, index=frame.index)
        return pd.concat([frame.copy(), pd.DataFrame(extra, index=frame.index)], axis=1)

    if cls is Baseline:
        setattr(strat, "_btc_select_use_czsc", bool(use_czsc))
        analyzed_df = strat.advise_indicators(work.copy(), metadata)
        analyzed_df = strat.advise_entry(analyzed_df, metadata)
        internal_cols = [c for c in analyzed_df.columns if c.startswith("_")]
        if internal_cols:
            analyzed_df = analyzed_df.drop(columns=internal_cols)
    else:
        base_mtf = build_multi_timeframe_features(work, symbol, use_czsc=use_czsc)
        pre_cols: dict[str, np.ndarray] = {"atr_4h": base_mtf["atr_4h"].to_numpy()}
        if use_czsc:
            for col in base_mtf.columns:
                if col.startswith("%-czsc_"):
                    pre_cols[col] = base_mtf[col].to_numpy()
        strat_input = pd.concat([work, pd.DataFrame(pre_cols, index=work.index)], axis=1)

        analyzed_df = strat.advise_indicators(strat_input, metadata)
        if not shim.called:
            analyzed_df = _run_feature_engineering_hooks(strat, analyzed_df, metadata, frames)
        analyzed_df = strat.advise_entry(analyzed_df, metadata)

        if len(analyzed_df) != len(work):
            raise ValueError(
                f"Strategy {cls.__name__} altered dataframe length ({len(analyzed_df)} != {len(work)})"
            )
        missing_extra: dict[str, np.ndarray] = {}
        if not analyzed_df["date"].reset_index(drop=True).equals(work["date"]):
            raise ValueError("Strategy changed the order or time of the input candles")
        # All strategies use the same frozen volatility scale for their labels.
        analyzed_df["atr_4h"] = base_mtf["atr_4h"].to_numpy()
        if use_czsc:
            for col in base_mtf.columns:
                if col.startswith("%-czsc_") and col not in analyzed_df.columns:
                    missing_extra[col] = base_mtf[col].to_numpy()
        if missing_extra:
            analyzed_df = pd.concat(
                [analyzed_df, pd.DataFrame(missing_extra, index=analyzed_df.index)], axis=1
            )

    # Preserve input index and input columns intact; append computed columns cleanly.
    out = frame.copy()
    n = len(out)

    out["atr_4h"] = pd.to_numeric(analyzed_df["atr_4h"], errors="coerce").to_numpy(dtype=np.float64)

    if "trend" in analyzed_df.columns:
        trend_series = analyzed_df["trend"]
        if trend_series.isna().any():
            raise ValueError(f"Strategy {cls.__name__} produced NaN in 'trend'")
        trend_vals = trend_series.astype(str).to_numpy()
        bad = set(trend_vals) - VALID_TRENDS
        if bad:
            raise ValueError(f"Invalid trend values produced by {cls.__name__}: {sorted(bad)}")
        out["trend"] = pd.Series(trend_vals, index=out.index, dtype=object)
    else:
        derived = _derive_causal_trend(work)
        out["trend"] = pd.Series(derived.to_numpy(), index=out.index, dtype=object)

    out["enter_long"] = _coerce_signal_column(
        analyzed_df["enter_long"] if "enter_long" in analyzed_df.columns else None, n, "enter_long"
    )
    out["enter_short"] = _coerce_signal_column(
        analyzed_df["enter_short"] if "enter_short" in analyzed_df.columns else None, n, "enter_short"
    )
    for side, source_trend in _alert_trends(cls).items():
        out[f"alert_eligible_{side}"] = out["trend"].eq(source_trend)

    extra_cols: dict[str, np.ndarray] = {}
    for col in analyzed_df.columns:
        if isinstance(col, str) and col.startswith("%") and not col.startswith("%%"):
            if not pd.api.types.is_numeric_dtype(analyzed_df[col]):
                raise ValueError(f"Feature column {col!r} produced by {cls.__name__} must be numeric")
            if col not in out.columns:
                extra_cols[col] = analyzed_df[col].to_numpy(dtype=np.float64)

    if extra_cols:
        out = pd.concat([out, pd.DataFrame(extra_cols, index=out.index)], axis=1)

    return out


_STRATEGY_META_CACHE: dict[tuple[str, int | None], dict[str, Any]] = {}


def is_czsc_feature(name: str) -> bool:
    return name.startswith("%-czsc_") or name.startswith("%czsc_")


def classify_feature_group(name: str) -> str:
    if is_czsc_feature(name):
        return "czsc"
    lower = name.lower()
    if lower.endswith("_1d") or "_1d_" in lower:
        return "1d"
    if lower.endswith("_4h") or "_4h_" in lower:
        return "4h"
    if lower.endswith("_1h") or "_1h_" in lower:
        return "1h"
    if lower.endswith("_15m") or "_15m_" in lower:
        return "15m"
    return "core"


def _sample_meta_frame(bars: int = 320) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=bars, freq="15min", tz="UTC")
    idx = np.arange(bars, dtype=np.float64)
    base = 50000.0 + 900.0 * np.sin(idx / 17.0) + 450.0 * np.cos(idx / 7.0)
    close = np.maximum(1000.0, base)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + 120.0
    low = np.maximum(100.0, np.minimum(open_, close) - 120.0)
    volume = 1000.0 + 300.0 * (1.0 + np.sin(idx / 5.0))
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def strategy_meta(strategy: str, *, display_name: str | None = None) -> dict[str, Any]:
    """Return cached strategy metadata: default label/exit spec, params, and grouped '%' features."""
    mtime: int | None = None
    if strategy not in BUILTIN_STRATEGY_CLASSES:
        path = Path(strategy)
        mtime = path.stat().st_mtime_ns if path.is_file() else None
    cache_key = (str(strategy), mtime)
    cached = _STRATEGY_META_CACHE.get(cache_key)
    if cached is not None:
        out = dict(cached)
        if display_name:
            out["strategy"] = display_name
        return out

    default_mode = strategy_label_mode(strategy)
    spec = resolve_label_spec(default_mode)
    params = declared_int_params(strategy)
    analyzed = analyze(_sample_meta_frame(), "BTC", strategy, use_czsc=True, params=None)
    feature_cols = [
        c for c in analyzed.columns if isinstance(c, str) and c.startswith("%") and not c.startswith("%%")
    ]
    features = [
        {
            "name": col,
            "group": classify_feature_group(col),
            "is_czsc": is_czsc_feature(col),
        }
        for col in feature_cols
    ]
    meta = {
        "strategy": display_name or (strategy if strategy in BUILTIN_STRATEGY_CLASSES else Path(strategy).stem),
        "label_version": spec["label_version"],
        "acceptance_mode": spec["acceptance_mode"],
        "label_config": dict(spec["label_config"]),
        "params": params,
        "features": features,
    }
    _STRATEGY_META_CACHE[cache_key] = meta
    return dict(meta)
