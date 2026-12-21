"""Causal 4h B2 signal construction and fixed-horizon, fee-aware replay."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import sqrt
from typing import Any

import numpy as np
import pandas as pd

BAR = pd.Timedelta(hours=4)
ANNUAL_4H_BARS = 6 * 365.25
LT_FAMILIES: tuple[tuple[tuple[int, int, int, int], int], ...] = (
    ((24, 48, 96, 192), 18),
    ((25, 50, 100, 200), 18),
    ((48, 96, 144, 200), 24),
)
VOLUME_MODES = ("ma6", "same_slot_6", "previous_1")


@dataclass(frozen=True)
class B2Params:
    lt_r_windows: tuple[int, int, int, int] = (24, 48, 96, 192)
    st_len: int = 18
    kdj_n: int = 18
    trend_win: int = 42
    dir_tol: float = 0.9998
    breakaway_mult: float = 1.04
    support_mult: float = 0.94
    pct_mode: str = "fixed"
    pct_th: float | None = 2.0
    atr_k: float = 1.2
    volume_mode: str = "ma6"
    daily_filter: bool = True
    hold_bars: int = 6
    fee_rate: float = 0.0005
    slippage: float = 0.0002

    def __post_init__(self) -> None:
        if len(self.lt_r_windows) != 4 or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 2 for value in self.lt_r_windows
        ):
            raise ValueError("lt_r_windows must contain four integer windows of at least 2 bars")
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (self.st_len, self.kdj_n, self.trend_win, self.hold_bars)
        ):
            raise ValueError("st_len, kdj_n, trend_win and hold_bars must be integer periods")
        if self.st_len < 2 or self.kdj_n < 2 or self.trend_win < 1 or self.hold_bars < 1:
            raise ValueError("st_len, kdj_n, trend_win and hold_bars must be positive integer periods")
        if self.pct_mode not in {"fixed", "atr"}:
            raise ValueError("pct_mode must be 'fixed' or 'atr'")
        if self.volume_mode not in VOLUME_MODES:
            raise ValueError(f"volume_mode must be one of {VOLUME_MODES}")
        for name in ("dir_tol", "breakaway_mult", "support_mult", "atr_k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.pct_mode == "fixed":
            if self.pct_th is None or isinstance(self.pct_th, bool) or not np.isfinite(self.pct_th) or self.pct_th < 0:
                raise ValueError("fixed pct mode requires a finite nonnegative pct_th")
        elif self.pct_th is not None and (isinstance(self.pct_th, bool) or not np.isfinite(self.pct_th)):
            raise ValueError("pct_th must be None or finite in ATR mode")
        for name in ("fee_rate", "slippage"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f"{name} must be finite and in [0, 1)")

    @property
    def family_name(self) -> str:
        return "ma" + "_".join(str(value) for value in self.lt_r_windows)

    @property
    def study_id(self) -> str:
        pct = f"p{self.pct_th:g}" if self.pct_mode == "fixed" else f"{self.atr_k:g}"
        pct = pct.replace(".", "_")
        return (
            f"{self.family_name}-st{self.st_len}-vol{self.volume_mode}-{self.pct_mode}{pct}"
            f"-d1{int(self.daily_filter)}"
        )


@dataclass
class SimulationResult:
    trades: list[dict[str, Any]]
    equity: np.ndarray
    timestamps: pd.Series


def generate_ablation_grid(
    *, fee_rate: float = 0.0005, slippage: float = 0.0002, hold_bars: int = 6
) -> list[B2Params]:
    """Build the declared 3 x 3 x 4 x 2 factorial comparison without score-based selection."""
    configurations = []
    for (windows, st_len), volume_mode, (pct_mode, pct_th), daily_filter in product(
        LT_FAMILIES,
        VOLUME_MODES,
        (("fixed", 1.5), ("fixed", 2.0), ("fixed", 2.5), ("atr", None)),
        (False, True),
    ):
        configurations.append(
            B2Params(
                lt_r_windows=windows,
                st_len=st_len,
                volume_mode=volume_mode,
                pct_mode=pct_mode,
                pct_th=pct_th,
                atr_k=1.2,
                daily_filter=daily_filter,
                fee_rate=fee_rate,
                slippage=slippage,
                hold_bars=hold_bars,
            )
        )
    return configurations


def _validate_bars(bars: pd.DataFrame) -> pd.DataFrame:
    required = {"date", "open", "high", "low", "close", "volume"}
    if not required.issubset(bars.columns):
        raise ValueError(f"4h bars are missing columns {sorted(required - set(bars.columns))}")
    frame = bars.loc[:, ["date", "open", "high", "low", "close", "volume"]].copy()
    dates = pd.to_datetime(frame.date, utc=True, errors="raise")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("4h bars must have unique UTC dates in ascending order")
    if len(dates) and ((dates.dt.floor("4h") != dates).any() or dates.diff().iloc[1:].ne(BAR).any()):
        raise ValueError("4h bars must be aligned to UTC 00/04/08/12/16/20 with no gaps")
    frame["date"] = dates
    values = frame[["open", "high", "low", "close", "volume"]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any():
        raise ValueError("4h bars must have positive finite OHLC prices and nonnegative finite volume")
    if (frame.high < frame[["open", "low", "close"]].max(axis=1)).any() or (
        frame.low > frame[["open", "high", "close"]].min(axis=1)
    ).any():
        raise ValueError("4h OHLC bounds are invalid")
    return frame.reset_index(drop=True)


def _wilder_atr_percent(bars: pd.DataFrame, period: int = 14) -> np.ndarray:
    high = bars.high.to_numpy(dtype=np.float64)
    low = bars.low.to_numpy(dtype=np.float64)
    close = bars.close.to_numpy(dtype=np.float64)
    true_range = np.full(len(bars), np.nan, dtype=np.float64)
    if len(bars) > 1:
        true_range[1:] = np.maximum.reduce(
            (high[1:] - low[1:], np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1]))
        )
    atr = np.full(len(bars), np.nan, dtype=np.float64)
    if len(bars) > period:
        atr[period] = np.mean(true_range[1 : period + 1])
        for index in range(period + 1, len(bars)):
            atr[index] = ((period - 1) * atr[index - 1] + true_range[index]) / period
    previous_close = np.roll(close, 1)
    previous_close[0] = np.nan
    return atr / previous_close * 100.0


def _recursive_kdj(bars: pd.DataFrame, period: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    close = bars.close.to_numpy(dtype=np.float64)
    low = bars.low.rolling(period, min_periods=period).min().to_numpy(dtype=np.float64)
    high = bars.high.rolling(period, min_periods=period).max().to_numpy(dtype=np.float64)
    rsv = (close - low) / (high - low + 1e-9) * 100.0
    k = np.full(len(bars), np.nan, dtype=np.float64)
    d = np.full(len(bars), np.nan, dtype=np.float64)
    j = np.full(len(bars), np.nan, dtype=np.float64)
    prev_k = prev_d = 50.0
    for index, value in enumerate(rsv):
        if not np.isfinite(value):
            continue
        prev_k = (2.0 * prev_k + value) / 3.0
        prev_d = (2.0 * prev_d + prev_k) / 3.0
        k[index] = prev_k
        d[index] = prev_d
        j[index] = 3.0 * prev_k - 2.0 * prev_d
    return rsv, k, d, j


def deduplicate_j_cycles(raw_b2: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep the first raw B2 in each completed J rising cycle."""
    raw = np.asarray(raw_b2, dtype=bool)
    values = np.asarray(j, dtype=np.float64)
    if raw.ndim != 1 or values.ndim != 1 or len(raw) != len(values):
        raise ValueError("raw_b2 and j must be one-dimensional arrays with equal lengths")
    j_up = np.zeros(len(values), dtype=bool)
    if len(values) > 1:
        valid_pair = np.isfinite(values[1:]) & np.isfinite(values[:-1])
        j_up[1:] = valid_pair & (values[1:] > values[:-1])
    j_turn_up = j_up & ~np.r_[False, j_up[:-1]]
    cycle_id = np.cumsum(j_turn_up)
    kept = np.zeros(len(raw), dtype=bool)
    for identifier in np.unique(cycle_id[cycle_id > 0]):
        positions = np.flatnonzero((cycle_id == identifier) & raw)
        if len(positions):
            kept[positions[0]] = True
    return kept, j_turn_up


def _point_in_time_daily_ma60(bars: pd.DataFrame) -> np.ndarray:
    dates = bars.date.dt.floor("1D")
    daily_close = bars.groupby(dates, sort=True).close.last()
    previous_59_sum = daily_close.shift(1).rolling(59, min_periods=59).sum()
    by_day = previous_59_sum.reindex(dates).to_numpy(dtype=np.float64)
    values = (by_day + bars.close.to_numpy(dtype=np.float64)) / 60.0
    values[~np.isfinite(by_day)] = np.nan
    return values


def _point_in_time_monthly_dea(bars: pd.DataFrame) -> np.ndarray:
    """MACD DEA from completed months plus one provisional current-month close."""
    closes = bars.close.to_numpy(dtype=np.float64)
    month_keys = bars.date.dt.tz_localize(None).dt.to_period("M")
    monthly_close = bars.groupby(month_keys, sort=True).close.last()
    month_key_values = month_keys.to_numpy()
    month_positions = pd.Index(monthly_close.index).get_indexer(month_key_values)
    fast_alpha = 2.0 / 13.0
    slow_alpha = 2.0 / 27.0
    signal_alpha = 2.0 / 10.0
    fast_state = monthly_close.ewm(span=12, adjust=False).mean().to_numpy(dtype=np.float64)
    slow_state = monthly_close.ewm(span=26, adjust=False).mean().to_numpy(dtype=np.float64)
    macd_state = fast_state - slow_state
    dea_state = pd.Series(macd_state).ewm(span=9, adjust=False).mean().to_numpy(dtype=np.float64)

    output = np.full(len(bars), np.nan, dtype=np.float64)
    for index, month_position in enumerate(month_positions):
        if month_position == 0:
            current_fast = closes[index]
            current_slow = closes[index]
            previous_dea = np.nan
        else:
            current_fast = (1.0 - fast_alpha) * fast_state[month_position - 1] + fast_alpha * closes[index]
            current_slow = (1.0 - slow_alpha) * slow_state[month_position - 1] + slow_alpha * closes[index]
            previous_dea = dea_state[month_position - 1]
        current_macd = current_fast - current_slow
        current_dea = current_macd if not np.isfinite(previous_dea) else (
            (1.0 - signal_alpha) * previous_dea + signal_alpha * current_macd
        )
        output[index] = current_dea
    return output


def _age_since_last_cross(cross_up: np.ndarray) -> np.ndarray:
    indexes = np.arange(len(cross_up), dtype=np.int64)
    last_cross = np.maximum.accumulate(np.where(cross_up, indexes, -1))
    return np.where(last_cross >= 0, indexes - last_cross, 1_000_000_000).astype(np.int64)


def previous_bar_cooldown(pct: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    """Compare the previous bar's move with the threshold active on the current bar."""
    moves = np.asarray(pct, dtype=np.float64)
    limits = np.asarray(threshold, dtype=np.float64)
    if moves.ndim != 1 or limits.ndim != 1 or len(moves) != len(limits):
        raise ValueError("pct and threshold must be one-dimensional arrays with equal lengths")
    previous_move = np.r_[np.nan, moves[:-1]]
    return np.isfinite(previous_move) & np.isfinite(limits) & (previous_move < limits)


def compute_b2_features(bars: pd.DataFrame, params: B2Params = B2Params()) -> pd.DataFrame:
    """Compute B2 feature/condition snapshots using information known at each 4h close."""
    frame = _validate_bars(bars)
    close = frame.close
    lt_parts = [close.rolling(window, min_periods=window).mean() for window in params.lt_r_windows]
    lt_r = pd.concat(lt_parts, axis=1).mean(axis=1, skipna=False)
    first_ema = close.ewm(span=params.st_len, adjust=False).mean()
    st_l = first_ema.ewm(span=params.st_len, adjust=False).mean()
    rsv, k, d, j = _recursive_kdj(frame, params.kdj_n)
    atr14_pct = _wilder_atr_percent(frame, 14)
    dates = frame.date
    utc_daily_ma60 = _point_in_time_daily_ma60(frame)
    monthly_dea = _point_in_time_monthly_dea(frame)

    lt_values = lt_r.to_numpy(dtype=np.float64)
    st_values = st_l.to_numpy(dtype=np.float64)
    close_values = close.to_numpy(dtype=np.float64)
    previous_lt = np.r_[np.nan, lt_values[:-1]]
    previous_st = np.r_[np.nan, st_values[:-1]]
    lt_valid = np.isfinite(lt_values) & np.isfinite(previous_lt)
    lt_dir = np.full(len(frame), np.nan, dtype=np.float64)
    lt_dir[lt_valid] = np.where(lt_values[lt_valid] >= previous_lt[lt_valid] * params.dir_tol, 1.0, -1.0)
    lt_flip = np.full(len(frame), np.nan, dtype=np.float64)
    flip_event = np.full(len(frame), np.nan, dtype=np.float64)
    valid_dir_pair = np.isfinite(lt_dir[1:]) & np.isfinite(lt_dir[:-1])
    flip_event[np.flatnonzero(valid_dir_pair) + 1] = (
        lt_dir[1:][valid_dir_pair] != lt_dir[:-1][valid_dir_pair]
    ).astype(float)
    lt_flip = pd.Series(flip_event).rolling(params.trend_win, min_periods=params.trend_win).sum().to_numpy()
    cross_up = np.isfinite(st_values) & np.isfinite(previous_st) & np.isfinite(lt_values) & np.isfinite(previous_lt)
    cross_up &= (st_values > lt_values) & (previous_st <= previous_lt)
    c_days = _age_since_last_cross(cross_up)
    above_lt = close_values > lt_values
    st_above = st_values > lt_values
    honeymoon = (c_days <= params.trend_win) & st_above
    breakaway = st_values > lt_values * params.breakaway_mult
    support = st_above & above_lt & (lt_flip <= 2.0) & (close_values >= lt_values * params.support_mult)
    tr_ok = honeymoon | breakaway | support

    previous_close = np.r_[np.nan, close_values[:-1]]
    pct = (close_values / previous_close - 1.0) * 100.0
    if params.pct_mode == "fixed":
        threshold = np.full(len(frame), float(params.pct_th), dtype=np.float64)
    else:
        threshold = params.atr_k * atr14_pct
    j_values = j
    previous_j = np.r_[np.nan, j_values[:-1]]
    j_up = np.isfinite(j_values) & np.isfinite(previous_j) & (j_values > previous_j)
    prior_j_up = np.r_[False, j_up[:-1]]
    j_turn_up = j_up & ~prior_j_up

    volume = frame.volume.to_numpy(dtype=np.float64)
    if params.volume_mode == "ma6":
        volume_reference = frame.volume.rolling(6, min_periods=6).mean().to_numpy(dtype=np.float64)
    elif params.volume_mode == "same_slot_6":
        volume_reference = np.r_[np.full(min(6, len(frame)), np.nan), volume[:-6]]
    else:
        volume_reference = np.r_[np.nan, volume[:-1]]

    bullish_body = close_values > frame.open.to_numpy(dtype=np.float64)
    upper_shadow_ok = frame.high.to_numpy(dtype=np.float64) - close_values <= close_values - frame.open.to_numpy(
        dtype=np.float64
    )
    mature = np.arange(len(frame)) >= max(params.lt_r_windows)
    # Keep current-bar and prior-bar trigger terms explicit to make the specification auditable.
    prior_pct_cool = previous_bar_cooldown(pct, threshold)
    j_strength = np.isfinite(j_values) & np.isfinite(previous_j) & (j_values > previous_j) & (previous_j < 39.0)
    candle_shape = bullish_body & upper_shadow_ok
    volume_ok = np.isfinite(volume_reference) & (volume > volume_reference)
    raw_before_daily = (
        mature
        & above_lt
        & tr_ok
        & np.isfinite(monthly_dea)
        & (monthly_dea > 0.0)
        & np.isfinite(pct)
        & (pct >= threshold)
        & prior_pct_cool
        & j_strength
        & candle_shape
        & volume_ok
    )
    daily_ok = np.isfinite(utc_daily_ma60) & (close_values > utc_daily_ma60)
    raw_b2 = raw_before_daily & (daily_ok if params.daily_filter else True)
    cur_b2, _ = deduplicate_j_cycles(raw_b2, j_values)
    phase = np.where((close_values > lt_values) & (lt_dir > 0.0), "bull", "")
    phase = np.where((close_values < lt_values) & (lt_dir < 0.0), "bear", phase)
    phase = np.where(phase == "", "range", phase)

    return pd.DataFrame(
        {
            "date": dates,
            "lt_r": lt_r,
            "st_l": st_l,
            "cross_up": cross_up,
            "c_days": c_days,
            "lt_dir": lt_dir,
            "flip_c": lt_flip,
            "above_lt": above_lt,
            "tr_ok": tr_ok,
            "pct": pct,
            "pct_threshold": threshold,
            "prior_pct_cool": prior_pct_cool,
            "atr14_pct": atr14_pct,
            "rsv": rsv,
            "k": k,
            "d": d,
            "j": j_values,
            "j_up": j_up,
            "j_turn_up": j_turn_up,
            "volume_reference": volume_reference,
            "daily_ma60": utc_daily_ma60,
            "monthly_dea": monthly_dea,
            "mature": mature,
            "daily_ok": daily_ok,
            "raw_b2": raw_b2,
            "cur_b2": cur_b2,
            "phase": phase,
        }
    )


def _trade_return(entry_raw: float, exit_raw: float, fee_rate: float, slippage: float) -> dict[str, float]:
    entry_fill = entry_raw * (1.0 + slippage)
    exit_fill = exit_raw * (1.0 - slippage)
    gross = exit_raw / entry_raw - 1.0
    price_return = exit_fill / entry_fill - 1.0
    net = exit_fill / entry_fill * (1.0 - fee_rate) / (1.0 + fee_rate) - 1.0
    return {
        "entry_fill": entry_fill,
        "exit_fill": exit_fill,
        "gross_return": gross,
        "slippage_return": price_return - gross,
        "fee_return": net - price_return,
        "net_return": net,
    }


def simulate_signals(
    bars: pd.DataFrame,
    signals: np.ndarray,
    *,
    hold_bars: int = 6,
    fee_rate: float = 0.0005,
    slippage: float = 0.0002,
    phases: np.ndarray | None = None,
    study_id: str = "study",
    next_open: dict[str, Any] | None = None,
) -> SimulationResult:
    """Replay one fully funded long position at a time, entering next open."""
    frame = _validate_bars(bars)
    signal_array = np.asarray(signals, dtype=bool)
    if signal_array.ndim != 1 or len(signal_array) != len(frame):
        raise ValueError("signals must be a one-dimensional array aligned with bars")
    if (
        isinstance(hold_bars, bool)
        or not isinstance(hold_bars, int)
        or hold_bars < 1
        or not 0 <= fee_rate < 1
        or not 0 <= slippage < 1
    ):
        raise ValueError("hold_bars and costs are outside supported ranges")
    if phases is None:
        phase_values = np.full(len(frame), "range", dtype=object)
    else:
        phase_values = np.asarray(phases, dtype=object)
        if phase_values.ndim != 1 or len(phase_values) != len(frame):
            raise ValueError("phases must be one-dimensional and aligned with bars")

    boundary_open_time = None
    boundary_open_price = None
    if next_open is not None:
        try:
            boundary_open_time = pd.Timestamp(next_open["date"])
            if boundary_open_time.tzinfo is None:
                raise ValueError("next_open date must include a timezone")
            boundary_open_time = boundary_open_time.tz_convert("UTC")
            boundary_open_price = float(next_open["open"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("next_open must contain an aware UTC date and positive finite open") from exc
        if not np.isfinite(boundary_open_price) or boundary_open_price <= 0.0:
            raise ValueError("next_open must contain an aware UTC date and positive finite open")
        if boundary_open_time != frame.date.iloc[-1] + BAR:
            raise ValueError("next_open date must immediately follow the final complete bar")

    signal_indices = np.flatnonzero(signal_array)
    next_free_entry = -1
    scheduled: list[dict[str, Any]] = []
    rows_by_signal: dict[int, dict[str, Any]] = {}
    for decision_index in signal_indices:
        entry_index = int(decision_index + 1)
        exit_index = int(entry_index + hold_bars)
        tail_open_available = (
            entry_index == len(frame)
            and boundary_open_time is not None
        )
        entry_available = entry_index < len(frame) or tail_open_available
        entry_raw = (
            float(frame.open.iloc[entry_index])
            if entry_index < len(frame)
            else float(boundary_open_price) if tail_open_available else np.nan
        )
        entry_time = (
            frame.date.iloc[entry_index]
            if entry_index < len(frame)
            else boundary_open_time if tail_open_available else pd.NaT
        )
        row: dict[str, Any] = {
            "study_id": study_id,
            "decision_time": frame.date.iloc[decision_index] + BAR,
            "entry_time": entry_time,
            "exit_time": frame.date.iloc[exit_index] if exit_index < len(frame) else pd.NaT,
            "signal_utc_hour": int((frame.date.iloc[decision_index] + BAR).hour),
            "signal_year": int((frame.date.iloc[decision_index] + BAR).year),
            "phase": str(phase_values[decision_index]),
            "candidate_entry_raw_price": entry_raw,
            "candidate_exit_raw_price": float(frame.open.iloc[exit_index]) if exit_index < len(frame) else np.nan,
            "entry_raw_price": np.nan,
            "exit_raw_price": np.nan,
            "entry_fill_price": np.nan,
            "exit_fill_price": np.nan,
            "gross_return": np.nan,
            "slippage_return": np.nan,
            "fee_return": np.nan,
            "net_return": np.nan,
            "mark_return": np.nan,
            "counterfactual_entry_fill_price": np.nan,
            "counterfactual_exit_fill_price": np.nan,
            "counterfactual_gross_return": np.nan,
            "counterfactual_slippage_return": np.nan,
            "counterfactual_fee_return": np.nan,
            "counterfactual_net_return": np.nan,
            "counterfactual_mark_return": np.nan,
            "status": "unfilled",
            "executed": False,
            "hold_bars": hold_bars,
        }
        if entry_available and exit_index < len(frame):
            candidate = _trade_return(entry_raw, float(frame.open.iloc[exit_index]), fee_rate, slippage)
            row["counterfactual_entry_fill_price"] = candidate["entry_fill"]
            row["counterfactual_exit_fill_price"] = candidate["exit_fill"]
            row["counterfactual_gross_return"] = candidate["gross_return"]
            row["counterfactual_slippage_return"] = candidate["slippage_return"]
            row["counterfactual_fee_return"] = candidate["fee_return"]
            row["counterfactual_net_return"] = candidate["net_return"]
        elif entry_available:
            entry_fill = entry_raw * (1.0 + slippage)
            exit_mark = float(frame.close.iloc[-1]) if entry_index < len(frame) else entry_raw
            mark_return = exit_mark / entry_fill / (1.0 + fee_rate) - 1.0
            row["counterfactual_entry_fill_price"] = entry_fill
            row["counterfactual_mark_return"] = mark_return

        if not entry_available:
            row["status"] = "unfilled"
        elif entry_index < next_free_entry:
            row["status"] = "overlap_suppressed"
        else:
            row["executed"] = True
            if exit_index < len(frame):
                row["status"] = "executed_closed"
                row["entry_raw_price"] = entry_raw
                row["exit_raw_price"] = float(frame.open.iloc[exit_index])
                row["entry_fill_price"] = candidate["entry_fill"]
                row["exit_fill_price"] = candidate["exit_fill"]
                row["gross_return"] = candidate["gross_return"]
                row["slippage_return"] = candidate["slippage_return"]
                row["fee_return"] = candidate["fee_return"]
                row["net_return"] = candidate["net_return"]
            else:
                row["status"] = "executed_right_censored"
                row["entry_raw_price"] = entry_raw
                row["entry_fill_price"] = entry_raw * (1.0 + slippage)
                row["mark_return"] = row["counterfactual_mark_return"]
            next_free_entry = exit_index
            scheduled.append(
                {
                    "decision_index": int(decision_index),
                    "entry_index": entry_index,
                    "exit_index": exit_index,
                    "entry_fill": entry_raw * (1.0 + slippage),
                    "row": row,
                }
            )
        rows_by_signal[int(decision_index)] = row

    equity = np.ones(len(frame), dtype=np.float64)
    cash = 1.0
    position: dict[str, Any] | None = None
    entries_by_index: dict[int, dict[str, Any]] = {item["entry_index"]: item for item in scheduled}
    for index in range(len(frame)):
        if position is not None and position["exit_index"] == index:
            exit_fill = float(frame.open.iloc[index]) * (1.0 - slippage)
            cash = position["shares"] * exit_fill * (1.0 - fee_rate)
            position = None
        item = entries_by_index.get(index)
        if item is not None:
            entry_fill = item["entry_fill"]
            shares = cash / (entry_fill * (1.0 + fee_rate))
            position = {"shares": shares, "exit_index": item["exit_index"]}
            cash = 0.0
        if position is None:
            equity[index] = cash
        else:
            equity[index] = position["shares"] * float(frame.close.iloc[index])
    return SimulationResult([rows_by_signal[int(index)] for index in signal_indices], equity, frame.date)


def trade_metrics(simulation: SimulationResult, *, evaluation_start: int = 0) -> dict[str, Any]:
    trades = simulation.trades
    completed = [row for row in trades if row["status"] == "executed_closed"]
    returns = np.asarray([row["net_return"] for row in completed], dtype=np.float64)
    winners = returns[returns > 0.0]
    losers = returns[returns < 0.0]
    if len(simulation.equity) > evaluation_start:
        account = simulation.equity[evaluation_start:]
        prior_equity = float(simulation.equity[evaluation_start - 1]) if evaluation_start > 0 else 1.0
        peak = np.maximum.accumulate(np.r_[prior_equity, account])
        drawdown = np.r_[prior_equity, account] / peak - 1.0
        prior_values = np.r_[prior_equity, account[:-1]]
        bar_returns = account / prior_values - 1.0
        standard_deviation = float(np.std(bar_returns, ddof=1)) if len(bar_returns) > 1 else 0.0
        sharpe = float(np.mean(bar_returns) / standard_deviation * sqrt(ANNUAL_4H_BARS)) if standard_deviation > 0 else 0.0
        max_drawdown = float(np.min(drawdown))
    else:
        max_drawdown = 0.0
        sharpe = 0.0
    positives = float(winners.sum())
    negative_magnitude = float(-losers.sum())
    return {
        "signals": len(trades),
        "executed_entries": sum(bool(row["executed"]) for row in trades),
        "closed_trades": len(completed),
        "censored_entries": sum(row["status"] == "executed_right_censored" for row in trades),
        "overlap_suppressed": sum(row["status"] == "overlap_suppressed" for row in trades),
        "win_rate": float(np.mean(returns > 0.0)) if len(returns) else np.nan,
        "mean_return": float(np.mean(returns)) if len(returns) else np.nan,
        "median_return": float(np.median(returns)) if len(returns) else np.nan,
        "avg_win_loss": float(winners.mean() / -losers.mean()) if len(winners) and len(losers) else np.nan,
        "profit_factor": positives / negative_magnitude if negative_magnitude else np.nan,
        "max_drawdown": max_drawdown,
        "sharpe_4h_annualized": sharpe,
        "sum_trade_return": float(returns.sum()) if len(returns) else 0.0,
    }


def run_ablation_grid(
    bars: pd.DataFrame,
    *,
    fee_rate: float = 0.0005,
    slippage: float = 0.0002,
    hold_bars: int = 6,
    next_open: dict[str, Any] | None = None,
):
    """Return all predeclared scenario summaries and one record per signal/configuration."""
    frame = _validate_bars(bars)
    default_features = compute_b2_features(frame, B2Params())
    common_phase = default_features.phase.to_numpy(dtype=object)
    summaries: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for params in generate_ablation_grid(fee_rate=fee_rate, slippage=slippage, hold_bars=hold_bars):
        features = compute_b2_features(frame, params)
        simulation = simulate_signals(
            frame,
            features.cur_b2.to_numpy(dtype=bool),
            hold_bars=hold_bars,
            fee_rate=fee_rate,
            slippage=slippage,
            phases=common_phase,
            study_id=params.study_id,
            next_open=next_open,
        )
        evaluation_start = int(np.flatnonzero(np.isfinite(features.monthly_dea.to_numpy(dtype=float)))[0])
        summary = {
            "study_id": params.study_id,
            "lt_family": params.family_name,
            "st_len": params.st_len,
            "volume_mode": params.volume_mode,
            "pct_mode": params.pct_mode,
            "pct_th": params.pct_th,
            "atr_k": params.atr_k,
            "daily_filter": params.daily_filter,
            "evaluation_start": frame.date.iloc[evaluation_start],
            **trade_metrics(simulation, evaluation_start=evaluation_start),
        }
        eligible_bars = len(frame) - evaluation_start
        summary["annualized_signal_frequency"] = (
            summary["signals"] / (eligible_bars / ANNUAL_4H_BARS) if eligible_bars > 0 else np.nan
        )
        summaries.append(summary)
        for row in simulation.trades:
            rows.append(
                {
                    **row,
                    "lt_family": params.family_name,
                    "st_len": params.st_len,
                    "volume_mode": params.volume_mode,
                    "pct_mode": params.pct_mode,
                    "pct_th": params.pct_th,
                    "atr_k": params.atr_k,
                    "daily_filter": params.daily_filter,
                    "fee_rate_per_side": fee_rate,
                    "slippage_per_side": slippage,
                }
            )
    return summaries, rows

