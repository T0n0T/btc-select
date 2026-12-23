"""Causal Python port of stock-select MACD pattern, zero-axis, and effective-wave state machine.

Strictly decoupled from desktop training and v2 model packages.

Two deliberate safety adaptations vs A-share `stock-select`:
1. Sign-based naming: A-share `Red` (> 0) / `Green` (< 0) is reversed on crypto charts, so all
   histogram states use unambiguous sign names (`pos_*` for hist > 0, `neg_*` for hist < 0).
2. Direction semantics: `WaveMachine` originates from bullish effective-wave counting (resets
   when DEA crosses <= 0). `pre_odd_adjusting` captures failed upside wave pushes directly, while
   `waiting_underwater` strictly means "no active upside wave", NOT "confirmed bear trend".
   `MacdPatternAnalyzer` (histogram strengthening + 16 divergence classes) is fully symmetric.

Also provides causal 4h/1d CZSC wrappers (reusing `btc_select.ml.features.compute_czsc_timeframe_features`
without modifying it) plus derived class-3-sell style failed-retest features.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from btc_select.ml.features import compute_czsc_timeframe_features
from btc_select.runtime.candles import aggregate

from .trend_state.data import BAR

EPS_HIST = 1e-12
EPS_MEANINGFUL = 1e-10
DEFAULT_PRICE_TOLERANCE = 0.002
MIN_TREND_PERIODS = 4

# Unambiguous sign-based names mirroring stock-select HistogramState / MacdWaveState / MacdAxisPosition.
HIST_STATES: tuple[str, ...] = (
    "zero",
    "pos_expanding",
    "pos_contracting",
    "pos_flat",
    "pos_strengthening",
    "neg_expanding",
    "neg_contracting",
    "neg_flat",
    "neg_strengthening",
)

WAVE_STATES: tuple[str, ...] = (
    "waiting_underwater",
    "pre_wave1_pushing",
    "pre_odd_pushing",
    "pre_odd_adjusting",
    "odd_wave_forming",
    "even_wave_forming",
)

AXIS_POSITIONS: tuple[str, ...] = ("both_above", "both_below", "straddling", "on_zero")

DIV_KINDS: tuple[str, ...] = ("same_top", "same_bot", "cross_top", "cross_bot")
DIV_INDICATORS: tuple[str, ...] = ("hist", "dif")
DIV_CONFIDENCES: tuple[str, ...] = ("confirmed", "suspected")


def _histogram_sign(value: float) -> int:
    if value > EPS_HIST:
        return 1
    if value < -EPS_HIST:
        return -1
    return 0


def _meaningfully_greater(a: float, b: float) -> bool:
    return (a - b) > EPS_MEANINGFUL * max(abs(a), abs(b), 1.0)


@dataclass
class _Segment:
    start: int
    end: int
    sign: int
    max_abs_hist: float = 0.0
    price_ext: float = 0.0
    hist_ext: float = 0.0
    dif_ext: float = 0.0

    def update(self, idx: int, high: float, low: float, hist: float, dif: float) -> None:
        self.end = idx
        ah = abs(hist)
        if ah > self.max_abs_hist:
            self.max_abs_hist = ah
        if self.sign > 0:
            if high > self.price_ext:
                self.price_ext = high
            if hist > self.hist_ext:
                self.hist_ext = hist
            if dif > self.dif_ext:
                self.dif_ext = dif
        else:
            if low < self.price_ext:
                self.price_ext = low
            if hist < self.hist_ext:
                self.hist_ext = hist
            if dif < self.dif_ext:
                self.dif_ext = dif


def _init_segment(idx: int, sign: int, high: float, low: float, hist: float, dif: float) -> _Segment:
    return _Segment(
        start=idx,
        end=idx,
        sign=sign,
        max_abs_hist=abs(hist),
        price_ext=high if sign > 0 else low,
        hist_ext=hist,
        dif_ext=dif,
    )


def _merge_extremes(sign: int, segs: list[_Segment]) -> tuple[float, float, float]:
    if sign > 0:
        return (
            max(s.price_ext for s in segs),
            max(s.hist_ext for s in segs),
            max(s.dif_ext for s in segs),
        )
    return (
        min(s.price_ext for s in segs),
        min(s.hist_ext for s in segs),
        min(s.dif_ext for s in segs),
    )


class _IncrementalPatternTracker:
    """O(1)-amortized incremental port of `stock-select` `MacdPatternAnalyzer`.

    Produces bitwise identical histogram states and divergence signals as re-running
    `MacdPatternAnalyzer.analyze(bars[:t+1])` at every single bar `t`.
    """

    def __init__(self, price_tolerance_ratio: float = DEFAULT_PRICE_TOLERANCE) -> None:
        if not math.isfinite(price_tolerance_ratio) or not (0.0 <= price_tolerance_ratio < 1.0):
            raise ValueError("price_tolerance_ratio must lie in [0, 1)")
        self.tol = float(price_tolerance_ratio)
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self.cur_seg: _Segment | None = None
        self.prev_hist: float = 0.0
        self.pulses: list[_Segment] = []
        self.pulse_contracting: bool = False
        # Latest completed opposite-free same-sign segments for cross-segment comparison:
        # Stock-select checks `any(sign == -current.sign)` strictly between prev and current.
        self.last_pos_seg: _Segment | None = None
        self.last_neg_seg: _Segment | None = None
        self.saw_neg_since_pos: bool = False
        self.saw_pos_since_neg: bool = False

    def _compare(
        self,
        sign: int,
        prev_price: float,
        prev_hist: float,
        prev_dif: float,
        curr_price: float,
        curr_hist: float,
        curr_dif: float,
        across: bool,
        out_divs: set[tuple[str, str, str]],
    ) -> None:
        kind = (
            ("cross_top" if across else "same_top")
            if sign > 0
            else ("cross_bot" if across else "same_bot")
        )
        fsign = float(sign)
        for indicator, p_val, c_val in (("hist", prev_hist, curr_hist), ("dif", prev_dif, curr_dif)):
            if not _meaningfully_greater(fsign * p_val, fsign * c_val):
                continue
            price_change = fsign * (curr_price - prev_price)
            tolerance = self.tol * prev_price
            rounding = 8.0 * np.finfo(np.float64).eps * max(prev_price, curr_price)
            if price_change > 0.0:
                conf = "confirmed"
            elif self.tol > 0.0 and price_change >= -tolerance - rounding:
                conf = "suspected"
            else:
                continue
            out_divs.add((kind, indicator, conf))

    def step(self, high: float, low: float, close: float, dif: float, dea: float) -> tuple[str, set[tuple[str, str, str]]]:
        hist = 2.0 * (dif - dea)
        valid_price = (
            math.isfinite(high)
            and math.isfinite(low)
            and math.isfinite(close)
            and low > 0.0
            and high >= low
            and low <= close <= high
        )
        valid = valid_price and math.isfinite(dif) and math.isfinite(dea) and math.isfinite(hist)
        if not valid:
            self.reset()
            return "unknown", set()

        idx = self.count
        self.count += 1
        sign = _histogram_sign(hist)

        if self.cur_seg is None:
            if sign == 0:
                self.cur_seg = _Segment(start=idx, end=idx, sign=0)
                self.prev_hist = hist
                return "zero" if self.count >= 2 else "unknown", set()
            self.cur_seg = _init_segment(idx, sign, high, low, hist, dif)
            self.pulses = [_init_segment(idx, sign, high, low, hist, dif)]
            self.pulse_contracting = False
            if sign > 0:
                self.saw_pos_since_neg = True
            else:
                self.saw_neg_since_pos = True
        elif self.cur_seg.sign == sign:
            if sign == 0:
                self.cur_seg.end = idx
                self.prev_hist = hist
                return "zero" if self.count >= 2 else "unknown", set()
            self.cur_seg.update(idx, high, low, hist, dif)
            a = abs(self.prev_hist)
            b = abs(hist)
            if _meaningfully_greater(b, a) and self.pulse_contracting:
                self.pulses.append(_init_segment(idx, sign, high, low, hist, dif))
                self.pulse_contracting = False
            else:
                if _meaningfully_greater(a, b):
                    self.pulse_contracting = True
                self.pulses[-1].update(idx, high, low, hist, dif)
        else:
            # Close previous segment cleanly before opening the new segment.
            finished = self.cur_seg
            if finished.sign > 0:
                self.last_pos_seg = finished
                self.saw_neg_since_pos = False
            elif finished.sign < 0:
                self.last_neg_seg = finished
                self.saw_pos_since_neg = False

            if sign == 0:
                self.cur_seg = _Segment(start=idx, end=idx, sign=0)
                self.pulses = []
                self.pulse_contracting = False
                self.prev_hist = hist
                return "zero" if self.count >= 2 else "unknown", set()

            self.cur_seg = _init_segment(idx, sign, high, low, hist, dif)
            self.pulses = [_init_segment(idx, sign, high, low, hist, dif)]
            self.pulse_contracting = False
            if sign > 0:
                self.saw_pos_since_neg = True
            else:
                self.saw_neg_since_pos = True

        # Wait for at least 2 bars to match stock-select InsufficientHistory guard.
        cur = self.cur_seg
        prev_h_abs = 0.0 if cur.start == cur.end else abs(self.prev_hist)
        self.prev_hist = hist
        if self.count < 2:
            return "unknown", set()

        # Histogram momentum classification
        latest_abs = abs(hist)
        expanding = _meaningfully_greater(latest_abs, prev_h_abs)
        contracting = _meaningfully_greater(prev_h_abs, latest_abs)
        prior_peak = max((p.max_abs_hist for p in self.pulses[:-1]), default=0.0)
        strengthening = expanding and len(self.pulses) > 1 and _meaningfully_greater(latest_abs, prior_peak)
        prefix = "pos" if cur.sign > 0 else "neg"
        if strengthening:
            hist_state = f"{prefix}_strengthening"
        elif expanding:
            hist_state = f"{prefix}_expanding"
        elif contracting:
            hist_state = f"{prefix}_contracting"
        else:
            hist_state = f"{prefix}_flat"

        # Divergences (same-segment + cross-segment)
        divs: set[tuple[str, str, str]] = set()
        if len(self.pulses) >= 2:
            # Find strongest pulse strictly before the current pulse (Rust max_by keeps last on tie).
            best_i = 0
            best_s = -1.0
            for pi in range(len(self.pulses) - 1):
                st = self.pulses[pi].max_abs_hist
                if st >= best_s:
                    best_s = st
                    best_i = pi
            prev_p = self.pulses[best_i]
            sub_p = self.pulses[best_i + 1 :]
            sp, sh, sd = _merge_extremes(cur.sign, sub_p)
            self._compare(
                cur.sign,
                prev_p.price_ext,
                prev_p.hist_ext,
                prev_p.dif_ext,
                sp,
                sh,
                sd,
                False,
                divs,
            )

        if cur.sign > 0 and self.last_pos_seg is not None and self.saw_neg_since_pos:
            lp = self.last_pos_seg
            self._compare(
                1,
                lp.price_ext,
                lp.hist_ext,
                lp.dif_ext,
                cur.price_ext,
                cur.hist_ext,
                cur.dif_ext,
                True,
                divs,
            )
        elif cur.sign < 0 and self.last_neg_seg is not None and self.saw_pos_since_neg:
            ln = self.last_neg_seg
            self._compare(
                -1,
                ln.price_ext,
                ln.hist_ext,
                ln.dif_ext,
                cur.price_ext,
                cur.hist_ext,
                cur.dif_ext,
                True,
                divs,
            )

        return hist_state, divs


class _IncrementalWaveMachine:
    """Bar-by-bar causal port of `stock-select` `WaveMachine`."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.n_valid = 0
        self.hist_tail: list[float] = []  # last up to 4 finite hist2 values
        self.prev_dif: float = 0.0
        self.prev_dea: float = 0.0
        self.prev_macd: float = 0.0
        self.current_state: str = "waiting_underwater"
        self.pre_odd_dead_crossed: bool = False
        self.has_prior_completed_pos_segment: bool = False
        self.positive_segment_active: bool = False
        self.current_wave_index: int = 0
        self.valid_odd_wave_count: int = 0
        self.h: float | None = None
        self.l_val: float | None = None
        self.baseline_h: float | None = None
        self.pre_odd_macd_max: float | None = None
        self.current_wave_macd_max: float | None = None
        self.current_even_macd_min: float | None = None
        self.current_even_l: float | None = None
        self.prev_even_l: float | None = None
        self.even_repair_started: bool = False
        self.golden_cross_imminent: bool = False

    def _end_cycle(self) -> None:
        self.current_state = "waiting_underwater"
        self.current_wave_index = 0
        self.h = None
        self.l_val = None
        self.baseline_h = None
        self.pre_odd_macd_max = None
        self.pre_odd_dead_crossed = False
        self.current_wave_macd_max = None
        self.current_even_macd_min = None
        self.current_even_l = None
        self.even_repair_started = False
        self.golden_cross_imminent = False

    def _confirm_odd_wave(self) -> None:
        self.current_state = "odd_wave_forming"
        self.current_wave_index = 1 if self.current_wave_index == 0 else self.current_wave_index + 1
        if self.current_wave_index % 2 == 0:
            self.current_wave_index += 1
        self.valid_odd_wave_count += 1
        self.current_wave_macd_max = self.pre_odd_macd_max

    def _start_even_wave(self, curr_macd: float) -> None:
        self.current_state = "even_wave_forming"
        self.current_wave_index += 1
        self.current_even_macd_min = curr_macd
        self.current_even_l = None
        self.even_repair_started = False
        self.golden_cross_imminent = False

    def _start_pre_odd_adjustment(self, curr_macd: float) -> None:
        self.current_state = "pre_odd_adjusting"
        self.current_even_macd_min = curr_macd
        self.current_even_l = None
        self.even_repair_started = False
        self.golden_cross_imminent = False
        if self.pre_odd_macd_max is not None and self.pre_odd_macd_max > 0.0:
            self.h = self.pre_odd_macd_max
            self.baseline_h = self.pre_odd_macd_max
        self.pre_odd_dead_crossed = False

    def step(self, dif: float, dea: float) -> tuple[str, int, int, int]:
        """Return `(public_wave_state, confirmed_wave_index, pending_wave_index, valid_odd_wave_count)`."""
        if not (math.isfinite(dif) and math.isfinite(dea)):
            return ("invalid", 0, 0, 0)
        curr_macd = 2.0 * (dif - dea)
        if not math.isfinite(curr_macd):
            return ("invalid", 0, 0, 0)

        self.n_valid += 1
        self.hist_tail.append(curr_macd)
        if len(self.hist_tail) > 4:
            self.hist_tail.pop(0)

        if self.n_valid == 1:
            self.prev_dif, self.prev_dea, self.prev_macd = dif, dea, curr_macd
            return ("invalid", 0, 0, 0)

        # Peak/valley check strictly on idx-1 once idx is available (so strictly causal at bar idx!).
        if len(self.hist_tail) >= 3:
            v_m2, v_m1, v_0 = self.hist_tail[-3], self.hist_tail[-2], self.hist_tail[-1]
            if v_m1 > 0.0 and v_m1 >= v_m2 and v_m1 >= v_0:
                self.h = v_m1
            if v_m1 <= 0.0 and v_m1 <= v_m2 and v_m1 <= v_0:
                self.l_val = v_m1
                if self.current_state in ("even_wave_forming", "pre_odd_adjusting"):
                    self.current_even_l = v_m1

        prev_dif, prev_dea, prev_macd = self.prev_dif, self.prev_dea, self.prev_macd
        above_golden_cross = prev_dif <= prev_dea and dif > dea and dea > 0.0 and curr_macd > 0.0
        dead_cross = prev_macd > 0.0 and curr_macd <= 0.0 and prev_dif > prev_dea
        dea_reentered_underwater = prev_dea > 0.0 and dea <= 0.0
        dea_crossed_above_zero = prev_dea <= 0.0 and dea > 0.0

        if curr_macd > 0.0:
            self.positive_segment_active = True
        elif self.positive_segment_active and curr_macd <= 0.0:
            self.has_prior_completed_pos_segment = True
            self.positive_segment_active = False

        if dea_reentered_underwater and self.current_state not in ("waiting_underwater", "pre_wave1_pushing"):
            self._end_cycle()
        elif self.current_state == "waiting_underwater":
            if dea_crossed_above_zero:
                if self.has_prior_completed_pos_segment:
                    self.current_state = "pre_wave1_pushing"
                    self.baseline_h = self.h
                    self.pre_odd_macd_max = curr_macd
                else:
                    self.current_state = "odd_wave_forming"
                    self.current_wave_index = 1
                    self.valid_odd_wave_count += 1
                    self.current_wave_macd_max = curr_macd
        elif self.current_state in ("pre_wave1_pushing", "pre_odd_pushing"):
            peak = curr_macd if self.pre_odd_macd_max is None else max(self.pre_odd_macd_max, curr_macd)
            self.pre_odd_macd_max = peak
            if self.baseline_h is not None and peak > self.baseline_h:
                self._confirm_odd_wave()
            elif dead_cross and self.baseline_h is None:
                self._confirm_odd_wave()
                self._start_even_wave(curr_macd)
            elif (
                self.current_state == "pre_wave1_pushing"
                and dea_reentered_underwater
                and (dead_cross or self.pre_odd_dead_crossed)
            ):
                self._end_cycle()
            elif dead_cross and self.current_state == "pre_wave1_pushing":
                self.pre_odd_dead_crossed = True
            elif dead_cross or (curr_macd <= 0.0 and dea > 0.0 and prev_macd > curr_macd):
                self._start_pre_odd_adjustment(curr_macd)
        elif self.current_state == "odd_wave_forming":
            self.current_wave_macd_max = (
                curr_macd if self.current_wave_macd_max is None else max(self.current_wave_macd_max, curr_macd)
            )
            if dead_cross:
                self._start_even_wave(curr_macd)
        elif self.current_state in ("even_wave_forming", "pre_odd_adjusting"):
            confirmed_even = self.current_state == "even_wave_forming"
            self.current_even_macd_min = (
                curr_macd if self.current_even_macd_min is None else min(self.current_even_macd_min, curr_macd)
            )
            self.golden_cross_imminent = False
            # Update even repair flag matching Rust update_even_repair_flags
            n_t = len(self.hist_tail)
            recent_neg_contract = (
                n_t >= 4
                and self.hist_tail[-3] <= 0.0
                and self.hist_tail[-2] <= 0.0
                and curr_macd <= 0.0
                and abs(curr_macd) < abs(self.hist_tail[-2])
                and abs(self.hist_tail[-2]) < abs(self.hist_tail[-3])
            )
            first_neg_rebound = (
                n_t >= 3
                and self.hist_tail[-2] <= 0.0
                and curr_macd <= 0.0
                and curr_macd > self.hist_tail[-2]
                and self.hist_tail[-2] <= self.hist_tail[-3]
            )
            if (recent_neg_contract or first_neg_rebound) and curr_macd <= 0.0 and dea > 0.0:
                self.even_repair_started = True
            if confirmed_even and self.even_repair_started and dea > 0.0 and -0.02 <= curr_macd < 0.0:
                self.golden_cross_imminent = True
            if above_golden_cross:
                self.prev_even_l = self.current_even_macd_min
                if confirmed_even:
                    self.current_even_macd_min = None
                    self.current_even_l = None
                self.even_repair_started = False
                self.golden_cross_imminent = False
                self.current_state = "pre_odd_pushing"
                self.baseline_h = self.h
                self.pre_odd_macd_max = curr_macd
                self.pre_odd_dead_crossed = False

        self.prev_dif, self.prev_dea, self.prev_macd = dif, dea, curr_macd
        if self.n_valid < MIN_TREND_PERIODS:
            return ("invalid", 0, 0, 0)

        pub_state = self.current_state
        if pub_state == "pre_wave1_pushing" and self.pre_odd_dead_crossed and curr_macd <= 0.0:
            pub_state = "pre_odd_adjusting"
        pending = (
            1
            if pub_state == "pre_wave1_pushing"
            else (self.current_wave_index + 1 if pub_state == "pre_odd_pushing" else 0)
        )
        return (pub_state, self.current_wave_index, pending, self.valid_odd_wave_count)


def _compute_ema_macd(close: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standard causal EMA(12,26,9) DIF and DEA matching BTC Select conventions."""
    n = len(close)
    if n < 34:
        return np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64)
    sc = pd.Series(close, dtype=np.float64)
    dif = (sc.ewm(span=12, adjust=False).mean() - sc.ewm(span=26, adjust=False).mean()).to_numpy(
        dtype=np.float64, copy=True
    )
    dea = pd.Series(dif, dtype=np.float64).ewm(span=9, adjust=False).mean().to_numpy(
        dtype=np.float64, copy=True
    )
    dif[:34] = np.nan
    dea[:34] = np.nan
    return dif, dea


def compute_macd_state_features(
    bars: pd.DataFrame,
    prefix: str,
    *,
    price_tolerance_ratio: float = DEFAULT_PRICE_TOLERANCE,
    step: pd.Timedelta | None = None,
) -> pd.DataFrame:
    """Compute strictly causal stock-select MACD pattern, zero-axis, and wave features on one bar series.

    Resets state cleanly across contiguous timestamp gaps when `step` is provided.
    All numeric columns use `%-ms_{prefix}_*` naming with sign-based histogram labels.
    """
    n = len(bars)
    base_p = f"%-ms_{prefix}"
    cols: dict[str, np.ndarray] = {
        f"{base_p}_ready": np.zeros(n, dtype=np.float64),
        f"{base_p}_pending_wave_index": np.full(n, np.nan, dtype=np.float64),
        f"{base_p}_valid_odd_wave_count": np.full(n, np.nan, dtype=np.float64),
        f"{base_p}_confirmed_wave_index": np.full(n, np.nan, dtype=np.float64),
        f"{base_p}_dea_cross_above": np.full(n, np.nan, dtype=np.float64),
        f"{base_p}_dea_cross_below": np.full(n, np.nan, dtype=np.float64),
        f"{base_p}_div_top_dif_conf": np.full(n, np.nan, dtype=np.float64),
        f"{base_p}_div_top_suspected_any": np.full(n, np.nan, dtype=np.float64),
        f"{base_p}_div_bot_dif_conf": np.full(n, np.nan, dtype=np.float64),
    }
    for st in HIST_STATES:
        cols[f"{base_p}_hist_{st}"] = np.full(n, np.nan, dtype=np.float64)
    for st in WAVE_STATES:
        cols[f"{base_p}_wave_{st}"] = np.full(n, np.nan, dtype=np.float64)
    for ax in AXIS_POSITIONS:
        cols[f"{base_p}_axis_{ax}"] = np.full(n, np.nan, dtype=np.float64)
    for kind in DIV_KINDS:
        for ind in DIV_INDICATORS:
            for conf in DIV_CONFIDENCES:
                cols[f"{base_p}_div_{kind}_{ind}_{conf}"] = np.full(n, np.nan, dtype=np.float64)

    if n == 0:
        return pd.DataFrame(cols, index=bars.index)

    if step is not None and "date" in bars.columns:
        seg_id = pd.to_datetime(bars["date"], utc=True).diff().ne(step).cumsum().to_numpy()
    else:
        seg_id = np.zeros(n, dtype=np.int64)

    highs = bars["high"].to_numpy(dtype=np.float64)
    lows = bars["low"].to_numpy(dtype=np.float64)
    closes = bars["close"].to_numpy(dtype=np.float64)

    for sid in np.unique(seg_id):
        pos = np.flatnonzero(seg_id == sid)
        dif, dea = _compute_ema_macd(closes[pos])
        pt = _IncrementalPatternTracker(price_tolerance_ratio=price_tolerance_ratio)
        wm = _IncrementalWaveMachine()
        prev_dea = math.nan

        for local_i, gi in enumerate(pos):
            d_val = float(dif[local_i])
            e_val = float(dea[local_i])
            h_state, divs = pt.step(float(highs[gi]), float(lows[gi]), float(closes[gi]), d_val, e_val)
            w_state, conf_idx, pend_idx, odd_cnt = wm.step(d_val, e_val)

            # Axis position & DEA zero-cross (matches stock-select MacdAxisAnalysis)
            axis_pos = "unknown"
            cross_above = 0.0
            cross_below = 0.0
            if math.isfinite(d_val) and math.isfinite(e_val):
                if d_val > 0.0 and e_val > 0.0:
                    axis_pos = "both_above"
                elif d_val < 0.0 and e_val < 0.0:
                    axis_pos = "both_below"
                elif d_val == 0.0 or e_val == 0.0:
                    axis_pos = "on_zero"
                else:
                    axis_pos = "straddling"
                if math.isfinite(prev_dea):
                    if prev_dea <= 0.0 and e_val > 0.0:
                        cross_above = 1.0
                    elif prev_dea > 0.0 and e_val <= 0.0:
                        cross_below = 1.0
            prev_dea = e_val

            ready = h_state != "unknown" and w_state != "invalid"
            if not ready:
                continue

            cols[f"{base_p}_ready"][gi] = 1.0
            cols[f"{base_p}_pending_wave_index"][gi] = float(pend_idx)
            cols[f"{base_p}_valid_odd_wave_count"][gi] = float(odd_cnt)
            cols[f"{base_p}_confirmed_wave_index"][gi] = float(conf_idx)
            cols[f"{base_p}_dea_cross_above"][gi] = cross_above
            cols[f"{base_p}_dea_cross_below"][gi] = cross_below

            for st in HIST_STATES:
                cols[f"{base_p}_hist_{st}"][gi] = 1.0 if h_state == st else 0.0
            for st in WAVE_STATES:
                cols[f"{base_p}_wave_{st}"][gi] = 1.0 if w_state == st else 0.0
            for ax in AXIS_POSITIONS:
                cols[f"{base_p}_axis_{ax}"][gi] = 1.0 if axis_pos == ax else 0.0
            for kind in DIV_KINDS:
                for ind in DIV_INDICATORS:
                    for conf in DIV_CONFIDENCES:
                        cols[f"{base_p}_div_{kind}_{ind}_{conf}"][gi] = (
                            1.0 if (kind, ind, conf) in divs else 0.0
                        )
            cols[f"{base_p}_div_top_dif_conf"][gi] = (
                1.0
                if (("same_top", "dif", "confirmed") in divs or ("cross_top", "dif", "confirmed") in divs)
                else 0.0
            )
            cols[f"{base_p}_div_top_suspected_any"][gi] = (
                1.0 if any(k in ("same_top", "cross_top") and c == "suspected" for k, _, c in divs) else 0.0
            )
            cols[f"{base_p}_div_bot_dif_conf"][gi] = (
                1.0
                if (("same_bot", "dif", "confirmed") in divs or ("cross_bot", "dif", "confirmed") in divs)
                else 0.0
            )

    return pd.DataFrame(cols, index=bars.index)


def compute_czsc_htf_structure(
    raw_15m: pd.DataFrame,
    decisions_1h: pd.DatetimeIndex,
    close_1h: np.ndarray,
    *,
    symbol: str = "BTC_STUDY_SHORT",
    retest_lookback_4h: int = 12,
) -> pd.DataFrame:
    """Build strictly causal 4h and 1d CZSC features aligned backward to UTC 1h decision timestamps.

    Reuses `btc_select.ml.features.compute_czsc_timeframe_features` unmodified, and adds:
    - `%-czsc_4h_retest_fail_zd`: 1.0 when price broke below 4h ZS lower edge (`zd`) within the
      prior `retest_lookback_4h` completed 4h bars and current 4h bar retested near `zd` (`high >= 0.995*zd`)
      yet closed strictly back below `zd` (class-3-sell style failed retest).
    - `%-czsc_1d_close1h_zs_pos`: current 1h close normalized inside completed 1d ZS `[zd, zg]`.
    """
    out = pd.DataFrame(index=decisions_1h)
    ohlcv = raw_15m[["date", "open", "high", "low", "close", "volume"]].copy()

    for tf, step in (("4h", BAR), ("1d", pd.Timedelta(days=1))):
        bars = aggregate(ohlcv, tf).reset_index(drop=True)
        if bars.empty:
            continue
        cz = compute_czsc_timeframe_features(bars, symbol, tf)
        close_ts = pd.DatetimeIndex(bars["date"] + step, name="decision")
        cz_idx = cz.set_axis(close_ts)

        if tf == "4h":
            c4 = bars["close"].to_numpy(dtype=np.float64)
            h4 = bars["high"].to_numpy(dtype=np.float64)
            has_zs = cz["%-czsc_4h_has_zs"].to_numpy(dtype=np.float64) > 0.5
            zd = cz["_czsc_4h_zs_zd"].to_numpy(dtype=np.float64)
            broke = has_zs & np.isfinite(zd) & (c4 < zd)
            recent_broke = (
                pd.Series(broke.astype(np.float64))
                .shift(1)
                .rolling(retest_lookback_4h, min_periods=1)
                .max()
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
                > 0.5
            )
            retest_fail = (
                has_zs
                & np.isfinite(zd)
                & recent_broke
                & (h4 >= zd * 0.995)
                & (c4 < zd)
            ).astype(np.float64)
            cz_idx["%-czsc_4h_retest_fail_zd"] = retest_fail

        loc = cz_idx.index.searchsorted(decisions_1h, side="right") - 1
        valid = loc >= 0
        for col in cz_idx.columns:
            if col.startswith("%") or col.startswith("_czsc_"):
                vals = np.full(len(decisions_1h), np.nan, dtype=np.float64)
                if valid.any():
                    vals[valid] = cz_idx[col].to_numpy(dtype=np.float64)[loc[valid]]
                out[col] = vals

    # Compute current 1h close relative to latest completed 4h and 1d ZS [zd, zg].
    for tf in ("4h", "1d"):
        zg_c, zd_c, has_c = f"_czsc_{tf}_zs_zg", f"_czsc_{tf}_zs_zd", f"%-czsc_{tf}_has_zs"
        pos = np.full(len(decisions_1h), np.nan, dtype=np.float64)
        if zg_c in out.columns and zd_c in out.columns and has_c in out.columns:
            zg = out[zg_c].to_numpy(dtype=np.float64)
            zd = out[zd_c].to_numpy(dtype=np.float64)
            has_zs = out[has_c].to_numpy(dtype=np.float64)
            has_htf = np.isfinite(has_zs)
            pos[has_htf] = 0.0
            formed = has_htf & (has_zs > 0.5) & np.isfinite(zg) & np.isfinite(zd)
            w = zg - zd
            wide = formed & (w > 0.0)
            flat = formed & (w <= 0.0)
            pos[wide] = (close_1h[wide] - zd[wide]) / w[wide]
            pos[flat] = 0.5
        out[f"%-czsc_{tf}_close1h_zs_pos"] = pos

    drop_internal = [c for c in out.columns if not c.startswith("%")]
    return out.drop(columns=drop_internal)


def build_ma144_stage_a_features(
    raw_15m: pd.DataFrame,
    decisions_1h: pd.DatetimeIndex,
    bars_1h: pd.DataFrame,
    close_1h: np.ndarray,
    *,
    symbol: str = "BTC_STUDY_SHORT",
) -> pd.DataFrame:
    """Attach strictly causal 1h/4h/1d stock-select MACD state features + 4h/1d CZSC to 1h decisions."""
    out = pd.DataFrame(index=decisions_1h)

    # 1h native MACD state machine
    ms_1h = compute_macd_state_features(bars_1h, "1h", step=pd.Timedelta(hours=1))
    ms_1h.index = pd.DatetimeIndex(bars_1h["date"] + pd.Timedelta(hours=1), name="decision")
    ms_1h = ms_1h.reindex(decisions_1h)
    out = pd.concat([out, ms_1h], axis=1)

    # 4h & 1d MACD state machine aligned backward strictly by completed bar close <= decision_ts
    ohlcv = raw_15m[["date", "open", "high", "low", "close", "volume"]].copy()
    for tf, step in (("4h", BAR), ("1d", pd.Timedelta(days=1))):
        bars_htf = aggregate(ohlcv, tf).reset_index(drop=True)
        if bars_htf.empty:
            continue
        ms_htf = compute_macd_state_features(bars_htf, tf, step=step)
        close_ts = pd.DatetimeIndex(bars_htf["date"] + step, name="decision")
        loc = close_ts.searchsorted(decisions_1h, side="right") - 1
        valid = loc >= 0
        aligned: dict[str, np.ndarray] = {}
        for col in ms_htf.columns:
            arr = np.full(len(decisions_1h), np.nan, dtype=np.float64)
            if valid.any():
                arr[valid] = ms_htf[col].to_numpy(dtype=np.float64)[loc[valid]]
            aligned[col] = arr
        out = pd.concat([out, pd.DataFrame(aligned, index=decisions_1h)], axis=1)

    # 4h & 1d CZSC features
    cz_df = compute_czsc_htf_structure(raw_15m, decisions_1h, close_1h, symbol=symbol)
    out = pd.concat([out, cz_df], axis=1)
    return out


def compute_macd_pattern_reference_single(
    bars: pd.DataFrame,
    price_tolerance_ratio: float = DEFAULT_PRICE_TOLERANCE,
) -> tuple[str, set[tuple[str, str, str]]]:
    """Direct brute-force reference matching `stock-select` `MacdPatternAnalyzer::analyze` for parity tests."""
    n = len(bars)
    if n < 2:
        return "unknown", set()
    highs = bars["high"].to_numpy(dtype=np.float64)
    lows = bars["low"].to_numpy(dtype=np.float64)
    closes = bars["close"].to_numpy(dtype=np.float64)
    dif = bars["dif"].to_numpy(dtype=np.float64)
    dea = bars["dea"].to_numpy(dtype=np.float64)
    hist = 2.0 * (dif - dea)
    for i in range(n):
        if not (
            math.isfinite(highs[i])
            and math.isfinite(lows[i])
            and math.isfinite(closes[i])
            and lows[i] > 0.0
            and highs[i] >= lows[i]
            and lows[i] <= closes[i] <= highs[i]
            and math.isfinite(dif[i])
            and math.isfinite(dea[i])
            and math.isfinite(hist[i])
        ):
            return "unknown", set()

    # Segment::partition
    segs: list[tuple[int, int, int]] = []
    for i in range(n):
        sg = _histogram_sign(float(hist[i]))
        if segs and segs[-1][2] == sg:
            segs[-1] = (segs[-1][0], i, sg)
        else:
            segs.append((i, i, sg))

    cur_s, cur_e, cur_sg = segs[-1]
    if cur_sg == 0:
        return "zero", set()

    # Segment::pulses
    pulses: list[tuple[int, int]] = []
    ps = cur_s
    contracting = False
    for i in range(cur_s + 1, cur_e + 1):
        a, b = abs(float(hist[i - 1])), abs(float(hist[i]))
        if _meaningfully_greater(b, a) and contracting:
            pulses.append((ps, i - 1))
            ps = i
            contracting = False
        elif _meaningfully_greater(a, b):
            contracting = True
    pulses.append((ps, cur_e))

    def _strength(p: tuple[int, int]) -> float:
        return float(np.max(np.abs(hist[p[0] : p[1] + 1])))

    latest = abs(float(hist[cur_e]))
    prev_v = 0.0 if cur_s == cur_e else abs(float(hist[cur_e - 1]))
    exp = _meaningfully_greater(latest, prev_v)
    ctr = _meaningfully_greater(prev_v, latest)
    prior_pk = max((_strength(p) for p in pulses[:-1]), default=0.0)
    stren = exp and len(pulses) > 1 and _meaningfully_greater(latest, prior_pk)
    pref = "pos" if cur_sg > 0 else "neg"
    h_state = (
        f"{pref}_strengthening"
        if stren
        else (f"{pref}_expanding" if exp else (f"{pref}_contracting" if ctr else f"{pref}_flat"))
    )

    def _anchor(s: int, e: int, ind: str) -> tuple[float, float]:
        if cur_sg > 0:
            p = float(np.max(highs[s : e + 1]))
            v = float(np.max(hist[s : e + 1] if ind == "hist" else dif[s : e + 1]))
        else:
            p = float(np.min(lows[s : e + 1]))
            v = float(np.min(hist[s : e + 1] if ind == "hist" else dif[s : e + 1]))
        return p, v

    def _cmp(ps_: int, pe_: int, cs_: int, ce_: int, across: bool, out: set[tuple[str, str, str]]) -> None:
        kind = (
            ("cross_top" if across else "same_top")
            if cur_sg > 0
            else ("cross_bot" if across else "same_bot")
        )
        for ind in ("hist", "dif"):
            pp, pv = _anchor(ps_, pe_, ind)
            cp, cv = _anchor(cs_, ce_, ind)
            if not _meaningfully_greater(cur_sg * pv, cur_sg * cv):
                continue
            pc = cur_sg * (cp - pp)
            tol = price_tolerance_ratio * pp
            rnd = 8.0 * np.finfo(np.float64).eps * max(pp, cp)
            if pc > 0.0:
                out.add((kind, ind, "confirmed"))
            elif price_tolerance_ratio > 0.0 and pc >= -tol - rnd:
                out.add((kind, ind, "suspected"))

    divs: set[tuple[str, str, str]] = set()
    if len(pulses) >= 2:
        best_i = 0
        best_st = -1.0
        for pi in range(len(pulses) - 1):
            st = _strength(pulses[pi])
            if st >= best_st:
                best_st = st
                best_i = pi
        _cmp(pulses[best_i][0], pulses[best_i][1], pulses[best_i + 1][0], cur_e, False, divs)

    for prev_seg in reversed(segs[:-1]):
        if prev_seg[2] == cur_sg:
            if any(_histogram_sign(float(hist[k])) == -cur_sg for k in range(prev_seg[1] + 1, cur_s)):
                _cmp(prev_seg[0], prev_seg[1], cur_s, cur_e, True, divs)
            break

    return h_state, divs
