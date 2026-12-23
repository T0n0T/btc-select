"""Unified causal exit-rule optimization engine for both Long (B) and Short (S) research studies.

Supports:
- Fixed ATR TP / SL / Timeout (including No-TP pure stop + timeout)
- Two-stage Partial TP (50% exit at TP1, remaining 50% held with original SL to timeout)
- Delayed Breakeven / Profit-Lock Ratchet (only arms after bar close confirms trigger; never
  uses bar j's own high/low to tighten bar j's own stop)
- Causal Trailing Stop (updates high/low watermark strictly AFTER bar j's stop check)
- Exact 15m execution: next-15m-open entry, conservative gap-through-SL fill, conservative
  SL-wins-intrabar-tie, 0.07%/side cost (0.14% round-trip without double counting), exact
  funding sign (Long pays positive funding; Short receives positive funding; partial exits
  pay/receive funding weighted by remaining notional).
- Matched-label strictly past-only walk-forward retraining for both Long (F4_core12) and
  Short (compact 12-feature MACD+KDJ+Structure core), plus strictly in-fold past-only exit
  selection and same-rule matched random baselines.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from btc_select.ml.signals import first_qualified, metric, pnl_stats
from btc_select.ml.training_models import _MonotonicPlattCalibrator
from btc_select.ml.validation import compute_brier
from btc_select.runtime.candles import STEP

from . import long_optimization as lopt
from . import short_sell_metrics as smet
from . import short_sell_study as sstudy
from .trend_state.data import BAR
from .trend_state.replay import COST, paired_interval, quarters

# Compact 12-feature Short domain core (pre-registered by domain group, mirroring Long F4_core12):
# 3 MACD overbought/wave + 3 KDJ/sell-momentum + 3 supply/volume/candle + 3 MTF/regime
SHORT_CORE12_COLS: list[str] = [
    "%-macd_dif_rank180",
    "%-macd_dea_rank180",
    "%-macd_peak_ratio_prev1",
    "%-sell_kdj_d",
    "%-sell_kdj_cross_delta",
    "%-sell_mom_decel",
    "%-uwick_ratio",
    "%-vol_vs_peak6",
    "%-bear_engulf_margin",
    "%-ctx_4h_macd_dea_rank180",
    "%-ctx_1d_dev_ma60",
    "%-atr_pct",
]


@dataclass(frozen=True)
class ExitSpec:
    name: str
    side: str  # "B" or "S"
    sl_atr: float | None
    tp_atr: float | None
    horizon_hours: int
    partial_tp_atr: float | None = None
    partial_frac: float = 0.5
    ratchet_trigger_atr: float | None = None
    ratchet_lock_atr: float | None = None
    trail_trigger_atr: float | None = None
    trail_dist_atr: float | None = None

    def __post_init__(self) -> None:
        if self.side not in ("B", "S"):
            raise ValueError(f"Invalid side: {self.side}")
        if self.horizon_hours <= 0:
            raise ValueError("horizon_hours must be positive")
        if self.partial_tp_atr is not None and not (0.0 < self.partial_frac < 1.0):
            raise ValueError("partial_frac must lie in (0, 1)")


LONG_EXIT_SPECS: tuple[ExitSpec, ...] = (
    ExitSpec("L_cur_tp25_sl20_72h", "B", sl_atr=2.0, tp_atr=2.5, horizon_hours=72),
    ExitSpec("L_tp35_sl20_72h", "B", sl_atr=2.0, tp_atr=3.5, horizon_hours=72),
    ExitSpec("L_notp_sl20_72h", "B", sl_atr=2.0, tp_atr=None, horizon_hours=72),
    ExitSpec("L_tp40_sl20_120h", "B", sl_atr=2.0, tp_atr=4.0, horizon_hours=120),
    ExitSpec("L_tp50_sl20_168h", "B", sl_atr=2.0, tp_atr=5.0, horizon_hours=168),
    ExitSpec("L_notp_sl20_168h", "B", sl_atr=2.0, tp_atr=None, horizon_hours=168),
    ExitSpec("L_scale50_tp25_rest168h", "B", sl_atr=2.0, tp_atr=None, horizon_hours=168, partial_tp_atr=2.5, partial_frac=0.5),
    ExitSpec("L_scale50_tp25_tp60_168h", "B", sl_atr=2.0, tp_atr=6.0, horizon_hours=168, partial_tp_atr=2.5, partial_frac=0.5),
    ExitSpec("L_ratchet_30_lock05_168h", "B", sl_atr=2.0, tp_atr=None, horizon_hours=168, ratchet_trigger_atr=3.0, ratchet_lock_atr=0.5),
    ExitSpec("L_trail20_after20_168h", "B", sl_atr=2.0, tp_atr=None, horizon_hours=168, trail_trigger_atr=2.0, trail_dist_atr=2.0),
    ExitSpec("L_notp_sl20_240h", "B", sl_atr=2.0, tp_atr=None, horizon_hours=240),
    ExitSpec("L_notp_sl20_336h", "B", sl_atr=2.0, tp_atr=None, horizon_hours=336),
)

# Strictly pre-registered small pool for causal in-fold Long exit selection (5 distinct archetypes).
LONG_INFOLD_EXIT_POOL: tuple[str, ...] = (
    "L_cur_tp25_sl20_72h",
    "L_tp50_sl20_168h",
    "L_notp_sl20_168h",
    "L_scale50_tp25_rest168h",
    "L_ratchet_30_lock05_168h",
)

SHORT_EXIT_SPECS: tuple[ExitSpec, ...] = (
    ExitSpec("S_cur_notp_sl15_24h", "S", sl_atr=1.5, tp_atr=None, horizon_hours=24),
    ExitSpec("S_cur_notp_sl20_72h", "S", sl_atr=2.0, tp_atr=None, horizon_hours=72),
    ExitSpec("S_notp_sl15_8h", "S", sl_atr=1.5, tp_atr=None, horizon_hours=8),
    ExitSpec("S_tp10_sl10_12h", "S", sl_atr=1.0, tp_atr=1.0, horizon_hours=12),
    ExitSpec("S_tp15_sl15_24h", "S", sl_atr=1.5, tp_atr=1.5, horizon_hours=24),
    ExitSpec("S_tp20_sl15_24h", "S", sl_atr=1.5, tp_atr=2.0, horizon_hours=24),
    ExitSpec("S_tp25_sl15_48h", "S", sl_atr=1.5, tp_atr=2.5, horizon_hours=48),
    ExitSpec("S_tp30_sl20_72h", "S", sl_atr=2.0, tp_atr=3.0, horizon_hours=72),
    ExitSpec("S_scale50_tp15_rest48h", "S", sl_atr=1.5, tp_atr=None, horizon_hours=48, partial_tp_atr=1.5, partial_frac=0.5),
    ExitSpec("S_ratchet_15_be_48h", "S", sl_atr=1.5, tp_atr=None, horizon_hours=48, ratchet_trigger_atr=1.5, ratchet_lock_atr=0.0),
    ExitSpec("S_trail10_after15_48h", "S", sl_atr=1.5, tp_atr=None, horizon_hours=48, trail_trigger_atr=1.5, trail_dist_atr=1.0),
    ExitSpec("S_notp_sl20_168h", "S", sl_atr=2.0, tp_atr=None, horizon_hours=168),
)

SHORT_INFOLD_EXIT_POOL: tuple[str, ...] = (
    "S_cur_notp_sl15_24h",
    "S_tp15_sl15_24h",
    "S_tp25_sl15_48h",
    "S_scale50_tp15_rest48h",
    "S_ratchet_15_be_48h",
)


def simulate_exit_outcomes(
    raw_15m: pd.DataFrame,
    decisions: pd.DatetimeIndex,
    atr_4h: np.ndarray,
    spec: ExitSpec,
    *,
    funding_4h: pd.Series | None = None,
    cost_per_side: float = COST,
) -> pd.DataFrame:
    """Strictly causal 15m execution simulator for Long or Short ExitSpec.

    Accounting guarantees:
    - Entry at open[i] where raw_15m.date[i] == decision_ts.
    - Total notional weight is always 1.0 (if partial TP hits, partial_frac exits at TP1 and
      1 - partial_frac continues until SL / TP2 / timeout). Total round-trip cost is ALWAYS
      exactly `2 * cost_per_side` (entry 1.0 * cost + exit_1 * cost + exit_2 * cost = 2 * cost).
    - Conservative intrabar rule: SL is checked BEFORE TP on every 15m bar; gap-through SL fills
      at worse open[j]; ratchet and trail watermarks update STRICTLY AFTER checking bar j's stop.
    - Funding: Long pays positive funding (`net - fund`); Short receives positive funding (`net + fund`);
      for partial exits, each leg pays/receives funding strictly over its own open interval.
    """
    dates = pd.DatetimeIndex(raw_15m["date"])
    if len(dates) < 2 or not dates.is_monotonic_increasing or not (dates[1:] - dates[:-1] == STEP).all():
        raise ValueError("Missing or unordered 15m execution bars")

    n_bars = len(raw_15m)
    count = int(spec.horizon_hours * 4)
    o = raw_15m["open"].to_numpy(dtype=np.float64)
    h = raw_15m["high"].to_numpy(dtype=np.float64)
    low = raw_15m["low"].to_numpy(dtype=np.float64)
    c = raw_15m["close"].to_numpy(dtype=np.float64)

    start_idx = dates.get_indexer(decisions)
    atr_vals = np.asarray(atr_4h, dtype=np.float64)
    if len(atr_vals) != len(decisions):
        raise ValueError("atr_4h length mismatch")

    n_dec = len(decisions)
    is_long = spec.side == "B"
    sign = 1.0 if is_long else -1.0

    entry_arr = np.full(n_dec, np.nan, dtype=np.float64)
    gross_arr = np.full(n_dec, np.nan, dtype=np.float64)
    net_arr = np.full(n_dec, np.nan, dtype=np.float64)
    dbl_arr = np.full(n_dec, np.nan, dtype=np.float64)
    label_arr = np.full(n_dec, np.nan, dtype=np.float64)
    hold_h_arr = np.full(n_dec, np.nan, dtype=np.float64)
    end_idx_arr = np.full(n_dec, -1, dtype=np.int64)
    part_idx_arr = np.full(n_dec, -1, dtype=np.int64)
    reasons: list[str] = ["unsettled"] * n_dec

    for k in range(n_dec):
        i = int(start_idx[k])
        atr = float(atr_vals[k])
        if i < 0 or i + count > n_bars or not np.isfinite(atr) or atr <= 0.0:
            continue
        en = o[i]
        if not np.isfinite(en) or en <= 0.0:
            continue
        entry_arr[k] = en
        last = i + count - 1

        base_sl = (en - spec.sl_atr * atr if is_long else en + spec.sl_atr * atr) if spec.sl_atr is not None else None
        full_tp = (en + spec.tp_atr * atr if is_long else en - spec.tp_atr * atr) if spec.tp_atr is not None else None
        part_tp = (
            (en + spec.partial_tp_atr * atr if is_long else en - spec.partial_tp_atr * atr)
            if spec.partial_tp_atr is not None
            else None
        )
        ratchet_trig = (
            (en + spec.ratchet_trigger_atr * atr if is_long else en - spec.ratchet_trigger_atr * atr)
            if spec.ratchet_trigger_atr is not None
            else None
        )
        ratchet_lock = (
            (en + spec.ratchet_lock_atr * atr if is_long else en - spec.ratchet_lock_atr * atr)
            if spec.ratchet_lock_atr is not None
            else None
        )
        trail_trig = (
            (en + spec.trail_trigger_atr * atr if is_long else en - spec.trail_trigger_atr * atr)
            if spec.trail_trigger_atr is not None
            else None
        )

        # Fast path for pure fixed barrier (no partial, no ratchet, no trail)
        if part_tp is None and ratchet_trig is None and trail_trig is None:
            o_win = o[i : last + 1]
            h_win = h[i : last + 1]
            l_win = low[i : last + 1]
            if base_sl is not None:
                sl_hits = np.flatnonzero((o_win <= base_sl) | (l_win <= base_sl)) if is_long else np.flatnonzero((o_win >= base_sl) | (h_win >= base_sl))
            else:
                sl_hits = np.empty(0, dtype=np.int64)
            if full_tp is not None:
                tp_hits = np.flatnonzero(h_win >= full_tp) if is_long else np.flatnonzero(l_win <= full_tp)
            else:
                tp_hits = np.empty(0, dtype=np.int64)

            if len(sl_hits) and (not len(tp_hits) or sl_hits[0] <= tp_hits[0]):
                eb = i + int(sl_hits[0])
                ex = min(o[eb], base_sl) if is_long else max(o[eb], base_sl)
                why = "stop_gap" if ((o[eb] <= base_sl) if is_long else (o[eb] >= base_sl)) else "stop"
            elif len(tp_hits):
                eb = i + int(tp_hits[0])
                ex = full_tp
                why = "take"
            else:
                eb = last
                ex = c[last]
                why = "timeout"

            gross = (ex - en) / en * sign
            net = gross - 2.0 * cost_per_side
            gross_arr[k] = gross
            net_arr[k] = net
            dbl_arr[k] = gross - 4.0 * cost_per_side
            label_arr[k] = 1.0 if net > 0.0 else 0.0
            end_idx_arr[k] = eb
            hold_h_arr[k] = float(eb - i + 1) * 0.25
            reasons[k] = why
            continue

        # Stateful causal 15m path for partial TP / delayed ratchet / trailing stop
        cur_sl = base_sl
        ratchet_armed = False
        trail_armed = False
        watermark = en
        partial_done = False
        partial_gross = 0.0
        rem_weight = 1.0

        eb = last
        ex_rem = c[last]
        why = "timeout"

        for j in range(i, last + 1):
            # 1. Check stop-loss FIRST using strictly pre-bar-j stop level (zero intrabar lookahead!)
            if cur_sl is not None:
                if is_long:
                    if o[j] <= cur_sl:
                        ex_rem, eb = o[j], j
                        why = "ratchet_or_trail" if (base_sl is None or cur_sl > base_sl + 1e-12) else "stop_gap"
                        break
                    if low[j] <= cur_sl:
                        ex_rem, eb = cur_sl, j
                        why = "ratchet_or_trail" if (base_sl is None or cur_sl > base_sl + 1e-12) else "stop"
                        break
                else:
                    if o[j] >= cur_sl:
                        ex_rem, eb = o[j], j
                        why = "ratchet_or_trail" if (base_sl is None or cur_sl < base_sl - 1e-12) else "stop_gap"
                        break
                    if h[j] >= cur_sl:
                        ex_rem, eb = cur_sl, j
                        why = "ratchet_or_trail" if (base_sl is None or cur_sl < base_sl - 1e-12) else "stop"
                        break

            # 2. Check partial TP (conservative: only if stop did not hit on bar j)
            if part_tp is not None and not partial_done:
                hit_p = (h[j] >= part_tp) if is_long else (low[j] <= part_tp)
                if hit_p:
                    partial_done = True
                    part_idx_arr[k] = j
                    partial_gross = spec.partial_frac * ((part_tp - en) / en * sign)
                    rem_weight = 1.0 - spec.partial_frac

            # 3. Check full TP on remaining weight
            if full_tp is not None:
                hit_f = (h[j] >= full_tp) if is_long else (low[j] <= full_tp)
                if hit_f:
                    ex_rem, eb = full_tp, j
                    why = "take_after_partial" if partial_done else "take"
                    break

            # 4. Update causal ratchet / trailing stop strictly AFTER bar j checks (takes effect at bar j+1)
            if is_long:
                if h[j] > watermark:
                    watermark = h[j]
                if ratchet_trig is not None and not ratchet_armed and h[j] >= ratchet_trig:
                    ratchet_armed = True
                    if ratchet_lock is not None:
                        cur_sl = ratchet_lock if cur_sl is None else max(cur_sl, ratchet_lock)
                if trail_trig is not None and spec.trail_dist_atr is not None:
                    if not trail_armed and h[j] >= trail_trig:
                        trail_armed = True
                    if trail_armed:
                        cand_sl = watermark - spec.trail_dist_atr * atr
                        cur_sl = cand_sl if cur_sl is None else max(cur_sl, cand_sl)
            else:
                if low[j] < watermark:
                    watermark = low[j]
                if ratchet_trig is not None and not ratchet_armed and low[j] <= ratchet_trig:
                    ratchet_armed = True
                    if ratchet_lock is not None:
                        cur_sl = ratchet_lock if cur_sl is None else min(cur_sl, ratchet_lock)
                if trail_trig is not None and spec.trail_dist_atr is not None:
                    if not trail_armed and low[j] <= trail_trig:
                        trail_armed = True
                    if trail_armed:
                        cand_sl = watermark + spec.trail_dist_atr * atr
                        cur_sl = cand_sl if cur_sl is None else min(cur_sl, cand_sl)

        if partial_done and why == "timeout":
            why = "timeout_after_partial"
        elif partial_done and why in ("stop", "stop_gap"):
            why = "stop_after_partial"

        gross = partial_gross + rem_weight * ((ex_rem - en) / en * sign)
        net = gross - 2.0 * cost_per_side
        gross_arr[k] = gross
        net_arr[k] = net
        dbl_arr[k] = gross - 4.0 * cost_per_side
        label_arr[k] = 1.0 if net > 0.0 else 0.0
        end_idx_arr[k] = eb
        hold_h_arr[k] = float(eb - i + 1) * 0.25
        reasons[k] = why

    end_times = pd.Series(pd.NaT, index=decisions, dtype="datetime64[ns, UTC]")
    valid_end = end_idx_arr >= 0
    if valid_end.any():
        end_times.iloc[valid_end] = dates[end_idx_arr[valid_end]] + STEP

    part_times = pd.Series(pd.NaT, index=decisions, dtype="datetime64[ns, UTC]")
    valid_part = part_idx_arr >= 0
    if valid_part.any():
        part_times.iloc[valid_part] = dates[part_idx_arr[valid_part]] + STEP

    out = pd.DataFrame(
        {
            "entry": entry_arr,
            "end": end_times.to_numpy(),
            "partial_end": part_times.to_numpy(),
            "reason": reasons,
            "hold_hours": hold_h_arr,
            "gross": gross_arr,
            "net": net_arr,
            "double_cost_net": dbl_arr,
            "label": label_arr,
            "funding": np.nan,
            "after_funding_net": np.nan,
        },
        index=decisions,
    )

    if funding_4h is not None and not funding_4h.empty:
        cumulative = funding_4h.cumsum()
        cumulative.index = cumulative.index + BAR
        elig = (
            out["net"].notna()
            & (out.index >= funding_4h.index[0])
            & (out["end"] <= cumulative.index[-1])
        )
        if elig.any():
            sub = out.loc[elig]
            f_start = cumulative.reindex(sub.index, method="ffill", fill_value=0.0).to_numpy()
            f_end = cumulative.reindex(pd.DatetimeIndex(sub["end"]), method="ffill", fill_value=0.0).to_numpy()
            has_p = sub["partial_end"].notna().to_numpy(bool)
            cum_rate = f_end - f_start
            if has_p.any():
                p_ts = pd.DatetimeIndex(sub.loc[has_p, "partial_end"])
                f_part = cumulative.reindex(p_ts, method="ffill", fill_value=0.0).to_numpy()
                cum_rate_p = spec.partial_frac * (f_part - f_start[has_p]) + (1.0 - spec.partial_frac) * (
                    f_end[has_p] - f_start[has_p]
                )
                cum_rate[has_p] = cum_rate_p
            out.loc[elig, "funding"] = cum_rate
            # Long PAYS positive funding (-cum_rate); Short RECEIVES positive funding (+cum_rate).
            out.loc[elig, "after_funding_net"] = sub["net"].to_numpy() + (-sign) * cum_rate

    return out


def summarize_exit_replay(
    outcomes: pd.DataFrame,
    signal_mask: pd.Series,
    *,
    spec: ExitSpec,
    timeframe: str,
    val_start: pd.Timestamp,
    val_end: pd.Timestamp,
    pool_mask: pd.Series | None = None,
    compute_random: bool = True,
) -> dict[str, Any]:
    """Single-position non-overlapping execution stats + same-rule matched random excess."""
    max_h = pd.Timedelta(hours=spec.horizon_hours)
    in_val = (outcomes.index >= val_start) & (outcomes.index < val_end)
    val_oc = outcomes.loc[in_val]
    val_sig = signal_mask.loc[in_val].astype(bool)

    trades, counts = smet.single_position_replay(val_oc, val_sig, max_horizon=max_h, boundary=val_end)
    n_tr = len(trades)
    tr_net = trades["net"].to_numpy(dtype=np.float64) if n_tr else np.array([], dtype=np.float64)
    tr_gross = trades["gross"].to_numpy(dtype=np.float64) if n_tr else np.array([], dtype=np.float64)
    tr_dbl = trades["double_cost_net"].to_numpy(dtype=np.float64) if n_tr else np.array([], dtype=np.float64)
    tr_funded = trades.dropna(subset=["after_funding_net"]) if n_tr else trades

    pnl = pnl_stats(tr_net) if n_tr else pnl_stats(None)
    gross_pnl = pnl_stats(tr_gross) if n_tr else pnl_stats(None)
    dbl_pnl = pnl_stats(tr_dbl) if n_tr else pnl_stats(None)
    hits_tr = int((tr_net > 0).sum()) if n_tr else 0
    m_tr = metric(hits_tr, n_tr, 50)

    # Event-level same-rule matched random baseline (strictly settled <= val_end)
    valid_ev = val_oc["net"].notna() & ((val_oc.index + max_h) <= val_end)
    ev = val_oc.loc[val_sig & valid_ev]
    mkt_rand = None
    pool_rand = None
    if compute_random and len(ev) > 0:
        mkt_rand = smet.matched_event_baseline(ev["net"], val_oc.loc[valid_ev, "net"], timeframe=timeframe)
        if pool_mask is not None:
            p_sub = val_oc.loc[pool_mask.loc[in_val].astype(bool) & valid_ev, "net"]
            if len(p_sub) > len(ev):
                pool_rand = smet.matched_event_baseline(ev["net"], p_sub, timeframe=timeframe)

    # Quarterly breakdown
    all_q = np.unique(quarters(val_oc.index))
    tr_q = quarters(trades.index) if n_tr else np.array([], dtype=str)
    quarterly: dict[str, dict[str, Any]] = {}
    for q_name in all_q:
        part = trades.loc[tr_q == q_name] if n_tr else trades
        qn = part["net"].to_numpy(dtype=np.float64)
        quarterly[str(q_name)] = {
            "trades": int(len(part)),
            "hits": int((qn > 0).sum()) if len(part) else 0,
            "net_mean": float(qn.mean()) if len(part) else None,
            "net_total": float(np.prod(1.0 + np.clip(qn, -0.99, None)) - 1.0) if len(part) else 0.0,
        }

    reasons = trades["reason"].value_counts().to_dict() if n_tr else {}
    stop_n = sum(reasons.get(k, 0) for k in ("stop", "stop_gap", "stop_after_partial"))
    take_n = sum(reasons.get(k, 0) for k in ("take", "take_after_partial"))
    ratchet_n = reasons.get("ratchet_or_trail", 0)

    return {
        "spec": asdict(spec),
        "counts": counts,
        "event_n": int(len(ev)),
        "event_mean_bp": float(ev["net"].mean() * 1e4) if len(ev) else None,
        "market_pool_mean_bp": float(val_oc.loc[valid_ev, "net"].mean() * 1e4) if valid_ev.any() else None,
        "market_random": mkt_rand,
        "candidate_pool_random": pool_rand,
        "replay": {
            "n": int(n_tr),
            "hits": hits_tr,
            "hit_rate": float(hits_tr / n_tr) if n_tr else None,
            "wilson_ci95": [m_tr["low"], m_tr["high"]] if n_tr else None,
            "gross_total": gross_pnl["total_return"],
            "net_total": pnl["total_return"],
            "net_mean_bp": float(tr_net.mean() * 1e4) if n_tr else None,
            "without_best_bp": float(np.sort(tr_net)[:-1].mean() * 1e4) if n_tr > 1 else None,
            "without_best3_bp": float(np.sort(tr_net)[:-3].mean() * 1e4) if n_tr > 3 else None,
            "profit_factor": pnl["profit_factor"],
            "rr": pnl["rr"],
            "max_drawdown": pnl["max_drawdown"],
            "worst_trade": float(tr_net.min()) if n_tr else None,
            "p05_tail": float(np.quantile(tr_net, 0.05)) if n_tr else None,
            "double_cost_total": dbl_pnl["total_return"],
            "double_cost_mean_bp": float(tr_dbl.mean() * 1e4) if n_tr else None,
            "funding_n": int(len(tr_funded)),
            "before_funding_bp": float(tr_funded["net"].mean() * 1e4) if len(tr_funded) else None,
            "after_funding_bp": float(tr_funded["after_funding_net"].mean() * 1e4) if len(tr_funded) else None,
            "med_hold_hours": float(trades["hold_hours"].median()) if n_tr else None,
            "stop_rate": float(stop_n / n_tr) if n_tr else None,
            "take_rate": float(take_n / n_tr) if n_tr else None,
            "ratchet_rate": float(ratchet_n / n_tr) if n_tr else None,
            "reasons": reasons,
            "zero_quarters": [q for q, s in quarterly.items() if s["trades"] == 0],
            "positive_quarters": sum(1 for s in quarterly.values() if s["trades"] > 0 and s["net_total"] > 0),
            "active_quarters": sum(1 for s in quarterly.values() if s["trades"] > 0),
            "quarterly": quarterly,
        },
    }


def walk_forward_infold_exit_selection(
    outcomes_by_exit: dict[str, pd.DataFrame],
    specs_by_name: dict[str, ExitSpec],
    signal_mask: pd.Series,
    *,
    pool_names: tuple[str, ...],
    folds: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select exit rule strictly on each fold's settled past training window (< val_start), replay out-of-fold.

    Uses the maximum horizon across pool_names for the training settlement purge so no exit
    candidate can ever peek at outcomes settling at or after val_start.
    """
    max_pool_h = pd.Timedelta(hours=max(specs_by_name[n].horizon_hours for n in pool_names))
    val_start = folds[0]["val_start"]
    val_end = folds[-1]["val_end"]

    chosen_records: list[dict[str, Any]] = []
    combined_parts: list[pd.DataFrame] = []

    for f in folds:
        vs, ve = f["val_start"], f["val_end"]
        best_name = pool_names[0]
        best_obj = -np.inf
        scores: dict[str, float] = {}
        for ename in pool_names:
            oc = outcomes_by_exit[ename]
            eh = pd.Timedelta(hours=specs_by_name[ename].horizon_hours)
            tr_mask = (oc.index < vs) & ((oc.index + max_pool_h) < vs)
            tr_trades, _ = smet.single_position_replay(
                oc.loc[tr_mask], signal_mask.loc[tr_mask].astype(bool), max_horizon=eh, boundary=vs
            )
            if len(tr_trades) >= 4:
                arr = tr_trades["net"].to_numpy(dtype=np.float64)
                tot = float(np.prod(1.0 + np.clip(arr, -0.99, None)) - 1.0)
                dd = pnl_stats(arr)["max_drawdown"] or 0.0
                obj = float(np.log1p(max(tot, -0.95)) + 0.5 * dd)
            else:
                obj = -1e9
            scores[ename] = obj
            if obj > best_obj:
                best_obj = obj
                best_name = ename

        chosen_records.append({"fold": int(f["fold_index"]), "chosen_exit": best_name, "train_scores": scores})
        oc_best = outcomes_by_exit[best_name]
        combined_parts.append(oc_best.loc[(oc_best.index >= vs) & (oc_best.index < ve)].copy())

    combined = pd.concat(combined_parts, verify_integrity=True)
    # Single-position chronological replay with cross-fold continuation using max_pool_h terminal purge
    trades, counts = smet.single_position_replay(
        combined, signal_mask.loc[combined.index].astype(bool), max_horizon=max_pool_h, boundary=val_end
    )
    arr = trades["net"].to_numpy(dtype=np.float64) if len(trades) else np.array([], dtype=np.float64)
    st = pnl_stats(arr) if len(trades) else pnl_stats(None)
    dbl = pnl_stats(trades["double_cost_net"].to_numpy(float)) if len(trades) else pnl_stats(None)
    funded = trades.dropna(subset=["after_funding_net"]) if len(trades) else trades
    return {
        "pool": list(pool_names),
        "val_start": val_start,
        "val_end": val_end,
        "chosen_by_fold": chosen_records,
        "counts": counts,
        "replay": {
            "n": int(len(trades)),
            "hits": int((arr > 0).sum()) if len(trades) else 0,
            "hit_rate": float((arr > 0).mean()) if len(trades) else None,
            "net_total": st["total_return"],
            "net_mean_bp": float(arr.mean() * 1e4) if len(trades) else None,
            "profit_factor": st["profit_factor"],
            "max_drawdown": st["max_drawdown"],
            "double_cost_total": dbl["total_return"],
            "after_funding_bp": float(funded["after_funding_net"].mean() * 1e4) if len(funded) else None,
        },
    }


def walk_forward_retrain_long_for_exit(
    frame_4h: pd.DataFrame,
    outcomes: pd.DataFrame,
    spec: ExitSpec,
    folds: list[dict[str, Any]],
    *,
    feature_cols: list[str] = lopt.CORE12_COLS,
    calibration: str = "forward_oof_prior",
    seeds: tuple[int, ...] = lopt.SEEDS_BAG5,
    xgb_params: dict[str, Any] = lopt.XGB_SHALLOW,
) -> dict[str, Any]:
    """Retrain F4_core12 Long model strictly under the target exit's binary outcome label & purge horizon."""
    max_h = pd.Timedelta(hours=spec.horizon_hours)
    val_start = folds[0]["val_start"]
    val_end = folds[-1]["val_end"]
    cands = frame_4h.loc[frame_4h["enter_long"].eq(1)].copy()
    cands["label_B"] = outcomes["label"].reindex(cands.index)
    cands["exec_net"] = outcomes["net"].reindex(cands.index)

    scored_blocks: list[pd.DataFrame] = []
    fold_audit: list[dict[str, Any]] = []

    for f in folds:
        vs, ve = f["val_start"], f["val_end"]
        tr_mask = (cands.index < vs) & ((cands.index + max_h) < vs) & cands["label_B"].notna()
        train_df = cands.loc[tr_mask].reset_index(drop=True)

        block = frame_4h.loc[(frame_4h["date"] >= vs) & (frame_4h["date"] < ve)].copy()
        block["fold"] = int(f["fold_index"])
        cand_mask = block["enter_long"].eq(1)
        test_cands = block.loc[cand_mask]

        p_arr = np.full(len(block), np.nan, dtype=np.float64)
        exp_arr = np.full(len(block), np.nan, dtype=np.float64)
        prior_val = float(train_df["label_B"].mean()) if len(train_df) else 0.5
        block["prior"] = prior_val

        rec: dict[str, Any] = {
            "fold": int(f["fold_index"]),
            "val_start": vs,
            "val_end": ve,
            "train_n": int(len(train_df)),
            "train_pos": int((train_df["label_B"] >= 0.5).sum()) if len(train_df) else 0,
            "val_candidates": int(cand_mask.sum()),
            "latest_train_settlement": (train_df["date"].max() + STEP + max_h) if len(train_df) else None,
        }

        if len(train_df) >= 24 and rec["train_pos"] >= 3 and (len(train_df) - rec["train_pos"]) >= 3 and not test_cands.empty:
            X_fit = train_df[feature_cols].to_numpy(dtype=np.float64)
            y_fit = (train_df["label_B"].to_numpy(dtype=np.float64) >= 0.5).astype(np.int64)
            X_te = test_cands[feature_cols].to_numpy(dtype=np.float64)

            p_oof, y_oof, oof_blks = lopt._forward_purged_oof_probs(
                train_df, feature_cols, xgb_params, seeds, purge_td=max_h
            )
            raw_te, split_idx, _ = lopt._xgb_fit_predict(X_fit, y_fit, X_te, xgb_params, seeds)
            prior_s = (float(y_fit.sum()) + 1.0) / (float(len(y_fit)) + 2.0)

            if len(y_oof) >= 8 and int(y_oof.sum()) >= 2 and int((1 - y_oof).sum()) >= 2:
                if calibration == "forward_oof_prior":
                    cal = lopt.PriorAnchoredCalibrator().fit_from_probs(p_oof, y_oof, prior=prior_s)
                else:
                    cal = _MonotonicPlattCalibrator().fit_from_probs(p_oof, y_oof)
                p_te = cal.transform_probs(raw_te)
                slope, intercept = float(cal.slope), float(cal.intercept)
            else:
                p_te = np.full(len(X_te), prior_s, dtype=np.float64)
                slope, intercept = 0.0, 0.0

            net_hist = train_df["exec_net"].to_numpy(dtype=np.float64)
            mean_w = float(net_hist[y_fit == 1].mean()) if (y_fit == 1).any() else 0.0
            mean_l = float(net_hist[y_fit == 0].mean()) if (y_fit == 0).any() else 0.0
            exp_te = p_te * mean_w + (1.0 - p_te) * mean_l

            p_arr[cand_mask.to_numpy(bool)] = p_te
            exp_arr[cand_mask.to_numpy(bool)] = exp_te
            rec.update(
                {
                    "status": "trained",
                    "cal_slope": slope,
                    "cal_intercept": intercept,
                    "oof_n": int(len(y_oof)),
                    "oof_blocks": oof_blks,
                    "total_splits": int(sum(split_idx.values())),
                }
            )
        else:
            rec["status"] = "insufficient"

        block["p_B"] = p_arr
        block["exp_B"] = exp_arr
        scored_blocks.append(block)
        fold_audit.append(rec)

    scored = pd.concat(scored_blocks, verify_integrity=True)
    # Prediction diagnostics on settled candidates
    val_oc = outcomes.loc[scored.index]
    valid_p = scored["enter_long"].eq(1) & scored["p_B"].notna() & val_oc["label"].notna() & ((scored.index + max_h) <= val_end)
    sub = scored.loc[valid_p]
    y = val_oc.loc[valid_p, "label"].to_numpy(dtype=np.float64)
    p = np.clip(sub["p_B"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pr = np.clip(sub["prior"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)

    auc_by_fold = {}
    for fid, part in sub.groupby("fold"):
        pf = part["p_B"].to_numpy(dtype=np.float64)
        yf = val_oc.loc[part.index, "label"].to_numpy(dtype=np.float64)
        w, m = pf[yf >= 0.5], pf[yf < 0.5]
        if len(w) and len(m):
            auc_by_fold[int(fid)] = float((np.sign(w[:, None] - m).mean() + 1.0) / 2.0)

    pred_diag = {
        "n": int(len(sub)),
        "brier": compute_brier(y, p),
        "brier_prior": compute_brier(y, pr),
        "delta_brier_vs_prior": float(np.mean((p - y) ** 2 - (pr - y) ** 2)) if len(sub) else None,
        "delta_brier_ci95": paired_interval((p - y) ** 2 - (pr - y) ** 2, quarters(sub.index))
        if len(set(quarters(sub.index))) >= 2
        else None,
        "mean_fold_auc": float(np.mean(list(auc_by_fold.values()))) if auc_by_fold else None,
        "auc_by_fold": auc_by_fold,
    }

    pool_deep = scored["enter_long"].eq(1)
    tiers_out = {}
    for tier_name, cond in (
        ("B50", scored["p_B"].ge(0.50)),
        ("B55", scored["p_B"].ge(0.55)),
        ("B60", scored["p_B"].ge(0.60)),
        ("E_gt_0", scored["exp_B"].gt(0.0)),
    ):
        mask = first_qualified(scored, "B", cond)
        tiers_out[tier_name] = summarize_exit_replay(
            outcomes,
            mask.reindex(outcomes.index, fill_value=False),
            spec=spec,
            timeframe="4h",
            val_start=val_start,
            val_end=val_end,
            pool_mask=pool_deep.reindex(outcomes.index, fill_value=False),
            compute_random=True,
        )

    return {
        "spec": asdict(spec),
        "calibration": calibration,
        "seeds": list(seeds),
        "prediction": pred_diag,
        "tiers": tiers_out,
        "folds": fold_audit,
        "scored": scored,
    }


def walk_forward_retrain_short_compact(
    table: pd.DataFrame,
    outcomes: pd.DataFrame,
    event_col: str,
    spec: ExitSpec,
    timeframe: str,
    folds: list[dict[str, Any]],
    *,
    feature_cols: list[str] = SHORT_CORE12_COLS,
    seeds: tuple[int, ...] = sstudy.S_MODEL_SEEDS,
) -> dict[str, Any]:
    """Retrain compact 12-feature MACD+KDJ Short S model strictly under target exit label & purge."""
    max_h = pd.Timedelta(hours=spec.horizon_hours)
    val_start = folds[0]["val_start"]
    val_end = folds[-1]["val_end"]
    xgb_params = dict(sstudy.S_XGB_PARAMS)
    p_grid = (0.45, 0.50, 0.55, 0.60)
    reg_grid = (0.0, 0.0015, 0.0030)

    ev_all = table[event_col].astype(bool)
    finite_all = np.isfinite(table[feature_cols].to_numpy(dtype=np.float64)).all(axis=1)
    scored_parts: list[pd.DataFrame] = []
    fold_audit: list[dict[str, Any]] = []

    for f in folds:
        vs, ve = f["val_start"], f["val_end"]
        tr_mask = (
            ev_all
            & finite_all
            & (table.index < vs)
            & ((table.index + max_h) < vs)
            & outcomes["label"].notna()
        )
        train_df = table.loc[tr_mask, feature_cols].join(
            outcomes.loc[tr_mask, ["label", "net", "end"]].rename(columns={"label": "label_S"})
        )

        val_slice = table.loc[(table.index >= vs) & (table.index < ve)]
        val_ev = (
            val_slice[event_col].astype(bool)
            & np.isfinite(val_slice[feature_cols].to_numpy(dtype=np.float64)).all(axis=1)
        )
        test_df = val_slice.loc[val_ev, feature_cols]

        p_arr = np.full(len(val_slice), np.nan, dtype=np.float64)
        r_arr = np.full(len(val_slice), np.nan, dtype=np.float64)
        pr_arr = np.full(len(val_slice), np.nan, dtype=np.float64)
        sig_p_in = np.zeros(len(val_slice), dtype=bool)
        sig_p50 = np.zeros(len(val_slice), dtype=bool)
        sig_r_in = np.zeros(len(val_slice), dtype=bool)

        rec: dict[str, Any] = {
            "fold": int(f["fold_index"]),
            "val_start": vs,
            "val_end": ve,
            "train_n": int(len(train_df)),
            "train_pos": int((train_df["label_S"] >= 0.5).sum()) if len(train_df) else 0,
            "val_candidates": int(val_ev.sum()),
            "status": "insufficient",
        }

        if len(train_df) >= 24 and rec["train_pos"] >= 4 and (len(train_df) - rec["train_pos"]) >= 4 and not test_df.empty:
            oof_df, oof_blks = sstudy._forward_oof_short(
                train_df, feature_cols, xgb_params, purge_td=max_h, seeds=seeds
            )
            X_fit = train_df[feature_cols].to_numpy(dtype=np.float64)
            y_bin = (train_df["label_S"].to_numpy(dtype=np.float64) >= 0.5).astype(np.int64)
            y_net = train_df["net"].to_numpy(dtype=np.float64)
            X_te = test_df[feature_cols].to_numpy(dtype=np.float64)

            raw_te, _, _ = lopt._xgb_fit_predict(X_fit, y_bin, X_te, xgb_params, seeds)
            reg_te = sstudy._xgb_reg_fit_predict(X_fit, y_net, X_te, xgb_params, seeds)
            prior = (float(y_bin.sum()) + 1.0) / (float(len(y_bin)) + 2.0)

            if len(oof_df) >= 10 and int(oof_df["y_bin"].sum()) >= 2 and int((1 - oof_df["y_bin"]).sum()) >= 2:
                cal = lopt.PriorAnchoredCalibrator().fit_from_probs(
                    oof_df["raw_p"].to_numpy(float), oof_df["y_bin"].to_numpy(int), prior=prior
                )
                p_te = cal.transform_probs(raw_te)
                p_oof_cal = pd.Series(cal.transform_probs(oof_df["raw_p"].to_numpy(float)), index=oof_df.index)
                oof_oc = outcomes.loc[oof_df.index]
                p_th, _ = sstudy._select_inner_threshold(p_oof_cal, oof_oc, max_horizon=max_h, boundary=vs, candidates=p_grid)
                r_th, _ = sstudy._select_inner_threshold(oof_df["pred_net"], oof_oc, max_horizon=max_h, boundary=vs, candidates=reg_grid)
            else:
                p_te = np.full(len(X_te), prior, dtype=np.float64)
                p_th, r_th = 0.50, 0.0

            pos = val_ev.to_numpy(bool)
            p_arr[pos] = p_te
            r_arr[pos] = reg_te
            pr_arr[pos] = prior
            sig_p_in[pos] = p_te >= p_th
            sig_p50[pos] = p_te >= 0.50
            sig_r_in[pos] = reg_te >= r_th
            rec.update(
                {
                    "status": "trained",
                    "latest_train_settlement": train_df.index.max() + max_h,
                    "oof_n": int(len(oof_df)),
                    "oof_blocks": oof_blks,
                    "chosen_p_th": float(p_th),
                    "chosen_r_th": float(r_th),
                }
            )

        scored_parts.append(
            pd.DataFrame(
                {
                    "fold": int(f["fold_index"]),
                    "event": val_ev.to_numpy(bool),
                    "p_S": p_arr,
                    "reg_S": r_arr,
                    "prior_S": pr_arr,
                    "sig_p_in": sig_p_in,
                    "sig_p50": sig_p50,
                    "sig_r_in": sig_r_in,
                },
                index=val_slice.index,
            )
        )
        fold_audit.append(rec)

    scored = pd.concat(scored_parts, verify_integrity=True)
    val_oc = outcomes.loc[scored.index]
    valid_p = scored["event"] & scored["p_S"].notna() & val_oc["label"].notna() & ((scored.index + max_h) <= val_end)
    sub = scored.loc[valid_p]
    pred_diag: dict[str, Any] = {"n": int(len(sub))}
    if len(sub):
        y = val_oc.loc[valid_p, "label"].to_numpy(dtype=np.float64)
        p = np.clip(sub["p_S"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
        pr = np.clip(sub["prior_S"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
        r_act = val_oc.loc[valid_p, "net"].to_numpy(dtype=np.float64)
        auc_f = {}
        for fid, part in sub.groupby("fold"):
            pf = part["p_S"].to_numpy(dtype=np.float64)
            yf = val_oc.loc[part.index, "label"].to_numpy(dtype=np.float64)
            w, m = pf[yf >= 0.5], pf[yf < 0.5]
            if len(w) and len(m):
                auc_f[int(fid)] = float((np.sign(w[:, None] - m).mean() + 1.0) / 2.0)
        pred_diag.update(
            {
                "brier": compute_brier(y, p),
                "brier_prior": compute_brier(y, pr),
                "mean_fold_auc": float(np.mean(list(auc_f.values()))) if auc_f else None,
                "p_rank_ic": float(pd.Series(p).corr(pd.Series(r_act), method="spearman")) if np.std(p) > 1e-12 else None,
                "reg_rank_ic": float(pd.Series(sub["reg_S"].to_numpy(float)).corr(pd.Series(r_act), method="spearman"))
                if np.std(sub["reg_S"]) > 1e-12
                else None,
            }
        )

    replays = {}
    for key, col in (("unfiltered", "event"), ("p_inner", "sig_p_in"), ("p_ge_050", "sig_p50"), ("reg_inner", "sig_r_in")):
        replays[key] = summarize_exit_replay(
            outcomes,
            scored[col].reindex(outcomes.index, fill_value=False),
            spec=spec,
            timeframe=timeframe,
            val_start=val_start,
            val_end=val_end,
            pool_mask=ev_all,
            compute_random=(key != "unfiltered"),
        )
    return {"spec": asdict(spec), "event_col": event_col, "timeframe": timeframe, "prediction": pred_diag, "replays": replays, "folds": fold_audit}
