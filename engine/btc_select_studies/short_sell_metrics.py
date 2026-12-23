"""Short-side execution accounting, stop-loss/timeout simulator, and matched random controls.

Conventions:
- Signal confirms strictly at native bar UTC close (`decision_ts`).
- Entry occurs at the next executable 15m bar open (`raw_15m.date == decision_ts`).
- Stop-loss width uses causal completed 4h ATR14 available at `decision_ts`.
- Conservative gap-through-stop rule: if 15m bar open >= stop_price, exit at open (worse for short).
- Intrabar stop hit: if 15m bar high >= stop_price, exit at stop_price.
- Timeout exit: close of the last 15m bar in the holding horizon (`decision_ts + H`).
- Cost: 0.05% fee + 0.02% adverse slippage = 0.07% per side (0.14% round-trip open+close).
- Funding sign for shorts: positive funding rate is RECEIVED by shorts (`net + funding_cum`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from btc_select.ml.signals import metric, pnl_stats
from btc_select.runtime.candles import STEP

from .trend_state.data import BAR
from .trend_state.replay import COST, paired_interval, quarters, shuffled_paths

SL_GRID: tuple[float | None, ...] = (None, 1.0, 1.5, 2.0, 2.5)
HORIZON_GRID: tuple[int, ...] = (24, 72)
SEED = 42
EVENT_DRAWS = 2000
REPLAY_DRAWS = 256


def simulate_short_outcomes(
    raw_15m: pd.DataFrame,
    decisions: pd.DatetimeIndex,
    atr_4h: np.ndarray,
    *,
    sl_atr: float | None,
    horizon_hours: int,
    funding_4h: pd.Series | None = None,
    cost_per_side: float = COST,
) -> pd.DataFrame:
    """Vectorized/fast exact 15m execution ledger for short entries at each decision timestamp."""
    dates = pd.DatetimeIndex(raw_15m["date"])
    if len(dates) < 2 or not dates.is_monotonic_increasing or not (dates[1:] - dates[:-1] == STEP).all():
        raise ValueError("Missing or unordered 15m execution bars")

    n_bars = len(raw_15m)
    count = int(horizon_hours * 4)
    if count <= 0:
        raise ValueError("horizon_hours must be positive")

    o = raw_15m["open"].to_numpy(dtype=np.float64)
    h = raw_15m["high"].to_numpy(dtype=np.float64)
    c = raw_15m["close"].to_numpy(dtype=np.float64)
    start_idx = dates.get_indexer(decisions)

    n_dec = len(decisions)
    entry_arr = np.full(n_dec, np.nan, dtype=np.float64)
    exit_arr = np.full(n_dec, np.nan, dtype=np.float64)
    stop_price_arr = np.full(n_dec, np.nan, dtype=np.float64)
    gross_arr = np.full(n_dec, np.nan, dtype=np.float64)
    net_arr = np.full(n_dec, np.nan, dtype=np.float64)
    dbl_arr = np.full(n_dec, np.nan, dtype=np.float64)
    label_arr = np.full(n_dec, np.nan, dtype=np.float64)
    hold_h_arr = np.full(n_dec, np.nan, dtype=np.float64)
    end_idx_arr = np.full(n_dec, -1, dtype=np.int64)
    reasons: list[str] = ["unsettled"] * n_dec

    atr_vals = np.asarray(atr_4h, dtype=np.float64)
    if len(atr_vals) != n_dec:
        raise ValueError("atr_4h length mismatch")

    for k in range(n_dec):
        i = int(start_idx[k])
        atr = float(atr_vals[k])
        if i < 0 or i + count > n_bars or not np.isfinite(atr) or atr <= 0.0:
            continue
        entry = o[i]
        if not np.isfinite(entry) or entry <= 0.0:
            continue
        last = i + count - 1
        entry_arr[k] = entry

        if sl_atr is not None:
            stop_px = entry + float(sl_atr) * atr
            stop_price_arr[k] = stop_px
            o_win = o[i : last + 1]
            h_win = h[i : last + 1]
            hits = np.flatnonzero((o_win >= stop_px) | (h_win >= stop_px))
            if len(hits):
                j = i + int(hits[0])
                if o[j] >= stop_px:
                    exit_px = o[j]
                    reason = "stop_gap"
                else:
                    exit_px = stop_px
                    reason = "stop"
                exit_bar = j
            else:
                exit_px = c[last]
                reason = "timeout"
                exit_bar = last
        else:
            exit_px = c[last]
            reason = "timeout"
            exit_bar = last

        gross = (entry - exit_px) / entry
        net = gross - 2.0 * cost_per_side
        dbl = gross - 4.0 * cost_per_side

        exit_arr[k] = exit_px
        gross_arr[k] = gross
        net_arr[k] = net
        dbl_arr[k] = dbl
        label_arr[k] = 1.0 if net > 0.0 else 0.0
        end_idx_arr[k] = exit_bar
        hold_h_arr[k] = float(exit_bar - i + 1) * 0.25
        reasons[k] = reason

    end_times = pd.Series(pd.NaT, index=decisions, dtype="datetime64[ns, UTC]")
    valid_end = end_idx_arr >= 0
    if valid_end.any():
        end_times.iloc[valid_end] = dates[end_idx_arr[valid_end]] + STEP

    out = pd.DataFrame(
        {
            "entry": entry_arr,
            "stop_price": stop_price_arr,
            "exit": exit_arr,
            "end": end_times.to_numpy(),
            "reason": reasons,
            "hold_hours": hold_h_arr,
            "gross": gross_arr,
            "net": net_arr,
            "double_cost_net": dbl_arr,
            "label_S": label_arr,
            "funding": np.nan,
            "after_funding_net": np.nan,
        },
        index=decisions,
    )

    if funding_4h is not None and not funding_4h.empty:
        # funding_4h is indexed at the START of each 4h interval; settlement occurs at interval END.
        # For a SHORT position, positive funding is RECEIVED by the short (+funding_cum).
        cumulative = funding_4h.cumsum()
        cumulative.index = cumulative.index + BAR
        valid_f = (
            out["net"].notna()
            & (out.index >= funding_4h.index[0])
            & (out["end"] <= cumulative.index[-1])
        )
        if valid_f.any():
            sub = out.loc[valid_f]
            paid_end = cumulative.reindex(pd.DatetimeIndex(sub["end"]), method="ffill", fill_value=0.0).to_numpy()
            paid_start = cumulative.reindex(sub.index, method="ffill", fill_value=0.0).to_numpy()
            cum_rate = paid_end - paid_start
            out.loc[valid_f, "funding"] = cum_rate
            out.loc[valid_f, "after_funding_net"] = sub["net"].to_numpy() + cum_rate

    return out


def single_position_replay(
    outcomes: pd.DataFrame,
    signal_mask: pd.Series,
    *,
    max_horizon: pd.Timedelta,
    boundary: pd.Timestamp,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Chronological single-position non-overlapping replay with cross-fold continuation.

    - Starts FLAT.
    - Signals whose potential max horizon (`decision_ts + max_horizon`) exceeds `boundary`
      are excluded as `terminal_purged` (never evaluated past the research boundary).
    - While holding a short, overlapping signals are skipped (`skipped_overlap`).
    - After exit (stop-loss or timeout) at `exit_ts`, a new signal confirmed at `t >= exit_ts`
      may enter at `open[t]` (no same-bar re-entry during the bar that triggered stop-loss).
    """
    if not outcomes.index.equals(signal_mask.index):
        raise ValueError("Misaligned outcomes and signal_mask")
    if not outcomes.index.is_monotonic_increasing or outcomes.index.has_duplicates:
        raise ValueError("Outcomes index must be strictly ordered and unique")

    sig_idx = outcomes.index[signal_mask.to_numpy(bool)]
    terminal_mask = (sig_idx + max_horizon) > boundary
    terminal_purged = int(terminal_mask.sum())
    eligible_idx = sig_idx[~terminal_mask]

    keep: list[pd.Timestamp] = []
    skipped_overlap = 0
    unsettled_skipped = 0
    free_ts: pd.Timestamp | None = None

    for ts in eligible_idx:
        row = outcomes.loc[ts]
        if pd.isna(row["net"]) or pd.isna(row["end"]):
            unsettled_skipped += 1
            continue
        if free_ts is None or ts >= free_ts:
            keep.append(ts)
            free_ts = pd.Timestamp(row["end"])
        else:
            skipped_overlap += 1

    trades = outcomes.loc[keep].copy()
    counts = {
        "total_signals": int(len(sig_idx)),
        "terminal_purged": terminal_purged,
        "unsettled_skipped": unsettled_skipped,
        "skipped_overlap": skipped_overlap,
        "executed_trades": int(len(trades)),
    }
    return trades, counts


def matched_event_baseline(
    chosen_net: pd.Series,
    pool_net: pd.Series,
    *,
    timeframe: str,
    draws: int = EVENT_DRAWS,
    seed: int = SEED,
) -> dict[str, Any] | None:
    """Matched-quarter (and UTC time-of-day bucket) random event baseline under identical SL/H/cost."""
    if chosen_net.empty:
        return None
    if not chosen_net.index.isin(pool_net.index).all():
        raise ValueError("Chosen events must belong to the same-timeframe pool")
    if chosen_net.index.equals(pool_net.index):
        return {
            "expected_bp": float(pool_net.mean() * 1e4),
            "excess_bp": 0.0,
            "random_range95_bp": [0.0, 0.0],
            "quarter_ci95_bp": None,
        }

    rng = np.random.default_rng(seed)
    q = pd.Series(quarters(pool_net.index), index=pool_net.index)
    if timeframe in ("4h", "1h"):
        keys = q + "-" + pool_net.index.strftime("%H")
    else:
        # 15m: match quarter + UTC 4h session block so diurnal liquidity/volatility is preserved
        keys = q + "-" + (pool_net.index.hour // 4).astype(str)

    ref = pool_net.groupby(keys).transform("mean").loc[chosen_net.index]
    delta_bp = (chosen_net - ref) * 1e4

    sim = np.zeros(draws, dtype=np.float64)
    for key, grp in chosen_net.groupby(keys.loc[chosen_net.index]):
        vals = pool_net.loc[keys.eq(key)].to_numpy(dtype=np.float64)
        n_pick = len(grp)
        if n_pick >= len(vals):
            sim += float(vals.sum())
        else:
            idx = np.argpartition(rng.random((draws, len(vals))), n_pick - 1, axis=1)[:, :n_pick]
            sim += vals[idx].sum(axis=1)

    sim_mean_bp = (chosen_net.mean() - sim / float(len(chosen_net))) * 1e4
    cq = quarters(chosen_net.index)
    return {
        "expected_bp": float(ref.mean() * 1e4),
        "excess_bp": float(delta_bp.mean()),
        "random_range95_bp": np.quantile(sim_mean_bp, [0.025, 0.975]).tolist(),
        "quarter_ci95_bp": paired_interval(delta_bp, cq, seed=seed) if len(set(cq)) >= 2 else None,
    }


def matched_replay_random(
    trades: pd.DataFrame,
    pool_outcomes: pd.DataFrame,
    raw_15m: pd.DataFrame,
    val_start: pd.Timestamp,
    val_end: pd.Timestamp,
    *,
    draws: int = REPLAY_DRAWS,
    seed: int = SEED,
) -> dict[str, Any] | None:
    """Two replay-level matched random controls:

    R1 (Matched-Frequency Same-SL Random Entries):
        Per calendar quarter, draw the exact same number of non-overlapping short trades from
        the same-timeframe pool under the identical (SL, H, cost) execution ledger.
    R2 (E6 Exact Exposure/Duration/Turnover Shuffled Path on 15m grid):
        Convert actual trades into a 15m short-state path s ∈ {0, -1} and shuffle interior
        run lengths within each calendar quarter, preserving exact quarterly exposure, turnover,
        and holding duration distribution.
    """
    if trades.empty:
        return None

    rng = np.random.default_rng(seed)
    valid_pool = pool_outcomes.loc[
        pool_outcomes["net"].notna()
        & (pool_outcomes.index >= val_start)
        & (pool_outcomes["end"] <= val_end)
    ]
    if valid_pool.empty:
        return None

    # --- R1: Unbiased chronological single-position random entries under identical SL/H/cost ---
    # Use a causal Bernoulli hazard while FLAT calibrated to each quarter's actual entry rate
    # K_q / F_q (trades per FLAT bar). Decisions never inspect trade duration/exit before entry,
    # eliminating the duration-packing bias that over-samples short stop-loss trades.
    t_quarters = quarters(trades.index)
    p_quarters = quarters(valid_pool.index)
    q_counts = pd.Series(t_quarters).value_counts().to_dict()

    pool_by_q: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    for q_name, target_n in q_counts.items():
        sub = valid_pool.loc[p_quarters == q_name]
        starts_ns = sub.index.asi8
        ends_ns = pd.DatetimeIndex(sub["end"]).asi8
        nets = sub["net"].to_numpy(dtype=np.float64)
        # Count how many pool bars were occupied by actual trades in this quarter.
        q_tr = trades.loc[t_quarters == q_name]
        busy = np.zeros(len(starts_ns), dtype=bool)
        for ts, end_ts in zip(q_tr.index, pd.DatetimeIndex(q_tr["end"]), strict=True):
            lo = int(np.searchsorted(starts_ns, ts.value, side="left"))
            hi = int(np.searchsorted(starts_ns, end_ts.value, side="left"))
            busy[lo:hi] = True
        flat_bars = max(int((~busy).sum()), 1)
        hazard = float(np.clip(target_n / flat_bars, 1e-6, 1.0))
        pool_by_q[q_name] = (starts_ns, ends_ns, nets, hazard)

    r1_totals = np.zeros(draws, dtype=np.float64)
    r1_means = np.zeros(draws, dtype=np.float64)
    q_rand_means: dict[str, list[float]] = {q_name: [] for q_name in q_counts}

    for d in range(draws):
        chosen_nets: list[float] = []
        for q_name in q_counts:
            starts_ns, ends_ns, nets, hazard = pool_by_q[q_name]
            m = len(nets)
            if m == 0:
                continue
            q_nets: list[float] = []
            pos = 0
            while pos < m:
                skip = int(rng.geometric(hazard)) - 1
                pos += skip
                if pos >= m:
                    break
                q_nets.append(float(nets[pos]))
                end_t = int(ends_ns[pos])
                pos = int(np.searchsorted(starts_ns, end_t, side="left"))
            if q_nets:
                q_rand_means[q_name].append(float(np.mean(q_nets)))
                chosen_nets.extend(q_nets)
        if chosen_nets:
            arr = np.asarray(chosen_nets, dtype=np.float64)
            r1_totals[d] = float(np.prod(1.0 + np.clip(arr, -0.99, None)) - 1.0)
            r1_means[d] = float(arr.mean())

    actual_total = float(np.prod(1.0 + np.clip(trades["net"].to_numpy(float), -0.99, None)) - 1.0)
    actual_mean = float(trades["net"].mean())
    q_excess_vec = []
    q_labels = []
    for _ts, net_val, q_name in zip(trades.index, trades["net"].to_numpy(float), t_quarters, strict=True):
        ref_q = float(np.mean(q_rand_means[q_name])) if q_rand_means[q_name] else 0.0
        q_excess_vec.append((net_val - ref_q) * 1e4)
        q_labels.append(q_name)

    r1_summary = {
        "draws": draws,
        "random_total_mean": float(r1_totals.mean()),
        "random_total_range95": np.quantile(r1_totals, [0.025, 0.975]).tolist(),
        "excess_total": float(actual_total - r1_totals.mean()),
        "random_trade_mean_bp": float(r1_means.mean() * 1e4),
        "excess_trade_mean_bp": float((actual_mean - r1_means.mean()) * 1e4),
        "excess_trade_range95_bp": np.quantile((actual_mean - r1_means) * 1e4, [0.025, 0.975]).tolist(),
        "quarter_ci95_bp": paired_interval(q_excess_vec, np.asarray(q_labels), seed=seed)
        if len(set(q_labels)) >= 2
        else None,
    }

    # --- R2: E6 exact exposure / duration / turnover shuffled 15m short state path ---
    sub_15m = raw_15m.loc[(raw_15m["date"] >= val_start) & (raw_15m["date"] <= val_end)].reset_index(drop=True)
    if len(sub_15m) < 2:
        return {"r1_same_sl_random": r1_summary, "r2_e6_shuffled_15m": None}

    grid_dates = pd.DatetimeIndex(sub_15m["date"].iloc[:-1])
    opens = sub_15m["open"].to_numpy(dtype=np.float64)
    step_mkt = opens[1:] / opens[:-1] - 1.0
    state_15m = np.zeros(len(grid_dates), dtype=np.int8)
    for ts, end_ts in zip(trades.index, pd.DatetimeIndex(trades["end"]), strict=True):
        lo = grid_dates.searchsorted(ts, side="left")
        hi = grid_dates.searchsorted(end_ts, side="left")
        state_15m[lo:hi] = -1

    groups_15m = quarters(grid_dates)
    shuf = shuffled_paths(state_15m, groups_15m, draws, seed)
    # Exact step-level turnover (each open or close costs 1 * COST).
    orig_units = np.abs(np.diff(state_15m, prepend=0))
    orig_units[-1] += abs(int(state_15m[-1]))
    orig_net = state_15m * step_mkt - COST * orig_units

    shuf_units = np.abs(np.diff(shuf, axis=-1, prepend=0))
    shuf_units[:, -1] += np.abs(shuf[:, -1])
    shuf_net = shuf * step_mkt - COST * shuf_units

    orig_tot = float(np.prod(1.0 + orig_net) - 1.0)
    shuf_tots = np.prod(1.0 + shuf_net, axis=1) - 1.0
    delta_step = (orig_net - shuf_net).mean(axis=0) * 1e4

    r2_summary = {
        "draws": draws,
        "changed_fraction": float(np.mean(shuf != state_15m)),
        "path_total_net": orig_tot,
        "random_total_mean": float(shuf_tots.mean()),
        "random_total_range95": np.quantile(shuf_tots, [0.025, 0.975]).tolist(),
        "excess_total": float(orig_tot - shuf_tots.mean()),
        "mean_step_excess_bp": float(delta_step.mean()),
        "quarter_ci95_bp": paired_interval(delta_step, groups_15m, seed=seed)
        if len(set(groups_15m)) >= 2
        else None,
    }
    return {"r1_same_sl_random": r1_summary, "r2_e6_shuffled_15m": r2_summary}


def summarize_short_candidate(
    outcomes: pd.DataFrame,
    signal_mask: pd.Series,
    raw_15m: pd.DataFrame,
    *,
    timeframe: str,
    horizon_hours: int,
    val_start: pd.Timestamp,
    val_end: pd.Timestamp,
    fold_bounds: list[tuple[int, pd.Timestamp, pd.Timestamp]],
    compute_random: bool = True,
) -> dict[str, Any]:
    """Comprehensive event-level AND single-position executable metrics for one short candidate."""
    max_h = pd.Timedelta(hours=horizon_hours)
    in_val = (outcomes.index >= val_start) & (outcomes.index < val_end)
    val_outcomes = outcomes.loc[in_val]
    val_mask = signal_mask.loc[in_val]

    # 1. Event-level settled signals (overlapping allowed; NEVER compounded into account total)
    settled_mask = val_mask & val_outcomes["net"].notna() & ((val_outcomes.index + max_h) <= val_end)
    ev = val_outcomes.loc[settled_mask]
    n_ev = int(len(ev))
    hits_ev = int(ev["label_S"].sum()) if n_ev else 0
    m_ev = metric(hits_ev, n_ev, 50)
    ev_net = ev["net"].to_numpy(dtype=np.float64)
    ev_funded = ev.dropna(subset=["after_funding_net"])

    ev_random = None
    if compute_random and n_ev > 0:
        pool_valid = val_outcomes.loc[
            val_outcomes["net"].notna() & ((val_outcomes.index + max_h) <= val_end),
            "net",
        ]
        ev_random = matched_event_baseline(ev["net"], pool_valid, timeframe=timeframe)

    # 2. Single-position non-overlapping executable replay
    trades, counts = single_position_replay(val_outcomes, val_mask, max_horizon=max_h, boundary=val_end)
    n_tr = int(len(trades))
    hits_tr = int(trades["label_S"].sum()) if n_tr else 0
    m_tr = metric(hits_tr, n_tr, 50)
    tr_net = trades["net"].to_numpy(dtype=np.float64)
    tr_gross = trades["gross"].to_numpy(dtype=np.float64)
    tr_dbl = trades["double_cost_net"].to_numpy(dtype=np.float64)
    tr_funded = trades.dropna(subset=["after_funding_net"])
    tr_pnl = pnl_stats(tr_net) if n_tr else pnl_stats(None)
    tr_gross_pnl = pnl_stats(tr_gross) if n_tr else pnl_stats(None)
    tr_dbl_pnl = pnl_stats(tr_dbl) if n_tr else pnl_stats(None)

    stop_mask = trades["reason"].isin(["stop", "stop_gap"]) if n_tr else pd.Series(dtype=bool)
    gap_mask = trades["reason"].eq("stop_gap") if n_tr else pd.Series(dtype=bool)

    total_val_hours = (val_end - val_start).total_seconds() / 3600.0
    held_hours = float(trades["hold_hours"].sum()) if n_tr else 0.0

    # Cross-fold continuation count
    cross_fold = 0
    per_fold: list[dict[str, Any]] = []
    for fid, fs, fe in fold_bounds:
        f_tr = trades.loc[(trades.index >= fs) & (trades.index < fe)]
        f_ev = ev.loc[(ev.index >= fs) & (ev.index < fe)]
        if not f_tr.empty:
            cross_fold += int((pd.DatetimeIndex(f_tr["end"]) > fe).sum())
        f_net = f_tr["net"].to_numpy(dtype=np.float64)
        per_fold.append(
            {
                "fold": int(fid),
                "event_n": int(len(f_ev)),
                "event_mean": float(f_ev["net"].mean()) if len(f_ev) else None,
                "trade_n": int(len(f_tr)),
                "trade_hits": int(f_tr["label_S"].sum()) if len(f_tr) else 0,
                "trade_hit_rate": float(f_tr["label_S"].mean()) if len(f_tr) else None,
                "trade_net_mean": float(f_net.mean()) if len(f_tr) else None,
                "trade_net_total": float(np.prod(1.0 + np.clip(f_net, -0.99, None)) - 1.0) if len(f_tr) else 0.0,
                "stop_rate": float(f_tr["reason"].isin(["stop", "stop_gap"]).mean()) if len(f_tr) else None,
            }
        )

    # Calendar quarterly summary
    all_q = np.unique(quarters(val_outcomes.index))
    tr_q = quarters(trades.index) if n_tr else np.array([], dtype=str)
    sig_q = quarters(val_outcomes.index[val_mask.to_numpy(bool)])
    quarterly: dict[str, dict[str, Any]] = {}
    for q_name in all_q:
        part = trades.loc[tr_q == q_name] if n_tr else trades
        q_net = part["net"].to_numpy(dtype=np.float64)
        quarterly[str(q_name)] = {
            "signals": int((sig_q == q_name).sum()),
            "trades": int(len(part)),
            "hits": int(part["label_S"].sum()) if len(part) else 0,
            "net_mean": float(q_net.mean()) if len(part) else None,
            "net_total": float(np.prod(1.0 + np.clip(q_net, -0.99, None)) - 1.0) if len(part) else 0.0,
        }

    replay_random = None
    if compute_random and n_tr > 0:
        replay_random = matched_replay_random(
            trades, val_outcomes, raw_15m, val_start, val_end
        )

    without_best3 = (
        float(np.sort(tr_net)[:-3].mean()) if n_tr > 3 else None
    )

    return {
        "counts": counts,
        "event_level": {
            "n": n_ev,
            "hits": hits_ev,
            "hit_rate": float(hits_ev / n_ev) if n_ev else None,
            "wilson_ci95": [m_ev["low"], m_ev["high"]] if n_ev else None,
            "stop_rate": float(ev["reason"].isin(["stop", "stop_gap"]).mean()) if n_ev else None,
            "timeout_rate": float(ev["reason"].eq("timeout").mean()) if n_ev else None,
            "gross_mean": float(ev["gross"].mean()) if n_ev else None,
            "net_mean": float(ev_net.mean()) if n_ev else None,
            "double_cost_mean": float(ev["double_cost_net"].mean()) if n_ev else None,
            "funding_n": int(len(ev_funded)),
            "before_funding_mean": float(ev_funded["net"].mean()) if len(ev_funded) else None,
            "after_funding_mean": float(ev_funded["after_funding_net"].mean()) if len(ev_funded) else None,
            "matched_random": ev_random,
        },
        "replay": {
            "n": n_tr,
            "hits": hits_tr,
            "hit_rate": float(hits_tr / n_tr) if n_tr else None,
            "wilson_ci95": [m_tr["low"], m_tr["high"]] if n_tr else None,
            "stop_rate": float(stop_mask.mean()) if n_tr else None,
            "stop_gap_rate": float(gap_mask.mean()) if n_tr else None,
            "timeout_rate": float(trades["reason"].eq("timeout").mean()) if n_tr else None,
            "mean_hold_hours": float(trades["hold_hours"].mean()) if n_tr else None,
            "median_hold_hours": float(trades["hold_hours"].median()) if n_tr else None,
            "exposure_fraction": float(held_hours / total_val_hours) if total_val_hours > 0 else 0.0,
            "cross_fold_trades": int(cross_fold),
            "gross_total": tr_gross_pnl["total_return"],
            "gross_mean": tr_gross_pnl["avg_return"],
            "net_total": tr_pnl["total_return"],
            "net_mean": tr_pnl["avg_return"],
            "profit_factor": tr_pnl["profit_factor"],
            "rr": tr_pnl["rr"],
            "max_drawdown": tr_pnl["max_drawdown"],
            "worst_trade": float(tr_net.min()) if n_tr else None,
            "p05_tail_loss": float(np.quantile(tr_net, 0.05)) if n_tr else None,
            "without_best3_mean": without_best3,
            "double_cost_total": tr_dbl_pnl["total_return"],
            "double_cost_mean": tr_dbl_pnl["avg_return"],
            "funding_n": int(len(tr_funded)),
            "before_funding_mean": float(tr_funded["net"].mean()) if len(tr_funded) else None,
            "after_funding_mean": float(tr_funded["after_funding_net"].mean()) if len(tr_funded) else None,
            "zero_alert_quarters": [q for q, s in quarterly.items() if s["trades"] == 0],
            "positive_quarters": sum(1 for s in quarterly.values() if s["trades"] > 0 and s["net_total"] > 0),
            "active_quarters": sum(1 for s in quarterly.values() if s["trades"] > 0),
            "total_quarters": len(quarterly),
            "quarterly": quarterly,
            "per_fold": per_fold,
            "matched_random": replay_random,
        },
    }
