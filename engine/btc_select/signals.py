"""Outcome labels, PnL metrics, direction gates, and alert-level evaluation shared by replay and live use."""

from __future__ import annotations

from math import sqrt
from typing import Any

import numpy as np
import pandas as pd

from .candles import STEP

TIERS = (50, 55, 60, 65, 70, 75, 80)
DIRECTIONS = {"B": "down", "S": "up"}

LABEL_VERSION = "six-4h-from-signal-v1"
WAVE_LABEL_VERSION = "atr-tp25-sl20-72h-v1"
ROUND_TRIP_FEE = 0.0010  # Conservative 0.10% round-trip fee (OKX perp taker 0.05% x 2)

WAVE_MIN_SEALED_ALERTS = 8
WAVE_MIN_ROLLING_ALERTS = 30

LABEL_SPECS: dict[str, dict[str, Any]] = {
    LABEL_VERSION: {
        "kind": "six_4h",
        "horizon_bars": 96,
        "purge_hours": 24,
        "acceptance_mode": "standard",
        "fee": ROUND_TRIP_FEE,
    },
    WAVE_LABEL_VERSION: {
        "kind": "atr_barrier",
        "horizon_bars": 288,
        "purge_hours": 72,
        "tp_atr": 2.5,
        "sl_atr": 2.0,
        "acceptance_mode": "wave",
        "fee": ROUND_TRIP_FEE,
    },
}


def label_spec(label_mode: str | None = None) -> dict[str, Any]:
    """Return validated label specification dictionary for a label version."""
    key = label_mode if label_mode in LABEL_SPECS else LABEL_VERSION
    return dict(LABEL_SPECS[key], label_version=key)


def _with_six_4h_labels(frame: pd.DataFrame, *, fee: float) -> pd.DataFrame:
    """Original 24h six-4h directional breakout label plus fee-adjusted 24h return."""
    price = frame.close
    atr = frame.atr_4h
    continuity = frame.date.diff().ne(STEP).cumsum()
    complete = continuity.eq(continuity.shift(-96)) & atr.gt(0)
    future = pd.concat([price.shift(-k) for k in range(16, 97, 16)], axis=1)
    complete &= future.notna().all(axis=1) & price.notna() & price.gt(0)
    close_24h = price.shift(-96)
    for side, sign in (("B", 1), ("S", -1)):
        moves = future.sub(price, axis=0) * sign
        success = moves.gt(0).sum(axis=1).ge(4) & moves.iloc[:, -1].ge(atr * 0.5)
        frame["label_" + side] = success.astype(float).where(complete)
        net_ret = ((close_24h - price) / price * sign) - fee
        frame["ret_" + side] = net_ret.astype(float).where(complete)
    return frame


def _with_atr_barrier_labels(
    frame: pd.DataFrame,
    *,
    horizon_bars: int,
    tp_atr: float,
    sl_atr: float,
    fee: float,
) -> pd.DataFrame:
    """Causal triple-barrier ATR TP/SL wave label (conservative SL-wins-tie, net of round-trip fee)."""
    n = len(frame)
    if n == 0:
        for side in ("B", "S"):
            frame["label_" + side] = pd.Series(dtype=np.float64, index=frame.index)
            frame["ret_" + side] = pd.Series(dtype=np.float64, index=frame.index)
        return frame

    highs = frame["high"].to_numpy(dtype=np.float64)
    lows = frame["low"].to_numpy(dtype=np.float64)
    closes = frame["close"].to_numpy(dtype=np.float64)
    atrs = frame["atr_4h"].to_numpy(dtype=np.float64)

    continuity = frame["date"].diff().ne(STEP).cumsum().to_numpy()
    complete = np.zeros(n, dtype=bool)
    if n > horizon_bars:
        complete[: n - horizon_bars] = (
            (continuity[: n - horizon_bars] == continuity[horizon_bars:])
            & np.isfinite(atrs[: n - horizon_bars])
            & (atrs[: n - horizon_bars] > 0.0)
            & np.isfinite(closes[: n - horizon_bars])
            & (closes[: n - horizon_bars] > 0.0)
        )

    for side, sig_col, sign in (("B", "enter_long", 1.0), ("S", "enter_short", -1.0)):
        labels = np.full(n, np.nan, dtype=np.float64)
        rets = np.full(n, np.nan, dtype=np.float64)
        if sig_col in frame.columns:
            target_mask = complete & frame[sig_col].eq(1).to_numpy()
        else:
            target_mask = complete

        for idx in np.flatnonzero(target_mask):
            entry = closes[idx]
            atr = atrs[idx]
            tp_dist = tp_atr * atr
            sl_dist = sl_atr * atr
            h_win = highs[idx + 1 : idx + horizon_bars + 1]
            l_win = lows[idx + 1 : idx + horizon_bars + 1]
            if not (np.all(np.isfinite(h_win)) and np.all(np.isfinite(l_win)) and np.isfinite(closes[idx + horizon_bars])):
                continue
            if side == "B":
                sl_hits = l_win <= (entry - sl_dist)
                tp_hits = h_win >= (entry + tp_dist)
            else:
                sl_hits = h_win >= (entry + sl_dist)
                tp_hits = l_win <= (entry - tp_dist)
            sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else horizon_bars + 1
            tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else horizon_bars + 1
            # Conservative intrabar rule: if both SL and TP occur in the same 15m candle, SL wins.
            if sl_i <= tp_i and sl_i <= horizon_bars:
                gross = -sl_dist / entry
            elif tp_i < sl_i and tp_i <= horizon_bars:
                gross = tp_dist / entry
            else:
                gross = (closes[idx + horizon_bars] - entry) / entry * sign
            net = gross - fee
            rets[idx] = net
            labels[idx] = 1.0 if net > 0.0 else 0.0

        frame["label_" + side] = labels
        frame["ret_" + side] = rets
    return frame


def with_labels(analyzed: pd.DataFrame, *, label_mode: str = LABEL_VERSION) -> pd.DataFrame:
    """Attach strictly causal future outcome labels (and fee-adjusted net returns) to analyzed bars."""
    frame = analyzed.copy()
    spec = label_spec(label_mode)
    if spec["kind"] == "atr_barrier":
        return _with_atr_barrier_labels(
            frame,
            horizon_bars=int(spec["horizon_bars"]),
            tp_atr=float(spec["tp_atr"]),
            sl_atr=float(spec["sl_atr"]),
            fee=float(spec["fee"]),
        )
    return _with_six_4h_labels(frame, fee=float(spec["fee"]))


def pnl_stats(returns: np.ndarray | pd.Series | None) -> dict[str, float | None]:
    """Compute fee-adjusted expectancy, compounded 1x return, R:R, profit factor, and max drawdown."""
    if returns is None:
        return dict(
            avg_return=None,
            total_return=None,
            rr=None,
            profit_factor=None,
            max_drawdown=None,
        )
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return dict(
            avg_return=None,
            total_return=None,
            rr=None,
            profit_factor=None,
            max_drawdown=None,
        )
    clipped = np.clip(arr, -0.99, None)
    eq = np.cumprod(1.0 + clipped)
    peak = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    dd = float(np.min((eq - peak) / np.maximum(peak, 1e-12)))
    dd = min(0.0, dd)
    wins = arr[arr > 0.0]
    losses = -arr[arr < 0.0]
    rr = float(wins.mean() / losses.mean()) if (wins.size > 0 and losses.size > 0) else None
    pf = float(wins.sum() / losses.sum()) if losses.sum() > 0.0 else None
    return dict(
        avg_return=float(arr.mean()),
        total_return=float(eq[-1] - 1.0),
        rr=rr,
        profit_factor=pf,
        max_drawdown=dd,
    )


def metric(
    hits: int,
    total: int,
    tier: int,
    *,
    returns: np.ndarray | pd.Series | None = None,
    min_alerts: int = 30,
    acceptance_mode: str = "standard",
) -> dict[str, Any]:
    low = high = rate = 0.0
    if total:
        rate = hits / total
        z = 1.959963984540054
        mid = (hits + z * z / 2) / (total + z * z)
        half = z * sqrt(total * rate * (1 - rate) + z * z / 4) / (total + z * z)
        low, high = max(0.0, mid - half), min(1.0, mid + half)
    pnl = pnl_stats(returns)
    return dict(
        hits=hits,
        total=total,
        rate=rate,
        low=low,
        high=high,
        passed=total >= min_alerts and rate >= tier / 100 and low >= 0.5,
        min_alerts=min_alerts,
        acceptance_mode=acceptance_mode,
        **pnl,
    )


def alert_eligibility(frame: pd.DataFrame, side: str) -> pd.Series:
    """Read strategy eligibility, falling back to the original reversal convention."""
    eligibility_col = f"alert_eligible_{side}"
    if eligibility_col in frame.columns:
        return frame[eligibility_col].fillna(False).astype(bool)
    return frame.trend.eq(DIRECTIONS[side])


def first_alerts(frame: pd.DataFrame, side: str, threshold, already_sent=False) -> pd.Series:
    """Keep only the first qualified candidate in each continuous eligible trend."""
    score = frame["prob_" + side]
    return first_qualified(frame, side, score.ge(threshold) & score.le(1), already_sent=already_sent)


def first_qualified(frame: pd.DataFrame, side: str, qualifies: pd.Series, *, already_sent=False) -> pd.Series:
    """Apply the shared candidate and trend gates to a decision made without future labels."""
    eligible = alert_eligibility(frame, side)
    runs = (~eligible).cumsum()
    qualified = eligible & qualifies.fillna(False)
    column = "enter_long" if side == "B" else "enter_short"
    if column in frame:
        qualified &= frame[column].eq(1)
    if already_sent:
        if not eligible.empty and bool(eligible.iloc[0]):
            first_run = runs.iloc[0]
            qualified &= runs.ne(first_run)
    return qualified & (qualified.groupby(runs, sort=False).cumsum() == 1)


def evaluate(scored: pd.DataFrame, *, acceptance_mode: str = "standard") -> dict[str, dict[str, dict[str, Any]]]:
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for side in DIRECTIONS:
        labels = scored["label_" + side]
        ret_col = "ret_" + side
        has_ret = ret_col in scored.columns
        result[side] = {}
        for tier in TIERS:
            selected = first_alerts(scored, side, tier / 100)
            valid = selected & labels.notna()
            outcomes = labels[valid]
            rets = scored.loc[valid, ret_col].to_numpy(dtype=np.float64) if has_ret else None
            result[side][str(tier)] = metric(
                int(outcomes.sum()),
                int(outcomes.size),
                tier,
                returns=rets,
                acceptance_mode=acceptance_mode,
            )
    return result


def apply_wave_acceptance(
    sealed_metrics: dict[str, dict[str, dict[str, Any]]],
    rolling_metrics: dict[str, dict[str, dict[str, Any]]],
    *,
    min_sealed_alerts: int = WAVE_MIN_SEALED_ALERTS,
    min_rolling_alerts: int = WAVE_MIN_ROLLING_ALERTS,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute joint rolling + sealed acceptance for low-frequency wave strategies.

    Requires multi-year rolling OOS sample sufficiency (>= 30 alerts) with positive net
    expectancy AND non-degrading sealed 1-year holdout (>= 8 alerts, rate >= tier, net avg > 0).
    """
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for side in DIRECTIONS:
        out[side] = {}
        for tier in TIERS:
            t_key = str(tier)
            s = dict(sealed_metrics[side][t_key])
            r = rolling_metrics.get(side, {}).get(t_key, {})

            s_total = int(s.get("total", 0))
            s_rate = float(s.get("rate", 0.0))
            s_low = float(s.get("low", 0.0))
            s_avg = s.get("avg_return")
            s_pf = s.get("profit_factor")

            r_hits = int(r.get("hits", 0))
            r_total = int(r.get("total", 0))
            r_rate = float(r.get("rate", 0.0))
            r_avg = r.get("avg_return")
            r_pf = r.get("profit_factor")

            sealed_positive = (s_avg is None or float(s_avg) > 0.0) and (
                s_pf is None or float(s_pf) >= 1.05
            )
            sealed_hits_tier = s_rate >= tier / 100.0 and sealed_positive

            rolling_positive = (
                r_total >= min_rolling_alerts
                and (r_avg is not None and float(r_avg) > 0.0)
                and (r_pf is None or float(r_pf) >= 1.02)
                and r_rate >= max(0.45, (tier - 5) / 100.0)
            )

            standalone_sealed = s_total >= 30 and sealed_hits_tier and s_low >= (0.50 if tier >= 60 else 0.45)
            joint_passed = s_total >= min_sealed_alerts and sealed_hits_tier and rolling_positive

            s.update(
                passed=bool(standalone_sealed or joint_passed),
                acceptance_mode="wave",
                min_alerts=min_sealed_alerts,
                rolling_hits=r_hits,
                rolling_total=r_total,
                rolling_rate=r_rate,
                rolling_avg_return=r_avg,
                rolling_profit_factor=r_pf,
            )
            out[side][t_key] = s
    return out


def alert_thresholds(metrics, tiers: pd.Series, side: str) -> pd.Series:
    side_metrics = metrics.get(side, {})
    eligible = {
        tier: tier / 100 if side_metrics.get(str(tier), {}).get("passed") else np.inf
        for tier in TIERS
    }
    return tiers.map(eligible)
