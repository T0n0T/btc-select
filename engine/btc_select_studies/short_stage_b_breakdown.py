"""Stage B Short-side Direction B: 4h structural breakdown & bear-continuation candidate pools + ablation.

Strictly causal, physically clipped per fold (`raw_15m < val_end`), research-only.
Never touches the 365-day sealed holdout, desktop training flow, v2 model packages,
or the frozen Long bundle (`macd4h-deep-core12-72hfit-168hnotp-v1`).

Candidate pools (all strictly on UTC 4h bar closes, fixed exit `S_tp25_sl15_48h`):
- `B0_all_4h`: unconditional all 4h bars baseline.
- `P1_czsc_retest_fail_ep`: fresh episode of 4h CZSC class-3-sell failed retest below `zd`.
- `P2_below_zd_bear_ep`: fresh episode of `close < zd` & `axis_both_below` & bearish `neg_exp/neg_str`.
- `P3_donchian24_ma48_ep`: fresh episode of 4h close below prior 24-bar (4d) low & MA48.
- `P4_swing_breakout_4h`: built-in `SwingBreakoutRetest` 4h `enter_short`.
- `P5_neg_strengthen_below_ep`: fresh episode of stock-select 4h `neg_strengthening` & `axis_both_below`.
- `P6_dea_cross_below_4h`: stock-select 4h `dea_cross_below` zero-axis cross event.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from btc_select.ml.features import compute_czsc_timeframe_features
from btc_select.ml.validation import compute_brier
from btc_select.runtime.candles import aggregate

from . import exit_optimization as eopt
from . import long_optimization as lopt
from . import macd_state_features as msf
from . import short_sell_study as sstudy
from . import short_structure_ablation as ssa
from .trend_state.data import BAR, validate_history

TARGET_EXIT_NAME = "S_tp25_sl15_48h"

BASE12_4H: list[str] = [
    "%-macd_dif_rank180",
    "%-macd_dea_rank180",
    "%-macd_peak_ratio_prev1",
    "%-sell_kdj_d",
    "%-sell_kdj_cross_delta",
    "%-sell_mom_decel",
    "%-uwick_ratio",
    "%-vol_vs_peak6",
    "%-bear_engulf_margin",
    "%-ctx_4h_dev_ma48",
    "%-ctx_1d_dev_ma60",
    "%-atr_pct",
]

STRUCT_CZSC_6: list[str] = [
    "%-czsc_4h_bi_dir",
    "%-czsc_4h_bi_signed_amp",
    "%-czsc_4h_zs_pos",
    "%-czsc_4h_zs_zd_dist",
    "%-czsc_4h_retest_fail_zd",
    "%-czsc_1d_close4h_zs_pos",
]

MACD_STATE_6: list[str] = [
    "%-ms_4h_hist_neg_strengthening",
    "%-ms_4h_hist_neg_expanding",
    "%-ms_4h_axis_both_below",
    "%-ms_4h_dea_cross_below",
    "%-ms_4h_wave_pre_odd_adjusting",
    "%-ms_1d_axis_both_below",
]

BREAK_CONT_6: list[str] = [
    "%-brk_dist_low24_atr",
    "%-brk_dist_low96_atr",
    "%-brk_vol_ratio20",
    "%-brk_squeeze_atr_ratio",
    "%-brk_er_signed_12",
    "%-brk_dd_30d",
]

MACD_DIV_4: list[str] = [
    "%-ms_4h_div_same_top_hist_confirmed",
    "%-ms_4h_div_cross_top_hist_confirmed",
    "%-ms_4h_div_cross_bot_hist_confirmed",
    "%-ms_4h_div_top_dif_conf",
]

NULL_6: list[str] = [f"%-null_ctrl_{i}" for i in range(6)]

PURE_STRUCT_12: list[str] = STRUCT_CZSC_6 + MACD_STATE_6
PURE_BREAK_STRUCT_12: list[str] = BREAK_CONT_6 + [
    "%-czsc_4h_zs_zd_dist",
    "%-czsc_4h_retest_fail_zd",
    "%-czsc_1d_close4h_zs_pos",
    "%-ms_4h_hist_neg_strengthening",
    "%-ms_4h_axis_both_below",
    "%-ms_1d_axis_both_below",
]

POOL_CATALOG: tuple[tuple[str, str], ...] = (
    ("B0_all_4h", "ev_all_bars"),
    ("P1_czsc_retest_fail_ep", "ev_p1_retest_fail_ep"),
    ("P2_below_zd_bear_ep", "ev_p2_below_zd_bear_ep"),
    ("P3_donchian24_ma48_ep", "ev_p3_donchian24_ep"),
    ("P4_swing_breakout_4h", "ev_repo_SwingBreakoutRetest_S"),
    ("P5_neg_strengthen_below_ep", "ev_p5_neg_str_below_ep"),
    ("P6_dea_cross_below_4h", "ev_p6_dea_xb"),
)

ML_POOL_IDS: tuple[str, ...] = (
    "P1_czsc_retest_fail_ep",
    "P2_below_zd_bear_ep",
    "P3_donchian24_ma48_ep",
    "P4_swing_breakout_4h",
    "P5_neg_strengthen_below_ep",
    "P6_dea_cross_below_4h",
)

STAGE_B_EXPERIMENTS: tuple[tuple[str, list[str]], ...] = (
    ("B_base12", BASE12_4H),
    ("B_ctrl_null6", BASE12_4H + NULL_6),
    ("B_czsc6", BASE12_4H + STRUCT_CZSC_6),
    ("B_macd_state6", BASE12_4H + MACD_STATE_6),
    ("B_break6", BASE12_4H + BREAK_CONT_6),
    ("B_macd_div4", BASE12_4H + MACD_DIV_4),
    ("B_pure_struct12", PURE_STRUCT_12),
    ("B_pure_break_struct12", PURE_BREAK_STRUCT_12),
)


def _fresh_episode(mask: np.ndarray, index: pd.DatetimeIndex) -> np.ndarray:
    s = pd.Series(mask.astype(bool), index=index)
    return (s & (~s.shift(1, fill_value=False))).to_numpy(dtype=bool)


def _build_4h_stage_b_extra(
    raw_clip: pd.DataFrame,
    decisions_4h: pd.DatetimeIndex,
    bars_4h: pd.DataFrame,
    atr_4h: np.ndarray,
    *,
    symbol: str = "BTC_STAGE_B_SHORT",
    retest_lookback_4h: int = 12,
) -> pd.DataFrame:
    """Compute strictly causal 4h/1d CZSC, stock-select MACD state, and breakdown continuation features."""
    out = pd.DataFrame(index=decisions_4h)
    ohlcv = raw_clip[["date", "open", "high", "low", "close", "volume"]].copy()

    # 1. Native 4h stock-select MACD state machine
    ms4 = msf.compute_macd_state_features(bars_4h, "4h", step=BAR).set_axis(decisions_4h)
    out = pd.concat([out, ms4], axis=1)

    # 2. 1d stock-select MACD state machine aligned backward strictly by completed 1d close <= decision_4h
    bars_1d = aggregate(ohlcv, "1d").reset_index(drop=True)
    if not bars_1d.empty:
        ms1d = msf.compute_macd_state_features(bars_1d, "1d", step=pd.Timedelta(days=1))
        close_1d = pd.DatetimeIndex(bars_1d["date"] + pd.Timedelta(days=1), name="decision")
        loc1d = close_1d.searchsorted(decisions_4h, side="right") - 1
        valid1d = loc1d >= 0
        aligned_1d: dict[str, np.ndarray] = {}
        for col in ms1d.columns:
            arr = np.full(len(decisions_4h), np.nan, dtype=np.float64)
            if valid1d.any():
                arr[valid1d] = ms1d[col].to_numpy(dtype=np.float64)[loc1d[valid1d]]
            aligned_1d[col] = arr
        out = pd.concat([out, pd.DataFrame(aligned_1d, index=decisions_4h)], axis=1)

    # 3. 4h CZSC + class-3-sell failed retest below zd
    cz4 = compute_czsc_timeframe_features(bars_4h, symbol, "4h").set_axis(decisions_4h)
    o4 = bars_4h["open"].to_numpy(dtype=np.float64)
    h4 = bars_4h["high"].to_numpy(dtype=np.float64)
    l4 = bars_4h["low"].to_numpy(dtype=np.float64)
    c4 = bars_4h["close"].to_numpy(dtype=np.float64)
    v4 = bars_4h["volume"].to_numpy(dtype=np.float64)

    has_zs4 = cz4["%-czsc_4h_has_zs"].to_numpy(dtype=np.float64) > 0.5
    zd4 = cz4["_czsc_4h_zs_zd"].to_numpy(dtype=np.float64)
    broke4 = has_zs4 & np.isfinite(zd4) & (c4 < zd4)
    recent_broke4 = (
        pd.Series(broke4.astype(np.float64))
        .shift(1)
        .rolling(retest_lookback_4h, min_periods=1)
        .max()
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
        > 0.5
    )
    retest_fail = has_zs4 & np.isfinite(zd4) & recent_broke4 & (h4 >= zd4 * 0.995) & (c4 < zd4)

    cz4_keep = {c: cz4[c].to_numpy(dtype=np.float64) for c in cz4.columns if c.startswith("%")}
    cz4_keep["%-czsc_4h_retest_fail_zd"] = retest_fail.astype(np.float64)
    out = pd.concat([out, pd.DataFrame(cz4_keep, index=decisions_4h)], axis=1)

    # 4. 1d CZSC aligned backward strictly by completed 1d close <= decision_4h + close4h position
    pos_1d = np.full(len(decisions_4h), np.nan, dtype=np.float64)
    if not bars_1d.empty:
        cz1d = compute_czsc_timeframe_features(bars_1d, symbol, "1d")
        close_1d = pd.DatetimeIndex(bars_1d["date"] + pd.Timedelta(days=1), name="decision")
        loc_cz1d = close_1d.searchsorted(decisions_4h, side="right") - 1
        valid_cz1d = loc_cz1d >= 0
        zg1d = np.full(len(decisions_4h), np.nan, dtype=np.float64)
        zd1d = np.full(len(decisions_4h), np.nan, dtype=np.float64)
        has1d = np.full(len(decisions_4h), np.nan, dtype=np.float64)
        if valid_cz1d.any():
            zg1d[valid_cz1d] = cz1d["_czsc_1d_zs_zg"].to_numpy(dtype=np.float64)[loc_cz1d[valid_cz1d]]
            zd1d[valid_cz1d] = cz1d["_czsc_1d_zs_zd"].to_numpy(dtype=np.float64)[loc_cz1d[valid_cz1d]]
            has1d[valid_cz1d] = cz1d["%-czsc_1d_has_zs"].to_numpy(dtype=np.float64)[loc_cz1d[valid_cz1d]]
        has_htf = np.isfinite(has1d)
        pos_1d[has_htf] = 0.0
        formed = has_htf & (has1d > 0.5) & np.isfinite(zg1d) & np.isfinite(zd1d)
        width = zg1d - zd1d
        wide = formed & (width > 0.0)
        flat = formed & (width <= 0.0)
        pos_1d[wide] = (c4[wide] - zd1d[wide]) / width[wide]
        pos_1d[flat] = 0.5
    out["%-czsc_1d_close4h_zs_pos"] = pos_1d

    # 5. Breakdown & bear-continuation causal OHLCV factors (strictly backward rolling)
    prev_l24 = pd.Series(l4).shift(1).rolling(24, min_periods=24).min().to_numpy(dtype=np.float64)
    prev_l96 = pd.Series(l4).shift(1).rolling(96, min_periods=48).min().to_numpy(dtype=np.float64)
    prev_ma48 = pd.Series(c4).shift(1).rolling(48, min_periods=48).mean().to_numpy(dtype=np.float64)
    prev_vma20 = pd.Series(v4).shift(1).rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
    atr_safe = np.where(np.isfinite(atr_4h) & (atr_4h > 0.0), atr_4h, np.nan)
    atr_ma48 = pd.Series(atr_safe).shift(1).rolling(48, min_periods=24).mean().to_numpy(dtype=np.float64)
    max_h180 = pd.Series(h4).shift(1).rolling(180, min_periods=48).max().to_numpy(dtype=np.float64)
    c_diff12 = pd.Series(c4) - pd.Series(c4).shift(12)
    path12 = pd.Series(c4).diff().abs().rolling(12, min_periods=12).sum()

    brk_df = pd.DataFrame(
        {
            "%-brk_dist_low24_atr": (prev_l24 - c4) / atr_safe,
            "%-brk_dist_low96_atr": (prev_l96 - c4) / atr_safe,
            "%-brk_vol_ratio20": np.clip(v4 / np.maximum(prev_vma20, 1e-12), 0.0, 25.0)
            * np.where(np.isfinite(prev_vma20) & (prev_vma20 > 0.0), 1.0, np.nan),
            "%-brk_squeeze_atr_ratio": atr_safe / np.where(np.isfinite(atr_ma48) & (atr_ma48 > 0.0), atr_ma48, np.nan),
            "%-brk_er_signed_12": (c_diff12 / path12.replace(0.0, np.nan)).to_numpy(dtype=np.float64),
            "%-brk_dd_30d": (c4 - max_h180) / np.where(np.isfinite(max_h180) & (max_h180 > 0.0), max_h180, np.nan),
        },
        index=decisions_4h,
    )
    out = pd.concat([out, brk_df], axis=1)

    # 6. Pre-registered 4h breakdown & bear-continuation event pools (episode-deduped)
    axis_below = out["%-ms_4h_axis_both_below"].fillna(0.0).to_numpy(dtype=np.float64) > 0.5
    neg_exp = out["%-ms_4h_hist_neg_expanding"].fillna(0.0).to_numpy(dtype=np.float64) > 0.5
    neg_str = out["%-ms_4h_hist_neg_strengthening"].fillna(0.0).to_numpy(dtype=np.float64) > 0.5
    dea_xb = out["%-ms_4h_dea_cross_below"].fillna(0.0).to_numpy(dtype=np.float64) > 0.5

    dk_raw = np.isfinite(prev_l24) & np.isfinite(prev_ma48) & (c4 < prev_l24) & (c4 < prev_ma48)
    bz_raw = broke4 & axis_below & (c4 < o4) & (neg_exp | neg_str)
    ns_raw = neg_str & axis_below

    out["ev_p1_retest_fail_ep"] = _fresh_episode(retest_fail, decisions_4h)
    out["ev_p2_below_zd_bear_ep"] = _fresh_episode(bz_raw, decisions_4h)
    out["ev_p3_donchian24_ep"] = _fresh_episode(dk_raw, decisions_4h)
    out["ev_p5_neg_str_below_ep"] = _fresh_episode(ns_raw, decisions_4h)
    out["ev_p6_dea_xb"] = dea_xb
    return out


def build_4h_stage_b_table(raw_15m: pd.DataFrame, boundary: pd.Timestamp) -> pd.DataFrame:
    """Build one physically bounded, strictly causal 4h Stage B table."""
    raw_clip = validate_history(raw_15m, boundary)
    tbl = sstudy.build_timeframe_tables(
        raw_clip,
        boundary,
        symbol="BTC",
        timeframes=("4h",),
        repo_strategies=("SwingBreakoutRetest",),
    )["4h"]
    bars_4h = sstudy._aggregate_tf(raw_clip, "4h")
    dec_4h = pd.DatetimeIndex(bars_4h["date"] + BAR, name="decision")
    atr_4h = tbl["atr_4h"].reindex(dec_4h).to_numpy(dtype=np.float64)
    extra = _build_4h_stage_b_extra(raw_clip, dec_4h, bars_4h, atr_4h)
    full_tbl = pd.concat([tbl, extra.reindex(tbl.index)], axis=1)

    for ci, col in enumerate(NULL_6):
        ts_hash = (full_tbl.index.asi8 // (4 * 3600 * 10**9) * (ci + 17) * 2654435761) % 100
        full_tbl[col] = (ts_hash < 15).astype(np.float64)
    return full_tbl


def build_fold_tables_4h(
    raw_pre_sealed: pd.DataFrame,
    folds: list[dict[str, Any]],
    *,
    boundary: pd.Timestamp,
) -> list[dict[str, Any]]:
    """Pre-compute physically clipped (`raw < val_end`) 4h tables once per fold."""
    bundles: list[dict[str, Any]] = []
    for f in folds:
        clip_end = min(pd.Timestamp(f["val_end"]), pd.Timestamp(boundary))
        raw_sliced = (
            raw_pre_sealed.loc[
                (pd.to_datetime(raw_pre_sealed["date"], utc=True) + pd.Timedelta(minutes=15)) <= clip_end
            ]
            .copy()
            .reset_index(drop=True)
        )
        bundles.append({"fold": f, "table": build_4h_stage_b_table(raw_sliced, clip_end)})
    return bundles


def run_stage_b_pool_experiment(
    pool_id: str,
    event_col: str,
    exp_name: str,
    feature_cols: list[str],
    fold_bundles: list[dict[str, Any]],
    outcomes_final: pd.DataFrame,
    spec: eopt.ExitSpec,
    *,
    seeds: tuple[int, ...] = sstudy.S_MODEL_SEEDS,
) -> dict[str, Any]:
    """Run one (pool × feature-group) experiment across all 12 strictly clipped 4h rolling folds."""
    max_h = pd.Timedelta(hours=spec.horizon_hours)
    val_start = fold_bundles[0]["fold"]["val_start"]
    val_end = fold_bundles[-1]["fold"]["val_end"]
    xgb_params = dict(sstudy.S_XGB_PARAMS)
    p_grid = (0.45, 0.50, 0.55, 0.60)
    reg_grid = (0.0, 0.0015, 0.0030)

    scored_parts: list[pd.DataFrame] = []
    fold_audit: list[dict[str, Any]] = []
    total_reg_splits: dict[str, int] = {c: 0 for c in feature_cols}
    ev_final = fold_bundles[-1]["table"][event_col].astype(bool)

    for fb in fold_bundles:
        f = fb["fold"]
        tbl = fb["table"]
        vs, ve = f["val_start"], f["val_end"]
        ev_all = tbl[event_col].astype(bool)
        finite_all = np.isfinite(tbl[feature_cols].to_numpy(dtype=np.float64)).all(axis=1)

        tr_mask = (
            ev_all
            & finite_all
            & (tbl.index < vs)
            & ((tbl.index + max_h) < vs)
            & outcomes_final["label"].reindex(tbl.index).notna()
        )
        train_df = tbl.loc[tr_mask, feature_cols].join(
            outcomes_final.reindex(tbl.index).loc[tr_mask, ["label", "net", "end"]].rename(
                columns={"label": "label_S"}
            )
        )
        val_slice = tbl.loc[(tbl.index >= vs) & (tbl.index < ve)]
        val_ev = (
            val_slice[event_col].astype(bool)
            & np.isfinite(val_slice[feature_cols].to_numpy(dtype=np.float64)).all(axis=1)
        )
        test_df = val_slice.loc[val_ev, feature_cols]

        p_arr = np.full(len(val_slice), np.nan, dtype=np.float64)
        r_arr = np.full(len(val_slice), np.nan, dtype=np.float64)
        pr_arr = np.full(len(val_slice), np.nan, dtype=np.float64)
        sig_p_in = np.zeros(len(val_slice), dtype=bool)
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
            reg_te, reg_sp, _ = ssa._xgb_reg_fit_predict_with_splits(X_fit, y_net, X_te, xgb_params, seeds)
            for idx_col, cnt in reg_sp.items():
                total_reg_splits[feature_cols[idx_col]] += int(cnt)

            prior = (float(y_bin.sum()) + 1.0) / (float(len(y_bin)) + 2.0)
            if len(oof_df) >= 10 and int(oof_df["y_bin"].sum()) >= 2 and int((1 - oof_df["y_bin"]).sum()) >= 2:
                cal = lopt.PriorAnchoredCalibrator().fit_from_probs(
                    oof_df["raw_p"].to_numpy(float), oof_df["y_bin"].to_numpy(int), prior=prior
                )
                p_te = cal.transform_probs(raw_te)
                p_oof_cal = pd.Series(cal.transform_probs(oof_df["raw_p"].to_numpy(float)), index=oof_df.index)
                oof_oc = outcomes_final.loc[oof_df.index]
                p_th, _ = sstudy._select_inner_threshold(
                    p_oof_cal, oof_oc, max_horizon=max_h, boundary=vs, candidates=p_grid
                )
                r_th, _ = sstudy._select_inner_threshold(
                    oof_df["pred_net"], oof_oc, max_horizon=max_h, boundary=vs, candidates=reg_grid
                )
            else:
                p_te = np.full(len(X_te), prior, dtype=np.float64)
                p_th, r_th = 0.50, 0.0

            pos = val_ev.to_numpy(bool)
            p_arr[pos] = p_te
            r_arr[pos] = reg_te
            pr_arr[pos] = prior
            sig_p_in[pos] = p_te >= p_th
            sig_r_in[pos] = reg_te >= r_th

            y_act_fold = outcomes_final.loc[test_df.index, "net"].to_numpy(dtype=np.float64)
            rec.update(
                {
                    "status": "trained",
                    "latest_train_settlement": train_df.index.max() + max_h,
                    "oof_n": int(len(oof_df)),
                    "oof_blocks": oof_blks,
                    "chosen_p_th": float(p_th),
                    "chosen_r_th": float(r_th),
                    "fold_reg_ic": ssa._spearman_safe(reg_te, y_act_fold),
                    "fold_p_ic": ssa._spearman_safe(p_te, y_act_fold),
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
                    "sig_r_in": sig_r_in,
                },
                index=val_slice.index,
            )
        )
        fold_audit.append(rec)

    scored = pd.concat(scored_parts, verify_integrity=True)
    val_oc = outcomes_final.reindex(scored.index)
    valid_p = scored["event"] & scored["p_S"].notna() & val_oc["label"].notna() & ((scored.index + max_h) <= val_end)
    sub = scored.loc[valid_p]

    pred_diag: dict[str, Any] = {"n": int(len(sub))}
    if len(sub):
        y = val_oc.loc[valid_p, "label"].to_numpy(dtype=np.float64)
        p = np.clip(sub["p_S"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
        pr = np.clip(sub["prior_S"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
        r_act = val_oc.loc[valid_p, "net"].to_numpy(dtype=np.float64)
        r_pred = sub["reg_S"].to_numpy(dtype=np.float64)

        auc_f: dict[int, float] = {}
        reg_ic_f: list[float] = []
        p_ic_f: list[float] = []
        for fid, part in sub.groupby("fold"):
            pf = part["p_S"].to_numpy(dtype=np.float64)
            rf = part["reg_S"].to_numpy(dtype=np.float64)
            yf = val_oc.loc[part.index, "label"].to_numpy(dtype=np.float64)
            af = val_oc.loc[part.index, "net"].to_numpy(dtype=np.float64)
            w, m = pf[yf >= 0.5], pf[yf < 0.5]
            if len(w) and len(m):
                auc_f[int(fid)] = float((np.sign(w[:, None] - m).mean() + 1.0) / 2.0)
            icr = ssa._spearman_safe(rf, af)
            icp = ssa._spearman_safe(pf, af)
            if icr is not None:
                reg_ic_f.append(icr)
            if icp is not None:
                p_ic_f.append(icp)

        pred_diag.update(
            {
                "brier": compute_brier(y, p),
                "brier_prior": compute_brier(y, pr),
                "mean_fold_auc": float(np.mean(list(auc_f.values()))) if auc_f else None,
                "reg_rank_ic_pooled": ssa._spearman_safe(r_pred, r_act),
                "p_rank_ic_pooled": ssa._spearman_safe(p, r_act),
                "reg_rank_ic_fold_n": len(reg_ic_f),
                "reg_rank_ic_fold_mean": float(np.mean(reg_ic_f)) if reg_ic_f else None,
                "reg_rank_ic_fold_median": float(np.median(reg_ic_f)) if reg_ic_f else None,
                "reg_rank_ic_pos_folds": sum(1 for v in reg_ic_f if v > 0.0),
                "p_rank_ic_fold_n": len(p_ic_f),
                "p_rank_ic_fold_mean": float(np.mean(p_ic_f)) if p_ic_f else None,
                "p_rank_ic_pos_folds": sum(1 for v in p_ic_f if v > 0.0),
                "reg_tertiles": ssa._tertile_monotonicity(r_pred, r_act),
                "p_tertiles": ssa._tertile_monotonicity(p, r_act),
            }
        )

    replays = {}
    for key, col in (("unfiltered", "event"), ("reg_inner", "sig_r_in"), ("p_inner", "sig_p_in")):
        replays[key] = eopt.summarize_exit_replay(
            outcomes_final,
            scored[col].reindex(outcomes_final.index, fill_value=False),
            spec=spec,
            timeframe="4h",
            val_start=val_start,
            val_end=val_end,
            pool_mask=ev_final,
            compute_random=(key != "unfiltered"),
        )

    return {
        "pool_id": pool_id,
        "event_col": event_col,
        "experiment": exp_name,
        "feature_cols": feature_cols,
        "n_features": len(feature_cols),
        "spec": asdict(spec),
        "prediction": pred_diag,
        "replays": replays,
        "reg_splits": total_reg_splits,
        "folds": fold_audit,
    }
