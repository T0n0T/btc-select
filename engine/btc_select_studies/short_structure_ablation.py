"""Stage A Short-side structure & MACD state-machine ablation on fixed Ma144MacdReversal (1h).

Follows docs/research/short-next-roadmap-20261223.md strictly:
- Fixed candidate pool: `S2_repo_Ma144_1h` (`ev_repo_Ma144_S`).
- Fixed execution exit & cost: `S_tp25_sl15_48h` (TP 2.5 ATR / SL 1.5 ATR / 48h, 0.07%/side cost).
- Primary selector: continuous net-return regression (`reg_inner`), with binary classifier
  (`p_inner`, `p_ge_050`) retained as comparison.
- Strict per-fold physical clipping (`raw_15m < val_end`) before computing ALL features
  (base Core12 + 4h/1d CZSC + 1h/4h/1d stock-select MACD state/pattern/wave/divergence).
- Pre-registered compact feature groups (4–8 cols added per group, plus width-matched null control).
- Reports PER-FOLD Spearman Rank IC (mean, median, positive fold count), score-quantile
  monotonicity, double-cost, without-best-1/3, funding sensitivity, zero-alert quarters,
  unbiased matched-market & matched-pool 95% CIs, candidate trigger counts, and XGB split counts.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from btc_select.ml.validation import compute_brier

from . import exit_optimization as eopt
from . import long_optimization as lopt
from . import macd_state_features as msf
from . import short_sell_study as sstudy
from .trend_state.data import validate_history

TARGET_EXIT_NAME = "S_tp25_sl15_48h"
EVENT_COL = "ev_repo_Ma144_S"
CORE12 = list(eopt.SHORT_CORE12_COLS)
CORE12_NO_MACD = [c for c in CORE12 if not c.startswith("%-macd_")]
CORE12_NO_KDJ = [c for c in CORE12 if not c.startswith("%-sell_")]

# Pre-registered compact groups (6–8 cols each, fixed BEFORE viewing any outer-fold scores).
CZSC_6 = [
    "%-czsc_4h_bi_dir",
    "%-czsc_4h_bi_signed_amp",
    "%-czsc_4h_zs_pos",
    "%-czsc_4h_zs_zd_dist",
    "%-czsc_4h_retest_fail_zd",
    "%-czsc_1d_close1h_zs_pos",
]
MACD_HIST_AXIS_6 = [
    "%-ms_4h_hist_pos_contracting",
    "%-ms_4h_hist_neg_expanding",
    "%-ms_4h_hist_neg_strengthening",
    "%-ms_4h_axis_both_below",
    "%-ms_4h_dea_cross_below",
    "%-ms_1d_axis_both_below",
]
MACD_WAVE_6 = [
    "%-ms_4h_wave_pre_odd_adjusting",
    "%-ms_4h_wave_waiting_underwater",
    "%-ms_4h_wave_odd_wave_forming",
    "%-ms_4h_wave_even_wave_forming",
    "%-ms_4h_valid_odd_wave_count",
    "%-ms_1d_wave_pre_odd_adjusting",
]
MACD_DIV_6 = [
    "%-ms_4h_div_same_top_hist_confirmed",
    "%-ms_4h_div_cross_top_hist_confirmed",
    "%-ms_4h_div_top_dif_conf",
    "%-ms_4h_div_top_suspected_any",
    "%-ms_1h_div_same_top_hist_confirmed",
    "%-ms_1h_div_cross_top_hist_confirmed",
]
COMBO_8 = [
    "%-czsc_4h_zs_zd_dist",
    "%-czsc_4h_retest_fail_zd",
    "%-ms_4h_hist_neg_strengthening",
    "%-ms_4h_axis_both_below",
    "%-ms_4h_wave_pre_odd_adjusting",
    "%-ms_4h_wave_odd_wave_forming",
    "%-ms_4h_div_cross_top_hist_confirmed",
    "%-ms_1h_div_same_top_hist_confirmed",
]
PURE_NEW_14 = list(
    dict.fromkeys(
        [
            *CZSC_6,
            "%-ms_4h_hist_pos_contracting",
            "%-ms_4h_hist_neg_strengthening",
            "%-ms_4h_axis_both_below",
            "%-ms_1d_axis_both_below",
            "%-ms_4h_wave_pre_odd_adjusting",
            "%-ms_4h_wave_odd_wave_forming",
            "%-ms_4h_div_cross_top_hist_confirmed",
            "%-ms_1h_div_same_top_hist_confirmed",
        ]
    )
)
CTRL_6 = [f"%-null_ctrl_{i}" for i in range(6)]

STAGE_A_EXPERIMENTS: tuple[tuple[str, list[str]], ...] = (
    ("E0_core12", CORE12),
    ("E0b_no_macd", CORE12_NO_MACD),
    ("E0b_no_kdj", CORE12_NO_KDJ),
    ("Ctrl_core12_plus_null6", CORE12 + CTRL_6),
    ("E1_core12_plus_czsc6", CORE12 + CZSC_6),
    ("E2_core12_plus_hist_axis6", CORE12 + MACD_HIST_AXIS_6),
    ("E3_core12_plus_wave6", CORE12 + MACD_WAVE_6),
    ("E4_core12_plus_div6", CORE12 + MACD_DIV_6),
    ("E5_core12_plus_combo8", CORE12 + COMBO_8),
    ("E6_pure_new14", PURE_NEW_14),
)


def get_target_exit_spec() -> eopt.ExitSpec:
    return next(s for s in eopt.SHORT_EXIT_SPECS if s.name == TARGET_EXIT_NAME)


def _spearman_safe(x: np.ndarray, y: np.ndarray) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 4:
        return None
    xs, ys = x[mask], y[mask]
    if np.std(xs) <= 1e-12 or np.std(ys) <= 1e-12:
        return None
    val = pd.Series(xs).corr(pd.Series(ys), method="spearman")
    return float(val) if pd.notna(val) else None


def _tertile_monotonicity(score: np.ndarray, net: np.ndarray) -> dict[str, Any]:
    mask = np.isfinite(score) & np.isfinite(net)
    if int(mask.sum()) < 9:
        return {"ok": False}
    df = pd.DataFrame({"s": score[mask], "r": net[mask]}).sort_values("s", kind="mergesort")
    chunks = np.array_split(df["r"].to_numpy(dtype=np.float64), 3)
    means_bp = [float(ch.mean() * 1e4) for ch in chunks]
    ns = [int(len(ch)) for ch in chunks]
    return {
        "ok": True,
        "ns": ns,
        "means_bp": means_bp,
        "spread_high_minus_low_bp": float(means_bp[-1] - means_bp[0]),
        "strict_monotonic": bool(means_bp[0] < means_bp[1] < means_bp[2]),
    }


def _xgb_reg_fit_predict_with_splits(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_pred: np.ndarray,
    xgb_params: dict[str, Any],
    seeds: tuple[int, ...],
) -> tuple[np.ndarray, dict[int, int], np.ndarray]:
    """Mirror short_sell_study._xgb_reg_fit_predict while also recording tree split counts."""
    import xgboost as xgb

    X_tr = np.where(np.isfinite(X_fit), X_fit, 0.0).astype(np.float64)
    X_te = np.where(np.isfinite(X_pred), X_pred, 0.0).astype(np.float64)
    lo = X_tr.min(axis=0)
    hi = X_tr.max(axis=0)
    span = hi - lo
    keep = span > 0.0
    if not np.any(keep):
        mean_y = float(np.mean(y_fit)) if len(y_fit) else 0.0
        return np.full(len(X_te), mean_y, dtype=np.float64), {}, keep

    X_tr_s = 2.0 * (X_tr[:, keep] - lo[keep]) / span[keep] - 1.0
    X_te_s = 2.0 * (X_te[:, keep] - lo[keep]) / span[keep] - 1.0
    kept_idx = np.flatnonzero(keep)
    preds = np.zeros(len(X_te_s), dtype=np.float64)
    splits: dict[int, int] = {}

    for seed in seeds:
        reg = xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            device="cpu",
            n_jobs=1,
            random_state=int(seed),
            **xgb_params,
        )
        reg.fit(X_tr_s, y_fit)
        preds += reg.predict(X_te_s)
        for key, cnt in reg.get_booster().get_score(importance_type="weight").items():
            orig = int(kept_idx[int(key[1:])])
            splits[orig] = splits.get(orig, 0) + int(cnt)
    preds /= float(len(seeds))
    return preds, splits, keep


def build_fold_tables_ma144(
    raw_pre_sealed: pd.DataFrame,
    folds: list[dict[str, Any]],
    *,
    boundary: pd.Timestamp,
) -> list[dict[str, Any]]:
    """Pre-compute physically clipped (`raw < val_end`) feature tables once per fold for all E0–E6 runs.

    Every experiment E0..E6 shares the exact same clipped fold tables, guaranteeing zero future
    leakage and identical candidate timestamps across all feature groups.
    """
    fold_bundles: list[dict[str, Any]] = []
    for f in folds:
        ve = f["val_end"]
        clip_end = min(pd.Timestamp(ve), pd.Timestamp(boundary))
        raw_sliced = raw_pre_sealed.loc[
            (pd.to_datetime(raw_pre_sealed["date"], utc=True) + pd.Timedelta(minutes=15)) <= clip_end
        ].copy().reset_index(drop=True)
        raw_clip = validate_history(raw_sliced, clip_end)
        tbl = sstudy.build_timeframe_tables(
            raw_clip,
            clip_end,
            symbol="BTC",
            timeframes=("1h",),
            repo_strategies=("Ma144MacdReversal",),
        )["1h"]
        bars_1h = sstudy._aggregate_tf(raw_clip, "1h")
        dec_1h = pd.DatetimeIndex(bars_1h["date"] + pd.Timedelta(hours=1), name="decision")
        extra = msf.build_ma144_stage_a_features(
            raw_clip,
            dec_1h,
            bars_1h,
            bars_1h["close"].to_numpy(dtype=np.float64),
            symbol="BTC_STAGE_A_SHORT",
        )
        full_tbl = pd.concat([tbl, extra.reindex(tbl.index)], axis=1)

        # Attach deterministic sparse null-control columns (zero-information random binary flags, ~15% rate).
        for ci, col in enumerate(CTRL_6):
            # Hash timestamp deterministically so growing prefixes give bitwise-identical null values.
            ts_hash = (full_tbl.index.asi8 // (3600 * 10**9) * (ci + 13) * 2654435761) % 100
            full_tbl[col] = (ts_hash < 15).astype(np.float64)

        fold_bundles.append({"fold": f, "table": full_tbl})
    return fold_bundles


def compute_feature_coverage(
    final_table: pd.DataFrame,
    val_start: pd.Timestamp,
    val_end: pd.Timestamp,
    feature_cols: list[str],
) -> dict[str, dict[str, Any]]:
    """Report non-null & non-zero trigger counts on Ma144_1h candidates (train + val)."""
    ev = final_table[EVENT_COL].astype(bool)
    in_val = (final_table.index >= val_start) & (final_table.index < val_end)
    out: dict[str, dict[str, Any]] = {}
    for col in feature_cols:
        s_all = final_table.loc[ev, col]
        s_val = final_table.loc[ev & in_val, col]
        arr_all = s_all.to_numpy(dtype=np.float64)
        arr_val = s_val.to_numpy(dtype=np.float64)
        fin_all = np.isfinite(arr_all)
        fin_val = np.isfinite(arr_val)
        out[col] = {
            "total_n": int(len(arr_all)),
            "finite_n": int(fin_all.sum()),
            "nonzero_all": int((arr_all[fin_all] != 0.0).sum()) if fin_all.any() else 0,
            "val_n": int(len(arr_val)),
            "val_nonzero": int((arr_val[fin_val] != 0.0).sum()) if fin_val.any() else 0,
        }
    return out


def run_stage_a_experiment(
    exp_name: str,
    feature_cols: list[str],
    fold_bundles: list[dict[str, Any]],
    outcomes_final: pd.DataFrame,
    spec: eopt.ExitSpec,
    *,
    seeds: tuple[int, ...] = sstudy.S_MODEL_SEEDS,
) -> dict[str, Any]:
    """Run one Stage A feature-group experiment across all 12 strictly clipped rolling folds."""
    max_h = pd.Timedelta(hours=spec.horizon_hours)
    val_start = fold_bundles[0]["fold"]["val_start"]
    val_end = fold_bundles[-1]["fold"]["val_end"]
    xgb_params = dict(sstudy.S_XGB_PARAMS)
    p_grid = (0.45, 0.50, 0.55, 0.60)
    reg_grid = (0.0, 0.0015, 0.0030)

    scored_parts: list[pd.DataFrame] = []
    fold_audit: list[dict[str, Any]] = []
    total_reg_splits: dict[str, int] = {c: 0 for c in feature_cols}
    total_clf_splits: dict[str, int] = {c: 0 for c in feature_cols}
    ev_final = fold_bundles[-1]["table"][EVENT_COL].astype(bool)

    for fb in fold_bundles:
        f = fb["fold"]
        tbl = fb["table"]
        vs, ve = f["val_start"], f["val_end"]
        ev_all = tbl[EVENT_COL].astype(bool)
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
            val_slice[EVENT_COL].astype(bool)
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

            raw_te, clf_sp, _ = lopt._xgb_fit_predict(X_fit, y_bin, X_te, xgb_params, seeds)
            reg_te, reg_sp, _ = _xgb_reg_fit_predict_with_splits(X_fit, y_net, X_te, xgb_params, seeds)
            for idx_col, cnt in clf_sp.items():
                total_clf_splits[feature_cols[idx_col]] += int(cnt)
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
            sig_p50[pos] = p_te >= 0.50
            sig_r_in[pos] = reg_te >= r_th

            # Per-fold Rank IC computed strictly inside this fold's settled validation candidates
            y_act_fold = outcomes_final.loc[test_df.index, "net"].to_numpy(dtype=np.float64)
            ic_reg_f = _spearman_safe(reg_te, y_act_fold)
            ic_p_f = _spearman_safe(p_te, y_act_fold)
            rec.update(
                {
                    "status": "trained",
                    "latest_train_settlement": train_df.index.max() + max_h,
                    "oof_n": int(len(oof_df)),
                    "oof_blocks": oof_blks,
                    "chosen_p_th": float(p_th),
                    "chosen_r_th": float(r_th),
                    "fold_reg_ic": ic_reg_f,
                    "fold_p_ic": ic_p_f,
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
            icr = _spearman_safe(rf, af)
            icp = _spearman_safe(pf, af)
            if icr is not None:
                reg_ic_f.append(icr)
            if icp is not None:
                p_ic_f.append(icp)

        pred_diag.update(
            {
                "brier": compute_brier(y, p),
                "brier_prior": compute_brier(y, pr),
                "mean_fold_auc": float(np.mean(list(auc_f.values()))) if auc_f else None,
                "reg_rank_ic_pooled": _spearman_safe(r_pred, r_act),
                "p_rank_ic_pooled": _spearman_safe(p, r_act),
                "reg_rank_ic_fold_n": len(reg_ic_f),
                "reg_rank_ic_fold_mean": float(np.mean(reg_ic_f)) if reg_ic_f else None,
                "reg_rank_ic_fold_median": float(np.median(reg_ic_f)) if reg_ic_f else None,
                "reg_rank_ic_pos_folds": sum(1 for v in reg_ic_f if v > 0.0),
                "p_rank_ic_fold_n": len(p_ic_f),
                "p_rank_ic_fold_mean": float(np.mean(p_ic_f)) if p_ic_f else None,
                "p_rank_ic_pos_folds": sum(1 for v in p_ic_f if v > 0.0),
                "reg_tertiles": _tertile_monotonicity(r_pred, r_act),
                "p_tertiles": _tertile_monotonicity(p, r_act),
            }
        )

    replays = {}
    for key, col in (("unfiltered", "event"), ("reg_inner", "sig_r_in"), ("p_inner", "sig_p_in")):
        replays[key] = eopt.summarize_exit_replay(
            outcomes_final,
            scored[col].reindex(outcomes_final.index, fill_value=False),
            spec=spec,
            timeframe="1h",
            val_start=val_start,
            val_end=val_end,
            pool_mask=ev_final,
            compute_random=(key != "unfiltered"),
        )

    return {
        "experiment": exp_name,
        "feature_cols": feature_cols,
        "n_features": len(feature_cols),
        "spec": asdict(spec),
        "prediction": pred_diag,
        "replays": replays,
        "reg_splits": total_reg_splits,
        "clf_splits": total_clf_splits,
        "folds": fold_audit,
    }
