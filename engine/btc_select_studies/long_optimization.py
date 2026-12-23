"""Long-side optimization study for Macd4hDeepReversal: past-only calibration, bagging, and continuous morphology/absorption factors.

Strictly research-only, causal, and physically bounded before sealed_start.
Does not modify desktop training, model packages, or strategy registration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
import talib
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import expit, logit

from btc_select.ml.signals import first_qualified
from btc_select.ml.training_models import _MonotonicPlattCalibrator
from btc_select.ml.validation import build_rolling_folds, compute_brier, window_train_bounds
from btc_select.runtime.candles import STEP, aggregate

from . import deep_engulf as base_study
from . import deep_engulf_metrics as metrics
from .trend_state.data import BAR
from .trend_state.replay import paired_interval, quarters

HORIZON = base_study.HORIZON
TIERS = (50, 55, 60)
SEEDS_BAG5 = (42, 43, 44, 45, 46)

XGB_R4 = dict(base_study.XGB)
XGB_SHALLOW = dict(
    n_estimators=90,
    max_depth=2,
    learning_rate=0.05,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=3.0,
)

# Pre-registered continuous morphology & multi-timeframe absorption feature groups.
ENGULF4H_COLS = list(base_study.MARGINS)
ABSORB_MORPH4H_COLS = [
    "%-engulf_min_margin_4h",
    "%-close_location_4h",
    "%-absorption_vol_close_4h",
    "%-bull_thrust_vol_4h",
]
MTF_ABSORB_COLS = [
    "%-engulf_reclaim_atr_4h",
    "%-engulf_log_vol_surge_4h",
    "%-max_1h_reclaim_atr_4h",
    "%-max_1h_absorb_4h",
]
# 12 domain-core features chosen purely by structural group (depth, wave, absorption, MTF) before scoring.
CORE12_COLS = [
    "%-macd_dif_rank180_4h",
    "%-macd_dea_rank180_4h",
    "%-macd_trough_pct_4h",
    "%-macd_peak_ratio_prev1_4h",
    "%-macd_shrink_trough_pct_4h",
    "%-macd_dif_accel_4h",
    "%-dist_bear_open_4h",
    "%-vol_vs_peak6_4h",
    "%-vol_ratio20_4h",
    "%-1h_dif_slope_4h",
    "%-1d_dev_ma60",
    "%-atr_pct_4h",
]


@dataclass(frozen=True)
class ProtocolSpec:
    name: str
    window: str  # "2y" or "full"
    calibration: str  # "purged_oof", "holdout", "forward_oof_platt", "forward_oof_prior"
    xgb_kind: str  # "r4" or "shallow"
    seeds: tuple[int, ...] = (42,)

    def xgb_params(self) -> dict[str, Any]:
        return dict(XGB_R4 if self.xgb_kind == "r4" else XGB_SHALLOW)


PROTOCOLS: tuple[ProtocolSpec, ...] = (
    ProtocolSpec("A0_archive_2y_purged_oof", "2y", "purged_oof", "r4", (42,)),
    ProtocolSpec("A1_past_2y_holdout", "2y", "holdout", "r4", (42,)),
    ProtocolSpec("A2_past_2y_fwd_platt", "2y", "forward_oof_platt", "r4", (42,)),
    ProtocolSpec("A3_past_full_fwd_platt", "full", "forward_oof_platt", "r4", (42,)),
    ProtocolSpec("A4_past_full_fwd_prior", "full", "forward_oof_prior", "r4", (42,)),
    ProtocolSpec("A5_past_full_fwd_platt_bag5", "full", "forward_oof_platt", "r4", SEEDS_BAG5),
    ProtocolSpec("A6_past_full_shallow_prior_bag5", "full", "forward_oof_prior", "shallow", SEEDS_BAG5),
    ProtocolSpec("A7_past_full_shallow_platt_bag5", "full", "forward_oof_platt", "shallow", SEEDS_BAG5),
)


class PriorAnchoredCalibrator:
    """Strictly monotonic 1-parameter temperature calibrator anchored to the past training base rate.

    Maps raw probability p to sigmoid(slope * (logit(p) - mean_oof_logit) + logit(prior)),
    eliminating intercept variance on small calibration windows while still calibrating
    probability spread strictly from past-only OOF predictions.
    """

    def __init__(
        self,
        *,
        prior: float = 0.5,
        slope: float = 1.0,
        center_logit: float = 0.0,
        min_slope: float = 0.15,
        max_slope: float = 2.5,
    ) -> None:
        self.prior = float(np.clip(prior, 0.05, 0.95))
        self.slope = float(slope)
        self.center_logit = float(center_logit)
        self.min_slope = float(min_slope)
        self.max_slope = float(max_slope)

    @property
    def intercept(self) -> float:
        return float(logit(self.prior) - self.slope * self.center_logit)

    def fit_from_probs(self, p_oof: np.ndarray, y_oof: np.ndarray, *, prior: float) -> PriorAnchoredCalibrator:
        self.prior = float(np.clip(prior, 0.05, 0.95))
        p = np.clip(np.asarray(p_oof, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        z = logit(p)
        yv = np.asarray(y_oof, dtype=np.float64)
        self.center_logit = float(np.mean(z)) if z.size else 0.0
        zc = z - self.center_logit
        prior_logit = float(logit(self.prior))
        n = max(1, int(yv.size))
        # Regularize toward moderate shrinkage (slope=0.5) on small OOF sizes.
        reg = 0.05 * (30.0 / max(30.0, float(n)))

        if z.size == 0 or float(np.std(zc)) < 1e-9:
            self.slope = 0.5
            return self

        def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            a = float(params[0])
            lin = a * zc + prior_logit
            ll = float(np.mean(np.logaddexp(0.0, lin) - yv * lin))
            pen = reg * (a - 0.5) ** 2
            pred = expit(lin)
            ga = float(np.dot(pred - yv, zc) / float(n) + 2.0 * reg * (a - 0.5))
            return ll + pen, np.array([ga], dtype=np.float64)

        res = minimize(
            _loss_and_grad,
            x0=np.array([0.5], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[(self.min_slope, self.max_slope)],
        )
        self.slope = float(np.clip(res.x[0], self.min_slope, self.max_slope))
        return self

    def transform_probs(self, p_raw: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p_raw, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        lin = self.slope * (logit(p) - self.center_logit) + float(logit(self.prior))
        return np.clip(expit(lin), 0.0, 1.0)


def compute_morphology_absorption_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal 4h and 1h-in-4h continuous morphology & absorption factors."""
    four = aggregate(raw, "4h")
    idx = pd.DatetimeIndex(four.date + BAR, name="decision")
    o = four.open.to_numpy(dtype=np.float64)
    h = four.high.to_numpy(dtype=np.float64)
    low = four.low.to_numpy(dtype=np.float64)
    c = four.close.to_numpy(dtype=np.float64)
    v = four.volume.to_numpy(dtype=np.float64)
    atr4 = pd.Series(talib.ATR(h, low, c, timeperiod=14), index=four.index).to_numpy(dtype=np.float64)

    prev_o = np.r_[np.nan, o[:-1]]
    prev_c = np.r_[np.nan, c[:-1]]
    prev_v = np.r_[np.nan, v[:-1]]

    vol_avg20 = pd.Series(v).rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
    prior_vol20 = pd.Series(v).shift(1).rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
    vol_ratio20 = np.clip(v / np.maximum(prior_vol20, 1e-12), 0.0, 25.0)
    vol_ratio20 = np.where(np.isfinite(prior_vol20) & (prior_vol20 > 0), vol_ratio20, np.nan)

    rng = np.maximum(h - low, 0.0)
    close_loc = np.where(rng > 0.0, (c - low) / np.maximum(rng, 1e-12), 0.5)
    absorb_vol_close = np.log1p(np.maximum(vol_ratio20, 0.0)) * (2.0 * close_loc - 1.0)
    vol_vs_prev_ratio = np.clip(v / np.maximum(prev_v, 1e-12), 0.0, 25.0)
    vol_vs_prev_ratio = np.where(np.isfinite(prev_v) & (prev_v > 0), vol_vs_prev_ratio, np.nan)
    bull_thrust_vol = np.where(
        np.isfinite(atr4) & (atr4 > 0.0),
        ((c - o) / np.maximum(atr4, 1e-12)) * np.log1p(vol_vs_prev_ratio),
        np.nan,
    )

    # Fixed-scale minimum continuous engulfing margin (zero data-dependent rescaling).
    scale_v = np.maximum(vol_avg20, 1e-12)
    z_bear = ((prev_o - prev_c) / np.maximum(prev_o, 1e-12)) / 0.01
    z_reclaim = ((c - prev_o) / np.maximum(prev_o, 1e-12)) / 0.01
    z_vmean = (v - 0.9 * vol_avg20) / scale_v
    z_vprev = (v - prev_v) / scale_v
    engulf_min_margin = np.minimum.reduce([z_bear, z_reclaim, z_vmean, z_vprev])

    reclaim_atr = np.where(
        np.isfinite(atr4) & (atr4 > 0.0),
        (c - prev_o) / np.maximum(atr4, 1e-12),
        np.nan,
    )
    log_vol_surge = np.where(
        np.isfinite(prev_v) & (prev_v > 0.0) & (v >= 0.0),
        np.log((v + 1e-9) / (prev_v + 1e-9)),
        np.nan,
    )

    # Causal 1h continuous engulfing & absorption aggregated strictly inside (t-4h, t].
    one = aggregate(raw, "1h")
    o1 = one.open.to_numpy(dtype=np.float64)
    h1 = one.high.to_numpy(dtype=np.float64)
    l1 = one.low.to_numpy(dtype=np.float64)
    c1 = one.close.to_numpy(dtype=np.float64)
    v1 = one.volume.to_numpy(dtype=np.float64)
    prev_o1 = np.r_[np.nan, o1[:-1]]
    prev_c1 = np.r_[np.nan, c1[:-1]]
    atr1 = pd.Series(talib.ATR(h1, l1, c1, timeperiod=14), index=one.index).to_numpy(dtype=np.float64)
    vma1 = pd.Series(v1).shift(1).rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
    rng1 = np.maximum(h1 - l1, 0.0)
    cloc1 = np.where(rng1 > 0.0, (c1 - l1) / np.maximum(rng1, 1e-12), 0.5)
    vr1 = np.where(np.isfinite(vma1) & (vma1 > 0.0), np.clip(v1 / np.maximum(vma1, 1e-12), 0.0, 25.0), np.nan)
    absorb1 = np.log1p(np.maximum(vr1, 0.0)) * (2.0 * cloc1 - 1.0)
    # Signed reclaim strength relative to previous 1h bar open, bonus-aligned when prior bar was bearish.
    reclaim1 = np.where(
        np.isfinite(atr1) & (atr1 > 0.0) & np.isfinite(prev_o1),
        np.where(prev_c1 < prev_o1, (c1 - prev_o1) / np.maximum(atr1, 1e-12), -0.5),
        np.nan,
    )
    bucket = one.date.dt.floor("4h") + BAR
    one_df = pd.DataFrame(
        {"reclaim1": reclaim1, "absorb1": absorb1},
        index=one.index,
    )
    max_1h_reclaim = one_df["reclaim1"].groupby(bucket).max().reindex(idx).to_numpy(dtype=np.float64)
    max_1h_absorb = one_df["absorb1"].groupby(bucket).max().reindex(idx).to_numpy(dtype=np.float64)

    return pd.DataFrame(
        {
            "%-engulf_min_margin_4h": engulf_min_margin,
            "%-close_location_4h": close_loc,
            "%-absorption_vol_close_4h": absorb_vol_close,
            "%-bull_thrust_vol_4h": bull_thrust_vol,
            "%-engulf_reclaim_atr_4h": reclaim_atr,
            "%-engulf_log_vol_surge_4h": log_vol_surge,
            "%-max_1h_reclaim_atr_4h": max_1h_reclaim,
            "%-max_1h_absorb_4h": max_1h_absorb,
        },
        index=idx,
    )


def prepare_extended(raw: pd.DataFrame, boundary: pd.Timestamp) -> tuple[pd.DataFrame, list[str]]:
    """Prepare R4 33-col base plus continuous morphology and MTF absorption columns."""
    frame, base = base_study.prepare(raw, boundary)
    extra = compute_morphology_absorption_features(raw)
    out = frame.join(extra, validate="1:1")
    check_cols = base + ENGULF4H_COLS + ABSORB_MORPH4H_COLS + MTF_ABSORB_COLS
    if not np.isfinite(out.loc[out.enter_long.eq(1), check_cols]).all().all():
        raise ValueError("Non-finite feature value on a deep-reversal candidate")
    return out, base


def _xgb_fit_predict(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_pred: np.ndarray,
    xgb_params: dict[str, Any],
    seeds: tuple[int, ...],
) -> tuple[np.ndarray, dict[int, int], np.ndarray]:
    """Fit deterministic multi-seed CPU XGBoost binary classifiers with causal min-max scaling."""
    # Replicate FreqAI's causal constant-column filter + train-only MinMaxScaler cleanly without temp dirs.
    X_tr = np.where(np.isfinite(X_fit), X_fit, 0.0).astype(np.float64)
    X_te = np.where(np.isfinite(X_pred), X_pred, 0.0).astype(np.float64)
    lo = X_tr.min(axis=0)
    hi = X_tr.max(axis=0)
    span = hi - lo
    keep = span > 0.0
    if not np.any(keep):
        prior = float(np.mean(y_fit)) if len(y_fit) else 0.5
        return np.full(len(X_te), prior, dtype=np.float64), {}, keep

    X_tr_s = 2.0 * (X_tr[:, keep] - lo[keep]) / span[keep] - 1.0
    X_te_s = 2.0 * (X_te[:, keep] - lo[keep]) / span[keep] - 1.0

    probs = np.zeros(len(X_te_s), dtype=np.float64)
    split_counts: dict[int, int] = {}
    kept_indices = np.flatnonzero(keep)

    for seed in seeds:
        clf = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            device="cpu",
            n_jobs=1,
            random_state=int(seed),
            **xgb_params,
        )
        clf.fit(X_tr_s, y_fit)
        probs += clf.predict_proba(X_te_s)[:, 1]
        raw_scores = clf.get_booster().get_score(importance_type="weight")
        for key, cnt in raw_scores.items():
            idx = int(key[1:])
            orig = int(kept_indices[idx])
            split_counts[orig] = split_counts.get(orig, 0) + int(cnt)

    probs /= float(len(seeds))
    return probs, split_counts, keep


def _forward_purged_oof_probs(
    train_df: pd.DataFrame,
    cols: list[str],
    xgb_params: dict[str, Any],
    seeds: tuple[int, ...],
    *,
    purge_td: pd.Timedelta = HORIZON,
    min_init: int = 20,
    n_blocks: int = 5,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Strictly past-only forward-chaining purged OOF inside the training window.

    Every OOF prediction in block k uses ONLY training rows whose final label settlement
    timestamp (decision_ts + purge_td) is strictly earlier than block k's first decision_ts.
    """
    n = len(train_df)
    if n < min_init + 4:
        return np.array([], dtype=np.float64), np.array([], dtype=np.int64), []

    start_pos = max(min_init, int(np.floor(0.40 * n)))
    if n - start_pos < 4:
        start_pos = max(min_init, n - 4)
    edges = np.unique(np.linspace(start_pos, n, n_blocks + 1, dtype=int))

    decisions = pd.DatetimeIndex(train_df.date + STEP)
    X_all = train_df[cols].to_numpy(dtype=np.float64)
    y_all = (train_df.label_B.to_numpy(dtype=np.float64) >= 0.5).astype(np.int64)

    oof_p: list[np.ndarray] = []
    oof_y: list[np.ndarray] = []
    block_audit: list[dict[str, Any]] = []

    for b_idx in range(len(edges) - 1):
        lo, hi = int(edges[b_idx]), int(edges[b_idx + 1])
        if hi <= lo:
            continue
        block_start = decisions[lo]
        # Strict past-only purge: label settlement time strictly before block_start.
        past_mask = (decisions + purge_td) < block_start
        n_past = int(past_mask.sum())
        if n_past < 16:
            continue
        y_past = y_all[past_mask]
        if int(y_past.sum()) < 2 or int((1 - y_past).sum()) < 2:
            continue
        p_block, _, _ = _xgb_fit_predict(X_all[past_mask], y_past, X_all[lo:hi], xgb_params, seeds)
        oof_p.append(p_block)
        oof_y.append(y_all[lo:hi])
        block_audit.append(
            {
                "block": b_idx,
                "fit_n": n_past,
                "pred_n": hi - lo,
                "latest_fit_settlement": (decisions[past_mask].max() + purge_td),
                "block_start": block_start,
            }
        )

    if not oof_p:
        return np.array([], dtype=np.float64), np.array([], dtype=np.int64), block_audit
    return np.concatenate(oof_p), np.concatenate(oof_y), block_audit


def _two_sided_purged_oof_probs(
    train_df: pd.DataFrame,
    cols: list[str],
    xgb_params: dict[str, Any],
    seeds: tuple[int, ...],
    *,
    purge_td: pd.Timedelta = HORIZON,
) -> tuple[np.ndarray, np.ndarray]:
    """Legacy two-sided purged K-fold inside the training window (for archive comparison only)."""
    n = len(train_df)
    n_splits = min(4, max(3, n // 35))
    edges = np.linspace(0, n, n_splits + 1, dtype=int)
    dates = train_df.date.to_numpy()
    purge_ns = np.timedelta64(int(purge_td.total_seconds()), "s")
    X_all = train_df[cols].to_numpy(dtype=np.float64)
    y_all = (train_df.label_B.to_numpy(dtype=np.float64) >= 0.5).astype(np.int64)

    oof_p: list[np.ndarray] = []
    oof_y: list[np.ndarray] = []
    for k in range(n_splits):
        lo, hi = int(edges[k]), int(edges[k + 1])
        if hi <= lo:
            continue
        t_lo, t_hi = dates[lo], dates[hi - 1]
        tr_mask = (dates < t_lo - purge_ns) | (dates > t_hi + purge_ns)
        if int(tr_mask.sum()) < 16:
            continue
        y_tr = y_all[tr_mask]
        if int(y_tr.sum()) < 2 or int((1 - y_tr).sum()) < 2:
            continue
        p_blk, _, _ = _xgb_fit_predict(X_all[tr_mask], y_tr, X_all[lo:hi], xgb_params, seeds)
        oof_p.append(p_blk)
        oof_y.append(y_all[lo:hi])
    if not oof_p:
        return np.array([], dtype=np.float64), np.array([], dtype=np.int64)
    return np.concatenate(oof_p), np.concatenate(oof_y)


def fit_and_score_fold(
    fit_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_cands: pd.DataFrame,
    cols: list[str],
    protocol: ProtocolSpec,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit one fold according to protocol and return (p_cal, expected_net_ret, audit_dict)."""
    xgb_params = protocol.xgb_params()
    X_test = test_cands[cols].to_numpy(dtype=np.float64)

    if protocol.calibration == "holdout":
        use_df = fit_df
        X_fit = use_df[cols].to_numpy(dtype=np.float64)
        y_fit = (use_df.label_B.to_numpy(dtype=np.float64) >= 0.5).astype(np.int64)
        X_cal = cal_df[cols].to_numpy(dtype=np.float64)
        y_cal = (cal_df.label_B.to_numpy(dtype=np.float64) >= 0.5).astype(np.int64)
        raw_cal, split_idx, keep = _xgb_fit_predict(X_fit, y_fit, X_cal, xgb_params, protocol.seeds)
        raw_test, _, _ = _xgb_fit_predict(X_fit, y_fit, X_test, xgb_params, protocol.seeds)
        calibrator = _MonotonicPlattCalibrator().fit_from_probs(raw_cal, y_cal)
        p_cal = calibrator.transform_probs(raw_test)
        oof_blocks: list[dict[str, Any]] = []
        cal_n, cal_pos = len(y_cal), int(y_cal.sum())
        brier_raw = compute_brier(y_cal.astype(float), raw_cal)
        brier_cal = compute_brier(y_cal.astype(float), calibrator.transform_probs(raw_cal))
        slope, intercept = float(calibrator.slope), float(calibrator.intercept)
    else:
        use_df = train_df
        X_fit = use_df[cols].to_numpy(dtype=np.float64)
        y_fit = (use_df.label_B.to_numpy(dtype=np.float64) >= 0.5).astype(np.int64)
        if protocol.calibration == "purged_oof":
            p_oof, y_oof = _two_sided_purged_oof_probs(use_df, cols, xgb_params, protocol.seeds)
            oof_blocks = []
        else:
            p_oof, y_oof, oof_blocks = _forward_purged_oof_probs(use_df, cols, xgb_params, protocol.seeds)

        raw_test, split_idx, keep = _xgb_fit_predict(X_fit, y_fit, X_test, xgb_params, protocol.seeds)
        prior = (float(y_fit.sum()) + 1.0) / (float(len(y_fit)) + 2.0)

        if len(y_oof) >= 8 and int(y_oof.sum()) >= 2 and int((1 - y_oof).sum()) >= 2:
            if protocol.calibration == "forward_oof_prior":
                calibrator = PriorAnchoredCalibrator().fit_from_probs(p_oof, y_oof, prior=prior)
            else:
                calibrator = _MonotonicPlattCalibrator().fit_from_probs(p_oof, y_oof)
            p_cal = calibrator.transform_probs(raw_test)
            cal_n, cal_pos = len(y_oof), int(y_oof.sum())
            brier_raw = compute_brier(y_oof.astype(float), p_oof)
            brier_cal = compute_brier(y_oof.astype(float), calibrator.transform_probs(p_oof))
            slope, intercept = float(calibrator.slope), float(calibrator.intercept)
        else:
            p_cal = np.full(len(X_test), prior, dtype=np.float64)
            cal_n, cal_pos = len(y_oof), int(y_oof.sum()) if len(y_oof) else 0
            brier_raw, brier_cal = None, None
            slope, intercept = 0.0, float(logit(prior))

    # Causal expected-net-return mapping strictly from settled past training wins/losses
    # (for TrendState common-unit compatibility; zero outer leakage).
    net_hist = use_df["exec_net"].to_numpy(dtype=np.float64)
    y_hist = (use_df.label_B.to_numpy(dtype=np.float64) >= 0.5).astype(bool)
    mean_win = float(net_hist[y_hist].mean()) if y_hist.any() else 0.0
    mean_loss = float(net_hist[~y_hist].mean()) if (~y_hist).any() else 0.0
    expected_net = p_cal * mean_win + (1.0 - p_cal) * mean_loss

    splits_named = {cols[idx]: cnt for idx, cnt in split_idx.items()}
    audit = {
        "protocol": protocol.name,
        "fit_n": int(len(use_df)),
        "fit_pos": int((use_df.label_B >= 0.5).sum()),
        "cal_n": int(cal_n),
        "cal_pos": int(cal_pos),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "brier_raw_cal": brier_raw,
        "brier_cal_cal": brier_cal,
        "total_splits": int(sum(splits_named.values())),
        "splits": splits_named,
        "kept_cols": int(keep.sum()),
        "mean_win_hist": mean_win,
        "mean_loss_hist": mean_loss,
        "forward_oof_blocks": oof_blocks,
    }
    return p_cal, expected_net, audit


def feature_sets(base_cols: list[str]) -> dict[str, list[str]]:
    """Pre-registered feature sets with exact equal-width sparse controls."""
    return {
        "F0_base33": list(base_cols),
        "F0_ctrl4_37": list(base_cols) + list(base_study.CONTROLS),
        "F1_engulf4h_37": list(base_cols) + ENGULF4H_COLS,
        "F2_absorb_morph4h_37": list(base_cols) + ABSORB_MORPH4H_COLS,
        "F3_mtf_absorb_37": list(base_cols) + MTF_ABSORB_COLS,
        "F4_core12_only": list(CORE12_COLS),
        "F5_core12_plus_engulf4h_16": list(CORE12_COLS) + ENGULF4H_COLS,
    }


def walk_forward_protocol(
    market: pd.DataFrame,
    trades: pd.DataFrame,
    cols_map: dict[str, list[str]],
    protocol: ProtocolSpec,
    start: pd.Timestamp,
    boundary: pd.Timestamp,
    *,
    fold_indices: tuple[int, ...] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run chronological rolling walk-forward on identical folds for all feature sets."""
    frame = market.copy()
    frame["exec_net"] = trades["net"].reindex(frame.index)
    candidates = frame.loc[frame.enter_long.eq(1)]
    all_folds = build_rolling_folds(start, boundary)
    if fold_indices is not None:
        folds = [f for f in all_folds if f["fold_index"] in fold_indices]
    else:
        folds = [f for f in all_folds if protocol.window in f["eligible_windows"]]
    if not folds:
        raise ValueError(f"No eligible folds for {protocol.name}")

    blocks: list[pd.DataFrame] = []
    audit: list[dict[str, Any]] = []

    for fold in folds:
        begin, end = fold["val_start"], fold["val_end"]
        left, split, _ = window_train_bounds(start, begin, protocol.window)
        fit = base_study.training_rows(candidates, left, split)
        cal = base_study.training_rows(candidates, split, begin)
        train = base_study.training_rows(candidates, left, begin)
        used = fit if protocol.calibration == "holdout" else train

        block = frame.loc[frame.date.between(begin, end, inclusive="left")].copy()
        block["fold"] = int(fold["fold_index"])
        # Suppress outcomes that settle at or after fold end (strict outer purge).
        block.loc[block.index + HORIZON >= end, ["label_B", "ret_B", "exec_net"]] = np.nan
        cand_mask = block.enter_long.eq(1)
        test_cands = block.loc[cand_mask].drop(columns=["label_B", "ret_B", "exec_net"])

        block["prior"] = float(used.label_B.mean())
        record: dict[str, Any] = {
            "fold": int(fold["fold_index"]),
            "protocol": asdict(protocol),
            "train_start": left,
            "cal_split": split,
            "val_start": begin,
            "val_end": end,
            "latest_settled_train": (used.date.max() + STEP + HORIZON) if not used.empty else None,
            "val_candidates": int(cand_mask.sum()),
            "models": {},
        }

        for name, cols in cols_map.items():
            p_arr = np.full(len(block), np.nan, dtype=np.float64)
            e_arr = np.full(len(block), np.nan, dtype=np.float64)
            if not test_cands.empty:
                p_c, e_c, info = fit_and_score_fold(fit, cal, train, test_cands, cols, protocol)
                p_arr[cand_mask.to_numpy()] = p_c
                e_arr[cand_mask.to_numpy()] = e_c
            else:
                info = {"status": "no_val_candidates"}
            block[f"p_{name}"] = p_arr
            block[f"exp_{name}"] = e_arr
            record["models"][name] = info

        blocks.append(block)
        audit.append(record)

    return pd.concat(blocks, verify_integrity=True), audit


def evaluate_predictions(block: pd.DataFrame, model_names: list[str]) -> dict[str, Any]:
    """Compare Brier, Log-Loss, ECE, within-fold AUC, and cross-fold probability stability."""
    rows = block.loc[block.enter_long.eq(1) & block.label_B.notna()]
    y = rows.label_B.to_numpy(dtype=np.float64)
    q_groups = quarters(rows.index)
    out: dict[str, Any] = {}

    all_names = ["prior", *model_names]
    p_base = np.clip(rows[f"p_{model_names[0]}"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
    loss_base = (p_base - y) ** 2

    for name in all_names:
        col = "prior" if name == "prior" else f"p_{name}"
        p = np.clip(rows[col].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
        brier_vec = (p - y) ** 2
        ll_vec = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        diff = brier_vec - loss_base

        # Fold-level AUC (strictly within fold to isolate ranking from intercept shifts)
        auc_by_fold: dict[int, float] = {}
        brier_by_fold: dict[int, float] = {}
        prob_std_by_fold: dict[int, float] = {}
        prob_mean_by_fold: dict[int, float] = {}
        for fold_id, part in rows.groupby("fold"):
            pf = np.clip(part[col].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
            yf = part.label_B.to_numpy(dtype=np.float64)
            brier_by_fold[int(fold_id)] = float(np.mean((pf - yf) ** 2))
            prob_std_by_fold[int(fold_id)] = float(np.std(pf))
            prob_mean_by_fold[int(fold_id)] = float(np.mean(pf))
            w = pf[yf >= 0.5]
            m = pf[yf < 0.5]
            if len(w) and len(m):
                auc_by_fold[int(fold_id)] = float((np.sign(w[:, None] - m).mean() + 1.0) / 2.0)

        # 5-bin ECE on settled candidates
        bins = np.linspace(0.0, 1.0, 6)
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:], strict=True):
            mask = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
            if mask.any():
                ece += float(mask.mean()) * abs(float(p[mask].mean()) - float(y[mask].mean()))

        # Rank correlation between expected_net and realized exec_net (if available)
        rank_ic = None
        if name != "prior" and f"exp_{name}" in rows.columns:
            e = rows[f"exp_{name}"].to_numpy(dtype=np.float64)
            r = rows["exec_net"].to_numpy(dtype=np.float64)
            if np.std(e) > 1e-12 and np.std(r) > 1e-12:
                rank_ic = float(pd.Series(e).corr(pd.Series(r), method="spearman"))

        out[name] = {
            "n": int(len(rows)),
            "brier": float(brier_vec.mean()),
            "logloss": float(ll_vec.mean()),
            "ece_5bin": float(ece),
            "delta_brier_vs_base": float(diff.mean()),
            "delta_brier_ci": paired_interval(diff, q_groups) if len(set(q_groups)) >= 2 else None,
            "mean_fold_auc": float(np.mean(list(auc_by_fold.values()))) if auc_by_fold else None,
            "min_fold_auc": float(np.min(list(auc_by_fold.values()))) if auc_by_fold else None,
            "auc_by_fold": auc_by_fold,
            "brier_by_fold": brier_by_fold,
            "brier_fold_std": float(np.std(list(brier_by_fold.values()))) if brier_by_fold else None,
            "prob_mean_fold_std": float(np.std(list(prob_mean_by_fold.values()))) if prob_mean_by_fold else None,
            "zero_spread_folds": int(sum(v < 1e-9 for v in prob_std_by_fold.values())),
            "exp_net_rank_ic": rank_ic,
        }
    return out


def evaluate_tiers(block: pd.DataFrame, trades: pd.DataFrame, model_names: list[str]) -> dict[str, Any]:
    """Evaluate B50/B55/B60 and E[net] > 0 alerts using exact desktop trend deduplication + next-open execution."""
    joined = block.join(
        trades.loc[trades.index.isin(block.index[block.label_B.notna()])],
        how="left",
    )
    pool = joined.enter_long.eq(1)
    result: dict[str, Any] = {}
    for tier in TIERS:
        tier_res: dict[str, Any] = {}
        for name in model_names:
            mask = first_qualified(joined, "B", joined[f"p_{name}"].ge(tier / 100.0))
            tier_res[name] = metrics.summarize(joined, mask, pool, tier)
        result[f"B{tier}"] = tier_res

    # Also evaluate TrendState economic threshold: calibrated expected net return > 0
    econ_res: dict[str, Any] = {}
    for name in model_names:
        mask = first_qualified(joined, "B", joined[f"exp_{name}"].gt(0.0))
        econ_res[name] = metrics.summarize(joined, mask, pool, 50)
    result["E_net_gt_0"] = econ_res
    return result
