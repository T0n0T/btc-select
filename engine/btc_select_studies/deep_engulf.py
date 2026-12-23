"""Offline ablation on the original BTC Macd4hDeepReversal long candidates."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from btc_select.ml.signals import WAVE_LABEL_VERSION, first_qualified, with_labels
from btc_select.ml.training import _fit_and_calibrate_side
from btc_select.ml.training_models import _feature_columns, _score_candidates_with_bundle
from btc_select.ml.validation import build_rolling_folds, window_train_bounds
from btc_select.runtime.candles import STEP, aggregate
from btc_select.strategies.loader import analyze

from .trend_state.data import BAR, validate_history
from .trend_state.event_filters import _b2_segment
from .trend_state.replay import paired_interval, quarters

# Pin the historical R4 settings. Current wave defaults differ in column sampling and L2.
PARAMS = dict(
    dea_rank_max_pct=25, min_shrink_bars=1, min_trough_bps=30, rearm_new_trough=1, require_dif_deep=1
)
XGB = dict(
    n_estimators=90,
    max_depth=3,
    learning_rate=0.05,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=2.0,
)
YANG = {tf: f"%-yang_{tf}" for tf in ("15m", "1h", "4h")}
MARGINS = ["%-bear_body", "%-reclaim_open", "%-volume_vs_mean", "%-volume_vs_prev"]
CONTROLS = [f"%-sparse_control_{i}" for i in range(len(MARGINS))]
FEATURES = {**{tf: [col] for tf, col in YANG.items()}, "margins": MARGINS}
HORIZON = pd.Timedelta(hours=72)
SEED = 42
TIERS = (50, 55)


def engulf_flags(raw: pd.DataFrame) -> pd.DataFrame:
    """Any JSON yangEngulf close in (t-4h, t]. Group by bar OPEN, never look beyond t."""
    four = aggregate(raw, "4h")
    flags = pd.DataFrame(index=pd.DatetimeIndex(four.date + BAR, name="decision"))
    for tf, name in YANG.items():
        bars = four if tf == "4h" else aggregate(raw, tf)
        event = _b2_segment(bars)["yang_engulf"]
        flags[name] = event.groupby(bars.date.dt.floor("4h") + BAR).any().reindex(flags.index).astype(float)
    # Secondary diagnostic: give the four 4h comparisons to the tree separately.
    # Every margin is positive exactly when its clause in the JSON is true.
    prev = four.shift()
    volume_avg = four.volume.rolling(20).mean()
    scale = volume_avg.clip(lower=1e-12)
    margins = [
        (prev.open - prev.close) / prev.open,
        (four.close - prev.open) / prev.open,
        (four.volume - 0.9 * volume_avg) / scale,
        (four.volume - prev.volume) / scale,
    ]
    flags[MARGINS] = np.column_stack(margins)
    if not flags[MARGINS].gt(0).all(axis=1).eq(flags[YANG["4h"]]).all():
        raise ValueError("Continuous comparisons disagree with JSON event")
    return flags


def prepare(raw: pd.DataFrame, boundary: pd.Timestamp) -> tuple[pd.DataFrame, list[str]]:
    """Keep the original 15m time and trend eligibility at every completed 4h decision."""
    raw = validate_history(raw, boundary)
    a = analyze(raw, "BTC", "Macd4hDeepReversal", use_czsc=False, params=PARAMS)
    base = _feature_columns(a)
    exact = (a.date + STEP).dt.floor("4h").eq(a.date + STEP)
    if len(base) != 33 or a.enter_short.any() or a.loc[~exact, "enter_long"].any():
        raise ValueError("Expected the R4 long-only 33-column strategy at UTC 4h closes")
    # A 4h representation can replay the desktop deduplication only if eligibility
    # never changes in the intervening 15m rows.
    if (a.alert_eligible_B.ne(a.alert_eligible_B.shift(fill_value=False)) & ~exact).any():
        raise ValueError("Eligibility changed between 4h closes")
    out = a.loc[exact].copy()
    out.index = pd.DatetimeIndex(out.date + STEP, name="decision")
    out = out.join(engulf_flags(raw), validate="1:1")
    # Variance filtering drops all-zero columns. A marker every twelfth candidate
    # survives, but is too rare to produce a legal split in any R4 training fold.
    serial = out.enter_long.cumsum().mod(12)
    for i, col in enumerate(CONTROLS):
        out[col] = (out.enter_long.eq(1) & serial.eq(i)).astype(float)
    if not np.isfinite(out.loc[out.enter_long.eq(1), _feature_columns(out)]).all().all():
        raise ValueError("Missing factor on a deep reversal")
    return out, base


def label_market(raw: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Same desktop barrier for all 4h bars, including the random reference population."""
    bars = raw.copy()
    decisions = pd.DatetimeIndex(bars.date + STEP)
    bars["atr_4h"] = frame.atr_4h.reindex(decisions).to_numpy()
    bars["enter_long"] = decisions.isin(frame.index).astype(int)
    bars["enter_short"] = 0
    labeled = with_labels(bars, label_mode=WAVE_LABEL_VERSION)
    labeled.index = decisions
    return frame.join(labeled[["label_B", "ret_B"]], validate="1:1")


def training_rows(candidates: pd.DataFrame, start: pd.Timestamp, stop: pd.Timestamp) -> pd.DataFrame:
    """Keep only observations whose entire label has settled before the next block."""
    mask = (candidates.date >= start) & (candidates.index + HORIZON < stop)
    return candidates.loc[mask & candidates.label_B.notna()].reset_index(drop=True)


def _fit(fit, cal, train, test, cols, mode, work):
    # The archive uses two-sided purged inner OOF. Disabling its fallback gives
    # a disjoint past-only calibration holdout with the exact same model adapter.
    bundle, info = _fit_and_calibrate_side(
        fit,
        cal,
        side="B",
        pair="BTC/USDT",
        feature_cols=cols,
        xgb_params=XGB,
        threads=1,
        work_dir=work,
        full_train_df=train if mode == "archive" else None,
        purge_hours=72,
        seed=SEED,
    )
    if bundle is None:
        raise RuntimeError(info["reason"])
    mask = bundle["dk"].feature_pipeline["const"].mask
    kept = np.asarray(cols)[mask].tolist()
    booster = bundle["freqai_model"].model.get_booster()
    counts = booster.get_score(importance_type="weight")
    info["splits"] = {kept[int(k[1:])] if k not in kept else k: int(n) for k, n in counts.items()}
    info["kept_columns"] = kept
    for col in set(CONTROLS).intersection(cols):
        if col not in kept or col in info["splits"]:
            raise ValueError("Control must survive variance filtering without splitting")
    return _score_candidates_with_bundle(test, "B", bundle), info


def walk_forward(frame, base, start, boundary, mode):
    """No model selection. Each added feature group has an equal-width control."""
    if mode not in ("archive", "past_only"):
        raise ValueError(mode)
    models = {"base": [], "control": CONTROLS[:1], "control4": CONTROLS, **FEATURES}
    candidates = frame.loc[frame.enter_long.eq(1)]
    blocks, audit = [], []
    folds = [f for f in build_rolling_folds(start, boundary) if "2y" in f["eligible_windows"]]
    if not folds:
        raise ValueError("No eligible two-year training window")
    for fold in folds:
        begin, end = fold["val_start"], fold["val_end"]
        left, split, _ = window_train_bounds(start, begin, "2y")
        fit = training_rows(candidates, left, split)
        cal = training_rows(candidates, split, begin)
        train = training_rows(candidates, left, begin)
        used = train if mode == "archive" else fit
        block = frame.loc[frame.date.between(begin, end, inclusive="left")].copy()
        block["fold"] = fold["fold_index"]
        # Still score late candidates so they can consume the current trend's
        # single alert. Never consult label availability to decide whom to alert.
        block.loc[block.index + HORIZON >= end, ["label_B", "ret_B"]] = np.nan
        test = block.drop(columns=["label_B", "ret_B"])
        record = dict(
            fold=fold["fold_index"],
            start=left,
            calibration_boundary=split,
            validation_start=begin,
            validation_end=end,
            training_n=len(used),
            latest_fit_end=used.date.max() + STEP + HORIZON,
            latest_holdout_end=cal.date.max() + STEP + HORIZON,
            event_counts=used[list(YANG.values())].sum().to_dict(),
            validation_candidates=int(block.enter_long.sum()),
            models={},
        )
        block["prior"] = used.label_B.mean()
        with tempfile.TemporaryDirectory(prefix="deep_engulf_") as root:
            for name, extra in models.items():
                p, info = _fit(fit, cal, train, test, base + extra, mode, Path(root) / name)
                base_width = len(record["models"].get("base", info)["kept_columns"])
                if len(info["kept_columns"]) != base_width + len(extra):
                    raise ValueError("Mismatched width after variance filtering")
                block[f"p_{name}"] = p
                record["models"][name] = info
        blocks.append(block)
        audit.append(record)
    return pd.concat(blocks, verify_integrity=True), audit


def predictions(block: pd.DataFrame) -> dict:
    """Paired Brier comparisons on the same labeled candidates, before alert thresholds."""
    rows = block.loc[block.enter_long.eq(1) & block.label_B.notna()]
    probs = rows.filter(regex="^p_").rename(columns=lambda s: s[2:]).assign(prior=rows.prior)
    if rows.empty or not np.isfinite(probs).all().all():
        raise ValueError("Incomplete validation predictions")
    loss = probs.sub(rows.label_B, axis=0).pow(2)
    result = {}
    for name in probs:
        diff = loss[name] - loss.base
        control = "control4" if name in ("margins", "control4") else "control"
        paired = loss[name] - loss[control]
        # Compare positives and negatives from the SAME model only. An
        # intercept change at retraining must not masquerade as ranking skill.
        by_fold = {}
        for number, part in rows.groupby("fold"):
            p = probs.loc[part.index, name]
            win = p[part.label_B.eq(1)].to_numpy()
            miss = p[part.label_B.eq(0)].to_numpy()
            if len(win) and len(miss):
                by_fold[number] = (np.sign(win[:, None] - miss).mean() + 1) / 2
        result[name] = dict(
            n=len(rows),
            brier=loss[name].mean(),
            delta=diff.mean(),
            delta_ci=paired_interval(diff, quarters(rows.index)),
            control=control,
            delta_control=paired.mean(),
            delta_control_ci=paired_interval(paired, quarters(rows.index)),
            max_abs_vs_control=(probs[name] - probs[control]).abs().max(),
            brier_by_fold=loss[name].groupby(rows.fold).mean().to_dict(),
            auc_by_fold=by_fold,
            mean_fold_auc=np.mean(list(by_fold.values())) if by_fold else None,
        )
    return result


def alert_masks(block: pd.DataFrame, tier: int) -> dict[str, pd.Series]:
    """Require confirmation before consuming a trend. Apply settlement masks separately."""
    probability = block.p_base.ge(tier / 100)
    masks = {"base": first_qualified(block, "B", probability)}
    for name in ("control", "control4", *FEATURES):
        masks[f"feature_{name}"] = first_qualified(block, "B", block[f"p_{name}"].ge(tier / 100))
    for tf, col in YANG.items():
        confirm = block[col].eq(1)
        masks[f"gate_{tf}"] = first_qualified(block, "B", probability & confirm)
        masks[f"post_{tf}"] = masks["base"] & confirm
    return masks
