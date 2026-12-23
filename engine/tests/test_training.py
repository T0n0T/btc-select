"""Tests for T10-T12 FreqAI training, sigmoid calibration, rolling validation, and prediction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import btc_select.ml.training as training_mod
from btc_select.ml.signals import LABEL_VERSION, TIERS, with_labels
from btc_select.ml.training import predict, train
from btc_select.ml.validation import (
    ONE_YEAR,
    STEP,
    THREE_MONTHS,
    build_rolling_folds,
    split_research_and_sealed,
    summarize_window_eligibility,
)


def _make_structured_ohlcv(days: int, *, start: str = "2022-01-01") -> pd.DataFrame:
    """Create contiguous 15m UTC OHLCV bars with learnable turning-point impulses."""
    n_bars = days * 96
    dates = pd.date_range(start, periods=n_bars, freq="15min", tz="UTC")
    idx = np.arange(n_bars, dtype=np.float64)

    close = 30_000.0 + 150.0 * np.sin(idx * 2.0 * np.pi / (96.0 * 14.0))
    volume = np.full(n_bars, 100.0, dtype=np.float64)

    # Plant deterministic causal cues every 4 days (384 bars) whose 24h future close drifts up/down.
    for k in range(n_bars // 384 - 1):
        base = k * 384
        b_idx = base + 40
        s_idx = base + 232
        good_b = (k % 3) != 0
        good_s = (k % 3) != 1

        if good_b:
            volume[b_idx] = 450.0 + (k % 5) * 10.0
            close[b_idx + 1 : b_idx + 98] += np.linspace(40.0, 350.0, 97)
        else:
            volume[b_idx] = 120.0 + (k % 5) * 5.0
            close[b_idx + 1 : b_idx + 98] -= np.linspace(40.0, 350.0, 97)

        if good_s:
            volume[s_idx] = 480.0 + (k % 5) * 10.0
            close[s_idx + 1 : s_idx + 98] -= np.linspace(40.0, 350.0, 97)
        else:
            volume[s_idx] = 130.0 + (k % 5) * 5.0
            close[s_idx + 1 : s_idx + 98] += np.linspace(40.0, 350.0, 97)

    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high_p = np.maximum(open_p, close) + 25.0
    low_p = np.minimum(open_p, close) - 25.0

    # Encode a clear causal open-close impulse on signal bars for feature extraction.
    for k in range(n_bars // 384 - 1):
        base = k * 384
        b_idx = base + 40
        s_idx = base + 232
        open_p[b_idx] = close[b_idx] - (40.0 if (k % 3) != 0 else 5.0)
        high_p[b_idx] = max(open_p[b_idx], close[b_idx]) + 30.0
        low_p[b_idx] = min(open_p[b_idx], close[b_idx]) - 30.0

        open_p[s_idx] = close[s_idx] + (40.0 if (k % 3) != 1 else 5.0)
        high_p[s_idx] = max(open_p[s_idx], close[s_idx]) + 30.0
        low_p[s_idx] = min(open_p[s_idx], close[s_idx]) - 30.0

    return pd.DataFrame(
        {
            "date": dates,
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "close": close,
            "volume": volume,
        }
    )


def _install_fast_mock_strategy(
    monkeypatch,
    *,
    sparse_s: bool = False,
    czsc_helps: bool = True,
) -> None:
    """Install deterministic causal mock strategy.analyze and param_space."""

    def fake_param_space(strategy: str) -> dict[str, tuple[int, int]]:
        return {"vol_gate": (100, 300), "body_scale": (1, 3)}

    def fake_analyze(
        frame: pd.DataFrame,
        symbol: str,
        strategy: str,
        *,
        use_czsc: bool = True,
        params: dict | None = None,
    ) -> pd.DataFrame:
        df = frame.copy().reset_index(drop=True)
        n = len(df)
        if n == 0:
            return pd.DataFrame(
                columns=[
                    "date",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "trend",
                    "atr_4h",
                    "enter_long",
                    "enter_short",
                    "%body_norm",
                    "%vol_ratio",
                ]
            )

        body_scale = int((params or {}).get("body_scale", 2))
        vol_gate = int((params or {}).get("vol_gate", 200))

        # Cycle phase strictly causal wrt fixed epoch origin so slicing preserves phase.
        origin = pd.Timestamp("2022-01-01", tz="UTC")
        rel = ((df["date"] - origin) // STEP).to_numpy(dtype=np.int64)
        phase = rel % 384

        trend = np.where(phase < 192, "down", "up")
        enter_long = (phase == 40).astype(np.int64)
        if sparse_s:
            enter_short = (rel == 232).astype(np.int64)  # single candidate -> insufficient
        else:
            enter_short = (phase == 232).astype(np.int64)

        atr_4h = np.full(n, 80.0, dtype=np.float64)
        vol_ratio = df["volume"].to_numpy(dtype=np.float64) / 100.0
        body_norm = (df["close"] - df["open"]).to_numpy(dtype=np.float64) * body_scale / 40.0

        df["trend"] = pd.Series(trend, dtype=object)
        df["atr_4h"] = atr_4h
        df["enter_long"] = enter_long
        df["enter_short"] = enter_short
        df["%vol_ratio"] = vol_ratio if vol_gate <= 250 else vol_ratio * 0.1
        df["%body_norm"] = body_norm
        df["%phase_cos"] = np.cos(phase * 2.0 * np.pi / 384.0)

        if use_czsc:
            # Informative causal CZSC proxy feature derived strictly from current candle's volume/body.
            df["%czsc_bi_strength"] = (vol_ratio > 3.0).astype(np.float64) * (1.0 if czsc_helps else 0.0)
            df["%czsc_zs_pos"] = np.tanh(body_norm)

        return df

    monkeypatch.setattr(training_mod, "analyze", fake_analyze)
    monkeypatch.setattr(training_mod, "param_space", fake_param_space)


def test_rolling_folds_and_boundary_purging():
    frame = _make_structured_ohlcv(days=920)
    split = split_research_and_sealed(frame, sealed_span=ONE_YEAR)
    assert not split["research"].empty
    assert not split["sealed"].empty
    assert split["research"]["date"].max() < split["sealed_start"]
    assert split["sealed"]["date"].min() >= split["sealed_start"]

    folds = build_rolling_folds(
        split["research_start"],
        split["sealed_start"],
        min_train=ONE_YEAR,
        val_span=THREE_MONTHS,
    )
    assert len(folds) == 2
    assert folds[0]["val_end"] == folds[1]["val_start"]
    assert folds[-1]["val_end"] == split["sealed_start"]

    elig, common = summarize_window_eligibility(folds, split["research_start"], split["sealed_start"])
    assert elig["1y"]["status"] == "eligible"
    assert elig["full"]["status"] == "eligible"
    assert elig["2y"]["status"] == "skipped"
    assert elig["3y"]["status"] == "skipped"
    assert common == [0, 1]

    # Verify future 24h boundary purge across research/sealed split.
    research_labeled = with_labels(split["research"].assign(atr_4h=80.0))
    assert research_labeled["label_B"].iloc[-96:].isna().all()
    assert research_labeled["label_S"].iloc[-96:].isna().all()
    assert research_labeled["label_B"].iloc[-97] in (0.0, 1.0)


def test_insufficient_history_reports_honestly_and_predicts_nan(tmp_path: Path, monkeypatch):
    _install_fast_mock_strategy(monkeypatch)
    short_frame = _make_structured_ohlcv(days=500)
    events: list[tuple[float, str]] = []

    out_dir = tmp_path / "v_short"
    report = train(
        short_frame,
        symbol="BTC/USDT:USDT",
        strategy="Baseline",
        output=out_dir,
        trials=1,
        threads=1,
        progress=lambda p, m: events.append((p, m)),
    )

    serialized = json.dumps(report, allow_nan=False)
    assert serialized
    assert events[-1][0] == 1.0
    assert report["sealed_test"]["status"] == "skipped"
    assert report["sides"]["B"]["status"] == "insufficient"
    assert report["sides"]["S"]["status"] == "insufficient"
    assert "Insufficient history" in report["details"]
    for side in ("B", "S"):
        for tier in TIERS:
            m = report["metrics"][side][str(tier)]
            assert m["total"] == 0
            assert m["hits"] == 0
            assert m["passed"] is False

    scored = predict(short_frame.tail(500).reset_index(drop=True), "BTC/USDT:USDT", "Baseline", out_dir)
    assert scored["prob_B"].isna().all()
    assert scored["prob_S"].isna().all()


def test_independent_side_training_and_single_side_insufficient(tmp_path: Path, monkeypatch):
    _install_fast_mock_strategy(monkeypatch, sparse_s=True, czsc_helps=True)
    frame = _make_structured_ohlcv(days=920)
    events: list[tuple[float, str]] = []

    out_dir = tmp_path / "v_single_side"
    report = train(
        frame,
        symbol="BTC/USDT:USDT",
        strategy="Baseline",
        output=out_dir,
        trials=2,
        threads=1,
        progress=lambda p, m: events.append((p, m)),
    )

    # Strict JSON safety and monotonic progress.
    json.dumps(report, allow_nan=False)
    pcts = [p for p, _ in events]
    assert pcts == sorted(pcts)
    assert pcts[-1] == 1.0

    # Side B succeeds independently while side S reports insufficient samples honestly.
    assert report["sides"]["B"]["status"] == "trained"
    assert report["sides"]["S"]["status"] == "insufficient"
    assert "Insufficient S" in report["sides"]["S"]["reason"]
    assert report["label_version"] == LABEL_VERSION

    # Window comparison evaluates 1y/full on same folds and skips 2y/3y honestly.
    w_cmp = report["rolling_validation"]["window_comparison"]
    assert w_cmp["1y"]["status"] == "evaluated"
    assert w_cmp["full"]["status"] == "evaluated"
    assert w_cmp["1y"]["common_folds_evaluated"] == w_cmp["full"]["common_folds_evaluated"] == 2
    assert w_cmp["2y"]["status"] == "skipped"
    assert w_cmp["3y"]["status"] == "skipped"

    # CZSC on/off comparison ran on the same folds.
    czsc_cmp = report["rolling_validation"]["czsc_comparison"]
    assert czsc_cmp["on"]["status"] == "evaluated"
    assert czsc_cmp["off"]["status"] == "evaluated"
    assert czsc_cmp["on"]["folds_evaluated"] == czsc_cmp["off"]["folds_evaluated"] == 2

    # Brier calibration info recorded for B and sealed 70% tier passes on learnable B signal.
    assert report["sides"]["B"]["calibration"]["method"] == "sigmoid"
    assert report["sides"]["B"]["calibration"]["brier_calibrated"] is not None
    assert report["metrics"]["B"]["70"]["passed"] is True
    assert report["metrics"]["B"]["70"]["total"] >= 30
    assert report["metrics"]["S"]["70"]["passed"] is False

    # Model files exist and predict() scores B candidates in [0, 1] while S stays NaN.
    assert (out_dir / "side_B" / "inference.json").is_file()
    assert (out_dir / "side_B" / "model.json").is_file()
    assert not list(out_dir.rglob("*.joblib")) and not list(out_dir.rglob("*.pkl"))
    sealed_slice = frame.tail(365 * 96).reset_index(drop=True)
    scored = predict(sealed_slice, "BTC/USDT:USDT", "Baseline", out_dir)
    assert list(scored.index) == list(range(len(sealed_slice)))
    b_cand = scored["enter_long"].eq(1)
    assert b_cand.any()
    assert scored.loc[b_cand, "prob_B"].between(0.0, 1.0).all()
    assert scored.loc[~b_cand, "prob_B"].isna().all()
    assert scored["prob_S"].isna().all()


def test_four_and_half_year_compares_1y_2y_3y_full_on_same_folds(tmp_path: Path, monkeypatch):
    _install_fast_mock_strategy(monkeypatch, sparse_s=False, czsc_helps=True)
    frame = _make_structured_ohlcv(days=1660)  # > 1y sealed + 3y train + 3mo val

    out_dir = tmp_path / "v_4p5y"
    report = train(
        frame,
        symbol="ETH/USDT:USDT",
        strategy="Baseline",
        output=out_dir,
        trials=3,
        threads=1,
        progress=lambda p, m: None,
    )

    json.dumps(report, allow_nan=False)
    w_cmp = report["rolling_validation"]["window_comparison"]
    for win in ("1y", "2y", "3y", "full"):
        assert w_cmp[win]["status"] == "evaluated"
        assert w_cmp[win]["common_folds_evaluated"] >= 1

    # All four windows share the exact same common fold count.
    common_counts = {w_cmp[w]["common_folds_evaluated"] for w in ("1y", "2y", "3y", "full")}
    assert len(common_counts) == 1

    assert report["sides"]["B"]["status"] == "trained"
    assert report["sides"]["S"]["status"] == "trained"

    # Prediction from saved model dir reproduces finite probabilities for both B and S.
    tail_df = frame.tail(4000).reset_index(drop=True)
    scored_1 = predict(tail_df, "ETH/USDT:USDT", "Baseline", out_dir)
    scored_2 = predict(tail_df, "ETH/USDT:USDT", "Baseline", out_dir)
    b_cand = scored_1["enter_long"].eq(1)
    s_cand = scored_1["enter_short"].eq(1)
    assert b_cand.any() and s_cand.any()
    assert np.allclose(scored_1.loc[b_cand, "prob_B"], scored_2.loc[b_cand, "prob_B"])
    assert np.allclose(scored_1.loc[s_cand, "prob_S"], scored_2.loc[s_cand, "prob_S"])
    assert scored_1.loc[~b_cand, "prob_B"].isna().all()
    assert scored_1.loc[~s_cand, "prob_S"].isna().all()

    # Edge cases: slice with 0 candidates and slice with exactly 1 candidate row.
    zero_cand_df = tail_df.loc[~b_cand & ~s_cand].head(20).reset_index(drop=True)
    scored_zero = predict(zero_cand_df, "ETH/USDT:USDT", "Baseline", out_dir)
    assert scored_zero["prob_B"].isna().all()
    assert scored_zero["prob_S"].isna().all()

    one_b_idx = int(tail_df.index[b_cand][0])
    one_b_df = tail_df.iloc[one_b_idx : one_b_idx + 1].reset_index(drop=True)
    scored_one = predict(one_b_df, "ETH/USDT:USDT", "Baseline", out_dir)
    assert scored_one["prob_B"].notna().all()
    assert scored_one["prob_B"].between(0.0, 1.0).all()


def test_predict_missing_model_returns_nan(tmp_path: Path, monkeypatch):
    _install_fast_mock_strategy(monkeypatch)
    frame = _make_structured_ohlcv(days=10)
    scored = predict(frame, "BTC/USDT:USDT", "Baseline", tmp_path / "missing_dir")
    assert scored["prob_B"].isna().all()
    assert scored["prob_S"].isna().all()


def _make_baseline_waves_ohlcv(days: int, *, start: str = "2022-01-01") -> pd.DataFrame:
    """Create multi-cycle 15m waves with realistic pullbacks for real Baseline/CZSC integration."""
    n_bars = days * 96
    dates = pd.date_range(start, periods=n_bars, freq="15min", tz="UTC")
    idx = np.arange(n_bars, dtype=np.float64)
    rng = np.random.default_rng(42)

    macro = 2_000.0 * np.sin(idx * 2.0 * np.pi / (96.0 * 18.0))
    swing = 600.0 * np.sin(idx * 2.0 * np.pi / (96.0 * 2.5))
    micro = 120.0 * np.sin(idx * 2.0 * np.pi / 24.0) + rng.normal(0.0, 25.0, size=n_bars)
    close = 30_000.0 + macro + swing + micro
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    spread = np.abs(close - open_p) + 35.0
    high_p = np.maximum(open_p, close) + spread * 0.4
    low_p = np.minimum(open_p, close) - spread * 0.4
    volume = 150.0 + 60.0 * np.abs(np.sin(idx * 0.13)) + rng.uniform(0.0, 40.0, size=n_bars)
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "close": close,
            "volume": volume,
        }
    )


def test_real_baseline_strategy_end_to_end(tmp_path: Path):
    """Verify training.train + training.predict against real Baseline strategy & CZSC."""
    frame = _make_baseline_waves_ohlcv(days=840)
    out_dir = tmp_path / "v_real_baseline"
    events: list[tuple[float, str]] = []

    report = train(
        frame,
        symbol="BTC/USDT:USDT",
        strategy="Baseline",
        output=out_dir,
        trials=1,
        threads=1,
        progress=lambda p, m: events.append((p, m)),
    )

    json.dumps(report, allow_nan=False)
    assert events[-1][0] == 1.0
    assert report["rolling_validation"]["total_folds"] >= 1
    assert report["sealed_test"]["status"] == "evaluated"
    assert report["sides"]["B"]["status"] == "trained"
    assert report["sides"]["S"]["status"] == "trained"

    for side in ("B", "S"):
        for tier in TIERS:
            entry = report["metrics"][side][str(tier)]
            assert set(entry) >= {"hits", "total", "rate", "low", "high", "passed"}

    scored = predict(frame.tail(2500).reset_index(drop=True), "BTC/USDT:USDT", "Baseline", out_dir)
    for col in ("date", "trend", "atr_4h", "enter_long", "enter_short", "prob_B", "prob_S"):
        assert col in scored.columns
    for side, sig_col in (("B", "enter_long"), ("S", "enter_short")):
        cand = scored[sig_col].eq(1)
        assert cand.any()
        assert scored.loc[cand, f"prob_{side}"].between(0.0, 1.0).all()
        assert scored.loc[~cand, f"prob_{side}"].isna().all()


def test_custom_external_strategy_path_train_and_predict(tmp_path: Path):
    """Verify training and prediction with an absolute local .py Freqtrade IStrategy path."""
    strat_file = tmp_path / "CustomReversal.py"
    strat_file.write_text(
        """from pandas import DataFrame
import numpy as np
from freqtrade.strategy import IStrategy, IntParameter

class CustomReversal(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "15m"
    can_short = True
    startup_candle_count = 10

    period = IntParameter(4, 12, default=6, space="buy", optimize=True)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        p = int(self.period.value)
        ret = dataframe["close"].pct_change(p).fillna(0.0)
        dataframe["%-ret_p"] = ret
        dataframe["%-vol_z"] = (dataframe["volume"] / dataframe["volume"].rolling(20, min_periods=1).mean()) - 1.0
        dataframe["trend"] = np.where(ret < -0.002, "down", np.where(ret > 0.002, "up", "flat"))
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = ((dataframe["trend"] == "down") & (dataframe["close"] > dataframe["open"])).astype(int)
        dataframe["enter_short"] = ((dataframe["trend"] == "up") & (dataframe["close"] < dataframe["open"])).astype(int)
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe
""",
        encoding="utf-8",
    )
    frame = _make_baseline_waves_ohlcv(days=840)
    out_dir = tmp_path / "v_custom"
    report = train(
        frame,
        symbol="ETH-USDT-SWAP",
        strategy=str(strat_file),
        output=out_dir,
        trials=1,
        threads=1,
        progress=lambda p, m: None,
    )
    json.dumps(report, allow_nan=False)
    assert report["strategy"] == str(strat_file)
    assert report["sides"]["B"]["status"] == "trained"
    assert report["sides"]["S"]["status"] == "trained"

    scored = predict(frame.tail(1000).reset_index(drop=True), "ETH-USDT-SWAP", str(strat_file), out_dir)
    assert scored.loc[scored["enter_long"].eq(1), "prob_B"].between(0.0, 1.0).all()
    assert scored.loc[scored["enter_short"].eq(1), "prob_S"].between(0.0, 1.0).all()


def test_resume_from_optuna_sqlite_and_frozen_cutoff(tmp_path: Path, monkeypatch):
    """Interrupted Optuna search resumes in isolated optuna.sqlite3 with frozen data range."""
    import optuna
    import pytest

    _install_fast_mock_strategy(monkeypatch, sparse_s=False, czsc_helps=True)
    frame_full = _make_structured_ohlcv(days=922)
    frame_v1 = frame_full.iloc[:-192].reset_index(drop=True)  # 920 days
    out_dir = tmp_path / "v_resume_optuna"

    real_run_pair = training_mod._run_rolling_pair
    optuna_calls = {"count": 0, "fail_once": True}

    def flaky_run_pair(*args, **kwargs):
        optuna_calls["count"] += 1
        if optuna_calls["fail_once"] and optuna_calls["count"] == 2:
            optuna_calls["fail_once"] = False
            raise RuntimeError("simulated crash during trial 2")
        return real_run_pair(*args, **kwargs)

    monkeypatch.setattr(training_mod, "_run_rolling_pair", flaky_run_pair)

    with pytest.raises(RuntimeError, match="simulated crash during trial 2"):
        train(
            frame_v1,
            symbol="BTC/USDT:USDT",
            strategy="Baseline",
            output=out_dir,
            trials=3,
            threads=1,
            progress=lambda p, m: None,
        )

    assert (out_dir / training_mod.OPTUNA_DB_FILENAME).is_file()
    assert (out_dir / training_mod.CHECKPOINT_FILENAME).is_file()
    assert not (out_dir / training_mod.REPORT_FILENAME).is_file()

    # Simulate a leftover RUNNING trial from an abrupt process kill.
    storage = training_mod._open_optuna_storage(out_dir)
    try:
        study = optuna.load_study(study_name="strategy_search", storage=storage)
        stale = study.ask()
        stale.suggest_int("strategy__vol_gate", 100, 300)
        stale.suggest_int("strategy__body_scale", 1, 3)
        completed_before = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        assert len(completed_before) == 1
    finally:
        training_mod._dispose_optuna_storage(storage)

    # Resume with 2 extra days appended: frozen cutoff must pin data_range.end to frame_v1.
    events: list[tuple[float, str]] = []
    report = train(
        frame_full,
        symbol="BTC/USDT:USDT",
        strategy="Baseline",
        output=out_dir,
        trials=3,
        threads=1,
        progress=lambda p, m: events.append((p, m)),
    )

    assert not (out_dir / training_mod.CHECKPOINT_FILENAME).is_file()
    assert (out_dir / training_mod.REPORT_FILENAME).is_file()
    assert report["selection"]["optuna_trials_completed"] == 3
    assert report["data_range"]["total_bars"] == len(frame_v1)
    assert pd.Timestamp(report["data_range"]["end"]) == frame_v1["date"].iloc[-1]
    pcts = [p for p, _ in events]
    assert pcts == sorted(pcts)
    assert pcts[-1] == 1.0

    storage = training_mod._open_optuna_storage(out_dir)
    try:
        study = optuna.load_study(study_name="strategy_search", storage=storage)
        complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        running_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.RUNNING]
        assert len(complete_trials) == 3
        assert len(running_trials) == 0
    finally:
        training_mod._dispose_optuna_storage(storage)


def test_resume_mid_final_fit_reuses_completed_stages_and_side_b(tmp_path: Path, monkeypatch):
    """Crash after fitting side_B resumes without re-running Optuna/windows/CZSC/folds/side_B."""
    import pytest

    _install_fast_mock_strategy(monkeypatch, sparse_s=False, czsc_helps=True)
    frame = _make_structured_ohlcv(days=920)
    out_dir = tmp_path / "v_resume_stage6"

    real_fit_side = training_mod._fit_and_calibrate_side
    fail_state = {"armed": True}

    def fail_on_final_s(*args, **kwargs):
        if fail_state["armed"] and kwargs.get("side") == "S" and kwargs.get("save_dir") is not None:
            fail_state["armed"] = False
            raise RuntimeError("simulated crash during final side_S")
        return real_fit_side(*args, **kwargs)

    monkeypatch.setattr(training_mod, "_fit_and_calibrate_side", fail_on_final_s)

    with pytest.raises(RuntimeError, match="simulated crash during final side_S"):
        train(
            frame,
            symbol="BTC/USDT:USDT",
            strategy="Baseline",
            output=out_dir,
            trials=2,
            threads=1,
            progress=lambda p, m: None,
        )

    assert (out_dir / "side_B" / "inference.json").is_file()
    cp = json.loads((out_dir / training_mod.CHECKPOINT_FILENAME).read_text(encoding="utf-8"))
    assert cp["strategy_search"]["done"] is True
    assert cp["window_comparison"]["done"] is True
    assert cp["czsc_comparison"]["done"] is True
    assert cp["xgb_refinement"]["done"] is True
    assert cp["rolling_folds"]["done"] is True
    assert cp["final_models"]["B"]["done"] is True

    # Ensure earlier stages are never re-executed on resume.
    def _must_not_run(*args, **kwargs):
        raise AssertionError("Completed checkpoint stage should not re-execute on resume")

    monkeypatch.setattr(training_mod, "_run_optuna_strategy_search", _must_not_run)
    monkeypatch.setattr(training_mod, "_compare_windows", _must_not_run)
    monkeypatch.setattr(training_mod, "_compare_czsc", _must_not_run)
    monkeypatch.setattr(training_mod, "_refine_xgb_per_side", _must_not_run)
    monkeypatch.setattr(training_mod, "_collect_rolling_folds", _must_not_run)

    fitted_final_sides: list[str] = []

    def track_final_fit(*args, **kwargs):
        if kwargs.get("save_dir") is not None:
            fitted_final_sides.append(str(kwargs.get("side")))
        return real_fit_side(*args, **kwargs)

    monkeypatch.setattr(training_mod, "_fit_and_calibrate_side", track_final_fit)

    report = train(
        frame,
        symbol="BTC/USDT:USDT",
        strategy="Baseline",
        output=out_dir,
        trials=2,
        threads=1,
        progress=lambda p, m: None,
    )

    assert fitted_final_sides == ["S"]
    assert not (out_dir / training_mod.CHECKPOINT_FILENAME).is_file()
    assert report["sides"]["B"]["status"] == "trained"
    assert report["sides"]["S"]["status"] == "trained"

    scored = predict(frame.tail(1500).reset_index(drop=True), "BTC/USDT:USDT", "Baseline", out_dir)
    assert scored.loc[scored["enter_long"].eq(1), "prob_B"].between(0.0, 1.0).all()
    assert scored.loc[scored["enter_short"].eq(1), "prob_S"].between(0.0, 1.0).all()


def test_resume_rejects_mismatched_history_cutoff(tmp_path: Path, monkeypatch):
    import pytest

    _install_fast_mock_strategy(monkeypatch)
    frame = _make_structured_ohlcv(days=920)
    out_dir = tmp_path / "v_mismatch"
    out_dir.mkdir(parents=True)
    (out_dir / training_mod.CHECKPOINT_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "version": out_dir.name,
                "symbol": "BTC",
                "strategy": "Baseline",
                "trials": 1,
                "threads": 1,
                "stage": "optuna_strategy",
                "data_cutoff": {
                    "start": frame["date"].iloc[0].isoformat(),
                    "end": frame["date"].iloc[-1].isoformat(),
                    "total_bars": len(frame),
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="数据范围不一致"):
        train(
            frame.iloc[:-10].reset_index(drop=True),
            symbol="BTC/USDT:USDT",
            strategy="Baseline",
            output=out_dir,
            trials=1,
            threads=1,
            progress=lambda p, m: None,
        )


def test_monotonic_platt_calibrator_never_inverts_ranking():
    cal = training_mod._MonotonicPlattCalibrator()
    # Deliberately anti-correlated small calibration labels that would flip unconstrained Platt scaling.
    p_raw = np.linspace(0.15, 0.85, 24)
    y_anti = np.array([1] * 12 + [0] * 12, dtype=np.float64)
    cal.fit_from_probs(p_raw, y_anti)
    assert cal.slope >= 0.20
    p_out = cal.transform_probs(p_raw)
    assert np.all(np.diff(p_out) > 0.0)


def test_sparse_calendar_cal_uses_purged_oof_calibration(tmp_path: Path):
    """Verify low-frequency candidates fall back to purged OOF calibration instead of failing."""
    n = 1600
    dates = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "date": dates,
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 10.0,
            "trend": "down",
            "enter_long": 0,
            "enter_short": 0,
            "%feat_a": rng.normal(size=n),
            "%feat_b": rng.normal(size=n),
            "label_B": np.nan,
            "label_S": np.nan,
        }
    )
    # Plant 40 sparse B candidates across first 1200 bars, only 3 in last 300 bars (calendar cal sparse).
    cand_idxs = np.linspace(20, 1180, 37, dtype=int).tolist() + [1300, 1400, 1500]
    df.loc[cand_idxs, "enter_long"] = 1
    df.loc[cand_idxs, "label_B"] = [1.0 if df.loc[i, "%feat_a"] > 0 else 0.0 for i in cand_idxs]

    fit_df = df.iloc[:1200].reset_index(drop=True)
    cal_df = df.iloc[1200:].reset_index(drop=True)  # only 3 candidates -> below MIN_CAL_SAMPLES=8

    bundle, info = training_mod._fit_and_calibrate_side(
        fit_df,
        cal_df,
        side="B",
        pair="BTC/USDT",
        feature_cols=["%feat_a", "%feat_b"],
        xgb_params=training_mod.WAVE_DEFAULT_XGB_PARAMS,
        threads=1,
        work_dir=tmp_path / "work",
        save_dir=tmp_path / "save",
        full_train_df=df,
        purge_hours=24,
    )
    assert bundle is not None
    assert info["status"] == "trained"
    assert info["calibration_mode"] == "purged_oof"
    assert info["calibration_slope"] >= 0.20
    assert info["calibration_samples"] >= 20
    probs = training_mod._score_candidates_with_bundle(df, "B", bundle)
    assert np.isfinite(probs[cand_idxs]).all()
