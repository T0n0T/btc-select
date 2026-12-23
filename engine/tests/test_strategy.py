"""Tests for T07/T08 strategy loading, causal MTF alignment, gap detection, and CZSC features."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from czsc import CZSC, Freq, RawBar

from btc_select.ml.features import compute_czsc_timeframe_features
from btc_select.strategies.loader import analyze, param_space, validate_strategy

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_STRATEGY = (REPO_ROOT / "examples" / "ExampleStrategy.py").resolve()


def _make_15m_waves(
    periods: int = 800,
    *,
    start: str = "2026-01-01",
    seed: int = 7,
) -> pd.DataFrame:
    """Create deterministic closed 15m UTC OHLCV bars with clear oscillations and waves."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=periods, freq="15min", tz="UTC")
    idx = np.arange(periods, dtype=np.float64)

    # Multi-frequency waves produce top/bottom fractals, finished strokes, zones, and up/down/flat trends.
    base = 40_000.0 + 2_200.0 * np.sin(idx * 2.0 * np.pi / 260.0) + 650.0 * np.sin(idx * 2.0 * np.pi / 38.0)
    noise = rng.normal(0.0, 55.0, size=periods)
    close = base + noise
    open_p = np.roll(close, 1)
    open_p[0] = close[0] - 20.0

    # Emphasize sharp local swings every ~20 bars so CZSC fractals/strokes/zones form cleanly.
    for i in range(6, periods, 22):
        close[i] -= 180.0
        if i + 4 < periods:
            close[i + 4] += 220.0

    spread = np.abs(rng.normal(70.0, 25.0, size=periods)) + 15.0
    high = np.maximum(open_p, close) + spread
    low = np.minimum(open_p, close) - spread
    volume = 120.0 + 40.0 * (1.0 + np.sin(idx * 0.25))

    return pd.DataFrame(
        {
            "date": dates,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def test_output_schema_preserves_index_and_input_columns() -> None:
    df = _make_15m_waves(400)
    df["extra_id"] = np.arange(100, 100 + len(df))
    custom_index = pd.Index([f"row_{i}" for i in range(len(df))], name="bar_key")
    df.index = custom_index

    out = analyze(df, "BTC", "Baseline", use_czsc=True)

    assert out.index.equals(custom_index)
    for col in ("date", "open", "high", "low", "close", "volume", "extra_id"):
        assert col in out.columns
        assert out[col].equals(df[col])

    assert "atr_4h" in out.columns
    assert pd.api.types.is_numeric_dtype(out["atr_4h"])
    assert set(out["trend"].unique()) <= {"up", "down", "flat"}
    assert set(out["enter_long"].unique()) <= {0, 1}
    assert set(out["enter_short"].unique()) <= {0, 1}
    assert out["enter_long"].notna().all()
    assert out["enter_short"].notna().all()

    pct_cols = [c for c in out.columns if isinstance(c, str) and c.startswith("%")]
    assert len(pct_cols) > 15
    for col in pct_cols:
        assert pd.api.types.is_numeric_dtype(out[col]), f"{col} must be numeric"


def test_empty_dataframe_handling() -> None:
    empty = pd.DataFrame(
        {
            "date": pd.Series(dtype="datetime64[ns, UTC]"),
            "open": pd.Series(dtype=np.float64),
            "high": pd.Series(dtype=np.float64),
            "low": pd.Series(dtype=np.float64),
            "close": pd.Series(dtype=np.float64),
            "volume": pd.Series(dtype=np.float64),
        }
    )
    out = analyze(empty, "BTC", "Baseline", use_czsc=True)
    assert out.empty
    for req in (
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "atr_4h",
        "trend",
        "enter_long",
        "enter_short",
    ):
        assert req in out.columns


def test_causal_htf_boundaries_and_no_backfill() -> None:
    # 20 days = 1920 15m bars -> 120 4h bars -> 20 1d bars
    df = _make_15m_waves(1920, start="2026-01-01")
    out = analyze(df, "BTC", "Baseline", use_czsc=True)

    # First 15 rows (00:00..03:30) occur BEFORE first 4h close (04:00) -> no bfill!
    assert out["atr_4h"].iloc[:15].isna().all()
    assert out["%-atr_pct_4h"].iloc[:15].isna().all()
    assert out["%-czsc_4h_has_fx"].iloc[:15].isna().all()

    # Row 15 (open 03:45, close 04:00) is the first bar where 00:00..04:00 4h bar is closed.
    assert np.isfinite(out["%-czsc_4h_has_fx"].iloc[15])

    # ATR(14) on 4h requires 15 closed 4h bars (14*16 + 15 = row 239 -> 15th 4h close).
    # Before row 239 (specifically row 238 at open 11:30 of day 3), atr_4h MUST still be NaN (no bfill!).
    assert out["atr_4h"].iloc[: 14 * 16 + 15].isna().all()
    assert np.isfinite(out["atr_4h"].iloc[14 * 16 + 15])
    assert out["atr_4h"].iloc[14 * 16 + 15] > 0.0

    # Daily bars: rows 0..94 (before 23:45 on day 1) have NO closed 1d bar yet -> NaN (no bfill!).
    assert out["%-czsc_1d_has_fx"].iloc[:95].isna().all()
    # Row 95 (open 23:45, close 00:00 next day) receives the first closed 1d bar!
    assert np.isfinite(out["%-czsc_1d_has_fx"].iloc[95])


def test_prefix_invariance_baseline_and_czsc_and_unclosed_htf() -> None:
    full = _make_15m_waves(900, start="2026-01-01")
    full_out = analyze(full, "BTC", "Baseline", use_czsc=True)

    # Check cutoffs covering:
    # - mid-4h unclosed bar (e.g. 245, 5 bars into a 4h candle)
    # - exact 4h close boundary (256 -> open 03:45 of 4h block)
    # - mid-1d unclosed bar (500)
    # - exact 1d close boundary (576 = 6 * 96)
    # - late bar with active CZSC strokes and zones (733)
    for cutoff in (245, 256, 500, 576, 733):
        prefix = full.iloc[:cutoff].copy()
        prefix_out = analyze(prefix, "BTC", "Baseline", use_czsc=True)

        pd.testing.assert_frame_equal(
            full_out.iloc[:cutoff].reset_index(drop=True),
            prefix_out.reset_index(drop=True),
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
        )

    # Explicitly perturb future candles inside the SAME unclosed 4h period and verify past rows are untouched.
    perturbed = full.copy()
    perturbed.loc[401:415, "close"] *= 1.35
    perturbed.loc[401:415, "high"] *= 1.40
    perturbed.loc[401:415, "low"] *= 0.80
    pert_out = analyze(perturbed, "BTC", "Baseline", use_czsc=True)

    pd.testing.assert_frame_equal(
        full_out.iloc[:401].reset_index(drop=True),
        pert_out.iloc[:401].reset_index(drop=True),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_czsc_structures_no_backfill_and_incremental_matches_batch() -> None:
    df = _make_15m_waves(1200, start="2026-01-01")
    cz_df = compute_czsc_timeframe_features(df, "BTC", "15m")

    # Early bars before 3 non-inclusive candles cannot have confirmed fractals, strokes, or zones.
    assert cz_df["%-czsc_15m_has_fx"].iloc[0] == 0.0
    assert cz_df["%-czsc_15m_has_fx"].iloc[1] == 0.0
    assert cz_df["%-czsc_15m_bars_since_fx"].iloc[0] == -1.0
    assert cz_df["%-czsc_15m_has_bi"].iloc[0] == 0.0
    assert cz_df["%-czsc_15m_has_zs"].iloc[0] == 0.0

    # Over 1200 wavy 15m bars, real CZSC must detect confirmed fractals, finished strokes, and zones.
    assert (cz_df["%-czsc_15m_has_fx"] == 1.0).any()
    assert (cz_df["%-czsc_15m_has_bi"] == 1.0).any()
    assert (cz_df["%-czsc_15m_has_zs"] == 1.0).any()
    assert set(cz_df["%-czsc_15m_bi_dir"].unique()) >= {-1.0, 1.0}

    # Newly confirmed fractal starts at bars_since_fx == 0 (never backfilled to the middle bar).
    first_fx_row = int(np.flatnonzero(cz_df["%-czsc_15m_has_fx"].to_numpy() == 1.0)[0])
    assert first_fx_row >= 2
    assert cz_df["%-czsc_15m_bars_since_fx"].iloc[first_fx_row] == 0.0

    # Incremental update path inside compute_czsc_timeframe_features must match batch CZSC(bars[:k]).
    dts_naive = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None).dt.to_pydatetime()
    bars = [
        RawBar(
            symbol="BTC",
            id=i,
            freq=Freq.F15,
            dt=dts_naive[i],
            open=float(df["open"].iloc[i]),
            close=float(df["close"].iloc[i]),
            high=float(df["high"].iloc[i]),
            low=float(df["low"].iloc[i]),
            vol=float(df["volume"].iloc[i]),
            amount=float(df["close"].iloc[i] * df["volume"].iloc[i]),
        )
        for i in range(450)
    ]
    batch_c = CZSC(bars, max_bi_num=50, min_bi_len=6)
    snap = cz_df.iloc[449]
    assert snap["%-czsc_15m_has_fx"] == (1.0 if batch_c.fx_list else 0.0)
    assert snap["%-czsc_15m_has_bi"] == (1.0 if batch_c.bi_list else 0.0)
    if batch_c.bi_list:
        expected_dir = 1.0 if batch_c.bi_list[-1].direction.name == "Up" else -1.0
        assert snap["%-czsc_15m_bi_dir"] == expected_dir

    # Feature toggle: use_czsc=False omits %-czsc_* columns.
    out_on = analyze(df.iloc[:400], "BTC", "Baseline", use_czsc=True)
    out_off = analyze(df.iloc[:400], "BTC", "Baseline", use_czsc=False)
    assert any(c.startswith("%-czsc_") for c in out_on.columns)
    assert not any(c.startswith("%-czsc_") for c in out_off.columns)


def test_linear_scaling_avoids_quadratic_replay() -> None:
    df = _make_15m_waves(4000, start="2025-11-01")
    t0 = time.perf_counter()
    out = analyze(df, "BTC", "Baseline", use_czsc=True)
    elapsed = time.perf_counter() - t0
    assert len(out) == 4000
    assert elapsed < 5.0


def test_gap_detection_15m_and_incomplete_4h_periods() -> None:
    df = _make_15m_waves(600, start="2026-01-01")
    # Drop 2 bars inside the 4h period starting at index 384 (open 2026-01-05 00:00).
    drop_indices = [386, 387]
    gapped = df.drop(index=drop_indices).reset_index(drop=True)

    out = analyze(gapped, "BTC", "Baseline", use_czsc=True)

    # Row right after the gap (previously index 388, now 386) must detect the 15m gap.
    gap_idx = 386
    assert out["%-gap_15m"].iloc[gap_idx] == 1.0
    assert out["%-gap_bars_15m"].iloc[gap_idx] == 2.0
    assert np.isnan(out["%-ret_1_15m"].iloc[gap_idx])
    assert out["enter_long"].iloc[gap_idx] == 0
    assert out["enter_short"].iloc[gap_idx] == 0

    # Because bars 386,387 were missing, the 4h candle [2026-01-05 00:00, 04:00) is incomplete and skipped.
    # At 04:00..07:30 (the next 4h window, before 07:45 closes), 4h is stale/gapped!
    stale_time = pd.Timestamp("2026-01-05 04:00:00+00:00")
    stale_pos = int(out.index[out["date"] == stale_time][0])
    assert out["%-stale_4h"].iloc[stale_pos] == 1.0
    assert out["%-gap_4h"].iloc[stale_pos] == 1.0
    # atr_4h must keep holding the last closed valid 4h ATR (not NaN or leaked from 04:00->08:00).
    prev_4h_pos = int(out.index[out["date"] == pd.Timestamp("2026-01-05 00:00:00+00:00")][0])
    assert out["atr_4h"].iloc[stale_pos] == pytest.approx(out["atr_4h"].iloc[prev_4h_pos])


def test_baseline_param_space_and_tuning_effects() -> None:
    space = param_space("Baseline")
    assert len(space) >= 4
    for name, bounds in space.items():
        assert isinstance(name, str)
        assert isinstance(bounds, tuple) and len(bounds) == 2
        low, high = bounds
        assert isinstance(low, int) and isinstance(high, int)
        assert low < high

    df = _make_15m_waves(900)
    loose = analyze(df, "BTC", "Baseline", params={"rsi_oversold": 45, "rsi_overbought": 55})
    strict = analyze(df, "BTC", "Baseline", params={"rsi_oversold": 20, "rsi_overbought": 80})
    assert (loose["enter_long"].sum() + loose["enter_short"].sum()) >= (
        strict["enter_long"].sum() + strict["enter_short"].sum()
    )
    assert loose["enter_long"].sum() > 0
    assert loose["enter_short"].sum() > 0

    with pytest.raises(ValueError):
        analyze(df, "BTC", "Baseline", params={"rsi_oversold": 999})
    with pytest.raises(ValueError):
        analyze(df, "BTC", "Baseline", params={"nonexistent_param": 5})


def test_example_strategy_import_validation_and_switching() -> None:
    strat_path = str(EXAMPLE_STRATEGY)
    validate_strategy(strat_path)

    ex_space = param_space(strat_path)
    assert "bb_period" in ex_space
    assert ex_space["bb_period"] == (14, 30)

    df = _make_15m_waves(800)
    base_out = analyze(df, "BTC", "Baseline", use_czsc=True)
    ex_out = analyze(df, "BTC", strat_path, use_czsc=True)

    assert set(ex_out["trend"].unique()) <= {"up", "down", "flat"}
    assert "atr_4h" in ex_out.columns
    assert "%-ex_rsi_15m" in ex_out.columns
    assert "%-ex_rsi_4h" in ex_out.columns
    assert "%-czsc_15m_bi_dir" in ex_out.columns

    # Switching strategies changes trend and/or candidate timings on identical market data.
    assert not base_out["trend"].equals(ex_out["trend"]) or not (
        base_out["enter_long"].equals(ex_out["enter_long"])
        and base_out["enter_short"].equals(ex_out["enter_short"])
    )

    # Prefix invariance also holds for ExampleStrategy!
    prefix_ex = analyze(df.iloc[:350].copy(), "BTC", strat_path, use_czsc=True)
    pd.testing.assert_frame_equal(
        ex_out.iloc[:350].reset_index(drop=True),
        prefix_ex.reset_index(drop=True),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_imported_freqai_hooks_and_fallback_trend(tmp_path: Path) -> None:
    strat_file = tmp_path / "FreqaiHooksStrategy.py"
    strat_file.write_text(
        """
from freqtrade.strategy import IStrategy
import talib.abstract as ta
import numpy as np

class FreqaiHooksStrategy(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "15m"
    can_short = True
    minimal_roi = {"0": 0.1}
    stoploss = -0.1

    def feature_engineering_expand_all(self, dataframe, period: int, metadata: dict, **kwargs):
        dataframe["%-hook_rsi"] = ta.RSI(dataframe, timeperiod=period)
        return dataframe

    def feature_engineering_standard(self, dataframe, metadata: dict, **kwargs):
        dataframe["%-hook_ret"] = dataframe["close"].pct_change().fillna(0.0)
        return dataframe

    def populate_indicators(self, dataframe, metadata: dict):
        return self.freqai.start(dataframe, metadata, self)

    def populate_entry_trend(self, dataframe, metadata: dict):
        dataframe["enter_long"] = np.where(dataframe["%-hook_ret"] > 0.01, 1, 0)
        dataframe["enter_short"] = np.where(dataframe["%-hook_ret"] < -0.01, 1, 0)
        return dataframe
""",
        encoding="utf-8",
    )

    validate_strategy(str(strat_file))
    assert param_space(str(strat_file)) == {}

    df = _make_15m_waves(400)
    out = analyze(df, "ETH", str(strat_file), use_czsc=False)
    assert "%-hook_ret" in out.columns
    assert "%-hook_rsi_15m_10" in out.columns
    # Fallback causal trend provided when strategy omits 'trend'.
    assert set(out["trend"].unique()) <= {"up", "down", "flat"}
    assert "atr_4h" in out.columns


def test_imported_informative_decorator_strategy_is_causal(tmp_path: Path) -> None:
    strat_file = tmp_path / "Informative4hStrategy.py"
    strat_file.write_text(
        """
from freqtrade.strategy import IStrategy, informative
import talib.abstract as ta
import numpy as np

class Informative4hStrategy(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "15m"
    can_short = True
    minimal_roi = {"0": 0.1}
    stoploss = -0.1

    @informative("4h")
    def populate_indicators_4h(self, dataframe, metadata: dict):
        dataframe["rsi"] = ta.RSI(dataframe, timeperiod=14)
        return dataframe

    def populate_indicators(self, dataframe, metadata: dict):
        dataframe["%-inf_rsi_4h"] = dataframe["rsi_4h"]
        dataframe["%-inf_rsi_15m"] = ta.RSI(dataframe, timeperiod=14)
        return dataframe

    def populate_entry_trend(self, dataframe, metadata: dict):
        dataframe["trend"] = np.where(
            dataframe["%-inf_rsi_4h"].fillna(50.0) > 52.0,
            "up",
            np.where(dataframe["%-inf_rsi_4h"].fillna(50.0) < 48.0, "down", "flat"),
        )
        dataframe["enter_long"] = np.where(
            (dataframe["trend"] == "down") & (dataframe["%-inf_rsi_15m"] < 35.0), 1, 0
        )
        dataframe["enter_short"] = np.where(
            (dataframe["trend"] == "up") & (dataframe["%-inf_rsi_15m"] > 65.0), 1, 0
        )
        return dataframe
""",
        encoding="utf-8",
    )

    validate_strategy(str(strat_file))
    df = _make_15m_waves(500)
    full_out = analyze(df, "BTC", str(strat_file), use_czsc=False)
    # Must stay NaN before 15 closed 4h bars (no bfill!)
    assert full_out["%-inf_rsi_4h"].iloc[: 14 * 16 + 15].isna().all()
    assert np.isfinite(full_out["%-inf_rsi_4h"].iloc[14 * 16 + 15])

    prefix_out = analyze(df.iloc[:350].copy(), "BTC", str(strat_file), use_czsc=False)
    pd.testing.assert_frame_equal(
        full_out.iloc[:350].reset_index(drop=True),
        prefix_out.reset_index(drop=True),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_validate_strategy_and_analyze_reject_invalid_inputs(tmp_path: Path) -> None:
    # Missing / relative / non-.py paths
    with pytest.raises(ValueError):
        validate_strategy("examples/ExampleStrategy.py")
    with pytest.raises(ValueError):
        validate_strategy(str(tmp_path / "does_not_exist.py"))
    txt = tmp_path / "not_py.txt"
    txt.write_text("x = 1", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_strategy(str(txt))

    # Syntax error
    bad_syntax = tmp_path / "BadSyntax.py"
    bad_syntax.write_text("def broken(:\n    pass\n", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_strategy(str(bad_syntax))

    # No IStrategy subclass
    no_strat = tmp_path / "NoStrat.py"
    no_strat.write_text("class Helper:\n    pass\n", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_strategy(str(no_strat))

    # Deprecated v2 interface
    v2_strat = tmp_path / "V2Strat.py"
    v2_strat.write_text(
        """
from freqtrade.strategy import IStrategy
class V2Strat(IStrategy):
    INTERFACE_VERSION = 2
    timeframe = "15m"
    stoploss = -0.1
    def populate_indicators(self, df, metadata):
        df["%-f"] = 1.0
        return df
    def populate_buy_trend(self, df, metadata):
        df["buy"] = 0
        return df
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        validate_strategy(str(v2_strat))

    # Missing %-prefixed feature columns
    no_feat = tmp_path / "NoFeat.py"
    no_feat.write_text(
        """
from freqtrade.strategy import IStrategy
class NoFeat(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "15m"
    stoploss = -0.1
    def populate_indicators(self, df, metadata):
        df["rsi"] = 50.0
        return df
    def populate_entry_trend(self, df, metadata):
        df["enter_long"] = 0
        df["enter_short"] = 0
        return df
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        validate_strategy(str(no_feat))

    # Non-numeric %-feature and invalid trend
    bad_trend = tmp_path / "BadTrend.py"
    bad_trend.write_text(
        """
from freqtrade.strategy import IStrategy
class BadTrend(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "15m"
    stoploss = -0.1
    def populate_indicators(self, df, metadata):
        df["%-ok"] = 1.0
        return df
    def populate_entry_trend(self, df, metadata):
        df["trend"] = "sideways"
        df["enter_long"] = 0
        df["enter_short"] = 0
        return df
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        validate_strategy(str(bad_trend))

    # Invalid OHLCV inputs to analyze
    df = _make_15m_waves(40)
    with pytest.raises(ValueError):
        analyze(df.drop(columns=["close"]), "BTC")
    naive = df.copy()
    naive["date"] = naive["date"].dt.tz_localize(None)
    with pytest.raises(ValueError):
        analyze(naive, "BTC")
    unsorted = df.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError):
        analyze(unsorted, "BTC")
    unclosed = df.copy()
    unclosed["is_closed"] = True
    unclosed.loc[len(unclosed) - 1, "is_closed"] = False
    with pytest.raises(ValueError):
        analyze(unclosed, "BTC")


def test_ma144_macd_reversal_strategy_valid_and_causal() -> None:
    from btc_select.ml.signals import LABEL_VERSION, WAVE_LABEL_VERSION
    from btc_select.strategies.loader import default_params, strategy_label_mode

    space = param_space("Ma144MacdReversal")
    assert set(space) == {
        "long_dev144_bps",
        "long_bear_vr_x10",
        "long_shrink_pct",
        "short_ma_dist_bps",
        "short_vol_vr_x10",
    }
    defaults = default_params("Ma144MacdReversal")
    assert defaults["long_dev144_bps"] == 180
    assert strategy_label_mode("Ma144MacdReversal") == WAVE_LABEL_VERSION
    assert strategy_label_mode("Baseline") == LABEL_VERSION

    df = _make_15m_waves(1200)
    full = analyze(df, "BTC", "Ma144MacdReversal", use_czsc=False)
    feat_cols = [c for c in full.columns if c.startswith("%") and not c.startswith("%%")]
    assert "%-h1_dev_ma144" in feat_cols
    assert "%-h1_macd_bot_div" in feat_cols
    assert "%-h1_macd_top_div" in feat_cols
    assert set(full["trend"].unique()) <= {"up", "down", "flat"}

    for cut in (961, 964):
        trunc = analyze(df.iloc[:cut].reset_index(drop=True), "BTC", "Ma144MacdReversal", use_czsc=False)
        for col in ("trend", "enter_long", "enter_short", "%-h1_dev_ma144", "%-h1_macd_bot_div", "%-h1_macd_top_div"):
            a = full[col].iloc[:cut].reset_index(drop=True)
            b = trunc[col].reset_index(drop=True)
            if pd.api.types.is_numeric_dtype(a):
                assert np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)
            else:
                assert bool((a == b).all())
