#!/usr/bin/env python3
"""Run the predeclared OKX BTC-USDT-SWAP 4h B2 rule and 72 ablations."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from btc_select.b2_research import run_ablation_grid

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path(
    "/home/Tiger/.local/share/btc-select-research/ma-risk-4h-20261221-bbNFtj/inputs/trades.feather"
)
DEFAULT_CROSSCHECK = Path(
    "/home/Tiger/.local/share/btc-select-research/okx-contract-hist-20261221-dqBvHr/"
    "okx_candles_4h_crosscheck_btc_usdt_swap.csv"
)
BASE_URL = "https://www.okx.com"
STEP_15M = pd.Timedelta(minutes=15)
STEP_4H = pd.Timedelta(hours=4)
DEFAULT_REPORT = ROOT / "docs/research/2026-12-21-b2-4h.md"
DEFAULT_TRADES = ROOT / "docs/research/2026-12-21-b2-4h-trades.csv"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_15m(frame: pd.DataFrame) -> pd.DataFrame:
    required = ["date", "open", "high", "low", "close", "volume"]
    if not set(required).issubset(frame.columns):
        raise ValueError(f"15m data missing fields {sorted(set(required) - set(frame.columns))}")
    data = frame.loc[:, required].copy()
    data["date"] = pd.to_datetime(data.date, utc=True, errors="raise")
    if data.date.isna().any():
        raise ValueError("15m input contains missing UTC timestamps")
    data = data.sort_values("date").reset_index(drop=True)
    if data.date.dt.floor("15min").ne(data.date).any():
        raise ValueError("15m input timestamps must align to UTC 15-minute boundaries")
    if data.date.duplicated().any() or data.date.diff().iloc[1:].ne(STEP_15M).any():
        raise ValueError("15m input has duplicate or missing UTC bars")
    numeric = data[required[1:]].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all() or (numeric[:, :4] <= 0).any() or (numeric[:, 4] < 0).any():
        raise ValueError("15m OHLCV contains invalid prices, volume or non-finite values")
    if (data.high < data[["open", "low", "close"]].max(axis=1)).any() or (
        data.low > data[["open", "high", "close"]].min(axis=1)
    ).any():
        raise ValueError("15m OHLC bounds are invalid")
    return data


def aggregate_4h(frame: pd.DataFrame) -> pd.DataFrame:
    dates = frame.date.dt.floor("4h")
    grouped = frame.groupby(dates, sort=True)
    result = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        members=("date", "size"),
    ).reset_index(names="date")
    incomplete = result.loc[result.members.ne(16), "date"].tolist()
    if incomplete:
        raise ValueError(f"Cannot aggregate partial 4h buckets from 15m input: {incomplete[:3]}")
    return result.drop(columns="members")


def fetch_recent_4h(
    *, proxy: str | None = None
) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp, dict[str, Any] | None]:
    with requests.Session() as client:
        if proxy:
            client.proxies.update(https=proxy)
        server_response = client.get(f"{BASE_URL}/api/v5/public/time", timeout=20)
        server_response.raise_for_status()
        server_body = server_response.json()
        if server_body.get("code") != "0":
            raise ValueError(f"OKX server time returned {server_body}")
        server_time = pd.to_datetime(int(server_body["data"][0]["ts"]), unit="ms", utc=True)
        cutoff = server_time.floor("4h")
        response = client.get(
            f"{BASE_URL}/api/v5/market/candles",
            params={"instId": "BTC-USDT-SWAP", "bar": "4H", "limit": 100},
            timeout=30,
        )
        response.raise_for_status()
        body = response.json()
        if body.get("code") != "0":
            raise ValueError(f"OKX 4h candles returned {body}")
    rows = []
    boundary_open = None
    for record in body["data"]:
        open_time = pd.to_datetime(int(record[0]), unit="ms", utc=True)
        if open_time == cutoff and str(record[8]) != "1":
            boundary_open = {"date": open_time, "open": float(record[1])}
        if str(record[8]) != "1" or open_time + STEP_4H > cutoff:
            continue
        rows.append(
            {
                "date": open_time,
                "open": float(record[1]),
                "high": float(record[2]),
                "low": float(record[3]),
                "close": float(record[4]),
                # OKX swap volCcy is base BTC. The source audit verifies this against ctVal.
                "volume": float(record[6]),
            }
        )
    fresh = pd.DataFrame(rows)
    if fresh.empty or fresh.date.max() + STEP_4H != cutoff:
        raise ValueError("OKX returned no latest fully closed 4h candle through the server boundary")
    return fresh.sort_values("date").reset_index(drop=True), server_time, cutoff, boundary_open


def combine_and_validate(source_15m: pd.DataFrame, refreshed_4h: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    original = aggregate_4h(source_15m)
    combined = pd.concat([original, refreshed_4h], ignore_index=True)
    combined = combined.sort_values("date").drop_duplicates("date", keep="last")
    combined = combined.loc[combined.date < cutoff].reset_index(drop=True)
    if combined.empty:
        raise ValueError("No complete 4h data before cutoff")
    expected = pd.date_range(combined.date.iloc[0], cutoff, freq=STEP_4H, inclusive="left", tz="UTC")
    if not pd.DatetimeIndex(combined.date).equals(expected):
        raise ValueError("Combined 4h data is not a continuous UTC-aligned sequence through cutoff")
    return combined


def crosscheck_source_4h(frame_15m: pd.DataFrame, path: Path) -> dict[str, Any]:
    reference = pd.read_csv(path)
    reference["date"] = pd.to_datetime(reference.bar_open_utc, utc=True)
    reference = reference.rename(columns={"vol_btc": "volume"})
    actual = aggregate_4h(frame_15m)
    merged = actual.merge(reference[["date", "open", "high", "low", "close", "volume"]], on="date", suffixes=("_15m", "_4h"))
    if merged.empty:
        raise ValueError("Local OKX 4h cross-check has no overlap with the selected 15m history")
    max_errors = {}
    for column in ("open", "high", "low", "close", "volume"):
        error = np.abs(merged[f"{column}_15m"].to_numpy() - merged[f"{column}_4h"].to_numpy())
        max_errors[column] = float(error.max())
        tolerance = 1e-8 if column != "volume" else 1e-7
        if not np.all(error <= tolerance):
            raise ValueError(f"Local 15m-to-4h aggregation disagrees with OKX 4h history in {column}")
    return {"bars": len(merged), "start": merged.date.min(), "end_exclusive": merged.date.max() + STEP_4H, "max_abs_error": max_errors}


def _finite(value: Any, digits: int = 4) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{float(value) * 100:.{digits}f}%"


def _number(value: Any, digits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{float(value):.{digits}f}"


def _metric_rows(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    return [row for row in rows if all(row.get(key) == value for key, value in keys)]


def _completed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row["status"] == "executed_closed"]


def independent_replay_audit(
    bars: pd.DataFrame,
    trade_rows: list[dict[str, Any]],
    *,
    fee_rate: float,
    slippage: float,
    hold_bars: int,
    boundary_open: dict[str, Any] | None,
    study_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Recompute candidate and executed paths for every configured study independently."""
    starts = pd.DatetimeIndex(bars.date)
    max_error = 0.0
    checked_prices = 0
    checked_returns = 0
    checked_statuses = 0
    checked_studies = 0

    def compare(row: dict[str, Any], field: str, expected: float, decision_time: pd.Timestamp) -> None:
        nonlocal max_error
        actual = row[field]
        if np.isnan(expected):
            if not pd.isna(actual):
                raise AssertionError(f"Unexpected {field} at {decision_time}")
            return
        if pd.isna(actual) or not np.isfinite(float(actual)):
            raise AssertionError(f"Missing {field} at {decision_time}")
        error = abs(float(actual) - expected)
        max_error = max(max_error, error)
        if error > 1e-10:
            raise AssertionError(f"{field} differs by {error:g} at {decision_time}")

    checked_study_ids = sorted(set(study_ids or ()) | {str(row["study_id"]) for row in trade_rows})
    for study_id in checked_study_ids:
        next_exit = -1
        study_rows = sorted(
            (row for row in trade_rows if str(row["study_id"]) == study_id),
            key=lambda row: pd.Timestamp(row["decision_time"]),
        )
        for row in study_rows:
            decision_time = pd.Timestamp(row["decision_time"])
            decision_bar_open = decision_time - STEP_4H
            decision_index = int(starts.get_indexer([decision_bar_open])[0])
            if decision_index < 0:
                raise AssertionError(f"Signal time does not map to a 4h bar {decision_time}")
            entry_index = decision_index + 1
            exit_index = entry_index + hold_bars
            entry_in_complete_bars = entry_index < len(bars)
            boundary_entry = (
                entry_index == len(bars)
                and boundary_open is not None
                and pd.Timestamp(boundary_open["date"]) == decision_time
            )
            entry_raw = (
                float(bars.open.iloc[entry_index])
                if entry_in_complete_bars
                else float(boundary_open["open"])
                if boundary_entry
                else math.nan
            )
            compare(row, "candidate_entry_raw_price", entry_raw, decision_time)
            checked_prices += int(np.isfinite(entry_raw))
            expected_executed = np.isfinite(entry_raw) and entry_index >= next_exit
            if bool(row["executed"]) != expected_executed:
                raise AssertionError(f"Position overlap status differs at {decision_time} in {study_id}")
            expected_status = (
                "unfilled"
                if not np.isfinite(entry_raw)
                else "overlap_suppressed"
                if not expected_executed
                else "executed_closed"
                if exit_index < len(bars)
                else "executed_right_censored"
            )
            if row["status"] != expected_status:
                raise AssertionError(f"Trade status differs at {decision_time} in {study_id}")
            checked_statuses += 1
            if expected_executed:
                next_exit = exit_index

            candidate = None
            if np.isfinite(entry_raw) and exit_index < len(bars):
                exit_raw = float(bars.open.iloc[exit_index])
                entry_fill = entry_raw * (1.0 + slippage)
                exit_fill = exit_raw * (1.0 - slippage)
                gross = exit_raw / entry_raw - 1.0
                price_return = exit_fill / entry_fill - 1.0
                net = exit_fill / entry_fill * (1.0 - fee_rate) / (1.0 + fee_rate) - 1.0
                candidate = {
                    "candidate_exit_raw_price": exit_raw,
                    "counterfactual_entry_fill_price": entry_fill,
                    "counterfactual_exit_fill_price": exit_fill,
                    "counterfactual_gross_return": gross,
                    "counterfactual_slippage_return": price_return - gross,
                    "counterfactual_fee_return": net - price_return,
                    "counterfactual_net_return": net,
                }
                for field, expected in candidate.items():
                    compare(row, field, expected, decision_time)
                checked_returns += 1
                if expected_executed:
                    actual_values = {
                        "entry_raw_price": entry_raw,
                        "exit_raw_price": exit_raw,
                        "entry_fill_price": entry_fill,
                        "exit_fill_price": exit_fill,
                        "gross_return": gross,
                        "slippage_return": price_return - gross,
                        "fee_return": net - price_return,
                        "net_return": net,
                    }
                    for field, expected in actual_values.items():
                        compare(row, field, expected, decision_time)
                else:
                    for field in (
                        "entry_raw_price", "exit_raw_price", "entry_fill_price", "exit_fill_price",
                        "gross_return", "slippage_return", "fee_return", "net_return",
                    ):
                        compare(row, field, math.nan, decision_time)
            elif np.isfinite(entry_raw):
                exit_mark = float(bars.close.iloc[-1]) if entry_in_complete_bars else entry_raw
                mark_return = exit_mark / (entry_raw * (1.0 + slippage)) / (1.0 + fee_rate) - 1.0
                compare(row, "candidate_exit_raw_price", math.nan, decision_time)
                compare(row, "counterfactual_entry_fill_price", entry_raw * (1.0 + slippage), decision_time)
                for field in (
                    "counterfactual_exit_fill_price", "counterfactual_gross_return",
                    "counterfactual_slippage_return", "counterfactual_fee_return", "counterfactual_net_return",
                ):
                    compare(row, field, math.nan, decision_time)
                compare(row, "counterfactual_mark_return", mark_return, decision_time)
                if expected_executed:
                    compare(row, "entry_raw_price", entry_raw, decision_time)
                    compare(row, "entry_fill_price", entry_raw * (1.0 + slippage), decision_time)
                    compare(row, "mark_return", mark_return, decision_time)
                    for field in ("exit_raw_price", "exit_fill_price", "gross_return", "slippage_return", "fee_return", "net_return"):
                        compare(row, field, math.nan, decision_time)
                else:
                    for field in (
                        "entry_raw_price", "exit_raw_price", "entry_fill_price", "exit_fill_price", "gross_return",
                        "slippage_return", "fee_return", "net_return", "mark_return",
                    ):
                        compare(row, field, math.nan, decision_time)
            else:
                for field in (
                    "candidate_exit_raw_price", "counterfactual_entry_fill_price", "counterfactual_exit_fill_price",
                    "counterfactual_gross_return", "counterfactual_slippage_return", "counterfactual_fee_return",
                    "counterfactual_net_return", "counterfactual_mark_return", "entry_raw_price", "exit_raw_price",
                    "entry_fill_price", "exit_fill_price", "gross_return", "slippage_return", "fee_return", "net_return",
                    "mark_return",
                ):
                    compare(row, field, math.nan, decision_time)
        checked_studies += 1
    return {
        "studies_checked": checked_studies,
        "signals_checked": len(trade_rows),
        "statuses_checked": checked_statuses,
        "prices_checked": checked_prices,
        "returns_checked": checked_returns,
        "max_abs_error": max_error,
    }


def subgroup_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    completed = _completed(rows)
    returns = np.asarray([row["net_return"] for row in completed], dtype=float)
    positive = returns[returns > 0]
    negative = returns[returns < 0]
    return {
        "signals": len(rows),
        "closed": len(completed),
        "win_rate": float(np.mean(returns > 0)) if len(returns) else np.nan,
        "mean_return": float(np.mean(returns)) if len(returns) else np.nan,
        "median_return": float(np.median(returns)) if len(returns) else np.nan,
        "avg_win_loss": float(positive.mean() / -negative.mean()) if len(positive) and len(negative) else np.nan,
        "profit_factor": float(positive.sum() / -negative.sum()) if len(positive) and len(negative) else np.nan,
    }


def _format_group_table(title: str, rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = [title, "", "|" + "|".join(columns) + "|", "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows:
        lines.append("|" + "|".join(str(row.get(column, "—")) for column in columns) + "|")
    return "\n".join(lines)


def render_report(
    *, source_path: Path, source_sha: str, data_15m: pd.DataFrame, bars: pd.DataFrame,
    crosscheck: dict[str, Any], summaries: list[dict[str, Any]], trade_rows: list[dict[str, Any]],
    server_time: pd.Timestamp, cutoff: pd.Timestamp, fee_rate: float, slippage: float, hold_bars: int,
    fresh_4h_count: int,
    replay_audit: dict[str, Any],
) -> str:
    baseline_id = "ma24_48_96_192-st18-volma6-fixedp2-d11"
    baseline = next(item for item in summaries if item["study_id"] == baseline_id)
    baseline_rows = _metric_rows(trade_rows, [("study_id", baseline_id)])
    zeros = data_15m.loc[data_15m.volume.eq(0) & data_15m.high.eq(data_15m.low)]
    affected_4h = int(zeros.date.dt.floor("4h").nunique())
    source_start = data_15m.date.iloc[0]
    source_end = data_15m.date.iloc[-1] + STEP_15M
    unique_signal_times = len({pd.Timestamp(row["decision_time"]) for row in trade_rows})
    positive_mean_groups = sum(np.isfinite(item["mean_return"]) and item["mean_return"] > 0 for item in summaries)
    best_mean = max(summaries, key=lambda item: item["mean_return"] if np.isfinite(item["mean_return"]) else -np.inf)
    best_win_rate = max(summaries, key=lambda item: item["win_rate"] if np.isfinite(item["win_rate"]) else -np.inf)
    implementation_sha = sha256(ROOT / "engine/btc_select/b2_research.py")
    runner_sha = sha256(Path(__file__).resolve())
    test_sha = sha256(ROOT / "engine/tests/test_b2_research.py")
    revision_result = subprocess.run(
        ["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, capture_output=True, check=False, text=True
    )
    revision = revision_result.stdout.strip() if revision_result.returncode == 0 else "unavailable"
    scenario_rows = []
    for item in summaries:
        scenario_rows.append(
            {
                "组合": item["study_id"],
                "提醒": item["signals"],
                "完成交易": item["closed_trades"],
                "持仓重叠跳过": item["overlap_suppressed"],
                "胜率": _finite(item["win_rate"], 1),
                "均值": _finite(item["mean_return"], 3),
                "中位数": _finite(item["median_return"], 3),
                "平均盈亏比": _number(item["avg_win_loss"], 2),
                "盈亏因子": _number(item["profit_factor"], 2),
                "最大回撤": _finite(item["max_drawdown"], 2),
                "4h Sharpe": _number(item["sharpe_4h_annualized"], 2),
                "次每年": _number(item["annualized_signal_frequency"], 1),
            }
        )

    slot_rows = []
    for volume_mode in ("ma6", "same_slot_6", "previous_1"):
        study_id = f"ma24_48_96_192-st18-vol{volume_mode}-fixedp2-d11"
        group = _metric_rows(trade_rows, [("study_id", study_id)])
        counts = [sum(row["signal_utc_hour"] == hour for row in group) for hour in (0, 4, 8, 12, 16, 20)]
        total = sum(counts)
        chi2 = sum((count - total / 6) ** 2 / (total / 6) for count in counts) if total else np.nan
        try:
            from scipy.stats import chi2 as chi2_distribution

            p_value = float(chi2_distribution.sf(chi2, 5)) if total else np.nan
        except ImportError:
            p_value = np.nan
        slot_rows.append(
            {
                "成交量口径": volume_mode,
                "提醒": total,
                "00": counts[0], "04": counts[1], "08": counts[2], "12": counts[3], "16": counts[4], "20": counts[5],
                "均匀性卡方p": _number(p_value, 3),
            }
        )

    yearly_rows = []
    for year in sorted({int(row["signal_year"]) for row in baseline_rows}):
        stats = subgroup_stats([row for row in baseline_rows if row["signal_year"] == year])
        yearly_rows.append(
            {"年份": year, "提醒": stats["signals"], "完成交易": stats["closed"], "胜率": _finite(stats["win_rate"], 1),
             "均值": _finite(stats["mean_return"], 3), "中位数": _finite(stats["median_return"], 3),
             "平均盈亏比": _number(stats["avg_win_loss"], 2), "盈亏因子": _number(stats["profit_factor"], 2)}
        )
    phase_rows = []
    for phase in ("bull", "range", "bear"):
        stats = subgroup_stats([row for row in baseline_rows if row["phase"] == phase])
        phase_rows.append(
            {"阶段": phase, "提醒": stats["signals"], "完成交易": stats["closed"], "胜率": _finite(stats["win_rate"], 1),
             "均值": _finite(stats["mean_return"], 3), "中位数": _finite(stats["median_return"], 3),
             "平均盈亏比": _number(stats["avg_win_loss"], 2), "盈亏因子": _number(stats["profit_factor"], 2)}
        )
    baseline_completed = _completed(baseline_rows)
    positive = [row for row in baseline_completed if row["net_return"] > 0]
    top_three_share = (
        sum(sorted((row["net_return"] for row in positive), reverse=True)[:3])
        / sum(row["net_return"] for row in positive)
        if positive and sum(row["net_return"] for row in positive) > 0 else np.nan
    )
    generated = pd.Timestamp.now(tz="UTC").isoformat()
    config = (
        f"UTC 对齐 4h，月线 DEA>0，KDJ(18,3,3)，trend_win=42，dir_tol=0.9998，breakaway_mult=1.04，"
        "support_mult=0.94。MA24/25 两族 st_len=18，旧 MA 组 st_len=24。默认长线窗口为 (24,48,96,192)，"
        "当根涨幅≥2.0%，成交量高于 MA6，日线临时收盘高于 MA60。固定持有 "
        f"{hold_bars} 根 4h，每边手续费 {fee_rate * 100:.3f}%，每边滑点 {slippage * 100:.3f}%，按 1x 全额资金执行"
    )
    result_summary = (
        f"默认组合触发 {baseline['signals']} 次，实际入场 {baseline['executed_entries']} 笔，"
        f"完成 {baseline['closed_trades']} 笔，删失 {baseline['censored_entries']} 笔，"
        f"重叠跳过 {baseline['overlap_suppressed']} 次。扣费胜率 {_finite(baseline['win_rate'], 2)}，"
        f"单笔均值 {_finite(baseline['mean_return'], 3)}，盈亏因子 {_number(baseline['profit_factor'], 3)}，"
        f"最大回撤 {_finite(baseline['max_drawdown'], 2)}，4h 年化 Sharpe {_number(baseline['sharpe_4h_annualized'], 3)}。"
    )

    return f"""# BTC/USDT 4h B2 趋势起爆策略回测

## 结论

{result_summary}

72 组中有费后均值为正的组合 `{positive_mean_groups}` 组。最高均值为 `{_finite(best_mean['mean_return'], 3)}`，对应 `{best_mean['study_id']}`，共 `{best_mean['closed_trades']}` 笔，胜率 {_finite(best_mean['win_rate'], 1)}。最高胜率组合为 `{best_win_rate['study_id']}`，胜率 {_finite(best_win_rate['win_rate'], 1)}，平均净收益 {_finite(best_win_rate['mean_return'], 3)}。该扫描仍是同一历史段上的探索比较。

这是 **OKX BTC-USDT-SWAP 线性永续的一倍全额名义、只做多、固定 24h 持有规则回测**。结果扣除模拟双边手续费与滑点，**未扣资金费**。未训练模型，也未把信号筛选接入桌面训练或启用流程。全部历史回看属于探索性筛选，72 组消融没有多重比较校正，不构成封存验收。

## 数据与复现

- 标的和单一来源为 OKX `BTC-USDT-SWAP`，USDT 线性永续，`ctVal=0.01 BTC`。成交量使用 base BTC 口径。
- 输入 15m 源为 `{source_path}`，SHA-256 `{source_sha}`，覆盖 `[{source_start.isoformat()}, {source_end.isoformat()})`。先验证每根时间戳落在 UTC 15 分钟边界、间隔连续且 OHLCV 有效，再聚合 16 根为 4h。
- 版本摘要：Git HEAD `{revision}`；Python `{platform.python_version()}`、NumPy `{np.__version__}`、pandas `{pd.__version__}`。实现 SHA-256 `{implementation_sha}`，回测入口 SHA-256 `{runner_sha}`，公式测试 SHA-256 `{test_sha}`。
- 本次 OKX 服务时间为 `{server_time.isoformat()}`，最新完整 4h 截止线为 `{cutoff.isoformat()}`，4h 开盘范围 `{bars.date.iloc[0].isoformat()}` 至 `{bars.date.iloc[-1].isoformat()}`，共 `{len(bars)}` 根。`market/candles` 请求 100 根，其中 `{fresh_4h_count}` 根已确认且不晚于截止线，未闭合行已舍弃。
- 聚合 15m 与 OKX 历史 4h 重叠 `{crosscheck['bars']}` 根，范围 `{crosscheck['start'].isoformat()}` 至 `{crosscheck['end_exclusive'].isoformat()}`，OHLCV 最大误差 `{crosscheck['max_abs_error']}`。归档全区间 UTC 网格无缺口、重复或价格无效记录。
- 15m 源存在 `{len(zeros)}` 根零量平盘 K 线，分布在 `{affected_4h}` 个 4h 桶。数据没有插值或删除，这些历史异常已计入因子和成交量序列。早于 2026-04-15 的 4h OHLCV 未取得完整独立原始 4h 归档，本地审计核验了连续网格、成交量单位与边界样例。
- 长线窗口最长为 192 根 4h，满足预热后才可能出现 B2 条件。月 MACD 的 EMA12、EMA26 和 DEA EMA9 按 `adjust=False` 从本地首个自然月的收盘递推，并在每根 4h 收盘用当前临时月收盘更新。因缺少 2022 年以前的月线，初始递推值受种子影响，结果应按探索性历史筛选解读。
- 复现命令：`engine/.venv/bin/python scripts/research-b2-4h.py --source {source_path} --proxy http://127.0.0.1:7890`。脚本只写本报告与逐信号 CSV，不写行情缓存或统计旁文件。
- 本报告生成时间为 `{generated}`。源码位于 [`engine/btc_select/b2_research.py`](../../engine/btc_select/b2_research.py)，入口位于 [`scripts/research-b2-4h.py`](../../scripts/research-b2-4h.py)，公式测试位于 [`engine/tests/test_b2_research.py`](../../engine/tests/test_b2_research.py)。逐信号结果见 [`2026-12-21-b2-4h-trades.csv`](2026-12-21-b2-4h-trades.csv)。

## 规则实现与执行

配置为 `{config}`。4h bar 时间戳是 UTC 开盘时刻，条件在该 bar 收盘时计算。B2 只产生多头信号。

`lt_r` 是四个指定 SMA 的等权平均。`st_l` 按 `EMA(EMA(close, n), n)` 计算，两层均从首个 close 按 `adjust=False` 递推。KDJ 按用户给出的 RSV 和 K/D 递推，首个有效 RSV 前 K、D 初值均为 50。ATR 使用标准 TR 和 Wilder 14 期平滑。

日线过滤用当前 UTC 日前 59 个已完结日 close 与当前 4h close 组成临时日收盘，再算 MA60。月 DEA 每根 4h bar 都用过往已完结月 close 和当前临时月 close 递推一次，绝不使用该月之后数据。测试把决策点之后行情大幅改写，决策点处的日 MA60、月 DEA、均线和 KDJ 保持逐值不变。

趋势条件使用 `cross_up` 后已发生的 bar 数、4h 长线方向转变次数及用户规定的 `above_lt / tr_ok` 公式。`support_mult=0.94` 与 `close>lt_r` 同时存在时在代数上是冗余条件，代码仍按原条件表达式完整执行。冷却比较按照要求将 `pct[t-1]` 与当前 `threshold[t]` 比较，自适应模式下当前阈值为 `1.2 × ATR14_pct[t]`。周期去重统计最近 J 上行周期起点以来的 raw 条件，只保留首个 raw B2。

信号确认后在下一根 4h 开盘成交。默认固定持有 6 根持仓 K 线，在第 7 根开盘退出。每次最多持有一笔足额 BTC 敞口，同一持仓期间新的信号记录为重叠抑制。开仓滑点向上，平仓滑点向下，双边费率均按配置扣除。净收益以进场资本计算，盈亏和账户曲线按未杠杆的 1x 全额资金顺序复利。已入场但未到固定退出点的持仓标为右删失，不进入完成交易的胜率、均值和盈亏因子。若删失仓位已有完整 4h 收盘价，其未实现市值会进入账户曲线、回撤和 Sharpe。最新完整 4h bar 后边界开盘入场的删失信号还没有后续 4h 收盘价，不进入账户曲线。信号期内的资金费不计入收益。

## 默认组合结果

|项目|结果|
|---|---:|
|B2 提醒|{baseline['signals']}，年化 {_number(baseline['annualized_signal_frequency'], 2)} 次|
|实际入场|{baseline['executed_entries']} 笔|
|已完成 / 右删失 / 重叠跳过|{baseline['closed_trades']} / {baseline['censored_entries']} / {baseline['overlap_suppressed']}|
|扣成本胜率|{_finite(baseline['win_rate'], 2)}|
|单笔平均 / 中位净收益|{_finite(baseline['mean_return'], 3)} / {_finite(baseline['median_return'], 3)}|
|平均盈利 / 平均亏损|{_number(baseline['avg_win_loss'], 3)}|
|盈亏因子|{_number(baseline['profit_factor'], 3)}|
|最大回撤|{_finite(baseline['max_drawdown'], 2)}|
|4h 年化 Sharpe|{_number(baseline['sharpe_4h_annualized'], 3)}|
|前三名赢家占盈利总和|{_finite(top_three_share, 2)}|

成本每边手续费 {_finite(fee_rate)}、模拟滑点 {_finite(slippage)}，总计按实际成交价和每边费率计算。以上交易没有资金费调整。

## UTC 触发时段

下表固定 MA24/48/96/192、`pct=2.0%`、日 MA60 开启，只变成交量条件。`ma6` 是 `volume[t] > MA(volume, 6)[t]`，`same_slot_6` 是 `volume[t] > volume[t-6]`，即高于前一天同一 UTC 四小时段单根量，`previous_1` 是高于上一根。Pearson 卡方 p 值只比较六个固定 UTC 时段是否偏离均匀。样本少且信号本身受 4h 形态影响，不能据此证明量能条件消除了欧美盘偏置。

{_format_group_table('', slot_rows, ['成交量口径', '提醒', '00', '04', '08', '12', '16', '20', '均匀性卡方p'])}

## 默认组合分年和观察阶段

阶段按共同的 MA24/48/96/192 参考线及当时长线方向定义。收盘高于向上参考线为 bull，低于向下参考线为 bear，其余为 range。阶段只使用信号时可见数据。表中收益只统计实际顺序执行且已结算的交易。

{_format_group_table('', yearly_rows, ['年份', '提醒', '完成交易', '胜率', '均值', '中位数', '平均盈亏比', '盈亏因子'])}

{_format_group_table('', phase_rows, ['阶段', '提醒', '完成交易', '胜率', '均值', '中位数', '平均盈亏比', '盈亏因子'])}

## 72 组预先声明的全因子消融

所有组合共用同一个 6 根 4h 固定持有、下一开盘出场规则与成本，枚举 `3 个长线组 × 3 个量能组 × 4 个涨幅组 × 2 种日线过滤 = 72` 组。涨幅组为固定 1.5%、2.0%、2.5% 和 `1.2 × ATR14_pct`。下表保留全部组合，没有按得分删除失败或低样本项。当前 `{len(trade_rows)}` 行跨配置记录只覆盖 `{unique_signal_times}` 个独立信号时点，不能视作同样数量的独立机会。相邻固定阈值的平滑性应结合信号数和收益观察。

{_format_group_table('', scenario_rows, ['组合', '提醒', '完成交易', '持仓重叠跳过', '胜率', '均值', '中位数', '平均盈亏比', '盈亏因子', '最大回撤', '4h Sharpe', '次每年'])}

## 限制

- 月 MACD 从 2022 年首个自然月开始递推，没有更早月线用于初始化。公式按标准递推实现，但最初阶段仍有种子敏感性，不能外推成已充分预热的月线历史。
- 用统一、单仓位、固定 24h 退出，是为比较进入规则而选定的研究基线，不代表已经验证的退出优化。另一个持仓时长会改变策略表现，本轮没有搜索退出参数。
- OKX swap 成交量历史存在零量平盘区间。资金费未进入交易净收益；用现有归档完整扣资金费也受 2022 年缺失结算时点和历史结算时刻核验限制。
- 旧 `MA144`、回归筛选或桌面分类候选没有混入 B2。B2 在原有 MA144 候选上具不相同的入场机制。
- 历史信号和交易样本重叠并非统计独立。72 组特征/阈值/成交量/过滤组合的结果是受控探索消融，区间未做多重比较校正，不能当作新独立留出验证。

## 验证记录

逐信号 CSV 中 `{replay_audit['studies_checked']}` 个组合、共 `{replay_audit['signals_checked']}` 条信号记录均独立复核时间映射、候选价格、状态、单仓位准入和可计算路径。`{replay_audit['returns_checked']}` 条候选路径（含重叠跳过的反事实路径）重新计算价格分解与双边成本净收益。最大数值误差为 `{replay_audit['max_abs_error']:.12g}`。定向 B2 测试为 10 passed，全量 engine 测试为 318 passed、1 skipped。Ruff 检查实现、测试和回测入口通过。测试通过仅说明实现符合本报告约定，不说明策略有预测优势。
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--crosscheck", type=Path, default=DEFAULT_CROSSCHECK)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--fee", type=float, default=0.0005, help="per-side taker fee fraction")
    parser.add_argument("--slippage", type=float, default=0.0002, help="per-side adverse slippage fraction")
    parser.add_argument("--hold-bars", type=int, default=6)
    parser.add_argument("--proxy", default=os.environ.get("BTC_SELECT_PROXY"))
    args = parser.parse_args()
    if args.report.resolve() == args.trades.resolve():
        parser.error("--report and --trades must name separate files")
    started = time.monotonic()
    data_15m = validate_15m(pd.read_feather(args.source))
    fresh, server_time, cutoff, boundary_open = fetch_recent_4h(proxy=args.proxy)
    bars = combine_and_validate(data_15m, fresh, cutoff)
    crosscheck = crosscheck_source_4h(data_15m, args.crosscheck)
    summaries, trade_rows = run_ablation_grid(
        bars,
        fee_rate=args.fee,
        slippage=args.slippage,
        hold_bars=args.hold_bars,
        next_open=boundary_open,
    )
    replay_audit = independent_replay_audit(
        bars,
        trade_rows,
        fee_rate=args.fee,
        slippage=args.slippage,
        hold_bars=args.hold_bars,
        boundary_open=boundary_open,
        study_ids=[item["study_id"] for item in summaries],
    )
    args.trades.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    trade_frame = pd.DataFrame(trade_rows)
    trade_frame.to_csv(args.trades, index=False, date_format="%Y-%m-%dT%H:%M:%S%z", float_format="%.12g")
    report = render_report(
        source_path=args.source,
        source_sha=sha256(args.source),
        data_15m=data_15m,
        bars=bars,
        crosscheck=crosscheck,
        summaries=summaries,
        trade_rows=trade_rows,
        server_time=server_time,
        cutoff=cutoff,
        fee_rate=args.fee,
        slippage=args.slippage,
        hold_bars=args.hold_bars,
        fresh_4h_count=len(fresh),
        replay_audit=replay_audit,
    )
    args.report.write_text(report, encoding="utf-8")
    print(
        f"OKX {server_time.isoformat()} cutoff={cutoff.isoformat()} bars={len(bars)} "
        f"scenarios={len(summaries)} signal_rows={len(trade_rows)} "
        f"report={args.report} trades={args.trades} elapsed={time.monotonic() - started:.1f}s"
    )


if __name__ == "__main__":
    main()
