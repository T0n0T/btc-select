#!/usr/bin/env python3
"""Compare B2 exits and replay observations against a frozen report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from btc_select.b2_exit_research import (
    FEE_RATE,
    INITIAL_RISK_ATR,
    SLIPPAGE,
    TRAIN_CUTOFF,
    B2ExitMarket,
    B2ExitPolicy,
    declared_exit_policies,
    utc_timestamp,
)
from btc_select.b2_exit_research import exit_metrics as metrics
from btc_select.b2_exit_validation import (
    DRAWS,
    SEED,
    audit_replay,
    funding_result,
    matched_opens,
    quarter,
    quarter_block_interval,
    random_comparison,
)
from btc_select.b2_research import BAR, B2Params, compute_b2_features
from btc_select.candles import COLUMNS, STEP

ARCHIVE = Path.home() / ".local/share/btc-select-research/ma-risk-4h-20261221-bbNFtj/inputs"
START = pd.Timestamp("2022-01-01T00:00:00Z")
HISTORY_END = pd.Timestamp("2026-12-21T08:00:00Z")
REPORT = ROOT / "docs/research/2026-12-21-b2-exits.md"
TRADES = ROOT / "docs/research/2026-12-21-b2-exits-trades.csv"
PRIOR_B2 = ROOT / "docs/research/2026-12-21-b2-4h-trades.csv"
FREEZE_PATTERN = r"<!-- B2 exit freeze v1 -->\s*```json\s*(.*?)\s*```"
SYMBOL = "BTC-USDT-SWAP"


def checksum(file):
    with file.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source_hashes():
    paths = [
        "engine/btc_select/b2_research.py", "engine/btc_select/b2_exit_research.py",
        "engine/btc_select/b2_exit_validation.py", "engine/btc_select/candles.py", "scripts/research-b2-exits.py",
    ]
    return {p: checksum(ROOT / p) for p in paths}


def market_digest(execution):
    digest = hashlib.sha256()
    digest.update(pd.DatetimeIndex(execution.date).as_unit("ns").asi8.astype("<i8").tobytes())
    digest.update(execution[COLUMNS[1:]].to_numpy(dtype="<f8").tobytes())
    return digest.hexdigest()


def read_freeze(path):
    match = re.search(FREEZE_PATTERN, path.read_text(encoding="utf-8"), re.DOTALL)
    return json.loads(match.group(1)) if match else None


def read_market(source, cutoff, proxy):
    if cutoff != cutoff.floor(BAR) or cutoff <= START:
        raise ValueError("Use a complete UTC 4h cutoff after 2022-01-01")
    original = pd.read_feather(source, columns=COLUMNS)
    original = original.loc[original.date.ge(START) & original.date.lt(cutoff)].copy()
    if original.empty or original.date.iloc[0] != START:
        raise ValueError("Archive must start at the frozen 2022-01-01 UTC boundary")
    resume = original.date.iloc[-1] + STEP
    if resume == cutoff:
        return original, 0, None
    if resume > cutoff:
        raise ValueError("Archive must end on the 15-minute grid before the requested cutoff")

    recent, server = fetch_confirmed(resume, cutoff, "15m", proxy)
    return pd.concat([original, recent], ignore_index=True), len(recent), server


def fetch_confirmed(resume, cutoff, period, proxy):
    step = {"15m": STEP, "4H": BAR}[period]

    def get(client, endpoint, params=None):
        for attempt in range(3):
            try:
                response = client.get("https://www.okx.com" + endpoint, params=params, timeout=15)
                response.raise_for_status()
                payload = response.json()
                if payload.get("code") != "0" or not payload.get("data"):
                    raise ValueError(f"Invalid OKX public response for {endpoint}")
                return payload["data"]
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)

    records = []
    with requests.Session() as client:
        if proxy:
            client.proxies.update(https=proxy)
        server = pd.to_datetime(int(get(client, "/api/v5/public/time")[0]["ts"]), unit="ms", utc=True)
        if cutoff > server.floor(BAR):
            raise ValueError(f"Requested boundary is later than the latest possible 4h close {server.floor(BAR)}")
        cursor = cutoff.value // 1_000_000
        while cursor > resume.value // 1_000_000:
            rows = get(client, "/api/v5/market/history-candles", {
                "instId": SYMBOL, "bar": period, "after": str(cursor), "limit": "100",
            })
            earliest = min(int(row[0]) for row in rows)
            if earliest >= cursor:
                raise ValueError("OKX pagination did not move backwards")
            for row in rows:
                date = pd.to_datetime(int(row[0]), unit="ms", utc=True)
                if resume <= date < cutoff:
                    if str(row[8]) != "1":
                        raise ValueError(f"Unconfirmed {period} bar at {date}")
                    records.append((date, *map(float, row[1:5]), float(row[6])))
            cursor = earliest
            if cursor > resume.value // 1_000_000:
                time.sleep(0.2)
    recent = pd.DataFrame(records, columns=COLUMNS).sort_values("date").reset_index(drop=True)
    expected = pd.date_range(resume, cutoff, freq=step, inclusive="left").as_unit("ns")
    if not expected.equals(pd.DatetimeIndex(recent.date).as_unit("ns")):
        raise ValueError(f"OKX did not provide every requested {period} candle exactly once")
    return recent, server


def crosscheck_native_4h(market, proxy, completed):
    reference, clock = fetch_confirmed(START, market.cutoff, "4H", proxy)
    if not pd.DatetimeIndex(reference.date).as_unit("ns").equals(pd.DatetimeIndex(market.bars.date).as_unit("ns")):
        raise AssertionError("Native and aggregated 4h bars have different timestamps")
    columns = COLUMNS[1:]
    observed = market.bars[columns].to_numpy(float)
    native = reference[columns].to_numpy(float)
    diff = native - observed
    errors = dict(zip(columns, np.abs(diff).max(axis=0), strict=True))
    bad_prices = int(np.any(abs(diff[:, :4]) > 1e-8, axis=1).sum())
    bad_volume = int((abs(diff[:, 4]) > 1e-8).sum())
    native_signals = compute_b2_features(reference).cur_b2
    disagreement = int(native_signals.ne(market.features.cur_b2).sum())
    result = (
        f"另外在 `{clock.isoformat()}` 通过 OKX 原生 4h 接口逐页获取 {len(reference):,} 根闭合 K 线交叉核验。"
        f"OHLC 超过 1e-8 的差异 {bad_prices} 根、成交量超过 1e-8 BTC 的差异 {bad_volume} 根。"
        f"各列最大绝对差为 {'、'.join(f'{name} {error:.4g}' for name, error in errors.items())}。"
        f"将原生 4h 输入同一入场公式，信号差异 {disagreement} 个。"
        f"原生数据摘要为 `{market_digest(reference)}`。执行仍使用单一 OKX 15m 成交归档。"
    )
    mismatches = np.flatnonzero((np.abs(diff) > 1e-8).any(axis=1))
    rows = []
    for index in mismatches[:8]:
        date = reference.date.iloc[index]
        values = "、".join(f"{column} {observed[index, j]:.10g} → {native[index, j]:.10g}"
                          for j, column in enumerate(columns) if abs(diff[index, j]) > 1e-8)
        overlaps = any(row["entry_time"] < date + BAR and row["exit_time"] >= date for row in completed)
        rows.append([date.isoformat(), values, "是" if overlaps else "否"])
    if rows:
        result += "\n\n" + table(["4h 开盘 UTC", "差异字段（聚合 → 原生）", "与已结算 B2 持仓重叠"], rows)
        if len(mismatches) > len(rows):
            result += f"\n\n表中列出前 {len(rows)} 个差异桶，共 {len(mismatches)} 个。"
    return result


def load_funding(filename, markfile):
    if not filename or not markfile or not filename.exists() or not markfile.exists():
        empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
        return empty, empty.copy(), "缺少资金费或标记价归档，覆盖时点未知"
    funding = pd.read_csv(filename)
    funding = funding.loc[funding.instrument_name.eq(SYMBOL)]
    dates = pd.DatetimeIndex(pd.to_datetime(funding.funding_time, unit="ms", utc=True)).as_unit("ns")
    mark = pd.read_feather(markfile, columns=["date", "open"])
    rates = pd.Series(funding.funding_rate.to_numpy(float), index=dates).sort_index()
    marks = pd.Series(mark.open.to_numpy(float), index=pd.DatetimeIndex(mark.date).as_unit("ns"))
    if rates.index.has_duplicates or marks.index.has_duplicates:
        raise ValueError("Funding or mark archive has duplicate observations")
    description = (
        f"[资金费归档]({filename.resolve()}) SHA-256 `{checksum(filename)}`，"
        f"[标记价归档]({markfile.resolve()}) SHA-256 `{checksum(markfile)}`"
    )
    return rates, marks, description


def default_split(market, left, right, policy, *, purge=False, include_boundary=False):
    indices = market.signal_indices(left, right + STEP if include_boundary else right)
    rows = market.replay(indices, policy, end=right, purge_boundary=purge)
    error = audit_replay(market, policy, indices, rows, end=right, purge=purge)
    return rows, error


def verify_old_baseline(rows, cutoff):
    if not PRIOR_B2.exists():
        return "未找到上一轮逐笔，未执行跨版本对照"
    old = pd.read_csv(PRIOR_B2, parse_dates=["decision_time", "exit_time"])
    old = old.loc[old.study_id.eq(B2Params().study_id) & old.decision_time.lt(min(cutoff, HISTORY_END))]
    eligible = [r for r in rows if r["decision_time"] < min(cutoff, HISTORY_END)]
    old = old.set_index("decision_time")
    if old.index.has_duplicates or set(old.index) != {r["decision_time"] for r in eligible}:
        raise AssertionError("B2 candidate set differs from the previous frozen entry")
    checked = 0
    for row in eligible:
        expected = old.loc[row["decision_time"]]
        if row["status"] == "closed" and expected.status == "executed_closed":
            if row["exit_time"] != expected.exit_time or not np.isclose(
                row["net_return"], expected.net_return, rtol=0, atol=1e-12
            ):
                raise AssertionError("Fixed 24h baseline differs from previous replay")
            checked += 1
    return f"与上一轮 4h 默认入场的 {len(eligible)} 个信号一致，重算 {checked} 笔固定 24h 交易的退出时间与收益"


def percent(number, digits=3):
    return f"{number:.{digits}%}" if np.isfinite(number) else "—"


def display(number, digits=3):
    if np.isposinf(number):
        return "∞"
    return f"{number:.{digits}f}" if np.isfinite(number) else "—"


def table(headers, rows):
    return "\n".join(
        "|" + " | ".join(map(str, items)) + "|" for items in (headers, ["---"] * len(headers), *rows)
    )


def summary_row(name, data):
    return [
        name, data["signals"], data["closed"], data["wins"], percent(data["win_rate"], 1),
        percent(data["mean"]), percent(data["median"]), display(data["avg_win_loss"]),
        display(data["profit_factor"]), display(data["mean_r"]), percent(data["worst"]),
        display(data["median_hours"], 2), f"{data['overlaps']} / {data['censored']} / {data['unfilled']}",
    ]


def selection(development, policies):
    # If an outcome window extends across the cutoff under any exit, remove the
    # whole opportunity from the ranking. A skipped position contributes zero.
    exclude = {r["decision_time"] for rows in development.values() for r in rows if r["period_purged"]}
    scores = {}
    for policy in policies[1:]:
        eligible = [row for row in development[policy.name] if row["decision_time"] not in exclude]
        values = [row["net_return"] if row["status"] == "closed" else 0 for row in eligible]
        if values:
            scores[policy.name] = float(np.mean(values))
    if not scores:
        raise ValueError("No comparable development opportunities")
    return max((p for p in policies[1:] if p.name in scores), key=lambda p: scores[p.name]), scores, exclude


def paired_comparison(baseline, candidate, start, end):
    def contributions(rows):
        return {
            row["decision_time"]: row["net_return"] if row["status"] == "closed" else 0.0
            for row in rows if row["status"] in {"closed", "overlap_suppressed"}
        }

    left, right = contributions(baseline), contributions(candidate)
    times = sorted(left.keys() & right.keys())
    values = [right[t] - left[t] for t in times]
    out = quarter_block_interval(times, values, start, end)
    return out | {"mean": np.mean(values) if values else np.nan, "count": len(times)}


def quarter_rows(baseline, candidate, start, end):
    rows = []
    for period in pd.period_range(quarter(start), quarter(end - STEP), freq="Q"):
        left, right = (metrics([r for r in trades if quarter(r["decision_time"]) == period])
                       for trades in (baseline, candidate))
        rows.append([
            period, left["signals"], left["closed"], percent(left["mean"]), right["closed"],
            percent(right["mean"]), display(right["avg_win_loss"]), display(right["profit_factor"]),
        ])
    return rows


def outcome_examples(development, holdout, baseline, chosen):
    cases = []
    dev_without_best = np.nan
    for label, splits in (("开发", development), ("历史留出", holdout)):
        original = {r["decision_time"]: r for r in splits[baseline.name] if r["status"] == "closed"}
        matched = [r for r in splits[chosen.name] if r["status"] == "closed" and r["decision_time"] in original]
        if not matched:
            continue

        deltas = {r["decision_time"]: r["net_return"] - original[r["decision_time"]]["net_return"] for r in matched}
        best_time = max(deltas, key=deltas.__getitem__)
        best = next(r for r in matched if r["decision_time"] == best_time)
        examples = [best]
        if label == "开发" and len(matched) > 1:
            dev_without_best = np.mean([value for date, value in deltas.items() if date != best_time])
        if label == "历史留出" and len(matched) > 1:
            worst_time = min(deltas, key=deltas.__getitem__)
            examples.append(next(r for r in matched if r["decision_time"] == worst_time))
        for row in examples:
            cases.append([
                label, row["decision_time"].strftime("%Y-%m-%d %H:%M"),
                percent(original[row["decision_time"]]["net_return"]), percent(row["net_return"]),
                row["exit_reason"], display(row["holding_hours_upper"], 2),
            ])
    return cases, dev_without_best


def render(args, market, appended, server, development, holdout, freeze, scores, purge_times, audit_error,
           previous, funding_source, *, stressed, native_check):
    policies = declared_exit_policies()
    baseline, chosen = policies[0], B2ExitPolicy(**freeze["candidate"])
    left, right = holdout[baseline.name], holdout[chosen.name]
    time_audit = paired_comparison(left, right, TRAIN_CUTOFF, market.cutoff)
    n_dev = len(development[baseline.name])
    n_holdout = len(left)
    n_paths = sum(map(len, development.values())) + sum(map(len, holdout.values())) + len(stressed)
    recent_text = f"，OKX 服务时间 `{server.isoformat()}`" if server is not None else ""
    candidate_stats = metrics(right)
    holdout_mean = quarter_block_interval(
        [r["decision_time"] for r in right if r["status"] == "closed"],
        [r["net_return"] for r in right if r["status"] == "closed"], TRAIN_CUTOFF, market.cutoff,
    )
    funding_rows = []
    for policy in (baseline, chosen):
        for split_label, sample in (("开发", development[policy.name]), ("历史留出", holdout[policy.name])):
            main = metrics(sample)
            adjusted = metrics(sample, return_key="net_after_funding")
            interval = [metrics(sample, return_key=key)["mean"] for key in ("net_after_funding_low", "net_after_funding_high")]
            funding_rows.append([
                policy.name, split_label, f"{adjusted['closed']} / {main['closed']}",
                percent(adjusted["mean"]), percent(interval[0]), percent(interval[1]),
                display(adjusted["profit_factor"]),
            ])

    match_rows = []
    n_control_paths = 0
    for policy in (baseline, chosen):
        sample = holdout[policy.name]
        dates = sorted(r["decision_time"] for r in sample if r["status"] == "closed")
        draws, counts = matched_opens(market, dates, start=TRAIN_CUTOFF, end=market.cutoff,
                                      horizon=max(p.max_bars for p in policies))
        outcome = random_comparison(market, policy, sample, draws, start=TRAIN_CUTOFF, end=market.cutoff)
        if outcome is not None:
            n_control_paths += outcome["paths"]
            audit_error = max(audit_error, outcome["audit_error"])
            ci = outcome["delta_interval"]
            match_rows.append([
                policy.name, " / ".join(map(str, counts)), outcome["paths"], outcome["draws"],
                percent(outcome["random_mean"]), " 至 ".join(map(percent, outcome["draw_range"])),
                percent(outcome["delta"]), f"{percent(ci['low'])} 至 {percent(ci['high'])}",
            ])
        else:
            match_rows.append([policy.name, counts, "—", 0, "—", "—", "—", "—"])

    coverage = time_audit["active"]
    candidate_mean = candidate_stats["mean"]
    baseline_stats = metrics(left)
    closed = [row for row in right if row["status"] == "closed"]
    biggest = max((r["net_return"] for r in closed if r["net_return"] > 0), default=np.nan)
    win_share = biggest / sum(r["net_return"] for r in closed if r["net_return"] > 0) if biggest > 0 else np.nan
    without_top = (sum(r["net_return"] for r in closed) - biggest) / (len(closed) - 1) if len(closed) > 1 else np.nan
    report_path = Path(args.report).resolve()
    strategy_sources = "\n".join(f"- [{path}]({ROOT / path}) SHA-256 `{digest}`"
                                 for path, digest in freeze["source_sha256"].items())
    src_command = shlex.join([
        "engine/.venv/bin/python", "scripts/research-b2-exits.py",
        "--source", str(args.source), "--funding", str(args.funding), "--marks", str(args.marks),
        "--cutoff", market.cutoff.isoformat(), "--report", "b2-exits-replay.md", "--trades", "b2-exits-replay.csv",
        *(["--crosscheck-native"] if args.crosscheck_native else []),
    ])
    paper_command = shlex.join([
        "engine/.venv/bin/python", "scripts/research-b2-exits.py", "--paper-from", str(report_path),
        "--cutoff", "<新的已闭合 UTC 4h 边界>",
    ])
    columns = ["退出", "提醒", "结算", "盈利笔数", "胜率", "均值", "中位数", "平均盈亏比",
               "盈亏因子", "均值 R", "最差单笔", "中位持仓小时上界", "重叠 / 删失 / 未成交"]
    nums = [
        summary_row(baseline.name, baseline_stats), summary_row(chosen.name, candidate_stats),
        summary_row(f"{chosen.name} 每边 5bp 滑点", metrics(stressed)),
    ]
    reasons = "、".join(f"{key} {amount} 笔" for key, amount in candidate_stats["reasons"].items()) or "无"
    examples, dev_without_best = outcome_examples(development, holdout, baseline, chosen)
    cases = table(["区间", "信号 UTC", "24h 基线", "候选", "退出原因", "候选持仓小时"], examples)
    zero = int((market.execution.volume.eq(0) & market.execution.high.eq(market.execution.low)).sum())
    disposition = ("留出期费后均值为正，仍需新的行情验证" if candidate_mean > 0
                   else "留出期未得到费后正收益，当前没有可采用的 B2 退出")
    return f"""# BTC/USDT 4h B2 退出规则研究

## 结果

{disposition}。开发期选中 `{chosen.name}`，随后只用该方案和固定 24h 基线比较历史留出。基线单笔均值 {percent(baseline_stats['mean'])}，候选 {percent(candidate_mean)}，平均盈利与平均亏损的比值由 {display(baseline_stats['avg_win_loss'])} 变为 {display(candidate_stats['avg_win_loss'])}。留出期仅 {n_holdout} 个 B2 提醒，提供有效配对的季度为 {coverage} 个。当前已完成独立成交复算，冻结后的独立前瞻验证尚无结算样本。

## 固定研究设计

入场保持上一轮默认 B2 多头 `{B2Params().study_id}`。4h UTC 收盘判定，下一根 4h 开盘成交。仅允许一个仓位，无杠杆、保证金、强平与模型训练。每边手续费 5bp、逆向滑点 2bp，主表均值均为**扣手续费及模拟滑点，未扣资金费**。资金费另表列示。

- 开发期为 2022–2024，决策时点严格早于 `{TRAIN_CUTOFF.isoformat()}`，且结算信息须严格早于划线。比较 10 个方案，选择 9 个替代方案中开发期**每信号费后均值最大**的一组。同一机会若任一方案跨界则全部剔除，合计 {len(purge_times)} 个。单仓重叠信号在选择和配对时按零贡献计，逐笔统计的胜率与平均盈亏比只用已结算交易。并列按列举顺序。
- 历史留出从 2025-01-01 起，重新从空仓开始。候选固定后才计算。2025–2026 已在上轮 B2 研究中被看过，所以这里只是历史时间留出。资金费和 5bp 滑点只用于敏感性核查。
- 固定时间对照持有 3、6、9、12 根 4h 后按开盘价出场。结构对照为 4h 收盘跌破 `st_l` 或 `lt_r` 后下一开盘，最长 12 根。保护方案为固定 `1.5 × ATR` 止损加 `st_l` 出场、`2.5 × ATR` 追踪、或 `−1R/+2R` 与 `−1R/+3R` 两档障碍，均限 12 根。追踪的 ATR 固定在信号时，高位只在 4h 收盘后纳入，止损单向上移。
- 15m 成交价 OHLC 回放盘中障碍。已有时间或结构出场在计划开盘优先执行。其他开盘低于止损按开盘成交，跳过目标只给目标价。同根 15m 同时触及止损与目标且顺序不明时，优先按止损处理。模拟卖出统一扣滑点。盘中成交时间记作 15m 区间左端，标签在右端确认。没有数据的开盘和未结算样本分别记录。
- 风险基准 `R0 = 1.5 × 信号时 4h ATR14`，以滑点后入场价计算风险比例。实际 R 为费滑后名义收益除以初始风险比例。移动止损不改分母。只有 −1R 初始硬止损真实使用该距离。追踪组初始止损为 2.5 ATR，其余组 R0 仅用于比较。预设目标、平均盈利除以平均亏损、累计盈利除以累计亏损和实际 R 分别解释。

## 开发期筛选

共有 {n_dev} 个 B2 提醒。候选开发期每信号均值为 {percent(scores[chosen.name])}。表中均值为已结算交易均值。历史留出未用于追加搜索。

{table(columns, [summary_row(p.name, metrics(development[p.name])) for p in policies])}

## 历史留出复核

{table(columns, nums)}

候选平均盈利 {percent(candidate_stats['avg_win'])}，平均亏损 {percent(candidate_stats['avg_loss'])}。实际 R 的 P10 / 中位 / P90 为 {display(candidate_stats['p10_r'])} / {display(candidate_stats['median_r'])} / {display(candidate_stats['p90_r'])}。候选退出原因为 {reasons}，同根 15m 触碰双障碍 {candidate_stats['ambiguous']} 笔。最不利波动保守界的中位数为 {percent(candidate_stats['median_mae'])}，已确认最有利波动的中位数为 {percent(candidate_stats['median_mfe'])}。盘中退出的逐笔 MAE/MFE 同时记录已确认范围与含退出所在 15m 极值的界限，后者可能包含成交后的价格。最大赢家占正收益总和 {percent(win_share, 1)}，去掉最大赢家后剩余交易均值为 {percent(without_top)}，仅供集中度诊断。

按扣费后的平均盈亏计算，胜率为 30% 或 40% 时，平均盈亏比分别需达到 2.33 或 1.50 才能打平。候选用收盘破位退出，破位后仍需等下一开盘，没有预设的单笔止损幅度。开发期加入 1.5 ATR 硬止损的版本也未达到正收益。

配对样本 {time_audit['count']} 个，候选减基线的每信号均值为 {percent(time_audit['mean'])}。季度分块的描述性 95% 区间为 {percent(time_audit['low'])} 至 {percent(time_audit['high'])}。候选自身均值区间 {percent(holdout_mean['low'])} 至 {percent(holdout_mean['high'])}。共 {time_audit['quarters']} 季，区间通过 {DRAWS:,} 次分块重采样得到，其中 {time_audit['empty_draws']} 次没有交易可计算均值。区间未作多重比较校正，少数活跃季度不足以可靠估计尾部。

{table(["季度 UTC", "提醒", "基线结算", "基线均值", "候选结算", "候选均值", "候选平均盈亏比", "候选盈亏因子"],
       quarter_rows(left, right, TRAIN_CUTOFF, market.cutoff))}

### 逐笔差异

下表列出开发期改善最大的一笔，以及留出期改善和退步各最大的一笔。去掉开发期改善最大的一笔，候选相对基线的配对均值差为 {percent(dev_without_best)}。这解释了开发期改善对单笔路径的依赖。

{cases}

## 同条件随机对照

每个留出期已结算信号匹配同季度、UTC 时段、多头方向、可见行情阶段，并满足成熟、长线结构、月 DEA 与日 MA60 的非 B2 开盘机会。联合抽取的候选至少间隔 48 小时。随机使用相同执行、退出与费用，分块区间保留零信号季度。匹配池大小按实际交易时间顺序列示。随机均值区间是抽样结果的分位范围，超额区间以各信号的匹配均值为基准作季度重采样。

{table(["退出", "逐信号匹配机会", "实际回放控制路径", "随机抽取组数", "随机均值", "随机均值抽样 95% 范围",
        "B2 超额", "超额季度分块 95% 区间"], match_rows)}

## 资金费核查

{funding_source}。按 00/08/16 UTC 调用已实现费率和对应 15m 标记开盘价。主估计排除与入场开盘或退出开盘同一时刻的结算，区间列反映这类结算是否归入该仓位。缺费率、异常时点或缺标记价时整笔资金费结果为空，覆盖和缺失分开。历史档位及逐笔成交延迟未核实，也未模拟杠杆。资金费是结算结果，未用作入场或退出特征。

{table(["退出", "区间", "覆盖 / 结算", "含资金费均值", "边界敏感性下界", "边界敏感性上界", "含资金费盈亏因子"],
       funding_rows)}

## 数据与实现校验

单一 OKX `{SYMBOL}`，基础币 BTC 成交量。先裁剪再计算。执行档覆盖 `[{START.isoformat()}, {market.cutoff.isoformat()})`，{len(market.execution):,} 根 15m 聚合成 {len(market.bars):,} 根 4h。原始[成交归档]({args.source.resolve()}) SHA-256 `{checksum(args.source)}`。末端追加 {appended} 根交易所已确认 15m{recent_text}。输入合并摘要和代码摘要见冻结节。保留 {zero} 根零量平盘 15m 历史记录。既有归档为事后下载，交易所历史发布时间和可能修订尚未核实。

{native_check}

{previous}。独立程序先构建已知价位和出场事件，再取第一个有效事件，另按现金流复算费用与 R。核对开发、留出和滑点敏感性 {n_paths} 条路径，另核对匹配随机 {n_control_paths} 条有效路径。检查字段的最大绝对误差为 `{audit_error:.3g}`。机器可读[逐笔 CSV]({Path(args.trades).resolve()}) 保存实际成交、未成交和右删失、止损及结果区间。未接入桌面，也未修改分类标签。

Python `{platform.python_version()}`，NumPy `{np.__version__}`，pandas `{pd.__version__}`。基准提交 `{freeze['git_base']}`，本轮实现保持未提交。

{strategy_sources}

## 冻结与后续独立观察

配置于 `{freeze['frozen_at']}`（UTC）冻结，记录研究数据截止线 `{freeze['data_cutoff']}`。候选只在开发期选一次。冻结之后的新行情才准纳入独立纸面观察。当前没有这部分已结算交易。纸面回放验证代码摘要和旧行情前缀，记录信号时点和实际回放时间。下一开盘仍是模拟成交。补跑未实时采集的行情时应如实标注批量回放。当前没有常驻进程，也没有订单。

历史复算命令如下。若直连不可用可设置 `BTC_SELECT_PROXY`。

```sh
{src_command}
```

新行情可供离线观察后运行下列命令。用实际 UTC 截止线替换占位值。可用 `--trades` 将独立纸面逐笔写入指定的新路径。

```sh
{paper_command}
```

<!-- B2 exit freeze v1 -->
```json
{json.dumps(freeze, ensure_ascii=False, indent=2, sort_keys=True)}
```
"""


def write_csv(out, rows):
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.13g")


def paper(args, market, freeze, rates, marks):
    if freeze["version"] != 1 or freeze["instrument"] != SYMBOL or freeze["initial_risk_atr"] != INITIAL_RISK_ATR:
        raise ValueError("Unsupported B2 freeze")
    if freeze["source_sha256"] != source_hashes() or freeze["entry"] != json.loads(json.dumps(asdict(B2Params()))):
        raise ValueError("Frozen source or entry configuration differs")
    cutoff = utc_timestamp(freeze["data_cutoff"])
    if market.cutoff < cutoff or market_digest(market.execution.loc[market.execution.date.lt(cutoff)]) != freeze["data_sha256"]:
        raise ValueError("Loaded data lacks the exact frozen history prefix")
    begin = max(cutoff, utc_timestamp(freeze["frozen_at"])) + pd.Timedelta(nanoseconds=1)
    baseline = B2ExitPolicy(**freeze["baseline"])
    chosen = B2ExitPolicy(**freeze["candidate"])
    observed = pd.Timestamp.now(tz="UTC")
    freeze_id = hashlib.sha256(json.dumps(freeze, sort_keys=True).encode()).hexdigest()
    rows = []
    for policy in (baseline, chosen):
        sample, _ = default_split(market, begin, market.cutoff, policy, include_boundary=True)
        for row in sample:
            row.update(
                funding_result(row, rates, marks, fee=market.fee), split="paper", observed_at_utc=observed,
                freeze_id=freeze_id, observation_cutoff=market.cutoff,
            )
        rows.extend(sample)
        stats = metrics(sample)
        print(f"{policy.name}  signals={stats['signals']}  closed={stats['closed']}  "
              f"pending={stats['censored'] + stats['unfilled']}  mean={percent(stats['mean'])}")
    print(f"paper replay observed_at={observed.isoformat()} cutoff={market.cutoff.isoformat()} "
          f"eligible_decision_after={begin - pd.Timedelta(nanoseconds=1)}")
    if args.trades:
        if args.trades.exists():
            raise ValueError("Paper mode requires a new CSV path to preserve earlier evidence")
        if rows:
            write_csv(args.trades, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ARCHIVE / "trades.feather")
    parser.add_argument("--funding", type=Path, default=ARCHIVE / "funding.csv")
    parser.add_argument("--marks", type=Path, default=ARCHIVE / "marks.feather")
    parser.add_argument("--cutoff", type=utc_timestamp, default=HISTORY_END)
    parser.add_argument("--proxy", default=os.environ.get("BTC_SELECT_PROXY"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--trades", type=Path)
    parser.add_argument("--paper-from", type=Path)
    parser.add_argument("--crosscheck-native", action="store_true", help="Check aggregation against public OKX 4H")
    args = parser.parse_args()

    freeze = None
    if args.paper_from:
        freeze = read_freeze(args.paper_from)
        if freeze is None:
            parser.error("Missing B2 freeze in --paper-from")
    elif not TRAIN_CUTOFF < args.cutoff <= HISTORY_END:
        parser.error("History ends between the development split and the declared study cutoff")

    frame, appended, server = read_market(args.source, args.cutoff, args.proxy)
    market = B2ExitMarket(frame, fee=freeze["fee_rate"] if freeze else FEE_RATE,
                          slippage=freeze["slippage"] if freeze else SLIPPAGE)
    rates, marks, funding_source = load_funding(args.funding, args.marks)
    if freeze:
        paper(args, market, freeze, rates, marks)
        return
    args.report = args.report or REPORT
    args.trades = args.trades or TRADES
    inputs = {
        args.source, args.funding, args.marks, PRIOR_B2, ROOT / "docs/research/2026-12-21-b2-4h.md",
    }
    if args.report.resolve() == args.trades.resolve() or any(
        p.resolve() in {args.report.resolve(), args.trades.resolve()} for p in inputs
    ):
        parser.error("Output paths must be distinct from each other and historical inputs")
    if args.report.exists() or args.trades.exists():
        parser.error("Use new output paths to preserve an existing research freeze and trade inventory")

    policies = declared_exit_policies()
    baseline = policies[0]
    # Recompute the development indicators on the cropped prefix before selection.
    dev_market = B2ExitMarket(market.execution.loc[market.execution.date.lt(TRAIN_CUTOFF)])
    development = {}
    error = 0.0
    for policy in policies:
        rows, diff = default_split(dev_market, START, TRAIN_CUTOFF, policy, purge=True)
        development[policy.name] = rows
        error = max(diff, error)
        for row in rows:
            row.update(funding_result(row, rates, marks, fee=market.fee), split="development")
    chosen, scores, excluded = selection(development, policies)
    print(f"Historical selection fixed from development: {chosen.name} score={scores[chosen.name]:.9f}", flush=True)
    holdout = {}
    for policy in (baseline, chosen):
        rows, diff = default_split(market, TRAIN_CUTOFF, market.cutoff, policy, include_boundary=True)
        holdout[policy.name] = rows
        error = max(diff, error)
        for row in rows:
            row.update(funding_result(row, rates, marks, fee=market.fee), split="historical_holdout")
    previous = verify_old_baseline(development[baseline.name] + holdout[baseline.name], market.cutoff)
    stressed, diff = default_split(
        B2ExitMarket(market.execution, slippage=.0005), TRAIN_CUTOFF, market.cutoff, chosen, include_boundary=True,
    )
    for row in stressed:
        row["split"] = "historical_holdout_slippage_5bp"
    git = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    rows = [r for split in (development, holdout) for paths in split.values() for r in paths] + stressed
    native_check = "本次运行沿用上一轮行情来源复核，未额外拉取全量原生 4h。"
    if args.crosscheck_native:
        try:
            native_check = crosscheck_native_4h(market, args.proxy, [r for r in rows if r["status"] == "closed"])
        except (requests.RequestException, ValueError) as exc:
            native_check = f"原生 4h 数据复核未完成。{exc}"
    freeze = {
        "version": 1, "frozen_at": pd.Timestamp.now(tz="UTC").isoformat(), "data_cutoff": market.cutoff.isoformat(),
        "data_sha256": market_digest(market.execution), "source_sha256": source_hashes(), "git_base": git.stdout.strip(),
        "instrument": SYMBOL, "entry": asdict(B2Params()), "baseline": asdict(baseline), "candidate": asdict(chosen),
        "selection_ends_before": TRAIN_CUTOFF.isoformat(), "initial_risk_atr": INITIAL_RISK_ATR,
        "fee_rate": FEE_RATE, "slippage": SLIPPAGE, "random_seed": SEED, "random_draws": DRAWS,
    }
    report = render(args, market, appended, server, development, holdout, freeze, scores, excluded,
                    max(error, diff), previous, funding_source, stressed=stressed, native_check=native_check)
    write_csv(args.trades, rows)
    args.report.write_text(report, encoding="utf-8")
    print(f"Historical cutoff={market.cutoff.isoformat()} report={args.report} trades={args.trades}")


if __name__ == "__main__":
    main()
