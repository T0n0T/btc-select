"""Ablate causal B/S direction-event features on common TrendState folds.

The experiment keeps the 4h decision clock, 24h ATR-normalized target, shallow
XGBoost parameters, calibration, policy selection, execution cost and matched
random baseline fixed.  Only the independent B/S event columns change.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1] / "engine"
sys.path.insert(0, str(ENGINE))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from btc_select.ml.validation import to_json_safe  # noqa: E402
from btc_select_studies.trend_state import data, features, metrics, replay, training, validation  # noqa: E402
from btc_select_studies.trend_state.directional_features import (  # noqa: E402
    append_directional_event_features,
)
from btc_select_studies.trend_state.prediction_metrics import prediction_summary  # noqa: E402


POLICIES = ("E2_24h", "E3_24h", "E4_24h", "E5H_24h")
TIMEFRAMES = ("15m", "1h", "4h")


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(to_json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    files = [
        Path(__file__).resolve(),
        root / "engine/btc_select_studies/trend_state/data.py",
        root / "engine/btc_select_studies/trend_state/directional_features.py",
        root / "engine/btc_select_studies/trend_state/event_filters.py",
        root / "engine/btc_select_studies/trend_state/features.py",
        root / "engine/btc_select_studies/trend_state/metrics.py",
        root / "engine/btc_select_studies/trend_state/policy.py",
        root / "engine/btc_select_studies/trend_state/prediction_metrics.py",
        root / "engine/btc_select_studies/trend_state/replay.py",
        root / "engine/btc_select_studies/trend_state/training.py",
        root / "engine/btc_select_studies/trend_state/validation.py",
        root / "engine/btc_select/strategies/macd_deep_reversal.py",
        root / "examples/indicators/crypto-adapted-b2-signals.json",
    ]
    return {path.relative_to(root).as_posix(): data.sha256(path) for path in sorted(files)}


def fmt_pct(value) -> str:
    return "n/a" if value is None else f"{float(value):+.2%}"


def fmt_number(value) -> str:
    return "n/a" if value is None else f"{float(value):+.4f}"


def fmt_bp(value) -> str:
    return "n/a" if value is None else f"{float(value):+.1f}"


def _variants(available: set[str]) -> dict[str, tuple[str, ...]]:
    variants: dict[str, tuple[str, ...]] = {"baseline": ()}
    for timeframe in TIMEFRAMES:
        if timeframe in available:
            variants[timeframe] = (timeframe,)
    if {"15m", "1h"} <= available:
        variants["15m_1h"] = ("15m", "1h")
    if {"15m", "4h"} <= available:
        variants["15m_4h"] = ("15m", "4h")
    if {"1h", "4h"} <= available:
        variants["1h_4h"] = ("1h", "4h")
    if set(TIMEFRAMES) <= available:
        variants["15m_1h_4h"] = TIMEFRAMES
    return variants


def _side(result: dict, side: str) -> dict:
    return result.get("sides", {}).get(side, {})


def _variant_rows(summary: dict) -> list[dict]:
    rows = []
    for variant, item in summary.items():
        prediction = item["prediction"]
        classification = prediction["classification"].get("p", {})
        for policy, result in item["policies"].items():
            match = result.get("matched", {})
            rows.append(
                {
                    "variant": variant,
                    "policy": policy,
                    "log_loss": classification.get("log_loss"),
                    "brier": classification.get("brier"),
                    "rank_ic": prediction["class_score"].get("rank_ic"),
                    "net": result.get("net"),
                    "max_dd": result.get("max_dd"),
                    "alerts": result.get("alerts"),
                    "flat": result.get("flat"),
                    "matched_excess_bp": match.get("mean_excess_bp"),
                    "matched_ci_low_bp": (match.get("paired_ci95_bp") or [None, None])[0],
                    "matched_ci_high_bp": (match.get("paired_ci95_bp") or [None, None])[1],
                    "B_net": _side(result, "B").get("net"),
                    "S_net": _side(result, "S").get("net"),
                    "B_alerts": _side(result, "B").get("alerts"),
                    "S_alerts": _side(result, "S").get("alerts"),
                    "silent_quarters": len(result.get("silent_quarters", [])),
                }
            )
    return rows


def write_report(
    path: Path,
    manifest: dict,
    summary: dict,
    diagnostics: dict,
    skipped: dict,
) -> None:
    lines = [
        "# TrendState 4H 方向事件特征时间框架消融",
        "",
        "**研究性质：离线探索性消融，不读取封存区间，不修改桌面训练流程。**",
        "",
        "## 研究设计",
        "",
        f"- 合约：`{manifest['symbol']}`，决策周期固定为 4h，预测目标固定为未来 24h ATR 归一化三分类。外层共 `{manifest['steps']}` 根决策，封存边界 `{manifest['input']['sealed_start']}`。",
        f"- 所有变体使用相同的 53 个基础因果特征、浅层 XGBoost（`min_child_weight={manifest['xgb_min_child_weight']}`）、温度校准、滚动折、内层策略阈值选择、下一根 4h 开盘执行和匹配随机基准。唯一变量是事件特征列。",
        "- 事件特征按 B/S 独立列加入模型，不直接门控状态。每个 4h 决策只读取事件收盘时间位于 `(t-4h, t]` 的已完成事件。",
        "- 本次 B/S 事件列是独立输入列，预测器仍是共享三分类和收益回归模型，没有改成两套独立 B/S 二分类器。",
        "- 4h 事件在 15m 研究归档上复用 `Macd4hDeepReversal` 与 B2 JSON 的已测试实现。15m 与 1h 事件使用因果 MACD 负柱收缩代理加同一 B2 JSON 条件。三种时间框架都只使用已完成的源 K 线。",
        "- 因 4h 使用既有策略的完整事件条件，而 15m/1h 使用同一固定 MACD 收缩代理，时间框架比较包含信号实现差异，不能解释为只改变 K 线周期的纯因果对照。",
        "- 成本为单边手续费 0.05% 加逆向滑点 0.02%，不含资金费。每个持有区间只结算一次收益，直接反转收取双倍切换成本。",
        "",
        "## 数据可用性",
        "",
        f"- 可运行时间框架：`{', '.join(manifest['available_timeframes'])}`。",
        f"- 未运行时间框架：`{', '.join(manifest['unavailable_timeframes']) or '无'}`。",
    ]
    for timeframe, item in diagnostics.items():
        lines.append(
            f"- `{timeframe}`：源步长 `{item['source_step']}`，事件 B/S 原始柱 `{item['event_B_bars']}/{item['event_S_bars']}`，映射到 4h 决策的 B/S 行 `{item['decision_B_rows']}/{item['decision_S_rows']}`。定义为 `{item['definition']}`。"
        )
    for timeframe, reason in skipped.items():
        lines.append(f"- `{timeframe}` 跳过原因：{reason}")
    lines += [
        "",
        "## 预测和决策结果",
        "",
        "表中匹配超额是相对方向、季度、持有时长和换手结构匹配随机路径的平均超额 bp。95% 区间按季度重采样。B/S 净值是分别只保留该方向的独立回放。",
        "",
        "|变体|策略|Log Loss|Brier|Rank IC|费后净值|B/S 净值|最大回撤|匹配超额 bp|95% 区间 bp|提醒|B/S 提醒|空仓|静默季度|",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in _variant_rows(summary):
        lines.append(
            f"|{row['variant']}|{row['policy']}|{fmt_number(row['log_loss'])}|{fmt_number(row['brier'])}|"
            f"{fmt_number(row['rank_ic'])}|{fmt_pct(row['net'])}|{fmt_pct(row['B_net'])}/{fmt_pct(row['S_net'])}|"
            f"{fmt_pct(row['max_dd'])}|{fmt_bp(row['matched_excess_bp'])}|"
            f"[{fmt_bp(row['matched_ci_low_bp'])}, {fmt_bp(row['matched_ci_high_bp'])}]|{row['alerts']}|"
            f"{row['B_alerts']}/{row['S_alerts']}|{fmt_pct(row['flat'])}|{row['silent_quarters']}|"
        )
    lines += ["", "XGBoost 实际使用的事件列（分类器 / 回归器）："]
    for variant, item in summary.items():
        classifier = ", ".join(item.get("used_event_columns_classifier", [])) or "无"
        regressor = ", ".join(item.get("used_event_columns_regressor", [])) or "无"
        lines.append(f"- `{variant}`：{classifier} / {regressor}")
    lines += [
        "",
        "## 判读约束",
        "",
        "1. 本实验只回答方向事件列能否提供增量信息，不能把事件本身的条件均值当成模型能力。",
        "2. 事件列若没有出现在任何 XGBoost gain 字典，说明它们没有通过当前 `min_child_weight` 分裂门槛。此时结果表示当前模型复杂度下没有增量，不能解释为事件在所有模型配置下都无信息。",
        "3. 先比较预测层 Log Loss、Brier、Rank IC，再看 E3/E5H 的 B/S 独立费后表现。单个变体的累计收益或单个季度改善不能作为选择依据。",
        "4. 15m、1h 与 4h 的事件列没有使用未来 4h 收盘后的信息。",
        "5. 事件数量很少时，匹配随机区间和季度稳定性优先于点估计。所有结果仍是探索性历史研究，未触碰封存集合，也未登记或启用模型。",
        "",
        "## 复现",
        "",
        "```bash",
        "engine/.venv/bin/python scripts/research-trend-directional-features.py \\",
        "  --input /home/Tiger/.local/share/btc-select-research/claude-deepseek-skill-practice-20261222/stage1/input \\",
        f"  --symbol {manifest['symbol']} \\",
        f"  --output {path}",
        "```",
        "",
    ]
    (path / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    output = data.isolated(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing output: {output}")
    if not args.symbol.endswith("-USDT-SWAP"):
        raise ValueError("Expected a single OKX USDT swap symbol")
    raw, input_meta = data.load_research(data.isolated(args.input))
    if args.min_child_weight is not None:
        if not np.isfinite(args.min_child_weight) or args.min_child_weight <= 0:
            raise ValueError("--min-child-weight must be positive and finite")
        training.PARAMS = {**training.PARAMS, "min_child_weight": float(args.min_child_weight)}
    x = features.features(raw, input_meta["sealed_start"])
    index = validation.outer_index(x, input_meta["sealed_start"])
    market = replay.open_returns(raw, index)

    skipped: dict[str, str] = {}
    available = set(TIMEFRAMES)
    variants = _variants(available)

    base_events, event_diagnostics = append_directional_event_features(
        x,
        raw,
        args.symbol,
        timeframes=TIMEFRAMES,
    )
    event_frames: dict[str, pd.DataFrame] = {
        timeframe: base_events[
            [f"%-direction_event_B_{timeframe}", f"%-direction_event_S_{timeframe}"]
        ]
        for timeframe in TIMEFRAMES
    }
    all_event_columns = [
        column
        for timeframe in TIMEFRAMES
        if timeframe in event_frames
        for column in event_frames[timeframe].columns
    ]
    zero_events = pd.DataFrame(0.0, index=x.index, columns=all_event_columns)

    manifest = {
        "symbol": args.symbol,
        "scope": "research_only_directional_feature_ablation",
        "input": input_meta,
        "decision_start": index[0],
        "decision_end_exclusive": index[-1] + pd.Timedelta(hours=4),
        "steps": len(index),
        "horizon_hours": 24,
        "decision_period": "4h",
        "requested_timeframes": TIMEFRAMES,
        "available_timeframes": sorted(available),
        "unavailable_timeframes": sorted(set(TIMEFRAMES) - available),
        "variants": variants,
        "policies": POLICIES,
        "seed": 42,
        "xgb_min_child_weight": training.PARAMS["min_child_weight"],
        "cost": {"fee": replay.FEE, "slippage": replay.SLIPPAGE, "total_per_side": replay.COST},
        "packages": {name: version(name) for name in ("numpy", "pandas", "ta-lib", "xgboost-cpu", "freqtrade")},
        "source_hashes": source_hashes(),
    }

    output.mkdir(parents=True)
    write_json(output / "manifest.json", manifest)
    event_table = base_events.loc[index].copy()
    event_table.to_csv(output / "events.csv")

    summary: dict[str, dict] = {}
    folds: dict[str, list] = {}
    for variant, timeframes in variants.items():
        # Every variant sees the same feature matrix shape and column order.
        # This prevents colsample_bytree from changing the baseline merely due
        # to adding sparse event columns that are all zero in the baseline.
        x_variant = x.join(zero_events)
        for timeframe in timeframes:
            for column in event_frames[timeframe].columns:
                x_variant[column] = event_frames[timeframe][column]
        states, forecasts, audit = validation.walk_forward(
            raw,
            x_variant,
            input_meta["sealed_start"],
            horizons=(24,),
            sampling_mode="S0_full",
        )
        prediction = forecasts[24]
        prediction.to_csv(output / f"forecast-{variant}.csv")
        policy_stats: dict[str, dict] = {}
        policy_states: dict[str, pd.Series] = {}
        for policy in POLICIES:
            state = states[policy]
            path = replay.replay(market, state)
            result, _ = metrics.decision_summary(
                path,
                x_variant.loc[index, "%-atr_pct_4h"],
                pd.Series(dtype=float),
                draws=512,
            )
            policy_stats[policy] = result
            policy_states[policy] = state
        pd.DataFrame(policy_states, index=index).to_csv(output / f"states-{variant}.csv")
        used_event_columns_classifier = sorted(
            {
                column
                for fold in audit
                for fit in fold["models"][24]["fits"]
                for column in fit.get("classifier_gain", {})
                if "direction_event" in column
            }
        )
        used_event_columns_regressor = sorted(
            {
                column
                for fold in audit
                for fit in fold["models"][24]["fits"]
                for column in fit.get("regressor_gain", {})
                if "direction_event" in column
            }
        )
        summary[variant] = {
            "timeframes": timeframes,
            "event_columns": [column for timeframe in timeframes for column in event_frames[timeframe].columns],
            "event_rows": {
                column: int(x_variant.loc[index, column].sum())
                for column in x_variant.filter(regex=r"^%-direction_event_").columns
            },
            "used_event_columns_classifier": used_event_columns_classifier,
            "used_event_columns_regressor": used_event_columns_regressor,
            "prediction": prediction_summary(prediction, market, 24),
            "policies": policy_stats,
        }
        folds[variant] = audit
        print(
            f"{variant}: E3={policy_stats['E3_24h']['net']:+.2%}, "
            f"E5H={policy_stats['E5H_24h']['net']:+.2%}",
            flush=True,
        )

    write_json(output / "summary.json", summary)
    write_json(output / "folds.json", folds)
    write_json(output / "event_diagnostics.json", event_diagnostics)
    write_json(output / "skipped.json", skipped)
    write_report(output, manifest, summary, event_diagnostics, skipped)
    write_json(output / "checksums.json", {p.name: data.sha256(p) for p in sorted(output.iterdir())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--min-child-weight", type=float)
    run(parser.parse_args())
