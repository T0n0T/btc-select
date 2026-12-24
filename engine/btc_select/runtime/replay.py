"""Apply the policy valid at each historical close and advance one durable cursor."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import BUILTIN_STRATEGIES
from .candles import STEP_MS
from ..ml.signals import LABEL_VERSION, alert_eligibility, first_alerts, with_labels


def close_times(frame):
    return frame.date.astype("datetime64[ns, UTC]").astype("int64") // 1_000_000 + STEP_MS


def replay(frame, symbol, root: Path, timeline, thresholds, cursor, pending, now, offline):
    from ..strategies.loader import analyze, strategy_alert_trends
    from ..ml.training import predict

    times = close_times(frame)
    frame = frame.loc[times <= now].reset_index(drop=True)
    if frame.empty:
        return cursor, [], []
    times = close_times(frame)
    latest = int(times.iloc[-1])
    alerts = []
    cursor = cursor.copy()
    # Evaluate newly visible rows with each version's own feature definitions.
    for index, model in enumerate(timeline):
        start = max(model["time"], cursor["time"] + STEP_MS)
        stop = timeline[index + 1]["time"] if index + 1 < len(timeline) else latest + STEP_MS
        mask = (times >= start) & (times < stop)
        if not mask.any():
            continue
        if not model.get("version"):
            # A deactivation tombstone has no model. During this interval only
            # publish the baseline trend preview, never candidate alerts.
            prefix = frame.loc[times < stop].reset_index(drop=True)
            preview = analyze(prefix.tail(6000).reset_index(drop=True), symbol, "Baseline", use_czsc=False)
            dates = times.loc[mask]
            cursor = dict(
                time=int(dates.iloc[-1]),
                trend=preview.trend.iloc[-1],
                sent=False,
            )
            continue
        output = root / "models" / model["version"]
        strategy = model["strategy"] if model["strategy"] in BUILTIN_STRATEGIES else str(output / "strategy.py")
        scored = predict(frame.loc[times < stop].copy(), symbol, strategy, output)
        chunk = scored.loc[mask.loc[scored.index]].copy()
        dates = times.loc[chunk.index]
        tier_times = pd.Series(thresholds).sort_index()
        tiers = pd.Series(
            tier_times.reindex(dates.to_numpy(), method="ffill").to_numpy(),
            index=chunk.index,
        )
        sent = False
        for side, trend in strategy_alert_trends(strategy).items():
            used = cursor["trend"] == trend and cursor["sent"]
            limits = tiers / 100.0
            winners = first_alerts(chunk, side, limits, used)
            for i in chunk.index[winners]:
                t = int(times.at[i])
                alerts.append(
                    (
                        symbol,
                        t,
                        side,
                        float(chunk.at[i, "prob_" + side]),
                        int(offline or t < now // STEP_MS * STEP_MS),
                        float(chunk.at[i, "close"]),
                        model["version"],
                        float(chunk.at[i, "atr_4h"]),
                    )
                )
            eligible = alert_eligibility(chunk, side)
            if eligible.iloc[-1]:
                last_run = (~eligible).cumsum()
                sent = (used and last_run.iloc[-1] == 0) or winners[last_run.eq(last_run.iloc[-1])].any()
        cursor = dict(time=int(dates.iloc[-1]), trend=chunk.trend.iloc[-1], sent=bool(sent))
    if latest > cursor["time"] and not any(m["time"] <= latest for m in timeline):
        # Before activation the baseline can show a trend but cannot issue an alert.
        preview = analyze(frame.tail(6000).reset_index(drop=True), symbol, "Baseline", use_czsc=False)
        cursor = dict(time=latest, trend=preview.trend.iloc[-1], sent=False)
    alerts.sort(key=lambda item: item[1])
    for sym, t, side, _, _, _, ver, atr in alerts:
        pending.append(dict(symbol=sym, time=t, side=side, atr=atr, version=ver))
    settled = []
    if pending:
        # ATR and label_version/label_config are frozen per signal even if a new strategy is activated later.
        label_by_version: dict[str, tuple[str, dict | None]] = {}
        for model in timeline:
            try:
                parsed = json.loads(model["report"])
                mode_val = parsed.get("label_version", LABEL_VERSION)
                cfg_val = parsed.get("label_config")
                if not isinstance(cfg_val, dict):
                    cfg_val = None
                offline_label = (parsed.get("offline_b55") or {}).get("label")
                if (
                    cfg_val is None
                    and isinstance(offline_label, dict)
                    and {"tp_atr", "sl_atr", "horizon_hours"} <= offline_label.keys()
                ):
                    total_bps = float(offline_label.get("round_trip_cost", 0.0014)) * 10_000.0
                    fee_bps = min(10.0, total_bps)
                    slippage_bps = max(0.0, (total_bps - fee_bps) / 2.0)
                    cfg_val = {
                        "kind": "atr_barrier",
                        "tp_atr": float(offline_label["tp_atr"]),
                        "sl_atr": float(offline_label["sl_atr"]),
                        "horizon_hours": int(offline_label["horizon_hours"]),
                        "fee_bps": fee_bps,
                        "slippage_bps": slippage_bps,
                    }
                label_by_version[model["version"]] = (mode_val, cfg_val)
            except (ValueError, TypeError):
                label_by_version[model["version"]] = (LABEL_VERSION, None)
        by_spec: dict[tuple[str, str], tuple[str, dict | None, list[dict]]] = {}
        for item in pending:
            mode, cfg = label_by_version.get(item.get("version"), (LABEL_VERSION, None))
            cfg_key = json.dumps(cfg, sort_keys=True) if cfg is not None else ""
            bucket = by_spec.setdefault((mode, cfg_key), (mode, cfg, []))
            bucket[2].append(item)
        for mode, cfg, items in by_spec.values():
            atrs = {p["time"]: p["atr"] for p in items}
            labels = with_labels(
                frame.assign(atr_4h=times.map(atrs)),
                label_mode=mode,
                label_config=cfg,
            )
            labels.index = times
            for item in items:
                if item["time"] in labels.index:
                    outcome = labels.at[item["time"], "label_" + item["side"]]
                    if np.isfinite(outcome):
                        settled.append(("hit" if outcome else "miss", symbol, item["time"]))
    return cursor, alerts, settled
