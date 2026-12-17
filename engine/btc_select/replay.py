"""Apply the policy valid at each historical close and advance one durable cursor."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .candles import STEP_MS
from .signals import DIRECTIONS, alert_thresholds, first_alerts, with_labels


def close_times(frame):
    return frame.date.astype("datetime64[ns, UTC]").astype("int64") // 1_000_000 + STEP_MS


def replay(frame, symbol, root: Path, timeline, thresholds, cursor, pending, now, offline):
    from .strategy import analyze
    from .training import predict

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
        output = root / "models" / model["version"]
        strategy = "Baseline" if model["strategy"] == "Baseline" else str(output / "strategy.py")
        scored = predict(frame.loc[times < stop].copy(), symbol, strategy, output)
        chunk = scored.loc[mask.loc[scored.index]].copy()
        dates = times.loc[chunk.index]
        tier_times = pd.Series(thresholds).sort_index()
        tiers = pd.Series(
            tier_times.reindex(dates.to_numpy(), method="ffill").to_numpy(),
            index=chunk.index,
        )
        metrics = json.loads(model["report"])["metrics"]
        sent = False
        for side, trend in DIRECTIONS.items():
            used = cursor["trend"] == trend and cursor["sent"]
            limits = alert_thresholds(metrics, tiers, side)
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
            if chunk.trend.iloc[-1] == trend:
                last_run = chunk.trend.ne(trend).cumsum()
                sent = (used and last_run.iloc[-1] == 0) or winners[last_run.eq(last_run.iloc[-1])].any()
        cursor = dict(time=int(dates.iloc[-1]), trend=chunk.trend.iloc[-1], sent=bool(sent))
    if latest > cursor["time"] and not any(m["time"] <= latest for m in timeline):
        # Before activation the baseline can show a trend but cannot issue an alert.
        preview = analyze(frame.tail(6000).reset_index(drop=True), symbol, "Baseline", use_czsc=False)
        cursor = dict(time=latest, trend=preview.trend.iloc[-1], sent=False)
    alerts.sort(key=lambda item: item[1])
    for sym, t, side, _, _, _, _, atr in alerts:
        pending.append(dict(symbol=sym, time=t, side=side, atr=atr))
    settled = []
    if pending:
        # ATR is frozen at the signal even if a new strategy has since been activated.
        atrs = {p["time"]: p["atr"] for p in pending}
        labels = with_labels(frame.assign(atr_4h=times.map(atrs)))
        labels.index = times
        for item in pending:
            if item["time"] in labels.index:
                outcome = labels.at[item["time"], "label_" + item["side"]]
                if np.isfinite(outcome):
                    settled.append(("hit" if outcome else "miss", symbol, item["time"]))
    return cursor, alerts, settled
