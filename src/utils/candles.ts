import type { Candle } from '../types/ipc';

function sanitizeCandle(bar: Candle): Candle | null {
  if (
    !bar ||
    !Number.isFinite(bar.time) ||
    !Number.isFinite(bar.open) ||
    !Number.isFinite(bar.high) ||
    !Number.isFinite(bar.low) ||
    !Number.isFinite(bar.close)
  ) {
    return null;
  }
  return {
    ...bar,
    volume: Number.isFinite(bar.volume) ? bar.volume : 0,
  };
}

export function normalizeCandles(raw: readonly Candle[]): Candle[] {
  const dedup = new Map<number, Candle>();
  for (const rawBar of raw) {
    const bar = sanitizeCandle(rawBar);
    if (!bar) continue;
    dedup.set(bar.time, bar);
  }
  return Array.from(dedup.values()).sort((a, b) => a.time - b.time);
}

/**
 * Prepends strictly earlier candles (`time < existing[0].time`) onto `existing`,
 * returning the merged sorted series and exact `addedCount` so callers can shift
 * logical visible ranges by `addedCount` without visual jump.
 */
export function prependCandles(
  existing: readonly Candle[],
  older: readonly Candle[],
): { merged: Candle[]; addedCount: number } {
  const base = normalizeCandles(existing);
  if (base.length === 0) {
    const merged = normalizeCandles(older);
    return { merged, addedCount: merged.length };
  }
  const oldestTime = base[0].time;
  const strictlyOlder = normalizeCandles(
    older.filter((bar) => Number.isFinite(bar?.time) && bar.time < oldestTime),
  );
  if (strictlyOlder.length === 0) {
    return { merged: base, addedCount: 0 };
  }
  return {
    merged: [...strictlyOlder, ...base],
    addedCount: strictlyOlder.length,
  };
}

/**
 * Merges recent candles into `existing` (updating overlapping timestamps and
 * appending newer bars) while preserving earlier paginated history.
 */
export function mergeRecentCandles(
  existing: readonly Candle[],
  latest: readonly Candle[],
): Candle[] {
  const merged = new Map<number, Candle>();
  for (const rawBar of existing) {
    const bar = sanitizeCandle(rawBar);
    if (!bar) continue;
    merged.set(bar.time, bar);
  }
  for (const rawBar of latest) {
    const bar = sanitizeCandle(rawBar);
    if (!bar) continue;
    merged.set(bar.time, bar);
  }
  return Array.from(merged.values()).sort((a, b) => a.time - b.time);
}
