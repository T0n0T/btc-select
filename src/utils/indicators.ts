export interface OhlcClosePoint {
  time: number;
  close: number;
}

export interface MacdPoint {
  time: number;
  dif: number;
  dea: number;
  hist: number;
}

export interface KdjCandle {
  time: number;
  high: number;
  low: number;
  close: number;
}

export interface KdjPoint {
  time: number;
  k: number;
  d: number;
  j: number;
}

export type MaType = 'MA' | 'EMA';

export interface MaLineConfig {
  id: string;
  type: MaType;
  period: number;
  color: string;
  enabled: boolean;
}

export interface MaPoint {
  time: number;
  value: number;
}

export const MAX_MA_LINES = 6;
export const MIN_MA_PERIOD = 1;
export const MAX_MA_PERIOD = 500;

export const MA_COLOR_PALETTE: readonly string[] = [
  '#e5a21d', // Gold
  '#a855f7', // Purple
  '#0ea5e9', // Sky
  '#f97316', // Orange
  '#ec4899', // Pink
  '#6366f1', // Indigo
];

export const MA_SUGGESTED_PERIODS: readonly number[] = [7, 25, 99, 5, 10, 20, 60, 120, 200];

export function createDefaultMaLines(): MaLineConfig[] {
  return [
    { id: 'ma-default-1', type: 'MA', period: 7, color: MA_COLOR_PALETTE[0], enabled: true },
    { id: 'ma-default-2', type: 'MA', period: 25, color: MA_COLOR_PALETTE[1], enabled: true },
    { id: 'ma-default-3', type: 'MA', period: 99, color: MA_COLOR_PALETTE[2], enabled: true },
  ];
}

export function clampMaPeriod(period: unknown, fallback = 20): number {
  const num = typeof period === 'number' ? period : Number(period);
  if (!Number.isFinite(num)) return fallback;
  return Math.max(MIN_MA_PERIOD, Math.min(MAX_MA_PERIOD, Math.round(num)));
}

export function parseMaType(raw: unknown): MaType {
  return raw === 'EMA' ? 'EMA' : 'MA';
}

export function parseMaLines(raw: unknown): MaLineConfig[] {
  if (!Array.isArray(raw)) {
    return createDefaultMaLines();
  }
  const result: MaLineConfig[] = [];
  const usedIds = new Set<string>();
  for (let i = 0; i < raw.length && result.length < MAX_MA_LINES; i += 1) {
    const item = raw[i];
    if (!item || typeof item !== 'object') continue;
    const obj = item as Partial<MaLineConfig>;
    const rawId = typeof obj.id === 'string' && obj.id.trim() ? obj.id.trim() : `ma-${i + 1}`;
    let id = rawId;
    let suffix = 2;
    while (usedIds.has(id)) {
      id = `${rawId}-${suffix}`;
      suffix += 1;
    }
    usedIds.add(id);

    const color =
      typeof obj.color === 'string' && /^#[0-9a-fA-F]{6}$/.test(obj.color.trim())
        ? obj.color.trim()
        : MA_COLOR_PALETTE[result.length % MA_COLOR_PALETTE.length];

    result.push({
      id,
      type: parseMaType(obj.type),
      period: clampMaPeriod(obj.period, 20),
      color,
      enabled: obj.enabled !== false,
    });
  }
  return result;
}

export function pickNextMaPeriod(existing: readonly MaLineConfig[]): number {
  const used = new Set(existing.map((line) => line.period));
  for (const candidate of MA_SUGGESTED_PERIODS) {
    if (!used.has(candidate)) return candidate;
  }
  return 20;
}

export function pickNextMaColor(existing: readonly MaLineConfig[]): string {
  const used = new Set(existing.map((line) => line.color.toLowerCase()));
  for (const color of MA_COLOR_PALETTE) {
    if (!used.has(color.toLowerCase())) return color;
  }
  return MA_COLOR_PALETTE[existing.length % MA_COLOR_PALETTE.length];
}

/**
 * Standard EMA seeded with the SMA of the first `period` values (matches TA-Lib / TradingView).
 */
function computeEma(values: readonly number[], period: number): (number | null)[] {
  const result: (number | null)[] = new Array(values.length).fill(null);
  if (period <= 0 || values.length < period) return result;
  let sum = 0;
  for (let i = 0; i < period; i += 1) {
    sum += values[i];
  }
  let ema = sum / period;
  result[period - 1] = ema;
  const k = 2 / (period + 1);
  for (let i = period; i < values.length; i += 1) {
    ema = values[i] * k + ema * (1 - k);
    result[i] = ema;
  }
  return result;
}

/**
 * Simple Moving Average over close prices (period >= 1).
 * Uses a sliding sum with periodic exact resync every 256 bars to stay O(N) with zero drift.
 */
export function computeSma(
  candles: readonly OhlcClosePoint[],
  period: number,
): MaPoint[] {
  const p = Math.round(period);
  if (p < MIN_MA_PERIOD || candles.length < p) return [];

  const points: MaPoint[] = [];
  let sum = 0;
  for (let i = 0; i < p; i += 1) {
    sum += candles[i].close;
  }
  if (Number.isFinite(sum)) {
    points.push({ time: candles[p - 1].time, value: sum / p });
  }

  for (let i = p; i < candles.length; i += 1) {
    if ((i - p) % 256 === 255) {
      let exact = 0;
      for (let j = i - p + 1; j <= i; j += 1) {
        exact += candles[j].close;
      }
      sum = exact;
    } else {
      sum += candles[i].close - candles[i - p].close;
    }
    if (Number.isFinite(sum)) {
      points.push({ time: candles[i].time, value: sum / p });
    }
  }
  return points;
}

/**
 * Moving Average (SMA or EMA) over close prices.
 */
export function computeMovingAverage(
  candles: readonly OhlcClosePoint[],
  type: MaType,
  period: number,
): MaPoint[] {
  const p = Math.round(period);
  if (p < MIN_MA_PERIOD || candles.length < p) return [];
  if (type === 'MA') {
    return computeSma(candles, p);
  }
  const closes = candles.map((bar) => bar.close);
  const emaValues = computeEma(closes, p);
  const points: MaPoint[] = [];
  for (let i = p - 1; i < candles.length; i += 1) {
    const val = emaValues[i];
    if (val !== null && Number.isFinite(val)) {
      points.push({ time: candles[i].time, value: val });
    }
  }
  return points;
}

/**
 * Standard MACD(12, 26, 9):
 *   DIF  = EMA(close, fast) - EMA(close, slow)
 *   DEA  = EMA(DIF, signal)
 *   HIST = DIF - DEA
 */
export function computeMacd(
  candles: readonly OhlcClosePoint[],
  fast = 12,
  slow = 26,
  signal = 9,
): MacdPoint[] {
  if (fast <= 0 || slow <= 0 || signal <= 0 || candles.length < slow) {
    return [];
  }
  const closes = candles.map((bar) => bar.close);
  const fastEma = computeEma(closes, fast);
  const slowEma = computeEma(closes, slow);

  const difValues: number[] = [];
  const difIndices: number[] = [];
  for (let i = slow - 1; i < candles.length; i += 1) {
    const f = fastEma[i];
    const s = slowEma[i];
    if (f === null || s === null) continue;
    difValues.push(f - s);
    difIndices.push(i);
  }

  const deaValues = computeEma(difValues, signal);
  const points: MacdPoint[] = [];
  for (let j = 0; j < difValues.length; j += 1) {
    const dea = deaValues[j];
    if (dea === null) continue;
    const dif = difValues[j];
    const idx = difIndices[j];
    points.push({
      time: candles[idx].time,
      dif,
      dea,
      hist: dif - dea,
    });
  }
  return points;
}

/**
 * Standard KDJ(9, 3, 3) using the Chinese SMA recursion
 *   SMA(X, N, 1) = (X + (N - 1) * prev) / N
 * K and D are seeded at 50, matching common desktop charting conventions.
 * A zero high-low range resolves to a neutral RSV of 50.
 */
export function computeKdj(
  candles: readonly KdjCandle[],
  period = 9,
  kPeriod = 3,
  dPeriod = 3,
): KdjPoint[] {
  if (
    period <= 0 ||
    kPeriod <= 0 ||
    dPeriod <= 0 ||
    candles.length < period
  ) {
    return [];
  }
  let k = 50;
  let d = 50;
  const points: KdjPoint[] = [];
  for (let i = period - 1; i < candles.length; i += 1) {
    let high = -Infinity;
    let low = Infinity;
    for (let j = i - period + 1; j <= i; j += 1) {
      const bar = candles[j];
      if (!Number.isFinite(bar.high) || !Number.isFinite(bar.low) || !Number.isFinite(bar.close)) {
        continue;
      }
      if (bar.high > high) high = bar.high;
      if (bar.low < low) low = bar.low;
    }
    const range = high - low;
    const rsv =
      Number.isFinite(range) && range > 0
        ? ((candles[i].close - low) / range) * 100
        : 50;
    k = (rsv + (kPeriod - 1) * k) / kPeriod;
    d = (k + (dPeriod - 1) * d) / dPeriod;
    points.push({
      time: candles[i].time,
      k,
      d,
      j: 3 * k - 2 * d,
    });
  }
  return points;
}

export function formatKdjValue(value: number): string {
  return Number.isFinite(value) ? value.toFixed(2) : '—';
}

export function getMacdPrecision(samplePrice?: number | null): number {
  if (samplePrice == null || !Number.isFinite(samplePrice) || samplePrice === 0) return 2;
  const abs = Math.abs(samplePrice);
  if (abs >= 1000) return 2;
  if (abs >= 10) return 3;
  if (abs >= 1) return 4;
  if (abs >= 0.01) return 5;
  if (abs >= 0.0001) return 7;
  return 9;
}

export function formatIndicatorValue(value: number, samplePrice?: number | null): string {
  if (!Number.isFinite(value)) return '—';
  const fixed = value.toFixed(getMacdPrecision(samplePrice));
  return fixed.replace(/^-(0+(?:\.0+)?)$/, '$1');
}
