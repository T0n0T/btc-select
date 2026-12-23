import assert from 'node:assert/strict';
import { test } from 'node:test';
import { prependCandles } from '../src/utils/candles.ts';
import {
  clampMaPeriod,
  computeKdj,
  computeMacd,
  computeMovingAverage,
  computeSma,
  createDefaultMaLines,
  formatIndicatorValue,
  getMacdPrecision,
  MAX_MA_LINES,
  parseMaLines,
  pickNextMaColor,
  pickNextMaPeriod,
} from '../src/utils/indicators.ts';

function series(closes, start = 1_700_000_000, step = 900) {
  return closes.map((close, index) => ({
    time: start + index * step,
    open: close,
    high: close,
    low: close,
    close,
    volume: 1,
  }));
}

test('computeMacd returns empty when candles are fewer than slow + signal - 1', () => {
  assert.deepEqual(computeMacd([]), []);
  assert.deepEqual(computeMacd(series(new Array(25).fill(100))), []);
  assert.deepEqual(computeMacd(series(new Array(33).fill(100))), []);
  const warmup = computeMacd(series(new Array(34).fill(100)));
  assert.equal(warmup.length, 1);
  assert.equal(warmup[0].time, 1_700_000_000 + 33 * 900);
  assert.equal(computeMacd(series(new Array(35).fill(100))).length, 2);
});

test('computeMacd yields zero for a flat price series', () => {
  const out = computeMacd(series(new Array(60).fill(42.5)));
  assert.equal(out.length, 60 - 26 - 9 + 2);
  for (const pt of out) {
    assert.ok(Math.abs(pt.dif) < 1e-12);
    assert.ok(Math.abs(pt.dea) < 1e-12);
    assert.ok(Math.abs(pt.hist) < 1e-12);
  }
});

test('computeMacd tracks positive and negative trends with exact hist = dif - dea', () => {
  const rising = computeMacd(series(Array.from({ length: 60 }, (_, i) => 100 + i * 2)));
  assert.ok(rising.at(-1).dif > 0);
  assert.ok(rising.at(-1).dea > 0);
  assert.ok(Math.abs(rising.at(-1).hist - (rising.at(-1).dif - rising.at(-1).dea)) < 1e-12);

  const falling = computeMacd(series(Array.from({ length: 60 }, (_, i) => 500 - i * 3)));
  assert.ok(falling.at(-1).dif < 0);
  assert.ok(falling.at(-1).dea < 0);
});

test('computeMacd matches manual calculation for small periods (2, 4, 2)', () => {
  // closes: 1, 2, 3, 4, 5, 6
  // fast=2 (k=2/3): idx1=1.5, idx2=2.5, idx3=3.5, idx4=4.5, idx5=5.5
  // slow=4 (k=0.4): idx3=2.5, idx4=3.5, idx5=4.5
  // dif (from idx3): 1.0, 1.0, 1.0
  // dea=2: first at idx4 = 1.0, idx5 = 1.0
  const out = computeMacd(series([1, 2, 3, 4, 5, 6]), 2, 4, 2);
  assert.equal(out.length, 2);
  assert.equal(out[0].time, 1_700_000_000 + 4 * 900);
  assert.ok(Math.abs(out[0].dif - 1) < 1e-12);
  assert.ok(Math.abs(out[0].dea - 1) < 1e-12);
  assert.ok(Math.abs(out[0].hist) < 1e-12);
});

test('computeMacd full recompute after prependCandles matches full history exactly', () => {
  const closes = Array.from({ length: 180 }, (_, i) => 100 + Math.sin(i / 7) * 8 + i * 0.25);
  const full = series(closes);
  const older = full.slice(0, 90);
  const recent = full.slice(90);

  const recentOnlyMacd = computeMacd(recent, 12, 26, 9);
  assert.equal(recentOnlyMacd[0].time, recent[33].time);

  const { merged, addedCount } = prependCandles(recent, older);
  assert.equal(addedCount, 90);

  const fullMacd = computeMacd(full, 12, 26, 9);
  const prependedMacd = computeMacd(merged, 12, 26, 9);
  assert.deepEqual(prependedMacd, fullMacd);
  // Early bars inside `recent` that previously lacked warmup now have values
  assert.ok(prependedMacd.some((pt) => pt.time === recent[0].time));
});

test('computeKdj follows SMA recursion with 50 seed and exact J = 3K - 2D', () => {
  assert.deepEqual(computeKdj([]), []);
  assert.deepEqual(computeKdj(series(new Array(8).fill(100))), []);

  const bars = Array.from({ length: 12 }, (_, i) => ({
    time: 1_700_000_000 + i * 900,
    high: i + 2,
    low: i,
    close: i + 1,
  }));
  const out = computeKdj(bars, 9, 3, 3);
  assert.equal(out.length, 4);
  assert.equal(out[0].time, bars[8].time);

  // First valid window: close=9, high=10, low=0 => RSV=90
  const k0 = (90 + 2 * 50) / 3;
  const d0 = (k0 + 2 * 50) / 3;
  assert.ok(Math.abs(out[0].k - k0) < 1e-12);
  assert.ok(Math.abs(out[0].d - d0) < 1e-12);
  assert.ok(Math.abs(out[0].j - (3 * k0 - 2 * d0)) < 1e-12);
  for (const pt of out) {
    assert.ok(Math.abs(pt.j - (3 * pt.k - 2 * pt.d)) < 1e-12);
    assert.ok(pt.k >= 0 && pt.k <= 100);
    assert.ok(pt.d >= 0 && pt.d <= 100);
  }
});

test('computeKdj resolves a flat high-low range to neutral 50', () => {
  const flat = Array.from({ length: 12 }, (_, i) => ({
    time: 1_700_000_000 + i * 900,
    high: 100,
    low: 100,
    close: 100,
  }));
  const out = computeKdj(flat, 9, 3, 3);
  assert.equal(out.length, 4);
  for (const pt of out) {
    assert.equal(pt.k, 50);
    assert.equal(pt.d, 50);
    assert.equal(pt.j, 50);
  }
});

test('precision and formatting scale across asset price tiers including micro-caps', () => {
  assert.equal(getMacdPrecision(90000), 2);
  assert.equal(getMacdPrecision(150), 3);
  assert.equal(getMacdPrecision(3.5), 4);
  assert.equal(getMacdPrecision(0.15), 5);
  assert.equal(getMacdPrecision(0.002), 7);
  assert.equal(getMacdPrecision(0.00002), 9);
  assert.equal(getMacdPrecision(null), 2);
  assert.equal(getMacdPrecision(0), 2);

  assert.equal(formatIndicatorValue(1.23456, 90000), '1.23');
  assert.equal(formatIndicatorValue(-0.00001234, 0.002), '-0.0000123');
  assert.equal(formatIndicatorValue(-1e-12, 90000), '0.00');
  assert.equal(formatIndicatorValue(Number.NaN, 100), '—');
  assert.equal(formatIndicatorValue(Number.POSITIVE_INFINITY, 100), '—');
});

test('computeSma and computeMovingAverage match exact SMA/EMA values and handle warmup', () => {
  const bars = series([10, 20, 30, 40, 50]);
  assert.deepEqual(computeSma(bars, 0), []);
  assert.deepEqual(computeSma(bars, 6), []);

  const sma3 = computeMovingAverage(bars, 'MA', 3);
  assert.equal(sma3.length, 3);
  assert.equal(sma3[0].time, bars[2].time);
  assert.ok(Math.abs(sma3[0].value - 20) < 1e-12);
  assert.ok(Math.abs(sma3[1].value - 30) < 1e-12);
  assert.ok(Math.abs(sma3[2].value - 40) < 1e-12);

  // EMA(3) seeded with SMA of first 3 = 20, k = 0.5:
  // idx2 = 20, idx3 = 40*0.5 + 20*0.5 = 30, idx4 = 50*0.5 + 30*0.5 = 40
  const ema3 = computeMovingAverage(bars, 'EMA', 3);
  assert.equal(ema3.length, 3);
  assert.ok(Math.abs(ema3[0].value - 20) < 1e-12);
  assert.ok(Math.abs(ema3[1].value - 30) < 1e-12);
  assert.ok(Math.abs(ema3[2].value - 40) < 1e-12);

  // Periodic exact resync over > 300 bars stays drift-free
  const longBars = series(Array.from({ length: 400 }, (_, i) => 1000 + (i % 7) * 13.37));
  const sma20 = computeSma(longBars, 20);
  assert.equal(sma20.length, 381);
  const lastExpected =
    longBars.slice(380).reduce((acc, bar) => acc + bar.close, 0) / 20;
  assert.ok(Math.abs(sma20[sma20.length - 1].value - lastExpected) < 1e-10);
});

test('computeMovingAverage full recompute after prependCandles matches full history', () => {
  const full = series(Array.from({ length: 120 }, (_, i) => 50 + Math.sin(i / 5) * 4 + i * 0.3));
  const older = full.slice(0, 60);
  const recent = full.slice(60);
  const { merged } = prependCandles(recent, older);

  assert.deepEqual(computeMovingAverage(merged, 'MA', 25), computeMovingAverage(full, 'MA', 25));
  assert.deepEqual(computeMovingAverage(merged, 'EMA', 25), computeMovingAverage(full, 'EMA', 25));
});

test('parseMaLines enforces MAX_MA_LINES cap, clamps periods, and preserves empty user list', () => {
  const defaults = parseMaLines(undefined);
  assert.equal(defaults.length, createDefaultMaLines().length);
  assert.deepEqual(defaults.map((l) => l.period), [7, 25, 99]);

  // Explicit empty array means user removed all lines
  assert.deepEqual(parseMaLines([]), []);

  // Caps at MAX_MA_LINES (6), clamps periods to [1, 500], deduplicates ids
  const noisy = Array.from({ length: 10 }, (_, i) => ({
    id: 'dup',
    type: i % 2 === 0 ? 'EMA' : 'BAD',
    period: i === 0 ? -5 : i === 1 ? 9999 : i * 10,
    color: i === 0 ? '#123456' : 'invalid',
    enabled: i !== 2,
  }));
  const parsed = parseMaLines(noisy);
  assert.equal(parsed.length, MAX_MA_LINES);
  assert.equal(new Set(parsed.map((l) => l.id)).size, MAX_MA_LINES);
  assert.equal(parsed[0].type, 'EMA');
  assert.equal(parsed[0].period, 1);
  assert.equal(parsed[0].color, '#123456');
  assert.equal(parsed[1].type, 'MA');
  assert.equal(parsed[1].period, 500);
  assert.equal(parsed[2].enabled, false);

  assert.equal(clampMaPeriod(0), 1);
  assert.equal(clampMaPeriod(600), 500);
  assert.equal(clampMaPeriod(Number.NaN, 30), 30);

  // Suggests unused period & color
  assert.equal(pickNextMaPeriod(defaults), 5);
  assert.ok(!defaults.some((l) => l.color === pickNextMaColor(defaults)));
});
