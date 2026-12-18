import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mergeRecentCandles, normalizeCandles, prependCandles } from '../src/utils/candles.ts';
import { computeMacd } from '../src/utils/indicators.ts';

function bar(time, close = 100, open = close - 1, high = close + 1, low = close - 2, volume = 10) {
  return { time, open, high, low, close, volume };
}

test('normalizeCandles deduplicates by time, drops non-finite timestamps, and sorts ascending', () => {
  const input = [
    bar(300, 103),
    bar(Number.NaN, 999),
    bar(100, 101),
    bar(200, 102),
    bar(200, 202),
  ];
  const out = normalizeCandles(input);
  assert.deepEqual(
    out.map((c) => [c.time, c.close]),
    [
      [100, 101],
      [200, 202],
      [300, 103],
    ],
  );
  // Clones objects so mutations do not leak back into callers' arrays
  out[0].close = 999;
  assert.equal(input[2].close, 101);
});

test('prependCandles inserts strictly older bars, excludes overlap >= existing[0].time, and returns exact addedCount', () => {
  const existing = [bar(1000, 10), bar(1900, 11), bar(2800, 12)];
  const older = [
    bar(100, 7),
    bar(-800, 6), // duplicate or earlier
    bar(100, 7.5), // duplicate inside older
    bar(1000, 999), // boundary overlap: must be ignored!
    bar(1900, 888), // newer overlap: must be ignored!
  ];
  const { merged, addedCount } = prependCandles(existing, older);
  assert.equal(addedCount, 2);
  assert.deepEqual(
    merged.map((c) => [c.time, c.close]),
    [
      [-800, 6],
      [100, 7.5],
      [1000, 10],
      [1900, 11],
      [2800, 12],
    ],
  );
  // Existing bar index shifted by exact addedCount
  assert.equal(merged[addedCount].time, existing[0].time);
});

test('prependCandles handles empty existing or no strictly older bars', () => {
  const emptyStart = prependCandles([], [bar(200, 2), bar(100, 1), bar(200, 3)]);
  assert.equal(emptyStart.addedCount, 2);
  assert.deepEqual(
    emptyStart.merged.map((c) => [c.time, c.close]),
    [
      [100, 1],
      [200, 3],
    ],
  );

  const existing = [bar(1000, 10), bar(1900, 11)];
  const noOlder = prependCandles(existing, [bar(1000, 99), bar(2800, 12)]);
  assert.equal(noOlder.addedCount, 0);
  assert.deepEqual(noOlder.merged, existing);
});

test('mergeRecentCandles preserves earlier paginated history while updating overlaps and appending new bars', () => {
  const paginated = [
    bar(100, 1),
    bar(200, 2),
    bar(300, 3),
    bar(400, 4),
  ];
  const recentWindow = [
    bar(300, 30),
    bar(400, 40),
    bar(500, 50),
  ];
  const merged = mergeRecentCandles(paginated, recentWindow);
  assert.deepEqual(
    merged.map((c) => [c.time, c.close]),
    [
      [100, 1],
      [200, 2],
      [300, 30],
      [400, 40],
      [500, 50],
    ],
  );

  // Handles empty latest window without discarding history
  assert.deepEqual(mergeRecentCandles(paginated, []), paginated);
});

test('candle helpers filter out non-finite OHLC bars, sanitize non-finite volume, and keep MACD finite', () => {
  const validSeries = Array.from({ length: 40 }, (_, i) => bar(1_700_000_000 + (i + 5) * 900, 100 + i));
  const dirtyOlder = [
    { time: 1_700_000_000, open: Number.NaN, high: 101, low: 99, close: 100, volume: 10 },
    { time: 1_700_000_900, open: 100, high: Number.POSITIVE_INFINITY, low: 99, close: 100, volume: 10 },
    { time: 1_700_001_800, open: 100, high: 101, low: Number.NEGATIVE_INFINITY, close: 100, volume: 10 },
    { time: 1_700_002_700, open: 100, high: 101, low: 99, close: Number.NaN, volume: 10 },
    { time: 1_700_003_600, open: 95, high: 97, low: 94, close: 96, volume: Number.NaN },
  ];

  const normalizedDirty = normalizeCandles(dirtyOlder);
  assert.equal(normalizedDirty.length, 1);
  assert.equal(normalizedDirty[0].time, 1_700_003_600);
  assert.equal(normalizedDirty[0].volume, 0);

  const { merged, addedCount } = prependCandles(validSeries, dirtyOlder);
  assert.equal(addedCount, 1);
  assert.equal(merged.length, 41);

  const afterMerge = mergeRecentCandles(merged, [
    { time: validSeries[0].time, open: 100, high: 101, low: 99, close: Number.NaN, volume: 10 },
    { time: validSeries.at(-1).time + 900, open: 140, high: 142, low: 139, close: 141, volume: Number.POSITIVE_INFINITY },
  ]);
  assert.equal(afterMerge.length, 42);
  assert.equal(afterMerge[1].close, validSeries[0].close);
  assert.equal(afterMerge.at(-1).volume, 0);

  const macd = computeMacd(afterMerge, 12, 26, 9);
  assert.ok(macd.length > 0);
  for (const pt of macd) {
    assert.ok(Number.isFinite(pt.dif));
    assert.ok(Number.isFinite(pt.dea));
    assert.ok(Number.isFinite(pt.hist));
  }
});
