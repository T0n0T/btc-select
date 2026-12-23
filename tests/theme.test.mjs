import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  DEFAULT_SUB_INDICATORS,
  parseSubIndicators,
} from '../src/utils/subIndicators.ts';

test('parseSubIndicators defaults to both sub charts', () => {
  assert.deepEqual(parseSubIndicators(undefined), [...DEFAULT_SUB_INDICATORS]);
  assert.deepEqual(parseSubIndicators(null), ['VOL', 'MACD']);
});

test('parseSubIndicators migrates the legacy single indicator', () => {
  assert.deepEqual(parseSubIndicators('VOL'), ['VOL']);
  assert.deepEqual(parseSubIndicators('MACD'), ['MACD']);
});

test('parseSubIndicators accepts KDJ and preserves canonical order', () => {
  assert.deepEqual(parseSubIndicators('KDJ'), ['KDJ']);
  assert.deepEqual(parseSubIndicators(['KDJ', 'VOL']), ['VOL', 'KDJ']);
  assert.deepEqual(parseSubIndicators(['KDJ', 'MACD', 'VOL']), ['VOL', 'MACD', 'KDJ']);
});

test('parseSubIndicators deduplicates, filters unknown values, and keeps explicit empty', () => {
  assert.deepEqual(parseSubIndicators(['MACD', 'UNKNOWN', 'MACD', 'VOL']), ['VOL', 'MACD']);
  assert.deepEqual(parseSubIndicators(['UNKNOWN']), []);
  assert.deepEqual(parseSubIndicators([]), []);
});
