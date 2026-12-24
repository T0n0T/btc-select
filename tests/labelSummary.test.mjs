import assert from 'node:assert/strict';
import { test } from 'node:test';
import { formatLabelSummary } from '../src/utils/labelSummary.ts';

test('formatLabelSummary renders wave and standard labels with optional cost', () => {
  assert.equal(
    formatLabelSummary(
      {
        kind: 'atr_barrier',
        tp_atr: 2.5,
        sl_atr: 2.0,
        horizon_hours: 72,
        fee_bps: 10,
        slippage_bps: 0,
      },
      'atr-tp25-sl20-72h-v1',
      'wave',
    ),
    '波段 TP 2.5×ATR / SL 2×ATR · 72h',
  );
  assert.equal(
    formatLabelSummary(
      { kind: 'atr_barrier', tp_atr: 3, sl_atr: 1.5, horizon_hours: 96, fee_bps: 10, slippage_bps: 2 },
      undefined,
      'wave',
    ),
    '波段 TP 3×ATR / SL 1.5×ATR · 96h · 成本 0.14%',
  );
  assert.equal(
    formatLabelSummary(undefined, undefined, 'standard'),
    '标准 24h 方向',
  );
  assert.equal(
    formatLabelSummary({ kind: 'six_4h', fee_bps: 12, slippage_bps: 1 }, undefined, 'standard'),
    '标准 24h 方向 · 成本 0.14%',
  );
});
