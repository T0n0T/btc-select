import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import {
  exportImportedIndicatorText,
  ImportedIndicatorLookupError,
  importedIndicatorId,
  MAX_IMPORTED_INDICATOR_BYTES,
  parseImportedIndicatorText,
  readImportedIndicatorState,
  resolveImportedIndicatorRecord,
} from '../src/utils/importedIndicators.ts';

const examplePath = new URL('../examples/indicators/double-volume-color.json', import.meta.url);
const adaptedSignalPath = new URL(
  '../examples/indicators/crypto-adapted-b2-signals.json',
  import.meta.url,
);

function validSpec(overrides = {}) {
  return {
    title: '测试指标',
    pane: 'price',
    values: { sma5: 'sma(close, 5)' },
    plots: [{ title: 'SMA5', value: 'sma5', color: 'orange' }],
    ...overrides,
  };
}

test('imports the example JSON indicator and accepts a standard overlay', () => {
  const parsed = parseImportedIndicatorText(readFileSync(examplePath, 'utf8'));
  assert.equal(parsed.title, '倍量K线变色');
  assert.equal(parsed.definition.metadata.overlay, true);
  assert.equal(parsed.definition.defaultInputs.ratio, 2);
  assert.equal(parsed.id, importedIndicatorId('倍量K线变色'));
});

test('imported indicator ids are stable for the same title', () => {
  assert.equal(importedIndicatorId('My Strategy'), importedIndicatorId('  my strategy '));
  assert.match(importedIndicatorId('我的主图指标'), /^btc-imported-[a-z0-9]+$/);
  assert.notEqual(importedIndicatorId('A'), importedIndicatorId('B'));
});

test('rejects invalid JSON and oversized files', () => {
  assert.throws(() => parseImportedIndicatorText('{'), /JSON 格式错误/);
  assert.throws(() => parseImportedIndicatorText('[]'), /顶层必须是 JSON 对象/);
  assert.throws(
    () => parseImportedIndicatorText('x'.repeat(MAX_IMPORTED_INDICATOR_BYTES + 1)),
    /超过 .* KB 上限/,
  );
});

test('checks JSON structure and formula syntax before import', () => {
  assert.throws(
    () => parseImportedIndicatorText(JSON.stringify({ pane: 'price' })),
    /指标文件格式错误/,
  );
  const badFormula = validSpec({
    values: { broken: 'notARealFunction(close)' },
  });
  assert.throws(
    () => parseImportedIndicatorText(JSON.stringify(badFormula)),
    /指标定义无效|公式无法计算/,
  );
});

test('the first iteration only accepts main-chart overlays', () => {
  const oscillator = {
    title: '测试 oscillator',
    pane: 'separate',
    values: { rsiValue: 'rsi(close, 14)' },
    plots: [{ title: 'RSI', value: 'rsiValue', color: 'purple' }],
  };
  assert.throws(
    () => parseImportedIndicatorText(JSON.stringify(oscillator)),
    /仅支持主图指标/,
  );
});

test('reads stored records and drops an active id without a record', () => {
  assert.deepEqual(readImportedIndicatorState(null), { records: [], activeId: null });
  assert.deepEqual(readImportedIndicatorState('{'), { records: [], activeId: null });

  const record = {
    id: 'btc-imported-test',
    title: '测试指标',
    fileName: 'test.json',
    importedAt: 1,
    spec: validSpec(),
  };
  const state = readImportedIndicatorState(
    JSON.stringify({ records: [record, { bogus: true }], activeId: record.id }),
  );
  assert.equal(state.records.length, 1);
  assert.equal(state.activeId, record.id);
  assert.equal(readImportedIndicatorState(JSON.stringify({ records: [record], activeId: 'nope' })).activeId, null);
});

test('resolves indicator selectors by id or title and reports structured errors', () => {
  const first = {
    id: 'btc-imported-first',
    title: '倍量K线变色',
    fileName: 'first.json',
    importedAt: 1,
    spec: validSpec(),
  };
  const second = {
    id: 'btc-imported-second',
    title: '另一个指标',
    fileName: 'second.json',
    importedAt: 2,
    spec: validSpec({ title: '另一个指标' }),
  };
  const records = [first, second];
  assert.equal(resolveImportedIndicatorRecord(records, first.id), first);
  assert.equal(resolveImportedIndicatorRecord(records, first.id.toUpperCase()), first);
  assert.equal(resolveImportedIndicatorRecord(records, '  倍量K线变色  '), first);
  assert.throws(
    () => resolveImportedIndicatorRecord(records, 'missing'),
    (error) => error instanceof ImportedIndicatorLookupError && error.code === 'not_found',
  );
  assert.throws(
    () => resolveImportedIndicatorRecord(records, '   '),
    (error) => error instanceof ImportedIndicatorLookupError && error.code === 'invalid_request',
  );
  assert.throws(
    () =>
      resolveImportedIndicatorRecord(
        [first, { ...first, id: 'btc-imported-duplicate' }],
        first.title,
      ),
    (error) => error instanceof ImportedIndicatorLookupError && error.code === 'conflict',
  );
});

test('exported indicator text round-trips through the importer', () => {
  const parsed = parseImportedIndicatorText(readFileSync(examplePath, 'utf8'));
  const record = {
    id: parsed.id,
    title: parsed.title,
    fileName: 'double-volume-color.json',
    importedAt: 1,
    spec: parsed.spec,
  };
  const exported = exportImportedIndicatorText(record);
  assert.notEqual(exported.length, 0);
  const reparsed = parseImportedIndicatorText(exported);
  assert.equal(reparsed.id, parsed.id);
  assert.deepEqual(reparsed.spec, parsed.spec);
});

test('crypto-adapted TDX example can emit 阳包阴, B2 and 卖出 signals', () => {
  const parsed = parseImportedIndicatorText(readFileSync(adaptedSignalPath, 'utf8'));
  let seed = 123456789;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  let close = 100;
  const bars = [];
  for (let index = 0; index < 4000; index += 1) {
    const drift = Math.sin(index / 70) * 0.0015 + Math.sin(index / 230) * 0.0008;
    const open = close;
    close = Math.max(1, open * (1 + (random() - 0.49) * 0.018 + drift));
    const wick = close * (0.003 + random() * 0.012);
    bars.push({
      time: 1_700_000_000 + index * 3_600,
      open,
      high: Math.max(open, close) + wick * (0.3 + random()),
      low: Math.min(open, close) - wick * (0.3 + random()),
      close,
      volume: 1000 * (0.5 + random() * 1.5) * (1 + Math.abs(close / open - 1) * 80),
    });
  }

  const result = parsed.definition.calculate(bars, parsed.definition.defaultInputs);
  const texts = new Set((result.markers ?? []).map((marker) => marker.text));
  assert.equal(texts.has('阳包阴'), true);
  assert.equal(texts.has('B2'), true);
  assert.equal(texts.has('←卖出'), true);
  assert.ok((result.barColors ?? []).length > 0);
});
