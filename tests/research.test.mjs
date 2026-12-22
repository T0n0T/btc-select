import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  DEFAULT_STUDY_BUDGET,
  buildResearchConfig,
  createDefaultConfigForm,
  deepMerge,
  ensureAllowedStrategies,
  historyPreview,
  makeRequestId,
  parseJsonObject,
  validateStudyBudget,
} from '../src/utils/researchConfig.ts';
import {
  buildAgentLaunchPrompt,
  budgetRows,
  holdoutStatusDisplay,
  shouldPollReportStatus,
  evaluationStatusDisplay,
  findEvaluationsForRun,
  findRecommendationForRun,
  formatBytes,
  formatConfigValue,
  formatDurationSeconds,
  isGrantActive,
  normalizePageInfo,
  risksToLines,
  runControlState,
  selectionEntries,
  studyStatusDisplay,
  usagePercent,
} from '../src/utils/researchFormat.ts';
import {
  normalizeCompareResponse,
  normalizeEvaluationStarted,
  normalizeReportResponse,
  normalizeRunPageResponse,
  normalizeStudyListResponse,
} from '../src/utils/researchNormalize.ts';
import {
  compareFoldRows,
  metricDisplayRows,
  metricEntries,
} from '../src/utils/researchDisplay.ts';

test('deepMerge merges nested objects without mutating inputs and replaces arrays', () => {
  const base = {
    features: { czsc: 'auto' },
    windows: ['1y', '2y'],
    search: { seed: 42, xgb_trials: { B: 3, S: 3 } },
  };
  const override = {
    features: { extra: true },
    windows: ['full'],
    search: { xgb_trials: { B: 5 } },
  };
  const merged = deepMerge(base, override);
  assert.deepEqual(merged, {
    features: { czsc: 'auto', extra: true },
    windows: ['full'],
    search: { seed: 42, xgb_trials: { B: 5, S: 3 } },
  });
  assert.deepEqual(base.windows, ['1y', '2y']);
  assert.equal(base.features.extra, undefined);
  assert.equal(base.search.xgb_trials.B, 3);
  merged.windows.push('3y');
  assert.deepEqual(override.windows, ['full']);
});

test('parseJsonObject accepts empty/object and rejects invalid or non-object JSON', () => {
  assert.deepEqual(parseJsonObject('   '), { ok: true, value: {} });
  assert.deepEqual(parseJsonObject('{"a":1}'), { ok: true, value: { a: 1 } });
  const invalid = parseJsonObject('{bad');
  assert.equal(invalid.ok, false);
  assert.match(invalid.error, /解析失败/);
  const array = parseJsonObject('[1,2]');
  assert.equal(array.ok, false);
  assert.match(array.error, /对象/);
});

test('preview clips to actual coverage and reserves a year for final evaluation', () => {
  const end = Date.parse('2026-12-20T00:00:00Z');
  const start = Date.parse('2019-12-16T00:00:00Z');
  assert.equal(historyPreview(undefined, 1095), '');
  assert.equal(historyPreview({ start, end }, 1095),
    'UTC 2023-12-21 至 2026-12-19 · 1095 天 · 研究 730 天 · 最多 4 个验证期 · 封存 365 天');
  assert.match(historyPreview({ start, end }, 900), /研究 535 天 · 最多 1 个验证期/);
  assert.match(historyPreview({ start, end }, 'full'), /2019-12-16/);
  assert.match(historyPreview({ start: end - 819 * 86400000, end }, 1095), /至少需要 820 天/);
});

test('total history is independent of per-fold windows and validated after overrides', () => {
  const form = createDefaultConfigForm();
  assert.equal(buildResearchConfig(form).config.history_days, 1095);
  for (const history_days of [820, 913, 'full']) {
    const item = buildResearchConfig(form, JSON.stringify({ history_days }));
    assert.equal(item.config.history_days, history_days);
    assert.deepEqual(item.config.windows, form.windows);
  }
  for (const history_days of [819, 820.1, true, null, '3y']) {
    assert.equal(buildResearchConfig(form, JSON.stringify({ history_days })).ok, false);
  }
});

test('buildResearchConfig decouples features, windows, search, resources, xgb and strategy_params', () => {
  const form = createDefaultConfigForm();
  form.czsc = 'off';
  form.windows = ['1y', 'full'];
  form.strategy_trials = 4;
  form.xgb_trials_b = 2;
  form.xgb_trials_s = 6;
  form.seed = 7;
  form.threads = 3;
  form.max_runtime_seconds = 900;
  form.xgb_b.max_depth = 3;
  form.xgb_s.n_estimators = 150;
  const result = buildResearchConfig(form);
  assert.equal(result.ok, true);
  const cfg = result.config;
  assert.deepEqual(Object.keys(cfg).sort(), [
    'features',
    'history_days',
    'resources',
    'search',
    'strategy_params',
    'windows',
    'xgb',
  ]);
  assert.deepEqual(cfg.features, { czsc: false });
  assert.deepEqual(cfg.windows, ['1y', 'full']);
  assert.deepEqual(cfg.search, { strategy_trials: 4, xgb_trials: { B: 2, S: 6 }, seed: 7 });
  assert.deepEqual(cfg.resources, { threads: 3, max_runtime_seconds: 900 });
  assert.equal(cfg.xgb.B.max_depth, 3);
  assert.equal(cfg.xgb.S.n_estimators, 150);
  assert.deepEqual(cfg.strategy_params, {});
});

test('buildResearchConfig deep-merges advanced JSON and validates the merged result', () => {
  const form = createDefaultConfigForm();
  form.czsc = 'on';
  const result = buildResearchConfig(
    form,
    JSON.stringify({
      features: { extra: 'keep' },
      xgb: { B: { max_depth: { min: 2, max: 4, step: 1 } } },
      strategy_params: { ema_period: 55 },
    }),
  );
  assert.equal(result.ok, true);
  assert.deepEqual(result.config.features, { czsc: true, extra: 'keep' });
  assert.deepEqual(result.config.xgb.B.max_depth, { min: 2, max: 4, step: 1 });
  assert.equal(result.config.xgb.S.max_depth, 4);
  assert.deepEqual(result.config.strategy_params, { ema_period: 55 });

  const badWindow = buildResearchConfig(form, JSON.stringify({ windows: ['5y'] }));
  assert.equal(badWindow.ok, false);
  assert.match(badWindow.error, /不支持的窗口/);

  const emptyWindows = buildResearchConfig(form, JSON.stringify({ windows: [] }));
  assert.equal(emptyWindows.ok, false);
  assert.match(emptyWindows.error, /至少选择一个窗口/);

  const badCzsc = buildResearchConfig(form, JSON.stringify({ features: { czsc: 'maybe' } }));
  assert.equal(badCzsc.ok, false);
  assert.match(badCzsc.error, /czsc/);

  const badLr = buildResearchConfig(form, JSON.stringify({ xgb: { B: { learning_rate: 2 } } }));
  assert.equal(badLr.ok, false);
  assert.match(badLr.error, /learning_rate/);

  const badRange = buildResearchConfig(
    form,
    JSON.stringify({ xgb: { B: { max_depth: { min: 5, max: 3, step: 1 } } } }),
  );
  assert.equal(badRange.ok, false);
  assert.match(badRange.error, /搜索区间/);

  const badMinChild = buildResearchConfig(
    form,
    JSON.stringify({ xgb: { S: { min_child_weight: 1.5 } } }),
  );
  assert.equal(badMinChild.ok, false);
  assert.match(badMinChild.error, /min_child_weight/);

  const badJson = buildResearchConfig(form, '{oops');
  assert.equal(badJson.ok, false);
});

test('buildResearchConfig rejects invalid base form values', () => {
  const form = createDefaultConfigForm();
  form.windows = [];
  assert.equal(buildResearchConfig(form).ok, false);

  const invalidSeed = createDefaultConfigForm();
  invalidSeed.seed = 1.5;
  const result = buildResearchConfig(invalidSeed);
  assert.equal(result.ok, false);
  assert.match(result.error, /seed/);

  const invalidThreads = createDefaultConfigForm();
  invalidThreads.threads = 0;
  assert.equal(buildResearchConfig(invalidThreads).ok, false);
});

test('ensureAllowedStrategies keeps base strategy, dedupes and drops blanks', () => {
  assert.deepEqual(ensureAllowedStrategies(['', 'Ma144MacdReversal', 'Baseline'], 'Baseline'), [
    'Ma144MacdReversal',
    'Baseline',
  ]);
  assert.deepEqual(ensureAllowedStrategies([], 'Baseline'), ['Baseline']);
});

test('validateStudyBudget checks each budget field and defaults are valid', () => {
  assert.deepEqual(validateStudyBudget({ ...DEFAULT_STUDY_BUDGET }), { ok: true, errors: [] });
  const invalid = validateStudyBudget({
    max_runs: 0,
    max_trials: -1,
    max_threads: 0,
    max_runtime_seconds: 0,
    max_disk_bytes: 0,
  });
  assert.equal(invalid.ok, false);
  assert.equal(invalid.errors.length, 5);
  const noTrials = validateStudyBudget({ ...DEFAULT_STUDY_BUDGET, max_trials: 0 });
  assert.equal(noTrials.ok, true);
});

test('makeRequestId is deterministic with injected time/random and safe against extremes', () => {
  const id = makeRequestId('eval-study-run', 1000, 0.5);
  assert.match(id, /^eval-study-run-rs-[a-z0-9]+$/);
  assert.equal(id, makeRequestId('eval-study-run', 1000, 0.5));
  assert.equal(makeRequestId('x', 1, 1), makeRequestId('x', 1, 0.999999));
});

test('study/run/evaluation status displays cover canonical and resumable states', () => {
  assert.deepEqual(studyStatusDisplay('open'), { label: '开放中', tone: 'gold' });
  assert.deepEqual(studyStatusDisplay('closed'), { label: '已关闭', tone: 'ok' });
  assert.deepEqual(studyStatusDisplay('weird'), { label: 'weird', tone: 'dim' });

  const running = runControlState('running');
  assert.equal(running.label, '运行中');
  assert.equal(running.canPause, true);
  assert.equal(running.canCancel, true);
  assert.equal(running.canResume, false);
  assert.equal(running.canEvaluate, false);
  assert.equal(running.isActive, true);

  const completed = runControlState('completed');
  assert.equal(completed.canEvaluate, true);
  assert.equal(completed.canCancel, false);

  const cancelled = runControlState('cancelled', true);
  assert.equal(cancelled.canResume, true);
  assert.equal(runControlState('cancelled', false).canResume, false);

  assert.equal(evaluationStatusDisplay('freezing').label, '冻结中');
  assert.equal(evaluationStatusDisplay('completed').tone, 'ok');
  assert.equal(evaluationStatusDisplay('failed').tone, 'danger');
});

test('formatting helpers handle bytes, durations and usage percentages', () => {
  assert.equal(formatBytes(512), '512 B');
  assert.equal(formatBytes(1536), '1.5 KB');
  assert.equal(formatBytes(1024 * 1024), '1.0 MB');
  assert.equal(formatBytes(-1), '—');
  assert.equal(formatDurationSeconds(45), '45 秒');
  assert.equal(formatDurationSeconds(125), '2 分 5 秒');
  assert.equal(formatDurationSeconds(3660), '1 小时 1 分');
  assert.equal(formatDurationSeconds(null), '—');
  assert.equal(usagePercent(5, 10), 50);
  assert.equal(usagePercent(20, 10), 100);
  assert.equal(usagePercent(1, 0), null);
});

test('normalizePageInfo clamps offsets and computes pager bounds', () => {
  assert.deepEqual(normalizePageInfo(45, 0, 20), {
    page: 1,
    offset: 0,
    totalPages: 3,
    rangeStart: 1,
    rangeEnd: 20,
    hasPrev: false,
    hasNext: true,
  });
  const last = normalizePageInfo(45, 999, 20);
  assert.equal(last.page, 3);
  assert.equal(last.offset, 40);
  assert.equal(last.rangeStart, 41);
  assert.equal(last.rangeEnd, 45);
  assert.equal(last.hasNext, false);
  const empty = normalizePageInfo(0, 0, 20);
  assert.equal(empty.totalPages, 1);
  assert.equal(empty.rangeStart, 0);
  assert.equal(empty.rangeEnd, 0);
  const odd = normalizePageInfo(45, 30, 20);
  assert.equal(odd.page, 2);
  assert.equal(odd.offset, 20);
});

test('metricDisplayRows handles B/S tier metrics, tier-map roots and flat compare metrics', () => {
  const nested = {
    B: { '50': { hits: 1, total: 2 }, '70': { hits: 3, total: 4 } },
    S: { '70': { hits: 1, total: 3 } },
  };
  const rows = metricDisplayRows(nested);
  assert.deepEqual(
    rows.map((row) => `${row.side}:${row.tier}`),
    ['B:50', 'B:70', 'S:70'],
  );

  const tierMap = metricDisplayRows({ '70': { hits: 2, total: 2 }, '50': { hits: 1, total: 2 } });
  assert.deepEqual(
    tierMap.map((row) => `${row.side}:${row.tier}`),
    ['—:50', '—:70'],
  );

  const flat = metricDisplayRows({ B: { hits: 10, total: 20, rate: 0.5 }, S: { hits: 1, total: 2 } });
  assert.equal(flat.length, 2);
  assert.equal(flat[0].side, 'B');
  assert.equal(flat[0].tier, '—');

  assert.deepEqual(metricDisplayRows(null), []);
});

test('metricEntries formats ratios, passes and preserves unknown fields', () => {
  const entries = metricEntries({
    hits: 8,
    total: 10,
    rate: 0.8,
    low: 0.49,
    high: 0.94,
    avg_return: 0.0123,
    profit_factor: 1.234,
    brier: 0.12345,
    passed: true,
    custom_field: 'abc',
    nested: { a: 1 },
  });
  const byKey = Object.fromEntries(entries.map((entry) => [entry.key, entry]));
  assert.equal(byKey.hits.value, '8');
  assert.equal(byKey.rate.value, '80.0%');
  assert.equal(byKey.avg_return.value, '+1.23%');
  assert.equal(byKey.profit_factor.value, '1.23');
  assert.equal(byKey.brier.value, '0.123');
  assert.equal(byKey.passed.value, '通过');
  assert.equal(byKey.passed.tone, 'ok');
  assert.equal(byKey.custom_field.label, 'custom_field');
  assert.equal(byKey.custom_field.value, 'abc');
  assert.equal(byKey.nested.value, '{"a":1}');
});

test('response normalizers tolerate malformed or partial payloads', () => {
  const studies = normalizeStudyListResponse({
    items: [
      { study_id: 's1', symbol: 'BTC', strategy: 'Baseline', tier: 70, created: 123 },
      { symbol: 'NO_ID' },
      null,
    ],
  });
  assert.equal(studies.items.length, 1);
  assert.equal(studies.items[0].baseline_id, null);
  assert.deepEqual(studies.items[0].grants, []);
  assert.deepEqual(studies.items[0].recommendations, []);
  assert.deepEqual(studies.items[0].evaluations, []);
  assert.deepEqual(normalizeStudyListResponse(null), { items: [] });

  const runs = normalizeRunPageResponse({
    items: [
      { run_id: 'r1', status: 'running', progress: 140, resumable: 1 },
      { status: 'missing' },
    ],
    total: 1,
  });
  assert.equal(runs.total, 1);
  assert.equal(runs.items[0].progress, 100);
  assert.equal(runs.items[0].resumable, true);
  assert.deepEqual(normalizeRunPageResponse('nope'), { items: [], total: 0 });

  assert.equal(normalizeReportResponse(null), null);
  const report = normalizeReportResponse({
    selection: { chosen: '1y' },
    rolling_validation: { metrics: { B: { '70': { hits: 1 } } } },
    folds: [{ fold_index: 0 }],
    config: { windows: ['1y'] },
    total: 3,
  });
  assert.equal(report.folds.length, 1);
  assert.equal(report.total, 3);
  assert.deepEqual(report.rolling_validation.metrics.B['70'], { hits: 1 });

  const compare = normalizeCompareResponse({
    comparable: true,
    changes: [{ field: 'xgb.B.max_depth', before: 4, after: 3 }, { before: 1 }],
    metrics: { B: { hits: 1 } },
    degraded_sides: ['S'],
    improved_sides: ['B', 7],
    limitations: ['few_common_folds'],
    coverage: { common_date_folds: 2 },
    folds: [
      {
        val_start: '2025-01-01T00:00:00+00:00',
        val_end: '2025-04-01T00:00:00+00:00',
        B: {
          paired: true,
          baseline: { evaluated: true, hits: 3, total: 4, rate: 0.75 },
          candidate: { evaluated: true, hits: 4, total: 4, rate: 1 },
          delta: { rate: 0.25, improved: true, degraded: false },
        },
        S: {
          paired: false,
          baseline: { evaluated: false, reason: 'metric_missing' },
          candidate: { evaluated: false, reason: 'metric_missing' },
          delta: null,
        },
      },
    ],
  });
  assert.equal(compare.comparable, true);
  assert.equal(compare.changes.length, 1);
  assert.deepEqual(compare.degradedSides, ['S']);
  assert.deepEqual(compare.improvedSides, ['B']);
  assert.deepEqual(compare.limitations, ['few_common_folds']);
  assert.deepEqual(compare.coverage, { common_date_folds: 2 });
  assert.equal(compare.folds.length, 1);
  assert.equal(normalizeCompareResponse(null).comparable, false);
  assert.deepEqual(normalizeCompareResponse(null).changes, []);
  assert.deepEqual(normalizeCompareResponse(null).degradedSides, []);

  const started = normalizeEvaluationStarted({
    evaluation_id: 'e1',
    status: 'freezing',
    diagnostic: 1,
  });
  assert.equal(started.diagnostic, true);
  assert.throws(() => normalizeEvaluationStarted(null));
});

test('compareFoldRows summarizes paired and missing fold evidence', () => {
  const rows = compareFoldRows([
    {
      val_start: '2025-01-01T00:00:00+00:00',
      val_end: '2025-04-01T00:00:00+00:00',
      B: {
        paired: true,
        baseline: { evaluated: true, hits: 3, total: 4, rate: 0.75 },
        candidate: { evaluated: true, hits: 4, total: 4, rate: 1 },
        delta: { rate: 0.25, improved: true, degraded: false },
      },
      S: {
        paired: false,
        baseline: { evaluated: false, reason: 'metric_missing' },
        candidate: { evaluated: false, reason: 'metric_missing' },
        delta: null,
      },
    },
  ]);
  assert.equal(rows.length, 2);
  assert.equal(rows[0].side, 'B');
  assert.equal(rows[0].valStart, '2025-01-01 00:00');
  assert.equal(rows[0].paired, true);
  assert.equal(rows[0].baselineSummary, '3/4 · 75.0%');
  assert.equal(rows[0].candidateSummary, '4/4 · 100.0%');
  assert.equal(rows[0].rateDelta, '+25.0pp');
  assert.equal(rows[0].improved, true);
  assert.equal(rows[0].degraded, false);
  assert.equal(rows[1].side, 'S');
  assert.equal(rows[1].paired, false);
  assert.match(rows[1].baselineSummary, /metric_missing/);
  assert.equal(rows[1].rateDelta, '—');
  assert.deepEqual(compareFoldRows('bad'), []);
});

test('display and lookup helpers handle risks, selection entries, recommendations and budgets', () => {
  assert.equal(formatConfigValue(null), '—');
  assert.equal(formatConfigValue(true), 'true');
  assert.equal(formatConfigValue({ a: 1 }), '{"a":1}');
  assert.deepEqual(selectionEntries({ a: 1, b: [2] }), [
    { key: 'a', value: '1' },
    { key: 'b', value: '[2]' },
  ]);
  assert.deepEqual(selectionEntries('x'), [{ key: '值', value: 'x' }]);
  assert.deepEqual(risksToLines('a\n\n b '), ['a', 'b']);
  assert.deepEqual(risksToLines(['r1', 2]), ['r1', '2']);
  assert.deepEqual(risksToLines({ risk: 'x' }), ['risk: x']);

  const study = {
    study_id: 's1',
    recommendations: [{ candidate_id: 'r2', summary: 'ok', risks: ['risk'], created: 1 }],
    evaluations: [
      { evaluation_id: 'e1', run_id: 'r2', status: 'completed', diagnostic: false },
      { evaluation_id: 'e2', run_id: 'r1', status: 'failed', diagnostic: true },
    ],
  };
  assert.equal(findRecommendationForRun(study, 'r2').summary, 'ok');
  assert.equal(findRecommendationForRun(study, 'r1'), null);
  assert.equal(findRecommendationForRun(null, 'r2'), null);
  assert.equal(findEvaluationsForRun(study, 'r2').length, 1);
  assert.equal(findEvaluationsForRun(study, 'r2')[0].evaluation_id, 'e1');

  const rows = budgetRows(
    { max_runs: 8, max_trials: 80, max_runtime_seconds: 3600, max_disk_bytes: 1024 },
    { runs: 2, trials: 20, runtime_seconds: 1800, disk_bytes: 512 },
  );
  assert.equal(rows.length, 4);
  assert.equal(rows[0].usedText, '2');
  assert.equal(rows[0].percent, 25);
  assert.equal(rows[2].usedText, '30 分钟');
  assert.equal(rows[2].limitText, '1 小时');
  assert.equal(rows[3].usedText, '512 B');

  assert.equal(isGrantActive({ revoked: false, expires_at: 2000 }, 1000), true);
  assert.equal(isGrantActive({ revoked: true, expires_at: 2000 }, 1000), false);
  assert.equal(isGrantActive({ revoked: false, expires_at: 1000 }, 1000), false);
});

test('acceptance results survive normalization and unfinished runs do not poll missing reports', () => {
  const study = normalizeStudyListResponse({ items: [{ study_id: 's1', holdout_info: {
    status: 'overlap', count: 2, sources: ['Primary_R4', 'eval_abc'],
  }, evaluations: [
    { evaluation_id: 'e1', run_id: 'r1', status: 'completed', diagnostic: true,
      overlap_count: 2, overlap_sources: ['Primary_R4'],
      metrics: { B: { '70': { total: 0, passed: false } } } },
  ] }] }).items[0];
  assert.equal(study.holdout_info.count, 2);
  assert.deepEqual(study.holdout_info.sources, ['Primary_R4', 'eval_abc']);
  assert.equal(study.evaluations[0].overlap_count, 2);
  assert.deepEqual(study.evaluations[0].overlap_sources, ['Primary_R4']);
  assert.equal(study.evaluations[0].metrics.B['70'].passed, false);
  assert.equal(shouldPollReportStatus('running'), false);
  assert.equal(shouldPollReportStatus('completed'), true);
  assert.equal(holdoutStatusDisplay('unused'), '尚无历史评估记录（首次评估）');
  assert.match(holdoutStatusDisplay('overlap', { count: 2, sources: ['Primary_R4'] }), /探索性/);
  assert.match(holdoutStatusDisplay('overlap', { count: 2, sources: ['Primary_R4'] }), /Primary_R4/);
  assert.match(holdoutStatusDisplay('unknown'), /探索性/);

  const prompt = buildAgentLaunchPrompt(
    { study_id: 'study_1', symbol: 'BTC', strategy: 'Macd4hDeepReversal', tier: 50 },
    "/tmp/user's/grant_abc.json",
  );
  assert.match(prompt, /btc-select-research/);
  assert.match(prompt, /study_1/);
  assert.match(prompt, /BTC_SELECT_GRANT='\/tmp\/user'\\''s\/grant_abc\.json'/);
  assert.match(prompt, /不要读取封存集/);
});
