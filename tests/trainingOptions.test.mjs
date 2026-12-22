import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  createDefaultTrainingOptionsForm,
  formatLabelSummary,
  groupFeatures,
  summarizeTrainingOptions,
  syncDefaultsFromStrategyMeta,
  validateAndBuildTrainOptions,
} from '../src/utils/trainingOptions.ts';

const SAMPLE_META = {
  strategy: 'Macd4hDeepReversal',
  label_version: 'atr-tp25-sl20-72h-v1',
  acceptance_mode: 'wave',
  label_config: {
    kind: 'atr_barrier',
    tp_atr: 2.5,
    sl_atr: 2.0,
    horizon_hours: 72,
    fee_bps: 10,
    slippage_bps: 0,
  },
  params: {
    dea_rank_max_pct: { low: 15, high: 50, default: 35, optimize: true },
  },
  features: [
    { name: '%-macd_dea_pct_4h', group: '4h', is_czsc: false },
    { name: '%-rsi_1h', group: '1h', is_czsc: false },
    { name: '%-ret_1d', group: '1d', is_czsc: false },
    { name: '%-czsc_4h_bi_dir', group: 'czsc', is_czsc: true },
  ],
};

test('groupFeatures orders groups deterministically and syncDefaults populates non-CZSC whitelist', () => {
  const groups = groupFeatures(SAMPLE_META.features);
  assert.deepEqual(
    groups.map((g) => g.group),
    ['4h', '1h', '1d', 'czsc'],
  );

  const form = createDefaultTrainingOptionsForm();
  syncDefaultsFromStrategyMeta(form, SAMPLE_META);
  assert.equal(form.tpAtr, 2.5);
  assert.equal(form.slAtr, 2.0);
  assert.equal(form.horizonHours, 72);
  assert.deepEqual(form.whitelist, ['%-macd_dea_pct_4h', '%-rsi_1h', '%-ret_1d']);
});

test('validateAndBuildTrainOptions builds auto-ablation, whitelist, and custom ATR exit payloads', () => {
  const form = createDefaultTrainingOptionsForm();
  syncDefaultsFromStrategyMeta(form, SAMPLE_META);

  // Default: strategy default label + auto ablation
  const defRes = validateAndBuildTrainOptions(form, SAMPLE_META);
  assert.equal(defRes.ok, true);
  assert.equal(defRes.options.label, undefined);
  assert.deepEqual(defRes.options.features, { czsc: 'auto', ablation: 'auto' });

  // Custom ATR exit + slippage + non-CZSC whitelist
  form.labelMode = 'atr_barrier';
  form.tpAtr = 3.0;
  form.slAtr = 1.5;
  form.horizonHours = 96;
  form.slippageBps = 2;
  form.featureMode = 'whitelist';
  form.whitelist = ['%-macd_dea_pct_4h', '%-rsi_1h'];
  const customRes = validateAndBuildTrainOptions(form, SAMPLE_META);
  assert.equal(customRes.ok, true);
  assert.deepEqual(customRes.options.label, {
    kind: 'atr_barrier',
    tp_atr: 3,
    sl_atr: 1.5,
    horizon_hours: 96,
    fee_bps: 10,
    slippage_bps: 2,
  });
  assert.deepEqual(customRes.options.features, {
    czsc: false,
    include: ['%-macd_dea_pct_4h', '%-rsi_1h'],
  });

  // Including a CZSC feature enables czsc automatically and supports in-whitelist ablation
  form.whitelist = ['%-macd_dea_pct_4h', '%-czsc_4h_bi_dir'];
  form.ablateWithinWhitelist = true;
  const czscRes = validateAndBuildTrainOptions(form, SAMPLE_META);
  assert.equal(czscRes.ok, true);
  assert.deepEqual(czscRes.options.features, {
    czsc: true,
    include: ['%-macd_dea_pct_4h', '%-czsc_4h_bi_dir'],
    ablation: 'auto',
  });

  // All features mode
  form.featureMode = 'all';
  const allRes = validateAndBuildTrainOptions(form, SAMPLE_META);
  assert.equal(allRes.ok, true);
  assert.deepEqual(allRes.options.features, { czsc: true });
});

test('validateAndBuildTrainOptions rejects invalid exit parameters and empty whitelist', () => {
  const form = createDefaultTrainingOptionsForm();
  form.featureMode = 'whitelist';
  form.whitelist = [];
  assert.equal(validateAndBuildTrainOptions(form, SAMPLE_META).ok, false);

  form.featureMode = 'auto_ablation';
  form.labelMode = 'atr_barrier';
  form.tpAtr = 0.2;
  assert.equal(validateAndBuildTrainOptions(form, SAMPLE_META).ok, false);

  form.tpAtr = 2.5;
  form.horizonHours = 500;
  assert.equal(validateAndBuildTrainOptions(form, SAMPLE_META).ok, false);

  form.horizonHours = 72;
  form.slippageBps = 150;
  assert.equal(validateAndBuildTrainOptions(form, SAMPLE_META).ok, false);
});

test('formatLabelSummary and summarizeTrainingOptions render readable summaries', () => {
  assert.equal(
    formatLabelSummary(SAMPLE_META.label_config, SAMPLE_META.label_version, 'wave'),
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
  const form = createDefaultTrainingOptionsForm();
  syncDefaultsFromStrategyMeta(form, SAMPLE_META);
  const summary = summarizeTrainingOptions(form, SAMPLE_META);
  assert.match(summary, /自动消融/);
  assert.match(summary, /搜参\/早停：自动/);

  form.windows = ['2y'];
  form.searchMode = 'fixed';
  form.strategyParamOverrides = { dea_rank_max_pct: '25' };
  const exactRes = validateAndBuildTrainOptions(form, SAMPLE_META);
  assert.equal(exactRes.ok, true);
  assert.deepEqual(exactRes.options.windows, ['2y']);
  assert.deepEqual(exactRes.options.search, { strategy_trials: 0, xgb_trials: { B: 0, S: 0 } });
  assert.deepEqual(exactRes.options.strategy_params, { dea_rank_max_pct: 25 });
  assert.match(summarizeTrainingOptions(form, SAMPLE_META), /dea_rank_max_pct=25/);

  form.strategyParamOverrides = { dea_rank_max_pct: '99' };
  assert.equal(validateAndBuildTrainOptions(form, SAMPLE_META).ok, false);
  form.strategyParamOverrides = {};
  form.windows = [];
  assert.equal(validateAndBuildTrainOptions(form, SAMPLE_META).ok, false);
});
