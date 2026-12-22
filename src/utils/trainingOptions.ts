import type {
  FeatureMeta,
  LabelConfig,
  LabelKind,
  StrategyMeta,
  TrainOptions,
} from '../types/ipc';

export type LabelModeChoice = 'strategy_default' | LabelKind;
export type FeatureSelectionMode = 'auto_ablation' | 'whitelist' | 'all';
export type SearchModeChoice = 'auto' | 'fixed';
export const TRAIN_WINDOWS = ['1y', '2y', '3y', 'full'] as const;

export interface TrainingOptionsForm {
  labelMode: LabelModeChoice;
  tpAtr: number;
  slAtr: number;
  horizonHours: number;
  feeBps: number;
  slippageBps: number;
  featureMode: FeatureSelectionMode;
  whitelist: string[];
  ablateWithinWhitelist: boolean;
  windows: string[];
  searchMode: SearchModeChoice;
  strategyParamOverrides: Record<string, string>;
}

export interface FeatureGroupBucket {
  group: string;
  label: string;
  items: FeatureMeta[];
}

export const FEATURE_GROUP_ORDER = ['core', '4h', '1h', '1d', '15m', 'czsc'] as const;

export const FEATURE_GROUP_LABELS: Record<string, string> = {
  core: '策略核心',
  '4h': '4 小时',
  '1h': '1 小时',
  '1d': '日线',
  '15m': '15 分钟',
  czsc: 'CZSC 缠论',
};

export function createDefaultTrainingOptionsForm(): TrainingOptionsForm {
  return {
    labelMode: 'strategy_default',
    tpAtr: 2.5,
    slAtr: 2.0,
    horizonHours: 72,
    feeBps: 10,
    slippageBps: 0,
    featureMode: 'auto_ablation',
    whitelist: [],
    ablateWithinWhitelist: false,
    windows: [...TRAIN_WINDOWS],
    searchMode: 'auto',
    strategyParamOverrides: {},
  };
}

export function isCzscFeatureName(name: string): boolean {
  return name.startsWith('%-czsc_') || name.startsWith('%czsc_');
}

export function groupFeatures(features: FeatureMeta[]): FeatureGroupBucket[] {
  const byGroup = new Map<string, FeatureMeta[]>();
  for (const item of features) {
    const key = item.group || (item.is_czsc ? 'czsc' : 'core');
    const list = byGroup.get(key) ?? [];
    list.push(item);
    byGroup.set(key, list);
  }
  const orderedKeys = [
    ...FEATURE_GROUP_ORDER.filter((k) => byGroup.has(k)),
    ...Array.from(byGroup.keys()).filter(
      (k) => !(FEATURE_GROUP_ORDER as readonly string[]).includes(k),
    ),
  ];
  return orderedKeys.map((group) => ({
    group,
    label: FEATURE_GROUP_LABELS[group] ?? group,
    items: byGroup.get(group) ?? [],
  }));
}

export function syncDefaultsFromStrategyMeta(
  form: TrainingOptionsForm,
  meta: StrategyMeta | null,
): void {
  if (!meta) return;
  if (form.labelMode === 'strategy_default') {
    const cfg = meta.label_config;
    if (cfg?.kind === 'atr_barrier') {
      form.tpAtr = typeof cfg.tp_atr === 'number' ? cfg.tp_atr : 2.5;
      form.slAtr = typeof cfg.sl_atr === 'number' ? cfg.sl_atr : 2.0;
      form.horizonHours = typeof cfg.horizon_hours === 'number' ? cfg.horizon_hours : 72;
    }
    form.feeBps = typeof cfg?.fee_bps === 'number' ? cfg.fee_bps : 10;
    form.slippageBps = typeof cfg?.slippage_bps === 'number' ? cfg.slippage_bps : 0;
  }
  const validNames = new Set(meta.features.map((item) => item.name));
  const retained = form.whitelist.filter((name) => validNames.has(name));
  if (retained.length > 0) {
    form.whitelist = retained;
  } else {
    const nonCzsc = meta.features.filter((item) => !item.is_czsc).map((item) => item.name);
    form.whitelist = nonCzsc.length > 0 ? nonCzsc : meta.features.map((item) => item.name);
  }
  const validParamKeys = new Set(Object.keys(meta.params ?? {}));
  const nextOverrides: Record<string, string> = {};
  for (const [key, val] of Object.entries(form.strategyParamOverrides)) {
    if (validParamKeys.has(key)) nextOverrides[key] = val;
  }
  form.strategyParamOverrides = nextOverrides;
}

function isFiniteInRange(value: number, min: number, max: number): boolean {
  return typeof value === 'number' && Number.isFinite(value) && value >= min && value <= max;
}

export function formatLabelSummary(
  labelConfig?: LabelConfig | null,
  labelVersion?: string,
  acceptanceMode?: 'standard' | 'wave',
): string {
  const kind =
    labelConfig?.kind ??
    (acceptanceMode === 'wave' || (labelVersion ?? '').startsWith('atr-')
      ? 'atr_barrier'
      : 'six_4h');
  const feeBps = typeof labelConfig?.fee_bps === 'number' ? labelConfig.fee_bps : 10;
  const slippageBps = typeof labelConfig?.slippage_bps === 'number' ? labelConfig.slippage_bps : 0;
  const totalCostPct = (feeBps + 2 * slippageBps) / 100;
  const costText =
    Math.abs(feeBps - 10) > 1e-6 || Math.abs(slippageBps) > 1e-6
      ? ` · 成本 ${totalCostPct.toFixed(2)}%`
      : '';
  if (kind === 'atr_barrier') {
    const tp = typeof labelConfig?.tp_atr === 'number' ? labelConfig.tp_atr : 2.5;
    const sl = typeof labelConfig?.sl_atr === 'number' ? labelConfig.sl_atr : 2.0;
    const hours = typeof labelConfig?.horizon_hours === 'number' ? labelConfig.horizon_hours : 72;
    return `波段 TP ${tp}×ATR / SL ${sl}×ATR · ${hours}h${costText}`;
  }
  return `标准 24h 方向${costText}`;
}

export function summarizeTrainingOptions(
  form: TrainingOptionsForm,
  meta: StrategyMeta | null,
): string {
  let labelPart: string;
  if (form.labelMode === 'strategy_default') {
    const base = meta
      ? formatLabelSummary(meta.label_config, meta.label_version, meta.acceptance_mode)
      : '跟随策略默认';
    const customCost =
      Math.abs(form.feeBps - 10) > 1e-6 || Math.abs(form.slippageBps) > 1e-6
        ? ` · 成本 ${((form.feeBps + 2 * form.slippageBps) / 100).toFixed(2)}%`
        : '';
    labelPart = `退出：策略默认（${base}${customCost && !base.includes('成本') ? customCost : ''}）`;
  } else if (form.labelMode === 'six_4h') {
    labelPart = `退出：${formatLabelSummary({
      kind: 'six_4h',
      fee_bps: form.feeBps,
      slippage_bps: form.slippageBps,
    })}`;
  } else {
    labelPart = `退出：${formatLabelSummary({
      kind: 'atr_barrier',
      tp_atr: form.tpAtr,
      sl_atr: form.slAtr,
      horizon_hours: form.horizonHours,
      fee_bps: form.feeBps,
      slippage_bps: form.slippageBps,
    })}`;
  }

  let featurePart: string;
  if (form.featureMode === 'auto_ablation') {
    featurePart = '特征：自动消融';
  } else if (form.featureMode === 'whitelist') {
    featurePart = `特征：白名单 ${form.whitelist.length} 项${
      form.ablateWithinWhitelist ? '（组内自动消融）' : ''
    }`;
  } else {
    featurePart = '特征：全部特征';
  }

  const winPart =
    form.windows.length > 0 && form.windows.length < TRAIN_WINDOWS.length
      ? ` · 窗口：${form.windows.join('/')}`
      : '';
  const searchPart = form.searchMode === 'fixed' ? '搜参：关闭(固定)' : '搜参/早停：自动';
  const paramOverrides = Object.entries(form.strategyParamOverrides).filter(([, v]) => v.trim() !== '');
  const paramPart =
    paramOverrides.length > 0
      ? ` · 参数：${paramOverrides.map(([k, v]) => `${k}=${v.trim()}`).join(',')}`
      : '';

  return `${labelPart} · ${featurePart}${winPart}${paramPart} · ${searchPart}`;
}

export function validateAndBuildTrainOptions(
  form: TrainingOptionsForm,
  meta: StrategyMeta | null,
): { ok: true; options: TrainOptions } | { ok: false; error: string } {
  if (!isFiniteInRange(form.feeBps, 0, 200)) {
    return { ok: false, error: '双边手续费必须在 0 到 200 bps 之间' };
  }
  if (!isFiniteInRange(form.slippageBps, 0, 100)) {
    return { ok: false, error: '单边滑点必须在 0 到 100 bps 之间' };
  }

  const options: TrainOptions = {};
  const effectiveKind: LabelKind =
    form.labelMode === 'strategy_default'
      ? meta?.label_config?.kind ?? (meta?.acceptance_mode === 'wave' ? 'atr_barrier' : 'six_4h')
      : form.labelMode;

  const isDefaultCost =
    Math.abs(form.feeBps - 10) < 1e-6 && Math.abs(form.slippageBps) < 1e-6;

  if (form.labelMode !== 'strategy_default' || !isDefaultCost) {
    if (effectiveKind === 'atr_barrier') {
      if (!isFiniteInRange(form.tpAtr, 0.5, 10)) {
        return { ok: false, error: '止盈倍数 tp_atr 必须在 0.5 到 10 之间' };
      }
      if (!isFiniteInRange(form.slAtr, 0.5, 10)) {
        return { ok: false, error: '止损倍数 sl_atr 必须在 0.5 到 10 之间' };
      }
      if (!Number.isInteger(form.horizonHours) || form.horizonHours < 12 || form.horizonHours > 336) {
        return { ok: false, error: '最大持有小时必须在 12 到 336 之间的整数' };
      }
      options.label = {
        kind: 'atr_barrier',
        tp_atr: Number(form.tpAtr.toFixed(4)),
        sl_atr: Number(form.slAtr.toFixed(4)),
        horizon_hours: Math.round(form.horizonHours),
        fee_bps: Number(form.feeBps.toFixed(4)),
        slippage_bps: Number(form.slippageBps.toFixed(4)),
      };
    } else {
      options.label = {
        kind: 'six_4h',
        fee_bps: Number(form.feeBps.toFixed(4)),
        slippage_bps: Number(form.slippageBps.toFixed(4)),
      };
    }
  }

  if (form.featureMode === 'auto_ablation') {
    options.features = { czsc: 'auto', ablation: 'auto' };
  } else if (form.featureMode === 'whitelist') {
    const clean = Array.from(new Set(form.whitelist.filter((item) => item.startsWith('%'))));
    if (clean.length === 0) {
      return { ok: false, error: '自定义特征白名单至少需要勾选 1 个特征' };
    }
    const hasCzsc = clean.some((name) => isCzscFeatureName(name));
    options.features = {
      czsc: hasCzsc,
      include: clean,
      ...(form.ablateWithinWhitelist ? { ablation: 'auto' as const } : {}),
    };
  } else {
    options.features = { czsc: true };
  }

  const orderedWindows = TRAIN_WINDOWS.filter((w) => form.windows.includes(w));
  if (orderedWindows.length === 0) {
    return { ok: false, error: '至少需要选择 1 个训练窗口（1y / 2y / 3y / full）' };
  }
  if (orderedWindows.length < TRAIN_WINDOWS.length) {
    options.windows = [...orderedWindows];
  }

  if (form.searchMode === 'fixed') {
    options.search = { strategy_trials: 0, xgb_trials: { B: 0, S: 0 } };
  }

  const overrides: Record<string, number> = {};
  for (const [key, raw] of Object.entries(form.strategyParamOverrides)) {
    const trimmed = raw.trim();
    if (!trimmed) continue;
    const num = Number(trimmed);
    if (!Number.isInteger(num)) {
      return { ok: false, error: `策略参数 ${key} 必须是整数` };
    }
    const metaParam = meta?.params?.[key];
    if (metaParam && (num < metaParam.low || num > metaParam.high)) {
      return { ok: false, error: `策略参数 ${key} 必须在 ${metaParam.low} 到 ${metaParam.high} 之间` };
    }
    overrides[key] = num;
  }
  if (Object.keys(overrides).length > 0) {
    options.strategy_params = overrides;
  }

  return { ok: true, options };
}
