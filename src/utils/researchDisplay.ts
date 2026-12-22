function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return isPlainObject(value) ? value : null;
}

function asArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function formatConfigValue(value: unknown): string {
  if (value === null || value === undefined) return '—';
  if (typeof value === 'string') return value;
  if (typeof value === 'number') return String(value);
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

export interface MetricDisplayRow {
  side: string;
  tier: string;
  raw: Record<string, unknown>;
}

const TIER_KEY_RE = /^\d{2,3}$/;

export function metricDisplayRows(metrics: unknown): MetricDisplayRow[] {
  const root = asRecord(metrics);
  if (!root) return [];
  const rootKeys = Object.keys(root);
  if (
    rootKeys.length > 0 &&
    rootKeys.every((key) => TIER_KEY_RE.test(key) && isPlainObject(root[key]))
  ) {
    return rootKeys
      .slice()
      .sort((a, b) => Number(a) - Number(b))
      .map((tier) => ({ side: '—', tier, raw: root[tier] as Record<string, unknown> }));
  }
  const sideKeys = ['B', 'S'].filter((side) => side in root);
  for (const key of rootKeys) {
    if (!sideKeys.includes(key) && isPlainObject(root[key])) sideKeys.push(key);
  }
  if (sideKeys.length === 0) {
    return [{ side: '—', tier: '—', raw: root }];
  }
  const rows: MetricDisplayRow[] = [];
  for (const side of sideKeys) {
    const sideValue = root[side];
    if (!isPlainObject(sideValue)) continue;
    const childKeys = Object.keys(sideValue).filter((key) => isPlainObject(sideValue[key]));
    if (childKeys.length === 0) {
      rows.push({ side, tier: '—', raw: sideValue });
      continue;
    }
    const sorted = childKeys.slice().sort((a, b) => {
      const na = Number(a);
      const nb = Number(b);
      if (Number.isFinite(na) && Number.isFinite(nb)) return na - nb;
      return a.localeCompare(b);
    });
    for (const tier of sorted) {
      rows.push({ side, tier, raw: sideValue[tier] as Record<string, unknown> });
    }
  }
  return rows;
}

const METRIC_LABELS: Record<string, string> = {
  hits: '命中',
  total: '提醒数',
  rate: '命中率',
  hit_rate: '命中率',
  low: 'Wilson 下限',
  high: 'Wilson 上限',
  wilson_low: 'Wilson 下限',
  wilson_high: 'Wilson 上限',
  passed: '验收状态',
  avg_return: '均收',
  total_return: '累计收益',
  net_expectancy: '净期望',
  profit_factor: 'PF',
  max_drawdown: '最大回撤',
  rr: '风险回报比',
  brier: 'Brier',
  brier_score: 'Brier',
  probability_brier: '概率 Brier',
  calibration_brier: '校准 Brier',
  alerts_per_month: '每月提醒',
  alerts_per_month_dedup: '每月去重提醒',
  dedup_alerts: '去重提醒',
  candidates: '候选数',
  valid_labels: '有效标签',
  skipped: '跳过',
  skip_reason: '跳过原因',
  reason: '原因',
  message: '说明',
  error: '错误',
  window: '窗口',
  chosen_window: '窗口',
  fit_samples: '训练样本',
  calibration_samples: '校准样本',
  sealed_candidates: '封存候选',
  folds: '折数',
  rolling_hits: '滚动命中',
  rolling_total: '滚动提醒',
  rolling_rate: '滚动命中率',
  rolling_avg_return: '滚动均收',
  rolling_profit_factor: '滚动 PF',
  acceptance_mode: '验收模式',
  min_alerts: '最少提醒',
};

const RATIO_KEYS = new Set([
  'rate',
  'hit_rate',
  'low',
  'high',
  'wilson_low',
  'wilson_high',
  'rolling_rate',
]);
const SIGNED_RATIO_KEYS = new Set([
  'avg_return',
  'total_return',
  'net_expectancy',
  'max_drawdown',
  'rolling_avg_return',
]);
const DECIMAL_KEYS: Record<string, number> = {
  profit_factor: 2,
  rr: 2,
  rolling_profit_factor: 2,
  brier: 3,
  brier_score: 3,
  probability_brier: 3,
  calibration_brier: 3,
};

function formatMetricValue(key: string, value: unknown): string {
  if (value === null || value === undefined) return '—';
  if (typeof value === 'boolean') return value ? '是' : '否';
  if (typeof value === 'number' && Number.isFinite(value)) {
    if (RATIO_KEYS.has(key)) return `${(value * 100).toFixed(1)}%`;
    if (SIGNED_RATIO_KEYS.has(key)) {
      const pct = value * 100;
      return `${pct > 0 ? '+' : ''}${pct.toFixed(2)}%`;
    }
    if (key in DECIMAL_KEYS) return value.toFixed(DECIMAL_KEYS[key]);
    if (Number.isInteger(value)) return String(value);
    return String(Number(value.toFixed(4)));
  }
  return formatConfigValue(value);
}

export interface MetricEntry {
  key: string;
  label: string;
  value: string;
  tone?: 'ok' | 'danger' | 'gold';
}

const METRIC_ORDER = [
  'acceptance_mode',
  'passed',
  'hits',
  'total',
  'rate',
  'hit_rate',
  'avg_return',
  'total_return',
  'net_expectancy',
  'rr',
  'profit_factor',
  'max_drawdown',
  'low',
  'wilson_low',
  'high',
  'wilson_high',
  'min_alerts',
  'rolling_hits',
  'rolling_total',
  'rolling_rate',
  'rolling_avg_return',
  'rolling_profit_factor',
  'brier',
  'brier_score',
  'probability_brier',
  'calibration_brier',
  'window',
  'chosen_window',
  'fit_samples',
  'calibration_samples',
  'sealed_candidates',
  'candidates',
  'valid_labels',
  'dedup_alerts',
  'alerts_per_month',
  'alerts_per_month_dedup',
  'folds',
  'skipped',
  'skip_reason',
  'reason',
  'message',
  'error',
];

const METRIC_ORDER_INDEX = new Map(METRIC_ORDER.map((k, idx) => [k, idx]));

export function isAcceptanceMetricRow(raw: Record<string, unknown>): boolean {
  return (
    typeof raw.hits === 'number' &&
    typeof raw.total === 'number' &&
    ('passed' in raw || 'rate' in raw || 'low' in raw)
  );
}

export function metricEntries(raw: Record<string, unknown>): MetricEntry[] {
  const keys = Object.keys(raw).sort((a, b) => {
    const ia = METRIC_ORDER_INDEX.get(a) ?? 999;
    const ib = METRIC_ORDER_INDEX.get(b) ?? 999;
    if (ia !== ib) return ia - ib;
    return a.localeCompare(b);
  });
  const entries: MetricEntry[] = [];
  for (const key of keys) {
    const value = raw[key];
    if (value === null || value === undefined) continue;
    if (typeof value === 'object' && !Array.isArray(value)) {
      // Nested metric groups are displayed by their parent fold view.
      if (key === 'metrics' || key === 'sides' || key === 'tiers') continue;
    }
    const entry: MetricEntry = {
      key,
      label: METRIC_LABELS[key] ?? key,
      value: key === 'passed' ? (value ? '通过' : '未通过') : formatMetricValue(key, value),
    };
    if (key === 'passed') entry.tone = value ? 'ok' : 'danger';
    entries.push(entry);
  }
  return entries;
}

export interface CompareFoldRow {
  key: string;
  valStart: string;
  valEnd: string;
  side: string;
  paired: boolean;
  baselineSummary: string;
  candidateSummary: string;
  rateDelta: string;
  degraded: boolean;
  improved: boolean;
}

function shortTime(value: unknown): string {
  if (typeof value !== 'string') return '—';
  return value.replace('T', ' ').slice(0, 16);
}

function foldSideSummary(raw: unknown): string {
  const obj = asRecord(raw);
  if (!obj) return '—';
  if (obj.evaluated === false) {
    return `未评估${typeof obj.reason === 'string' && obj.reason ? `（${obj.reason}）` : ''}`;
  }
  const hits = typeof obj.hits === 'number' ? obj.hits : null;
  const total = typeof obj.total === 'number' ? obj.total : null;
  const rate = typeof obj.rate === 'number' ? `${(obj.rate * 100).toFixed(1)}%` : '—';
  const counts = hits !== null && total !== null ? `${hits}/${total}` : '—';
  return `${counts} · ${rate}`;
}

export function compareFoldRows(folds: unknown): CompareFoldRow[] {
  const rows: CompareFoldRow[] = [];
  for (const foldRaw of asArray(folds)) {
    const fold = asRecord(foldRaw);
    if (!fold) continue;
    const valStart = shortTime(fold.val_start);
    const valEnd = shortTime(fold.val_end);
    for (const side of ['B', 'S']) {
      const sideRaw = asRecord(fold[side]);
      if (!sideRaw) continue;
      const delta = asRecord(sideRaw.delta);
      const paired = Boolean(sideRaw.paired);
      const deltaRate = delta && typeof delta.rate === 'number' ? delta.rate : null;
      rows.push({
        key: `${valStart}-${valEnd}-${side}`,
        valStart,
        valEnd,
        side,
        paired,
        baselineSummary: foldSideSummary(sideRaw.baseline),
        candidateSummary: foldSideSummary(sideRaw.candidate),
        rateDelta:
          deltaRate === null
            ? '—'
            : `${deltaRate > 0 ? '+' : ''}${(deltaRate * 100).toFixed(1)}pp`,
        degraded: delta?.degraded === true,
        improved: delta?.improved === true,
      });
    }
  }
  return rows;
}
