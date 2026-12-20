import type {
  ResearchBudget,
  ResearchConfig,
  ResearchConfigForm,
} from '../types/research';

/** Preview the trailing span before window eligibility and gap checks in the engine. */
export function historyPreview(
  data: { start: number | null; end: number | null } | undefined,
  requested: number | 'full',
): string {
  if (data?.start == null || data.end == null || data.end <= data.start) return '';
  const day = 86_400_000;
  const start = requested === 'full' ? data.start : Math.max(data.start, data.end - requested * day);
  const days = Math.floor((data.end - start) / day);
  const date = (ms: number) => new Date(ms).toISOString().slice(0, 10);
  const span = `UTC ${date(start)} 至 ${date(data.end - 900_000)} · ${days} 天`;
  if (days < 820) return `${span} · 至少需要 820 天连续行情`;
  const folds = Math.floor((days - 365 - 365) / 90);
  return `${span} · 研究 ${days - 365} 天 · 最多 ${folds} 个验证期 · 封存 365 天`;
}

export const RESEARCH_WINDOWS = ['1y', '2y', '3y', 'full'] as const;
export const RESEARCH_TIERS = [50, 55, 60, 65, 70, 75, 80] as const;

export const DEFAULT_STUDY_BUDGET: ResearchBudget = {
  max_runs: 8,
  max_trials: 80,
  max_threads: 2,
  max_runtime_seconds: 4 * 3600,
  max_disk_bytes: 1024 * 1024 * 1024,
};

export const DEFAULT_GRANT_HOURS = 24;
export const DEFAULT_RUN_PAGE_SIZE = 20;
export const DEFAULT_REPORT_PAGE_SIZE = 10;
export const RESEARCH_POLL_INTERVAL_MS = 8000;

export interface XgbParamsForm {
  max_depth: number;
  n_estimators: number;
  learning_rate: number;
  min_child_weight: number;
  subsample: number;
  colsample_bytree: number;
  reg_lambda: number;
}

function defaultXgbParams(): XgbParamsForm {
  return {
    max_depth: 4,
    n_estimators: 120,
    learning_rate: 0.06,
    min_child_weight: 3,
    subsample: 0.85,
    colsample_bytree: 0.85,
    reg_lambda: 2,
  };
}

export function createDefaultConfigForm(): ResearchConfigForm {
  return {
    czsc: 'auto',
    history_days: 1095,
    windows: ['1y', '2y', '3y', 'full'],
    strategy_trials: 0,
    xgb_trials_b: 0,
    xgb_trials_s: 0,
    seed: 42,
    threads: 2,
    max_runtime_seconds: 1800,
    xgb_b: defaultXgbParams(),
    xgb_s: defaultXgbParams(),
  };
}

export function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function cloneValue<T>(value: T): T {
  if (Array.isArray(value)) {
    return value.map((item) => cloneValue(item)) as T;
  }
  if (isPlainObject(value)) {
    const out: Record<string, unknown> = {};
    for (const [key, item] of Object.entries(value)) {
      out[key] = cloneValue(item);
    }
    return out as T;
  }
  return value;
}

/** Deep merge plain objects without mutating either input. Arrays and scalars are replaced. */
export function deepMerge<T extends Record<string, unknown>>(
  base: T,
  override: Record<string, unknown>,
): T {
  const out: Record<string, unknown> = cloneValue(base);
  for (const [key, value] of Object.entries(override)) {
    if (isPlainObject(value) && isPlainObject(out[key])) {
      out[key] = deepMerge(out[key] as Record<string, unknown>, value);
    } else {
      out[key] = cloneValue(value);
    }
  }
  return out as T;
}

export type ParseJsonResult =
  | { ok: true; value: Record<string, unknown> }
  | { ok: false; error: string };

export function parseJsonObject(text: string): ParseJsonResult {
  const trimmed = text.trim();
  if (!trimmed) return { ok: true, value: {} };
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch (err) {
    const reason = err instanceof Error ? err.message : String(err);
    return { ok: false, error: `高级 JSON 解析失败：${reason}` };
  }
  if (!isPlainObject(parsed)) {
    return { ok: false, error: '高级 JSON 必须是一个对象' };
  }
  return { ok: true, value: parsed };
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isNonNegativeInt(value: unknown): value is number {
  return isFiniteNumber(value) && Number.isInteger(value) && value >= 0;
}

function isPositiveInt(value: unknown): value is number {
  return isFiniteNumber(value) && Number.isInteger(value) && value >= 1;
}

function isParamRange(value: unknown): value is Record<string, unknown> {
  if (!isPlainObject(value)) return false;
  if (!isFiniteNumber(value.min) || !isFiniteNumber(value.max)) return false;
  if (value.min > value.max) return false;
  if ('step' in value && value.step !== undefined) {
    if (!isFiniteNumber(value.step) || value.step <= 0) return false;
  }
  return true;
}

function checkXgbScalar(
  key: string,
  value: number,
): string | null {
  switch (key) {
    case 'max_depth':
    case 'n_estimators':
      if (!Number.isInteger(value) || value < 1) return '必须为正整数';
      return null;
    case 'learning_rate':
      if (value <= 0 || value > 1) return '必须在 (0, 1] 范围内';
      return null;
    case 'min_child_weight':
      if (!Number.isInteger(value) || value < 0) return '必须为非负整数';
      return null;
    case 'subsample':
    case 'colsample_bytree':
      if (value <= 0 || value > 1) return '必须在 (0, 1] 范围内';
      return null;
    case 'reg_lambda':
      if (value < 0) return '必须 ≥ 0';
      return null;
    default:
      return null;
  }
}

function validateXgbSide(side: unknown, label: string): string | null {
  if (!isPlainObject(side)) return `${label} 超参必须是对象`;
  for (const key of [
    'max_depth',
    'n_estimators',
    'learning_rate',
    'min_child_weight',
    'subsample',
    'colsample_bytree',
    'reg_lambda',
  ] as const) {
    if (!(key in side)) continue;
    const value = side[key];
    if (isPlainObject(value)) {
      if (!isParamRange(value)) {
        return `${label} ${key} 搜索区间必须包含有限 min/max（min ≤ max）且 step > 0`;
      }
      const minProblem = checkXgbScalar(key, value.min as number);
      if (minProblem) return `${label} ${key} ${minProblem}`;
      const maxProblem = checkXgbScalar(key, value.max as number);
      if (maxProblem) return `${label} ${key} ${maxProblem}`;
      continue;
    }
    if (!isFiniteNumber(value)) {
      return `${label} ${key} 必须为有限数值或搜索区间`;
    }
    const problem = checkXgbScalar(key, value);
    if (problem) return `${label} ${key} ${problem}`;
  }
  return null;
}

export function validateResearchConfig(
  config: unknown,
): { ok: true; config: ResearchConfig } | { ok: false; error: string } {
  if (!isPlainObject(config)) return { ok: false, error: '配置必须是对象' };

  if ('features' in config) {
    const features = config.features;
    if (!isPlainObject(features)) return { ok: false, error: 'features 必须是对象' };
    if ('czsc' in features) {
      const czsc = features.czsc;
      if (czsc !== 'auto' && typeof czsc !== 'boolean') {
        return { ok: false, error: "features.czsc 必须是 'auto' 或布尔值" };
      }
    }
  }

  if ('history_days' in config && config.history_days !== 'full' &&
      (typeof config.history_days !== 'number' || !Number.isSafeInteger(config.history_days) || config.history_days < 820)) {
    return { ok: false, error: 'history_days 至少 820 天，或选 full 使用整个快照' };
  }
  if ('windows' in config) {
    const windows = config.windows;
    if (!Array.isArray(windows) || windows.length === 0) {
      return { ok: false, error: 'windows 至少选择一个窗口' };
    }
    for (const win of windows) {
      if (typeof win !== 'string' || !(RESEARCH_WINDOWS as readonly string[]).includes(win)) {
        return { ok: false, error: `不支持的窗口：${String(win)}` };
      }
    }
  }

  if ('search' in config) {
    const search = config.search;
    if (!isPlainObject(search)) return { ok: false, error: 'search 必须是对象' };
    if ('strategy_trials' in search && !isNonNegativeInt(search.strategy_trials)) {
      return { ok: false, error: 'search.strategy_trials 必须为非负整数' };
    }
    if ('seed' in search) {
      if (!isFiniteNumber(search.seed) || !Number.isInteger(search.seed)) {
        return { ok: false, error: 'search.seed 必须为整数' };
      }
    }
    if ('xgb_trials' in search) {
      const trials = search.xgb_trials;
      if (!isPlainObject(trials)) return { ok: false, error: 'search.xgb_trials 必须是对象' };
      for (const side of ['B', 'S'] as const) {
        if (side in trials && !isNonNegativeInt(trials[side])) {
          return { ok: false, error: `search.xgb_trials.${side} 必须为非负整数` };
        }
      }
    }
  }

  if ('resources' in config) {
    const resources = config.resources;
    if (!isPlainObject(resources)) return { ok: false, error: 'resources 必须是对象' };
    if ('threads' in resources && !isPositiveInt(resources.threads)) {
      return { ok: false, error: 'resources.threads 必须为正整数' };
    }
    if (
      'max_runtime_seconds' in resources &&
      !(isFiniteNumber(resources.max_runtime_seconds) && resources.max_runtime_seconds >= 1)
    ) {
      return { ok: false, error: 'resources.max_runtime_seconds 必须 ≥ 1' };
    }
  }

  if ('xgb' in config) {
    const xgb = config.xgb;
    if (!isPlainObject(xgb)) return { ok: false, error: 'xgb 必须是对象' };
    for (const side of ['B', 'S'] as const) {
      if (side in xgb) {
        const problem = validateXgbSide(xgb[side], `xgb.${side}`);
        if (problem) return { ok: false, error: problem };
      }
    }
  }

  if ('strategy_params' in config && !isPlainObject(config.strategy_params)) {
    return { ok: false, error: 'strategy_params 必须是对象' };
  }

  return { ok: true, config: cloneValue(config) as ResearchConfig };
}

function buildBaseConfig(
  form: ResearchConfigForm,
): { ok: true; config: ResearchConfig } | { ok: false; error: string } {
  if (!Array.isArray(form.windows) || form.windows.length === 0) {
    return { ok: false, error: '至少选择一个验证窗口' };
  }
  const config: ResearchConfig = {
    features: { czsc: form.czsc === 'auto' ? 'auto' : form.czsc === 'on' },
    history_days: form.history_days,
    windows: [...form.windows],
    search: {
      strategy_trials: form.strategy_trials,
      xgb_trials: { B: form.xgb_trials_b, S: form.xgb_trials_s },
      seed: form.seed,
    },
    resources: {
      threads: form.threads,
      max_runtime_seconds: form.max_runtime_seconds,
    },
    xgb: {
      B: { ...form.xgb_b },
      S: { ...form.xgb_s },
    },
    strategy_params: {},
  };
  return validateResearchConfig(config);
}

export function buildResearchConfig(
  form: ResearchConfigForm,
  advancedJson = '',
): { ok: true; config: ResearchConfig } | { ok: false; error: string } {
  const base = buildBaseConfig(form);
  if (!base.ok) return base;
  const advanced = parseJsonObject(advancedJson);
  if (!advanced.ok) return advanced;
  const merged = deepMerge(
    base.config as Record<string, unknown>,
    advanced.value,
  ) as ResearchConfig;
  return validateResearchConfig(merged);
}

export function validateStudyBudget(
  budget: ResearchBudget,
): { ok: boolean; errors: string[] } {
  const errors: string[] = [];
  if (!isPositiveInt(budget.max_runs)) errors.push('变体实验次数必须为正整数');
  if (!isNonNegativeInt(budget.max_trials)) errors.push('搜索试验次数必须为非负整数');
  if (!isPositiveInt(budget.max_threads)) errors.push('最大线程数必须为正整数');
  if (!(isFiniteNumber(budget.max_runtime_seconds) && budget.max_runtime_seconds >= 1)) {
    errors.push('最长运行时间必须 ≥ 1 秒');
  }
  if (!isPositiveInt(budget.max_disk_bytes)) errors.push('磁盘限额必须为正整数（字节）');
  return { ok: errors.length === 0, errors };
}

export function ensureAllowedStrategies(selected: string[], strategy: string): string[] {
  const out = new Set<string>();
  for (const name of selected) {
    if (typeof name === 'string' && name.trim()) out.add(name);
  }
  if (strategy) out.add(strategy);
  return Array.from(out);
}

export function makeRequestId(
  prefix: string,
  now = Date.now(),
  random = Math.random(),
): string {
  const safeRandom = Number.isFinite(random) ? Math.min(Math.max(random, 0), 0.999999) : 0;
  const suffix = Math.floor(safeRandom * 0xffffff)
    .toString(36)
    .padStart(4, '0');
  return `${prefix}-${now.toString(36)}-${suffix}`;
}
