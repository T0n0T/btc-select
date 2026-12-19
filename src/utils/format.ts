import type { DataStatus, JobInfo, SignalRecord, TrendDirection } from '@/types/ipc';

const BAR_MS = 15 * 60 * 1000;

const SYMBOL_COLORS: Record<string, string> = {
  BTC: '#f49a28',
  ETH: '#7287ee',
  SOL: '#53d4b6',
  XRP: '#abb9cc',
  DOGE: '#d6ac50',
  ADA: '#609cf4',
  LINK: '#6889e6',
  AVAX: '#f36c75',
  BNB: '#f0b90b',
  SUI: '#4da2ff',
  TON: '#39a0ed',
  ARB: '#4c8bf5',
  OP: '#ff4852',
};

const PALETTE = [
  '#53d4b6',
  '#7287ee',
  '#f49a28',
  '#609cf4',
  '#d6ac50',
  '#f36c75',
  '#a586f7',
  '#76c6e8',
];

export function getSymbolColor(symbol: string): string {
  const upper = symbol.toUpperCase();
  if (SYMBOL_COLORS[upper]) return SYMBOL_COLORS[upper];
  let hash = 0;
  for (let i = 0; i < upper.length; i += 1) {
    hash = (hash * 31 + upper.charCodeAt(i)) >>> 0;
  }
  return PALETTE[hash % PALETTE.length];
}

export function getPriceDigits(symbol: string, value?: number | null): number {
  if (value == null || !Number.isFinite(value)) return symbol === 'BTC' ? 1 : 2;
  const abs = Math.abs(value);
  if (symbol === 'BTC' && abs >= 100) return 1;
  if (abs === 0) return 2;
  if (abs >= 1000) return 1;
  if (abs >= 10) return 2;
  if (abs >= 1) return 3;
  if (abs >= 0.01) return 4;
  if (abs >= 0.0001) return 6;
  return 8;
}

export function formatPrice(symbol: string, value?: number | null): string {
  if (value == null || !Number.isFinite(value)) return '—';
  const digits = getPriceDigits(symbol, value);
  return value.toLocaleString('en-US', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function formatChange(change?: number | null): string {
  if (change == null || !Number.isFinite(change)) return '—';
  const prefix = change > 0 ? '+' : '';
  return `${prefix}${change.toFixed(2)}%`;
}

export function formatRatePercent(ratio?: number | null, digits = 1): string {
  if (ratio == null || !Number.isFinite(ratio)) return '—';
  return `${(ratio * 100).toFixed(digits)}%`;
}

export function formatSignedPercent(ratio?: number | null, digits = 2): string {
  if (ratio == null || !Number.isFinite(ratio)) return '—';
  const pct = ratio * 100;
  const prefix = pct > 0 ? '+' : '';
  return `${prefix}${pct.toFixed(digits)}%`;
}

export function formatRatio(value?: number | null, digits = 2): string {
  if (value == null || !Number.isFinite(value)) return '—';
  return value.toFixed(digits);
}

export function formatProfitFactor(
  pf?: number | null,
  hits?: number,
  total?: number,
): string {
  if (pf != null && Number.isFinite(pf)) return pf.toFixed(2);
  if (total && total > 0 && hits === total) return '∞';
  return '—';
}

export function formatCiRange(low?: number | null, high?: number | null): string {
  if (low == null || high == null || !Number.isFinite(low) || !Number.isFinite(high)) return '—';
  return `${Math.round(low * 100)}–${Math.round(high * 100)}%`;
}

export function formatProbabilityPercent(prob?: number | null): string {
  if (prob == null || !Number.isFinite(prob)) return '—';
  return `${Math.round(prob * 100)}%`;
}

function getBeijingParts(ms: number): Record<string, string> {
  const fmt = new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Shanghai',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hourCycle: 'h23',
  });
  const parts: Record<string, string> = {};
  for (const part of fmt.formatToParts(new Date(ms))) {
    if (part.type !== 'literal') parts[part.type] = part.value;
  }
  return parts;
}

export function formatBeijingTime(ms?: number | null, pattern: 'HH:mm' | 'HH:mm:ss' | 'MM/DD HH:mm' | 'YYYY-MM-DD HH:mm' | 'YYYY-MM-DD HH:mm:ss' = 'HH:mm'): string {
  if (ms == null || !Number.isFinite(ms)) return '—';
  const p = getBeijingParts(ms);
  switch (pattern) {
    case 'HH:mm':
      return `${p.hour}:${p.minute}`;
    case 'HH:mm:ss':
      return `${p.hour}:${p.minute}:${p.second}`;
    case 'MM/DD HH:mm':
      return `${p.month}/${p.day} ${p.hour}:${p.minute}`;
    case 'YYYY-MM-DD HH:mm':
      return `${p.year}-${p.month}-${p.day} ${p.hour}:${p.minute}`;
    case 'YYYY-MM-DD HH:mm:ss':
      return `${p.year}-${p.month}-${p.day} ${p.hour}:${p.minute}:${p.second}`;
  }
}

export function formatUtcDate(ms?: number | null): string {
  if (ms == null || !Number.isFinite(ms)) return '—';
  const d = new Date(ms);
  const y = d.getUTCFullYear();
  const m = String(d.getUTCMonth() + 1).padStart(2, '0');
  const day = String(d.getUTCDate()).padStart(2, '0');
  return `${y}-${m}-${day}`;
}

export function formatUtcDateTime(sec?: number | null, includeTime = true): string {
  if (sec == null || !Number.isFinite(sec)) return '—';
  const d = new Date(sec * 1000);
  const y = d.getUTCFullYear();
  const m = String(d.getUTCMonth() + 1).padStart(2, '0');
  const day = String(d.getUTCDate()).padStart(2, '0');
  if (!includeTime) return `${y}-${m}-${day} UTC`;
  const hh = String(d.getUTCHours()).padStart(2, '0');
  const mm = String(d.getUTCMinutes()).padStart(2, '0');
  return `${y}-${m}-${day} ${hh}:${mm} UTC`;
}

export function nextQuarterHourMs(nowMs: number): number {
  return (Math.floor(nowMs / BAR_MS) + 1) * BAR_MS;
}

export function clampProgress(value?: number | null, isDone = false): number {
  if (value == null || !Number.isFinite(value) || value <= 0) return 0;
  if (isDone) return 100;
  return Math.min(100, value);
}

export type CanonicalDataState = 'syncing' | 'paused' | 'error' | 'synced' | 'empty';

export function getDataState(d?: DataStatus | null): CanonicalDataState {
  if (!d) return 'empty';
  const s = (d.status || '').toLowerCase();
  if (['syncing', 'running', 'downloading', 'queued', 'pending', '同步中', '排队中'].includes(s)) {
    return 'syncing';
  }
  if (['paused', '已暂停'].includes(s)) {
    return 'paused';
  }
  if (['error', 'failed', '失败', '异常'].includes(s) || Boolean(d.error)) {
    return 'error';
  }
  if (d.count > 0 || ['ready', 'synced', 'completed', 'done', 'ok', '已同步'].includes(s)) {
    return 'synced';
  }
  return 'empty';
}

export type CanonicalJobState = 'running' | 'paused' | 'interrupted' | 'error' | 'done' | 'idle';

export function getJobState(status?: string | null): CanonicalJobState {
  const s = (status || '').toLowerCase();
  if (['running', 'queued', 'pending', 'training', 'tuning', '运行中', '训练中', '排队中'].includes(s)) {
    return 'running';
  }
  if (['paused', '已暂停'].includes(s)) {
    return 'paused';
  }
  if (['interrupted', 'resumable', '已中断', '可续训'].includes(s)) {
    return 'interrupted';
  }
  if (['error', 'failed', '失败', '异常'].includes(s)) {
    return 'error';
  }
  if (['done', 'completed', 'finished', 'success', '已完成'].includes(s)) {
    return 'done';
  }
  return 'idle';
}

export function findTrainingJob(
  jobs: Record<string, JobInfo> | undefined,
  symbol: string,
): { key: string; job: JobInfo } | null {
  if (!jobs || !symbol) return null;
  const candidates = [
    `train:${symbol}`,
    `train_${symbol}`,
    `training:${symbol}`,
    `training_${symbol}`,
  ];
  for (const key of candidates) {
    if (jobs[key]) return { key, job: jobs[key] };
  }
  const upperSym = symbol.toUpperCase();
  for (const [key, job] of Object.entries(jobs)) {
    const lowerKey = key.toLowerCase();
    if (lowerKey.startsWith('sync')) continue;
    const isTrainKey =
      lowerKey.includes('train') || lowerKey.includes('tune') || lowerKey.includes('optuna');
    if (
      isTrainKey &&
      (key.toUpperCase().includes(upperSym) || (job.message ?? '').toUpperCase().includes(upperSym))
    ) {
      return { key, job };
    }
  }
  return null;
}

export function getTrendDisplay(
  trend: TrendDirection | undefined,
  hasData: boolean,
): { arrow: string; label: string; tone: 'gain' | 'loss' | 'dim' } | null {
  if (!hasData || !trend) return null;
  if (trend === 'up') return { arrow: '↑', label: '上涨', tone: 'gain' };
  if (trend === 'down') return { arrow: '↓', label: '下跌', tone: 'loss' };
  return { arrow: '→', label: '震荡', tone: 'dim' };
}

export function getActiveTickerSignal(
  symbol: string,
  signals: SignalRecord[],
  threshold: number,
  nowMs: number,
): SignalRecord | null {
  // The engine checks the active version and sealed tier. Expire locally even if disconnected.

  let latest: SignalRecord | null = null;
  for (const sig of signals) {
    if (sig.symbol !== symbol) continue;
    if (sig.result !== 'pending') continue;
    if (sig.probability * 100 + 1e-6 < threshold) continue;

    if (sig.time > nowMs || nowMs >= sig.time + BAR_MS) continue;

    if (!latest || sig.time > latest.time) {
      latest = sig;
    }
  }
  return latest;
}
