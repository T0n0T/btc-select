export type Period = '15m' | '4h' | '1d';
export type TrendDirection = 'up' | 'down' | 'flat';
export type SignalSide = 'B' | 'S';
export type SignalResult = 'pending' | 'hit' | 'miss';
export type TierValue = 60 | 65 | 70 | 75 | 80;
export type TierKey = '60' | '65' | '70' | '75' | '80';

export const TIERS: readonly TierValue[] = [60, 65, 70, 75, 80] as const;

export interface QuoteInfo {
  price: number;
  change: number;
  at: number;
  online: boolean;
}

export interface DataStatus {
  start: number | null;
  end: number | null;
  count: number;
  gaps: number;
  status: string;
  progress: number;
  error: string;
  initialized?: boolean;
}

export interface SignalRecord {
  symbol: string;
  time: number;
  side: SignalSide;
  probability: number;
  offline: boolean;
  result: SignalResult;
  price: number;
  version: string;
}

export interface TierMetric {
  hits: number;
  total: number;
  rate: number;
  low: number;
  high: number;
  passed: boolean;
}

export type Metrics = Record<SignalSide, Record<string, TierMetric>>;
interface Comparison {
  status: string;
  common_metrics?: Metrics;
  metrics?: Metrics;
  calibration_brier?: Record<SignalSide, number | null>;
}
export interface ModelReport {
  metrics: Metrics;
  details: string;
  data_range?: { start: string; end: string; total_bars: number; sealed_start: string };
  use_czsc?: boolean;
  params?: Record<string, number>;
  sides?: Record<SignalSide, { chosen_window: string | null; fit_samples: number; calibration_samples: number; sealed_candidates: number }>;
  rolling_validation?: {
    total_folds: number;
    window_comparison: Record<string, Comparison>;
    czsc_comparison: Record<string, Comparison>;
  };
  folds?: {
    fold_index: number;
    val_start: string;
    val_end: string;
    sides: Partial<Record<SignalSide, { window: string; val_candidates: number; metrics: Record<string, TierMetric> }>>;
  }[];
}

export interface ModelInfo {
  symbol: string;
  version: string;
  strategy: string;
  active: boolean;
  pending: boolean;
  created: number;
}

export interface JobInfo {
  status: string;
  progress: number;
  message: string;
}

export interface SnapshotResponse {
  watchlist: string[];
  capacity: number;
  quotes: Record<string, QuoteInfo>;
  markets: string[];
  data: Record<string, DataStatus>;
  trends: Record<string, TrendDirection>;
  signals: SignalRecord[];
  signalRevision: number;
  threshold: number;
  strategies: string[];
  models: ModelInfo[];
  jobs: Record<string, JobInfo>;
  error: string;
  ticker: boolean;
}

export interface StateFrame {
  generation: number;
  revision: number;
  initial: boolean;
  data: Omit<Partial<SnapshotResponse>, 'data' | 'jobs'> & {
    data?: Record<string, DataStatus | null>;
    jobs?: Record<string, JobInfo | null>;
  };
}

export type StateEvent = StateFrame | { generation: number; error: string };

export interface SignalPage {
  items: SignalRecord[];
  counts: Partial<Record<SignalResult, number>>;
  symbols: string[];
  page: number;
  total: number;
}

export interface Candle {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface IpcRequestMap {
  snapshot: {
    params: Record<string, never>;
    result: StateFrame;
  };
  signal_page: {
    params: { symbol?: string; result?: SignalResult; page: number; limit: number };
    result: SignalPage;
  };
  model_report: {
    params: { version: string };
    result: ModelReport;
  };
  model_metrics: {
    params: { symbol: string };
    result: Record<string, Metrics>;
  };
  add: {
    params: { symbol: string };
    result: unknown;
  };
  remove: {
    params: { symbol: string };
    result: unknown;
  };
  delete_data: {
    params: { symbol: string };
    result: unknown;
  };
  sync: {
    params: { symbols: string[] };
    result: unknown;
  };
  pause_sync: {
    params: { symbol: string };
    result: unknown;
  };
  resume_sync: {
    params: { symbol: string };
    result: unknown;
  };
  candles: {
    params: {
      symbol: string;
      period: Period;
      refresh?: boolean;
      remote?: boolean;
      before?: number;
      limit?: number;
    };
    result: Candle[];
  };
  train: {
    params: { symbol: string; strategy: string; trials: number; threads: number };
    result: unknown;
  };
  pause_train: {
    params: { symbol: string };
    result: unknown;
  };
  resume_train: {
    params: { symbol: string };
    result: unknown;
  };
  activate: {
    params: { symbol: string; version: string };
    result: unknown;
  };
  threshold: {
    params: { value: number };
    result: unknown;
  };
  import_strategy: {
    params: { source: string; filename: string };
    result: unknown;
  };
}

export type IpcMethod = keyof IpcRequestMap;
