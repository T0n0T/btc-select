export type Period = '15m' | '1h' | '4h' | '1d';
export type TrendDirection = 'up' | 'down' | 'flat';
export type TrendDisplayMode = 'strategy' | 'ma' | 'macd_engulf' | 'hidden';
export type TrendDisplayPeriod = '15m' | '1h' | '4h' | '1d';
export interface TrendDisplayRule {
  mode: TrendDisplayMode;
  period: TrendDisplayPeriod;
  fast: number;
  slow: number;
  neutralBps: number;
}
export type SignalSide = 'B' | 'S';
export type SignalResult = 'pending' | 'hit' | 'miss';
export type TierValue = 50 | 55 | 60 | 65 | 70 | 75 | 80;
export type TierKey = '50' | '55' | '60' | '65' | '70' | '75' | '80';

export const TIERS: readonly TierValue[] = [50, 55, 60, 65, 70, 75, 80] as const;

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
  min_alerts?: number;
  acceptance_mode?: 'standard' | 'wave';
  avg_return?: number | null;
  total_return?: number | null;
  rr?: number | null;
  profit_factor?: number | null;
  max_drawdown?: number | null;
  rolling_hits?: number;
  rolling_total?: number;
  rolling_rate?: number;
  rolling_avg_return?: number | null;
  rolling_profit_factor?: number | null;
}

export type LabelKind = 'six_4h' | 'atr_barrier';

export interface LabelConfig {
  kind: LabelKind;
  tp_atr?: number;
  sl_atr?: number;
  horizon_hours?: number;
  fee_bps?: number;
  slippage_bps?: number;
}

export type Metrics = Record<SignalSide, Record<string, TierMetric>>;
interface Comparison {
  status: string;
  label?: string;
  feature_count?: number;
  selected?: boolean;
  score?: number;
  adjusted_score?: number;
  common_metrics?: Metrics;
  metrics?: Metrics;
  calibration_brier?: Record<SignalSide, number | null>;
}
export interface FrozenB55Report {
  reference_replay?: {
    decisions: number;
    scored_candidates: number;
    alerts: number;
    max_probability_error: number;
    recent_alerts: { decision_utc: string; probability: number; price: number }[];
  };
}

export interface ModelReport {
  metrics: Metrics;
  details: string;
  label_version?: string;
  label_config?: LabelConfig;
  acceptance_mode?: 'standard' | 'wave';
  data_range?: { start: string; end: string; total_bars: number; sealed_start: string };
  use_czsc?: boolean;
  feature_columns?: string[];
  params?: Record<string, number>;
  offline_b55?: FrozenB55Report;
  sides?: Record<SignalSide, { chosen_window: string | null; fit_samples: number; calibration_samples: number; sealed_candidates: number }>;
  rolling_validation?: {
    total_folds: number;
    window_comparison: Record<string, Comparison>;
    czsc_comparison: Record<string, Comparison>;
    feature_ablation?: Record<string, Comparison>;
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
  deletable: boolean;
  created: number;
}

export interface ModelExportResult {
  path: string;
  filename: string;
  size: number;
}

export interface ModelImportResult {
  version: string;
  symbol: string;
  strategy: string;
  warnings: string[];
}

export interface ModelPackageFile {
  path: string;
  filename: string;
  size: number;
}

export interface ModelTransferInfo {
  exportsDir: string;
  importsDir: string;
  importFiles: ModelPackageFile[];
}

export interface JobInfo {
  status: string;
  progress: number;
  message: string;
  version?: string;
  strategy?: string;
  trials?: number;
  history_days?: number | 'full';
  threads?: number;
  stage?: string;
  resumable?: boolean;
}

export interface SnapshotResponse {
  watchlist: string[];
  tickerSymbols: string[];
  capacity: number;
  quotes: Record<string, QuoteInfo>;
  markets: string[];
  data: Record<string, DataStatus>;
  trends: Record<string, TrendDirection>;
  trendRule: TrendDisplayRule;
  signals: SignalRecord[];
  signalRevision: number;
  threshold: number;
  strategies: string[];
  builtinStrategies: string[];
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
    params: { scale?: number };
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
    params: { symbol: string; scale?: number };
    result: unknown;
  };
  remove: {
    params: { symbol: string };
    result: unknown;
  };
  set_ticker_symbol: {
    params: { symbol: string; pinned: boolean; scale?: number };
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
  activate: {
    params: { symbol: string; version: string };
    result: unknown;
  };
  deactivate: {
    params: { symbol: string };
    result: unknown;
  };
  delete_model: {
    params: { symbol: string; version: string };
    result: unknown;
  };
  export_model: {
    params: { symbol: string; version: string; path?: string };
    result: ModelExportResult;
  };
  import_model: {
    params: { path: string; overwrite?: boolean };
    result: ModelImportResult;
  };
  model_transfer_info: {
    params: Record<string, never>;
    result: ModelTransferInfo;
  };
  threshold: {
    params: { value: number };
    result: unknown;
  };
  trend_rule: {
    params: { value: TrendDisplayRule };
    result: unknown;
  };
}

export type IpcMethod = keyof IpcRequestMap;
