import type { TierMetric } from './ipc';

export type ResearchSide = 'B' | 'S';
export type ResearchTone = 'ok' | 'gold' | 'sky' | 'danger' | 'dim';

export interface ResearchBudget {
  max_runs: number;
  max_trials: number;
  max_threads: number;
  max_runtime_seconds: number;
  max_disk_bytes: number;
}

export interface ResearchUsage {
  runs?: number;
  trials?: number;
  runtime_seconds?: number;
  disk_bytes?: number;
}

export interface ResearchGrant {
  grant_id: string;
  path: string;
  expires_at: number;
  revoked: boolean;
}

export interface ResearchRecommendation {
  candidate_id: string;
  summary: string;
  risks: unknown;
  created: number;
}

export interface HoldoutInfo {
  status: string;
  count: number;
  sources: string[];
}

export interface ResearchEvaluation {
  evaluation_id: string;
  run_id: string;
  status: string;
  diagnostic: boolean;
  overlap_count?: number;
  overlap_sources?: string[];
  metrics?: unknown;
  version?: string;
  message?: string;
}

export interface ResearchStudy {
  study_id: string;
  symbol: string;
  strategy: string;
  tier: number;
  status: string;
  baseline_id: string | null;
  created: number;
  budget: Partial<ResearchBudget>;
  usage: ResearchUsage;
  grants: ResearchGrant[];
  recommendations: ResearchRecommendation[];
  evaluations: ResearchEvaluation[];
  holdout_status: string;
  holdout_info?: HoldoutInfo;
  allowed_strategies?: string[];
  history_days?: number | 'full';
}

export interface XgbParamsConfig {
  max_depth?: number;
  n_estimators?: number;
  learning_rate?: number;
  min_child_weight?: number;
  subsample?: number;
  colsample_bytree?: number;
  reg_lambda?: number;
  [key: string]: unknown;
}

export interface ResearchConfig {
  features?: {
    czsc?: 'auto' | boolean;
    [key: string]: unknown;
  };
  history_days?: number | 'full';
  windows?: string[];
  search?: {
    strategy_trials?: number;
    xgb_trials?: { B?: number; S?: number; [key: string]: unknown };
    seed?: number;
    [key: string]: unknown;
  };
  resources?: {
    threads?: number;
    max_runtime_seconds?: number;
    [key: string]: unknown;
  };
  xgb?: {
    B?: XgbParamsConfig;
    S?: XgbParamsConfig;
    [key: string]: unknown;
  };
  strategy_params?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface ResearchConfigForm {
  czsc: 'auto' | 'on' | 'off';
  history_days: number | 'full';
  windows: string[];
  strategy_trials: number;
  xgb_trials_b: number;
  xgb_trials_s: number;
  seed: number;
  threads: number;
  max_runtime_seconds: number;
  xgb_b: Required<
    Pick<
      XgbParamsConfig,
      | 'max_depth'
      | 'n_estimators'
      | 'learning_rate'
      | 'min_child_weight'
      | 'subsample'
      | 'colsample_bytree'
      | 'reg_lambda'
    >
  >;
  xgb_s: Required<
    Pick<
      XgbParamsConfig,
      | 'max_depth'
      | 'n_estimators'
      | 'learning_rate'
      | 'min_child_weight'
      | 'subsample'
      | 'colsample_bytree'
      | 'reg_lambda'
    >
  >;
}

export interface ResearchRun {
  run_id: string;
  status: string;
  progress: number;
  message: string;
  hypothesis: string;
  config: ResearchConfig | null;
  created: number;
  resumable: boolean;
  source: string;
}

export interface ResearchGrantCreated {
  grant_id: string;
  path: string;
  expires_at: number;
}

export interface ResearchRunPage {
  items: ResearchRun[];
  total: number;
}

export interface ResearchStudyList {
  items: ResearchStudy[];
}

export interface ResearchReport {
  selection: unknown;
  rolling_validation: {
    metrics?: Record<string, Record<string, TierMetric>> | null;
    [key: string]: unknown;
  } | null;
  folds: unknown[];
  config: ResearchConfig | null;
  total?: number;
  [key: string]: unknown;
}

export interface ResearchChange {
  field: string;
  before: unknown;
  after: unknown;
}

export interface ResearchCompareResult {
  comparable: boolean;
  reason: string;
  changes: ResearchChange[];
  metrics: Record<string, unknown> | null;
  degradedSides: string[];
  improvedSides: string[];
  limitations: string[];
  folds: unknown[];
  coverage: Record<string, unknown> | null;
}

export interface ResearchEvaluationStarted {
  evaluation_id: string;
  status: string;
  diagnostic: boolean;
  overlap_count?: number;
  overlap_sources?: string[];
}

export interface StudyCreateParams {
  symbol: string;
  strategy: string;
  allowed_strategies: string[];
  tier: number;
  budget: ResearchBudget;
  config?: ResearchConfig;
}

export interface ExperimentSubmitParams {
  study_id: string;
  config: ResearchConfig;
  request_id: string;
  hypothesis: string;
}
