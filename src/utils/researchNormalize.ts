import type {
  HoldoutInfo,
  ResearchBudget,
  ResearchChange,
  ResearchCompareResult,
  ResearchConfig,
  ResearchEvaluation,
  ResearchEvaluationStarted,
  ResearchGrant,
  ResearchGrantCreated,
  ResearchRecommendation,
  ResearchReport,
  ResearchRun,
  ResearchRunPage,
  ResearchStudy,
  ResearchStudyList,
  ResearchUsage,
} from '../types/research';

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function formatValue(value: unknown): string {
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

export function asRecord(value: unknown): Record<string, unknown> | null {
  return isPlainObject(value) ? value : null;
}

export function asArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function asString(value: unknown, fallback = ''): string {
  return typeof value === 'string' ? value : fallback;
}

function asFiniteNumber(value: unknown, fallback = 0): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function normalizeGrant(raw: unknown): ResearchGrant | null {
  const obj = asRecord(raw);
  if (!obj) return null;
  const grantId = asString(obj.grant_id);
  if (!grantId) return null;
  return {
    grant_id: grantId,
    path: asString(obj.path),
    expires_at: asFiniteNumber(obj.expires_at),
    revoked: Boolean(obj.revoked),
  };
}

function normalizeRecommendation(raw: unknown): ResearchRecommendation | null {
  const obj = asRecord(raw);
  if (!obj) return null;
  const candidateId = asString(obj.candidate_id);
  if (!candidateId) return null;
  return {
    candidate_id: candidateId,
    summary: typeof obj.summary === 'string' ? obj.summary : formatValue(obj.summary),
    risks: obj.risks ?? null,
    created: asFiniteNumber(obj.created),
  };
}

function normalizeEvaluation(raw: unknown): ResearchEvaluation | null {
  const obj = asRecord(raw);
  if (!obj) return null;
  const evaluationId = asString(obj.evaluation_id);
  if (!evaluationId) return null;
  return {
    evaluation_id: evaluationId,
    run_id: asString(obj.run_id),
    status: asString(obj.status),
    diagnostic: Boolean(obj.diagnostic),
    ...(typeof obj.overlap_count === 'number' && Number.isFinite(obj.overlap_count)
      ? { overlap_count: obj.overlap_count }
      : {}),
    ...(Array.isArray(obj.overlap_sources)
      ? { overlap_sources: asStringList(obj.overlap_sources) }
      : {}),
    ...(asRecord(obj.metrics) ? { metrics: obj.metrics } : {}),
    ...(typeof obj.version === 'string' ? { version: obj.version } : {}),
    ...(typeof obj.message === 'string' ? { message: obj.message } : {}),
  };
}

function normalizeHoldoutInfo(raw: unknown): HoldoutInfo | undefined {
  const obj = asRecord(raw);
  if (!obj) return undefined;
  return {
    status: asString(obj.status),
    count: asFiniteNumber(obj.count),
    sources: asStringList(obj.sources),
  };
}

export function normalizeStudy(raw: unknown): ResearchStudy | null {
  const obj = asRecord(raw);
  if (!obj) return null;
  const studyId = asString(obj.study_id);
  if (!studyId) return null;
  const budget = asRecord(obj.budget) ?? {};
  const usage = asRecord(obj.usage) ?? {};
  const grants = asArray(obj.grants)
    .map(normalizeGrant)
    .filter((item): item is ResearchGrant => item !== null);
  const recommendations = asArray(obj.recommendations)
    .map(normalizeRecommendation)
    .filter((item): item is ResearchRecommendation => item !== null);
  const evaluations = asArray(obj.evaluations)
    .map(normalizeEvaluation)
    .filter((item): item is ResearchEvaluation => item !== null);
  const history = asRecord(obj.config)?.history_days;
  const allowed = asArray(obj.allowed_strategies).filter(
    (item): item is string => typeof item === 'string',
  );
  return {
    study_id: studyId,
    symbol: asString(obj.symbol),
    strategy: asString(obj.strategy),
    tier: asFiniteNumber(obj.tier, 70),
    status: asString(obj.status),
    baseline_id: typeof obj.baseline_id === 'string' ? obj.baseline_id : null,
    created: asFiniteNumber(obj.created),
    budget: budget as Partial<ResearchBudget>,
    usage: usage as ResearchUsage,
    grants,
    recommendations,
    evaluations,
    holdout_status: asString(obj.holdout_status),
    ...(normalizeHoldoutInfo(obj.holdout_info)
      ? { holdout_info: normalizeHoldoutInfo(obj.holdout_info) }
      : {}),
    ...(history === 'full' || typeof history === 'number' ? { history_days: history } : {}),
    ...(allowed.length > 0 ? { allowed_strategies: allowed } : {}),
  };
}

export function normalizeStudyListResponse(raw: unknown): ResearchStudyList {
  const obj = asRecord(raw);
  const source = obj && Array.isArray(obj.items) ? obj.items : Array.isArray(raw) ? raw : [];
  const items = source.map(normalizeStudy).filter((item): item is ResearchStudy => item !== null);
  return { items };
}

export function normalizeRun(raw: unknown): ResearchRun | null {
  const obj = asRecord(raw);
  if (!obj) return null;
  const runId = asString(obj.run_id);
  if (!runId) return null;
  const progress = Math.max(0, Math.min(100, asFiniteNumber(obj.progress)));
  const config = asRecord(obj.config);
  return {
    run_id: runId,
    status: asString(obj.status),
    progress,
    message: asString(obj.message),
    hypothesis: asString(obj.hypothesis),
    config: config ? (config as ResearchConfig) : null,
    created: asFiniteNumber(obj.created),
    resumable: Boolean(obj.resumable),
    source: asString(obj.source),
  };
}

export function normalizeRunPageResponse(raw: unknown): ResearchRunPage {
  const obj = asRecord(raw);
  const source = obj && Array.isArray(obj.items) ? obj.items : [];
  const items = source.map(normalizeRun).filter((item): item is ResearchRun => item !== null);
  const total = obj && typeof obj.total === 'number' && Number.isFinite(obj.total)
    ? Math.max(obj.total, items.length)
    : items.length;
  return { items, total };
}

export function normalizeGrantCreated(raw: unknown): ResearchGrantCreated {
  const obj = asRecord(raw);
  if (!obj) throw new Error('授权结果格式无效');
  return {
    grant_id: asString(obj.grant_id),
    path: asString(obj.path),
    expires_at: asFiniteNumber(obj.expires_at),
  };
}

export function normalizeReportResponse(raw: unknown): ResearchReport | null {
  const obj = asRecord(raw);
  if (!obj) return null;
  const rolling = asRecord(obj.rolling_validation);
  const config = asRecord(obj.config);
  const total =
    typeof obj.total === 'number' && Number.isFinite(obj.total) ? obj.total : undefined;
  const rollingOut = rolling
    ? ({
        ...rolling,
        metrics: asRecord(rolling.metrics) ?? null,
      } as ResearchReport['rolling_validation'])
    : null;
  return {
    selection: obj.selection ?? null,
    rolling_validation: rollingOut,
    folds: asArray(obj.folds),
    config: config ? (config as ResearchConfig) : null,
    ...(total !== undefined ? { total } : {}),
  };
}

function normalizeChange(raw: unknown): ResearchChange | null {
  const obj = asRecord(raw);
  if (!obj) return null;
  const field = asString(obj.field);
  if (!field) return null;
  return { field, before: obj.before ?? null, after: obj.after ?? null };
}

function asStringList(value: unknown): string[] {
  return asArray(value).filter((item): item is string => typeof item === 'string');
}

export function normalizeCompareResponse(raw: unknown): ResearchCompareResult {
  const obj = asRecord(raw);
  if (!obj) {
    return {
      comparable: false,
      reason: '比较结果格式无效',
      changes: [],
      metrics: null,
      degradedSides: [],
      improvedSides: [],
      limitations: [],
      folds: [],
      coverage: null,
    };
  }
  const changes = asArray(obj.changes)
    .map(normalizeChange)
    .filter((item): item is ResearchChange => item !== null);
  return {
    comparable: Boolean(obj.comparable),
    reason: asString(obj.reason),
    changes,
    metrics: asRecord(obj.metrics),
    degradedSides: asStringList(obj.degraded_sides),
    improvedSides: asStringList(obj.improved_sides),
    limitations: asStringList(obj.limitations),
    folds: asArray(obj.folds),
    coverage: asRecord(obj.coverage),
  };
}

export function normalizeEvaluationStarted(raw: unknown): ResearchEvaluationStarted {
  const obj = asRecord(raw);
  if (!obj) throw new Error('验收请求结果格式无效');
  return {
    evaluation_id: asString(obj.evaluation_id),
    status: asString(obj.status),
    diagnostic: Boolean(obj.diagnostic),
    ...(typeof obj.overlap_count === 'number' && Number.isFinite(obj.overlap_count)
      ? { overlap_count: obj.overlap_count }
      : {}),
    ...(Array.isArray(obj.overlap_sources)
      ? { overlap_sources: asStringList(obj.overlap_sources) }
      : {}),
  };
}
