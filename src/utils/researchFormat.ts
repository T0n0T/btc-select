import type {
  ResearchBudget,
  ResearchEvaluation,
  ResearchGrant,
  ResearchRecommendation,
  ResearchStudy,
  ResearchTone,
  ResearchUsage,
} from '../types/research';

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return isPlainObject(value) ? value : null;
}

function asFiniteNumber(value: unknown, fallback = 0): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

export interface StatusDisplay {
  label: string;
  tone: ResearchTone;
}

export function studyStatusDisplay(status: unknown): StatusDisplay {
  const s = String(status ?? '').trim().toLowerCase();
  if (['open', 'active', 'running', '开放', '进行中'].includes(s)) {
    return { label: '开放中', tone: 'gold' };
  }
  if (['paused', '已暂停'].includes(s)) return { label: '已暂停', tone: 'sky' };
  if (['closed', 'completed', 'done', '已关闭', '已完成'].includes(s)) {
    return { label: '已关闭', tone: 'ok' };
  }
  if (['failed', 'error', '异常', '失败'].includes(s)) return { label: '异常', tone: 'danger' };
  if (s === 'cleaned') return { label: '已清理', tone: 'dim' };
  if (['revoked', '已撤销'].includes(s)) return { label: '已撤销', tone: 'dim' };
  return { label: status ? String(status) : '未知', tone: 'dim' };
}

export interface RunControlState extends StatusDisplay {
  canPause: boolean;
  canResume: boolean;
  canCancel: boolean;
  canEvaluate: boolean;
  isActive: boolean;
}

export function runControlState(status: unknown, resumable = false): RunControlState {
  const s = String(status ?? '').trim().toLowerCase();
  const base = {
    canPause: false,
    canResume: false,
    canCancel: false,
    canEvaluate: false,
    isActive: false,
  };
  if (['queued', 'pending', '排队中'].includes(s)) {
    return { ...base, label: '排队中', tone: 'sky', canPause: true, canCancel: true, isActive: true };
  }
  if (['running', 'training', 'tuning', '运行中', '训练中'].includes(s)) {
    return { ...base, label: '运行中', tone: 'gold', canPause: true, canCancel: true, isActive: true };
  }
  if (['paused', '已暂停'].includes(s)) {
    return { ...base, label: '已暂停', tone: 'sky', canResume: true, canCancel: true, isActive: true };
  }
  if (['completed', 'done', 'success', 'finished', '已完成'].includes(s)) {
    return { ...base, label: '已完成', tone: 'ok', canEvaluate: true };
  }
  if (['failed', 'error', '失败', '异常'].includes(s)) {
    return { ...base, label: '失败', tone: 'danger', canResume: resumable };
  }
  if (['cancelled', 'canceled', '已取消'].includes(s)) {
    return { ...base, label: '已取消', tone: 'dim', canResume: resumable };
  }
  if (['interrupted', '已中断'].includes(s)) {
    return { ...base, label: '已中断', tone: 'gold', canResume: resumable };
  }
  return { ...base, label: s || '未知', tone: 'dim', canResume: resumable };
}

export function evaluationStatusDisplay(status: unknown): StatusDisplay {
  const s = String(status ?? '').trim().toLowerCase();
  if (['queued', 'pending', '排队中'].includes(s)) return { label: '排队中', tone: 'sky' };
  if (['freezing', '冻结中'].includes(s)) return { label: '冻结中', tone: 'sky' };
  if (['fitting', '拟合中'].includes(s)) return { label: '拟合中', tone: 'gold' };
  if (['evaluating', '评估中'].includes(s)) return { label: '评估中', tone: 'gold' };
  if (['completed', 'done', 'success', '已完成'].includes(s)) return { label: '已完成', tone: 'ok' };
  if (['failed', 'error', '失败', '异常'].includes(s)) return { label: '失败', tone: 'danger' };
  if (['interrupted', '中断', '已中断'].includes(s)) return { label: '已中断', tone: 'gold' };
  return { label: status ? String(status) : '未知', tone: 'dim' };
}

export function shouldPollReportStatus(status: unknown): boolean {
  const s = String(status ?? '').trim().toLowerCase();
  return ['completed', 'done', 'success', 'finished'].includes(s);
}

export function formatBytes(bytes?: number | null): string {
  if (bytes == null || !Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  const units = ['KB', 'MB', 'GB', 'TB'];
  let value = bytes / 1024;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  return `${value.toFixed(value >= 100 ? 0 : 1)} ${units[idx]}`;
}

export function formatDurationSeconds(seconds?: number | null): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return '—';
  const total = Math.floor(seconds);
  if (total < 60) return `${total} 秒`;
  if (total < 3600) {
    const m = Math.floor(total / 60);
    const s = total % 60;
    return s > 0 ? `${m} 分 ${s} 秒` : `${m} 分钟`;
  }
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  return m > 0 ? `${h} 小时 ${m} 分` : `${h} 小时`;
}

export function usagePercent(used?: number | null, limit?: number | null): number | null {
  if (used == null || limit == null || !Number.isFinite(used) || !Number.isFinite(limit) || limit <= 0) {
    return null;
  }
  return Math.max(0, Math.min(100, (used / limit) * 100));
}

export interface PageInfo {
  page: number;
  offset: number;
  totalPages: number;
  rangeStart: number;
  rangeEnd: number;
  hasPrev: boolean;
  hasNext: boolean;
}

export function normalizePageInfo(totalInput: unknown, offsetInput: unknown, limitInput: unknown): PageInfo {
  const limit = Number.isFinite(Number(limitInput)) && Number(limitInput) >= 1 ? Math.floor(Number(limitInput)) : 1;
  const total = Number.isFinite(Number(totalInput)) && Number(totalInput) > 0 ? Math.floor(Number(totalInput)) : 0;
  const totalPages = Math.max(1, Math.ceil(total / limit));
  const rawOffset = Number.isFinite(Number(offsetInput)) && Number(offsetInput) > 0 ? Math.floor(Number(offsetInput)) : 0;
  const page = Math.min(totalPages, Math.floor(rawOffset / limit) + 1);
  const offset = (page - 1) * limit;
  const rangeStart = total === 0 ? 0 : offset + 1;
  const rangeEnd = Math.min(total, offset + limit);
  return {
    page,
    offset,
    totalPages,
    rangeStart,
    rangeEnd,
    hasPrev: page > 1,
    hasNext: page < totalPages,
  };
}

export function formatConfigValue(value: unknown): string {
  if (value === null || value === undefined) return '—';
  if (typeof value === 'string') return value;
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : String(value);
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

export interface KeyValueEntry {
  key: string;
  value: string;
}

export function selectionEntries(value: unknown): KeyValueEntry[] {
  if (value === null || value === undefined) return [];
  const obj = asRecord(value);
  if (!obj) return [{ key: '值', value: formatConfigValue(value) }];
  return Object.entries(obj).map(([key, item]) => ({
    key,
    value: formatConfigValue(item),
  }));
}

export function risksToLines(risks: unknown): string[] {
  if (risks === null || risks === undefined) return [];
  if (typeof risks === 'string') {
    const text = risks.trim();
    return text ? text.split(/\n+/).map((line) => line.trim()).filter(Boolean) : [];
  }
  if (Array.isArray(risks)) {
    return risks
      .map((item) => (typeof item === 'string' ? item.trim() : formatConfigValue(item)))
      .filter(Boolean);
  }
  return selectionEntries(risks).map((entry) => `${entry.key}: ${entry.value}`);
}

export function findRecommendationForRun(
  study: ResearchStudy | null,
  runId: string,
): ResearchRecommendation | null {
  if (!study || !runId) return null;
  return study.recommendations.find((rec) => rec.candidate_id === runId) ?? null;
}

export function findEvaluationsForRun(
  study: ResearchStudy | null,
  runId: string,
): ResearchEvaluation[] {
  if (!study || !runId) return [];
  return study.evaluations.filter((item) => item.run_id === runId);
}

export function isGrantActive(grant: ResearchGrant, now = Date.now()): boolean {
  return !grant.revoked && Number.isFinite(grant.expires_at) && grant.expires_at > now;
}

export function budgetRows(
  budget: Partial<ResearchBudget>,
  usage: ResearchUsage,
): {
  key: keyof ResearchBudget;
  label: string;
  used: number;
  limit: number | null;
  percent: number | null;
  usedText: string;
  limitText: string;
}[] {
  const runsUsed = asFiniteNumber(usage.runs);
  const trialsUsed = asFiniteNumber(usage.trials);
  const runtimeUsed = asFiniteNumber(usage.runtime_seconds);
  const diskUsed = asFiniteNumber(usage.disk_bytes);
  const limitOf = (key: keyof ResearchBudget): number | null =>
    typeof budget[key] === 'number' && Number.isFinite(budget[key]) ? (budget[key] as number) : null;
  return [
    {
      key: 'max_runs',
      label: '实验总数（含基线）',
      used: runsUsed,
      limit: limitOf('max_runs'),
      percent: usagePercent(runsUsed, limitOf('max_runs')),
      usedText: `${runsUsed}`,
      limitText: limitOf('max_runs') == null ? '—' : `${limitOf('max_runs')} 次`,
    },
    {
      key: 'max_trials',
      label: '搜索试验',
      used: trialsUsed,
      limit: limitOf('max_trials'),
      percent: usagePercent(trialsUsed, limitOf('max_trials')),
      usedText: `${trialsUsed}`,
      limitText: limitOf('max_trials') == null ? '—' : `${limitOf('max_trials')} 次`,
    },
    {
      key: 'max_runtime_seconds',
      label: '运行时间',
      used: runtimeUsed,
      limit: limitOf('max_runtime_seconds'),
      percent: usagePercent(runtimeUsed, limitOf('max_runtime_seconds')),
      usedText: formatDurationSeconds(runtimeUsed),
      limitText: formatDurationSeconds(limitOf('max_runtime_seconds')),
    },
    {
      key: 'max_disk_bytes',
      label: '磁盘占用',
      used: diskUsed,
      limit: limitOf('max_disk_bytes'),
      percent: usagePercent(diskUsed, limitOf('max_disk_bytes')),
      usedText: formatBytes(diskUsed),
      limitText: formatBytes(limitOf('max_disk_bytes')),
    },
  ];
}

export function holdoutStatusDisplay(
  status: string,
  info?: { count?: number; sources?: string[] },
): string {
  if (status === 'unused') return '尚无历史评估记录（首次评估）';
  if (status === 'overlap') {
    const countText =
      info && typeof info.count === 'number' && info.count > 0
        ? `同区间历史已评估 ${info.count} 次`
        : '与已使用区间重叠';
    const sourceText =
      info?.sources && info.sources.length > 0 ? `（${info.sources.slice(0, 3).join('、')}）` : '';
    return `${countText}${sourceText} · 验收仍会登记入模型列表（标记为探索性）`;
  }
  if (status === 'unknown') {
    return '存在日期不明的旧模型记录 · 验收仍会登记入模型列表（标记为探索性）';
  }
  return status;
}

export function buildAgentLaunchPrompt(
  study: Pick<ResearchStudy, 'study_id' | 'symbol' | 'strategy' | 'tier'>,
  grantPath: string,
): string {
  const safePath = grantPath.trim();
  const escaped = safePath.replace(/'/g, "'\\''");
  return [
    `请使用 btc-select-research Skill，基于本机研究授权迭代研究 ${study.study_id}（${study.symbol} / ${study.strategy}，主档位 ${study.tier}%）。`,
    `授权文件路径：export BTC_SELECT_GRANT='${escaped}'`,
    '请先执行 btc-select-ctl capabilities --json、study get --json 与基线报告检查，再提出单变量假设并用 experiment validate / submit / compare 迭代；不要读取封存集或打印授权文件正文，收敛后提交 recommendation 等待我人工冻结验收。',
  ].join('\n');
}
