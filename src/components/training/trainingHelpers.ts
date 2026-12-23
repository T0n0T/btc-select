import {
  TIERS,
  type DataStatus,
  type JobInfo,
  type Metrics,
  type ModelInfo,
  type ModelReport,
  type TierMetric,
  type TierValue,
} from '@/types/ipc';
import { clampProgress, findTrainingJob, getJobState } from '@/utils/format';
import type { ModelConfigMeta, SidebarBadge, TierStatusInfo } from './types';

export function getSymbolAsideBadge(
  jobs: Record<string, JobInfo>,
  models: ModelInfo[],
  dataMap: Record<string, DataStatus>,
  sym: string,
): SidebarBadge {
  const jobEntry = findTrainingJob(jobs, sym);
  if (jobEntry) {
    const st = getJobState(jobEntry.job.status);
    if (st === 'running') {
      return { text: `${Math.round(clampProgress(jobEntry.job.progress))}%`, tone: 'gold' };
    }
    if (st === 'paused') {
      return { text: '暂停', tone: 'sky' };
    }
    if (st === 'interrupted') {
      return { text: `断点 ${Math.round(clampProgress(jobEntry.job.progress))}%`, tone: 'gold' };
    }
  }
  const active = models.find((m) => m.symbol === sym && m.active);
  if (active) return { text: active.version, tone: 'ok' };
  const pending = models.find((m) => m.symbol === sym && m.pending);
  if (pending) return { text: pending.version, tone: 'gold' };
  if ((dataMap[sym]?.count ?? 0) === 0) return { text: '未同步', tone: 'dim' };
  return { text: '—', tone: 'dim' };
}

function modelPassedTiersSummary(
  metrics: Record<string, Metrics>,
  model: ModelInfo,
): string {
  const src = metrics[model.version];
  if (!src) return '';
  const passed = TIERS.filter((t) => src.B?.[String(t)]?.passed || src.S?.[String(t)]?.passed);
  return passed.length > 0 ? `通过档位 ${passed.map((t) => `${t}%`).join('/')}` : '';
}

export function formatVersionSummary(
  metrics: Record<string, Metrics>,
  threshold: number,
  model: ModelInfo,
): string {
  const b = metrics[model.version]?.B?.[String(threshold)];
  const s = metrics[model.version]?.S?.[String(threshold)];
  const fmtSide = (name: string, m?: TierMetric) => {
    if (!m) return `${name} —`;
    if (m.passed) return `${name} 通过(${m.hits}/${m.total})`;
    const minAlerts = m.min_alerts ?? 30;
    if (m.total < minAlerts) return `${name} ${m.total}次`;
    return `${name} 未达(${m.hits}/${m.total})`;
  };
  const extra = modelPassedTiersSummary(metrics, model);
  return `${fmtSide('B', b)} · ${fmtSide('S', s)}${extra ? ` · ${extra}` : ''}`;
}

export function getTierStatusInfo(metric: TierMetric | null, tier: TierValue): TierStatusInfo {
  if (!metric) return { label: '无数据', tone: 'dim', reason: '该档位暂无验证指标' };
  if (metric.passed) {
    if (metric.acceptance_mode === 'wave') {
      return {
        label: '通过',
        tone: 'ok',
        reason: `联合验收通过：滚动 ${metric.rolling_hits ?? 0}/${metric.rolling_total ?? 0} 正期望，封存 ${metric.hits}/${metric.total} 达标且净期望为正`,
      };
    }
    return { label: '通过', tone: 'ok', reason: '满足样本量、命中率与 Wilson 下限要求' };
  }
  if (metric.acceptance_mode === 'wave') {
    const minSealed = metric.min_alerts ?? 8;
    const rollTotal = metric.rolling_total ?? 0;
    if (metric.total < minSealed || (metric.total < 30 && rollTotal < 30)) {
      return {
        label: '样本不足',
        tone: 'gold',
        reason: `封存 ${metric.total}/${minSealed} 次，滚动样本外 ${rollTotal}/30 次`,
      };
    }
    const reasons: string[] = [];
    if (metric.rate * 100 < tier) reasons.push(`封存命中率低于 ${tier}%`);
    if (metric.avg_return != null && metric.avg_return <= 0) reasons.push('封存扣费净期望 ≤ 0');
    if (metric.profit_factor != null && metric.profit_factor < 1.05) {
      reasons.push(`封存 PF ${metric.profit_factor.toFixed(2)} < 1.05`);
    }
    if (metric.total < 30) {
      if (metric.rolling_avg_return == null || metric.rolling_avg_return <= 0) {
        reasons.push('滚动样本外扣费净期望 ≤ 0');
      } else if (metric.rolling_profit_factor != null && metric.rolling_profit_factor < 1.02) {
        reasons.push(`滚动 PF ${metric.rolling_profit_factor.toFixed(2)} < 1.02`);
      }
      if ((metric.rolling_rate ?? 0) * 100 < Math.max(45, tier - 5)) {
        reasons.push(`滚动胜率低于 ${Math.max(45, tier - 5)}%`);
      }
    }
    return {
      label: '未达标',
      tone: 'danger',
      reason: reasons.join('，') || '未通过波段联合验收',
    };
  }
  const minAlerts = metric.min_alerts ?? 30;
  if (metric.total < minAlerts) {
    return {
      label: '样本不足',
      tone: 'gold',
      reason: `样本数 ${metric.total} < ${minAlerts} 次最低要求`,
    };
  }
  const reasons: string[] = [];
  if (metric.rate * 100 < tier) reasons.push(`命中率低于 ${tier}%`);
  if (metric.low < 0.5) reasons.push('95% 区间下限 < 50%');
  return {
    label: '未达标',
    tone: 'danger',
    reason: reasons.join('，') || '未通过验收标准',
  };
}

export function modelConfigMeta(rep: ModelReport | null): ModelConfigMeta | null {
  if (!rep) return null;
  const sideWin = (s: 'B' | 'S') => rep.sides?.[s]?.chosen_window || '—';
  const windows = `B: ${sideWin('B')} / S: ${sideWin('S')}`;
  const czsc = rep.use_czsc === true ? '启用' : rep.use_czsc === false ? '关闭' : '自动';
  const features = rep.feature_columns ?? [];
  const paramEntries = Object.entries(rep.params ?? {});
  const paramsText =
    paramEntries.length > 0 ? paramEntries.map(([k, v]) => `${k}=${v}`).join(' · ') : '默认';
  return { windows, czsc, featureCount: features.length, features, paramsText };
}

export function deleteModelDisabledReason(model: ModelInfo): string {
  if (model.active) return '当前正在盯盘的版本不可删除，请先停用盯盘';
  if (model.pending) return '待接管的版本不可删除，请先取消待接管';
  if (!model.deletable) return '该版本存在历史激活或信号记录，不可删除';
  return '删除该模型版本及其磁盘文件，操作不可撤销';
}

export function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function basenameOfPath(path: string): string {
  const parts = path.split(/[\\/]/);
  return parts[parts.length - 1] || path;
}
