<script setup lang="ts">
import { AlertTriangle } from '@lucide/vue';
import { computed } from 'vue';
import ResearchMetricsTable from '@/components/research/ResearchMetricsTable.vue';
import type { ResearchReport } from '@/types/research';
import { asRecord } from '@/utils/researchNormalize';
import {
  metricEntries,
  type MetricEntry,
} from '@/utils/researchDisplay';
import {
  normalizePageInfo,
  selectionEntries,
} from '@/utils/researchFormat';

const props = defineProps<{
  report: ResearchReport | null;
  loading: boolean;
  error: string;
  page: number;
  limit: number;
}>();

const emit = defineEmits<{
  'page-change': [delta: number];
  retry: [];
}>();

const selectionRows = computed(() => selectionEntries(props.report?.selection ?? null));

const shortSelectionRows = computed(() =>
  selectionRows.value.filter((item) => item.key !== 'feature_columns' && item.value.length <= 100),
);

const longSelectionRows = computed(() =>
  selectionRows.value
    .filter((item) => item.key === 'feature_columns' || item.value.length > 100)
    .map((item) => {
      let label = item.key;
      if (item.key === 'feature_columns') {
        try {
          const parsed = JSON.parse(item.value);
          if (Array.isArray(parsed)) label = `${item.key}（${parsed.length} 项）`;
        } catch {
          // keep key label
        }
      }
      return { ...item, label };
    }),
);

const pager = computed(() => {
  const total = props.report?.total;
  if (typeof total === 'number' && Number.isFinite(total)) {
    return normalizePageInfo(total, (props.page - 1) * props.limit, props.limit);
  }
  const foldCount = props.report?.folds.length ?? 0;
  return {
    page: props.page,
    offset: (props.page - 1) * props.limit,
    totalPages: props.page + (foldCount >= props.limit ? 1 : 0),
    rangeStart: foldCount > 0 ? (props.page - 1) * props.limit + 1 : 0,
    rangeEnd: (props.page - 1) * props.limit + foldCount,
    hasPrev: props.page > 1,
    hasNext: foldCount >= props.limit,
  };
});

const rollingMetaEntries = computed(() => {
  const rv = props.report?.rolling_validation;
  if (!rv) return [];
  const scalars: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(rv)) {
    if (key === 'metrics' || key === 'window_comparison' || key === 'czsc_comparison') continue;
    if (typeof value !== 'object' || value === null || Array.isArray(value)) {
      scalars[key] = value;
    }
  }
  return metricEntries(scalars);
});

interface RollingCmpView {
  key: string;
  label: string;
  status: string;
  reason: string;
  metrics: unknown;
  brierEntries: { key: string; value: string }[];
}

const WINDOW_CMP_LABELS: Record<string, string> = {
  '1y': '近 1 年',
  '2y': '近 2 年',
  '3y': '近 3 年',
  full: '全部历史',
  on: '加入 CZSC',
  off: '关闭 CZSC',
};

function rollingComparisonViews(raw: unknown): RollingCmpView[] {
  const obj = asRecord(raw);
  if (!obj) return [];
  return Object.entries(obj).map(([name, value]) => {
    const rec = asRecord(value) ?? {};
    const metrics = rec.common_metrics ?? rec.metrics ?? null;
    const brier = asRecord(rec.calibration_brier);
    return {
      key: name,
      label: WINDOW_CMP_LABELS[name] ?? name,
      status: typeof rec.status === 'string' ? rec.status : '',
      reason: typeof rec.reason === 'string' ? rec.reason : '',
      metrics,
      brierEntries: brier ? selectionEntries(brier) : [],
    };
  });
}

const windowComparisons = computed(() =>
  rollingComparisonViews(props.report?.rolling_validation?.window_comparison),
);
const czscComparisons = computed(() =>
  rollingComparisonViews(props.report?.rolling_validation?.czsc_comparison),
);

function foldScalarEntries(fold: unknown): MetricEntry[] {
  const obj = asRecord(fold);
  if (!obj) return [];
  const scalars: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(obj)) {
    if (key === 'sides' || key === 'metrics' || key === 'tiers') continue;
    if (typeof value === 'object' && value !== null && !Array.isArray(value)) continue;
    scalars[key] = value;
  }
  return metricEntries(scalars);
}

function foldMetrics(fold: unknown): unknown {
  const obj = asRecord(fold);
  if (!obj) return null;
  if (obj.metrics && typeof obj.metrics === 'object') return obj.metrics;
  if (obj.tiers && typeof obj.tiers === 'object') return obj.tiers;
  return null;
}

function isTierMap(obj: Record<string, unknown>): boolean {
  const keys = Object.keys(obj);
  return keys.length > 0 &&
    keys.every((key) => /^\d{2,3}$/.test(key) && typeof obj[key] === 'object' && obj[key] !== null && !Array.isArray(obj[key]));
}

interface FoldSideView {
  side: string;
  entries: MetricEntry[];
  metricBlocks: unknown[];
}

function foldSides(fold: unknown): FoldSideView[] {
  const obj = asRecord(fold);
  if (!obj) return [];
  const sidesObj = asRecord(obj.sides);
  if (!sidesObj) return [];
  const views: FoldSideView[] = [];
  for (const [side, sideRaw] of Object.entries(sidesObj)) {
    const sideObj = asRecord(sideRaw);
    if (!sideObj) {
      views.push({ side, entries: [], metricBlocks: [sideRaw] });
      continue;
    }
    if (isTierMap(sideObj)) {
      views.push({ side, entries: [], metricBlocks: [sideObj] });
      continue;
    }
    const scalar: Record<string, unknown> = {};
    const metricBlocks: unknown[] = [];
    for (const [key, value] of Object.entries(sideObj)) {
      if (typeof value === 'object' && value !== null && !Array.isArray(value)) {
        if (key === 'metrics' || key === 'tiers' || key === 'by_tier' || isTierMap(value as Record<string, unknown>)) {
          metricBlocks.push(value);
        }
      } else {
        scalar[key] = value;
      }
    }
    views.push({ side, entries: metricEntries(scalar), metricBlocks });
  }
  return views;
}

function foldTitle(fold: unknown, index: number): string {
  const obj = asRecord(fold);
  const rawIndex = obj?.fold_index ?? obj?.index;
  if (typeof rawIndex === 'number' && Number.isFinite(rawIndex)) {
    return `第 ${rawIndex + 1} 折`;
  }
  if (typeof rawIndex === 'string' && rawIndex) return `第 ${rawIndex} 折`;
  return `第 ${index + 1} 折`;
}

function foldSidesRaw(fold: unknown): unknown {
  return asRecord(fold)?.sides ?? null;
}
</script>

<template>
  <section class="detail-section">
    <div class="detail-section-head">
      <b>研究报告</b>
      <div v-if="report" class="actions-row">
        <span class="sub mono">
          {{ pager.rangeStart }}–{{ pager.rangeEnd }} · 第 {{ pager.page }}
          <template v-if="report.total != null">/ {{ pager.totalPages }}</template> 页
        </span>
        <button
          type="button"
          class="ui-btn icon-only"
          :disabled="!pager.hasPrev || loading"
          aria-label="上一页报告"
          @click="emit('page-change', -1)"
        >
          ‹
        </button>
        <button
          type="button"
          class="ui-btn icon-only"
          :disabled="!pager.hasNext || loading"
          aria-label="下一页报告"
          @click="emit('page-change', 1)"
        >
          ›
        </button>
      </div>
    </div>

    <div v-if="error" class="inline-alert danger">
      <AlertTriangle :size="13" aria-hidden="true" />
      <span>{{ error }}</span>
      <button type="button" class="ui-link" @click="emit('retry')">重试</button>
    </div>
    <div v-else-if="loading && !report" class="sub">正在读取研究报告…</div>
    <div v-else-if="!report" class="sub">暂无研究报告</div>

    <template v-else>
      <div v-if="selectionRows.length > 0" class="subsection">
        <b class="mini-label">选优记录（selection）</b>
        <div v-if="shortSelectionRows.length > 0" class="kv-grid">
          <div v-for="item in shortSelectionRows" :key="item.key" class="kv-item">
            <span class="kv-key mono">{{ item.key }}</span>
            <span class="kv-value mono">{{ item.value }}</span>
          </div>
        </div>
        <details v-for="item in longSelectionRows" :key="item.key" class="sub-details kv-long">
          <summary class="mono">{{ item.label }}</summary>
          <pre class="details-pre">{{ item.value }}</pre>
        </details>
      </div>

      <div v-if="report.rolling_validation" class="subsection">
        <b class="mini-label">滚动验证指标（仅研究数据，不含封存）</b>
        <div v-if="rollingMetaEntries.length > 0" class="metric-chips">
          <span v-for="entry in rollingMetaEntries" :key="entry.key" class="metric-chip mono">
            <span class="metric-chip-label">{{ entry.label }}</span>
            <b :class="entry.tone">{{ entry.value }}</b>
          </span>
        </div>
        <ResearchMetricsTable
          v-if="report.rolling_validation.metrics"
          :metrics="report.rolling_validation.metrics"
          max-height="320px"
        />
        <div v-else class="sub">该报告未提供滚动指标明细</div>

        <details v-if="windowComparisons.length > 0" class="sub-details">
          <summary class="sky">窗口对比（{{ windowComparisons.length }} 项）</summary>
          <div class="rolling-cmp-list">
            <div v-for="view in windowComparisons" :key="view.key" class="rolling-cmp-card">
              <div class="actions-row">
                <b>{{ view.label }}</b>
                <span class="sub">
                  {{ view.status || '—' }}
                  <template v-if="view.reason"> · {{ view.reason }}</template>
                </span>
              </div>
              <ResearchMetricsTable
                v-if="view.metrics"
                :metrics="view.metrics"
                max-height="200px"
              />
              <div v-if="view.brierEntries.length > 0" class="metric-chips">
                <span v-for="entry in view.brierEntries" :key="entry.key" class="metric-chip mono">
                  <span class="metric-chip-label">{{ entry.key }} 校准 Brier</span>
                  <b>{{ entry.value }}</b>
                </span>
              </div>
            </div>
          </div>
        </details>

        <details v-if="czscComparisons.length > 0" class="sub-details">
          <summary class="sky">CZSC 特征对比（{{ czscComparisons.length }} 项）</summary>
          <div class="rolling-cmp-list">
            <div v-for="view in czscComparisons" :key="view.key" class="rolling-cmp-card">
              <div class="actions-row">
                <b>{{ view.label }}</b>
                <span class="sub">
                  {{ view.status || '—' }}
                  <template v-if="view.reason"> · {{ view.reason }}</template>
                </span>
              </div>
              <ResearchMetricsTable
                v-if="view.metrics"
                :metrics="view.metrics"
                max-height="200px"
              />
            </div>
          </div>
        </details>

        <details class="sub-details">
          <summary class="sky">滚动验证原始 JSON</summary>
          <pre class="details-pre">{{ JSON.stringify(report.rolling_validation, null, 2) }}</pre>
        </details>
      </div>

      <div class="subsection">
        <div class="line-between">
          <b class="mini-label">逐折详情（{{ report.folds.length }} 折）</b>
        </div>
        <div v-if="report.folds.length === 0" class="sub">本页无逐折数据</div>
        <div v-else class="fold-list">
          <div v-for="(fold, idx) in report.folds" :key="idx" class="fold-card">
            <div class="fold-head">
              <b>{{ foldTitle(fold, idx) }}</b>
              <div class="metric-chips">
                <span
                  v-for="entry in foldScalarEntries(fold)"
                  :key="entry.key"
                  class="metric-chip mono"
                >
                  <span class="metric-chip-label">{{ entry.label }}</span>
                  <b :class="entry.tone">{{ entry.value }}</b>
                </span>
              </div>
            </div>

            <div v-if="foldMetrics(fold)" class="fold-metrics">
              <ResearchMetricsTable :metrics="foldMetrics(fold)" max-height="220px" />
            </div>

            <div v-for="sideView in foldSides(fold)" :key="sideView.side" class="fold-side">
              <div class="fold-side-head">
                <span
                  class="status-tag"
                  :class="sideView.side === 'B' ? 'gain' : sideView.side === 'S' ? 'loss' : 'dim'"
                >
                  {{ sideView.side }}
                </span>
                <div class="metric-chips">
                  <span
                    v-for="entry in sideView.entries"
                    :key="entry.key"
                    class="metric-chip mono"
                  >
                    <span class="metric-chip-label">{{ entry.label }}</span>
                    <b :class="entry.tone">{{ entry.value }}</b>
                  </span>
                </div>
              </div>
              <div
                v-for="(block, blockIdx) in sideView.metricBlocks"
                :key="blockIdx"
                class="fold-side-metrics"
              >
                <ResearchMetricsTable :metrics="block" max-height="220px" />
              </div>
              <details
                v-if="sideView.metricBlocks.length === 0 && sideView.entries.length === 0"
                class="sub-details"
              >
                <summary class="sky">查看该方向原始数据</summary>
                <pre class="details-pre">{{ JSON.stringify(foldSidesRaw(fold), null, 2) }}</pre>
              </details>
            </div>

            <details class="sub-details">
              <summary class="sky">查看原始逐折 JSON</summary>
              <pre class="details-pre">{{ JSON.stringify(fold, null, 2) }}</pre>
            </details>
          </div>
        </div>
      </div>

      <details v-if="report.config" class="sub-details">
        <summary class="sky">实际执行配置（config）</summary>
        <pre class="details-pre">{{ JSON.stringify(report.config, null, 2) }}</pre>
      </details>

      <details class="sub-details">
        <summary class="sky">完整报告原始 JSON</summary>
        <pre class="details-pre">{{ JSON.stringify(report, null, 2) }}</pre>
      </details>
    </template>
  </section>
</template>

<style scoped>
.detail-section {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding-top: 9px;
  border-top: 1px solid var(--border-edge);
}

.detail-section-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  font-size: 12.5px;
}

.inline-alert {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  padding: 6px 9px;
  border-radius: var(--radius-ui);
  font-size: 12px;
  border: 1px solid var(--border-edge);
}

.inline-alert.danger {
  background: var(--danger-bg);
  border-color: var(--danger-border);
  color: var(--danger-text);
}

.mini-label {
  font-size: 11px;
  color: var(--text-dim);
  font-weight: 600;
}

.subsection {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.kv-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 5px;
}

.kv-item {
  display: flex;
  flex-direction: column;
  gap: 1px;
  padding: 5px 8px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-bar);
  min-width: 0;
}

.kv-key {
  font-size: 10.5px;
  color: var(--text-muted);
}

.kv-value {
  font-size: 11.5px;
  color: var(--text-light);
  word-break: break-word;
}

.kv-long {
  padding: 5px 8px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-bar);
}

.kv-long summary {
  font-size: 11.5px;
  color: var(--text-dim);
}

.fold-list {
  display: flex;
  flex-direction: column;
  gap: 7px;
}

.fold-card {
  padding: 8px 9px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-bar);
  display: flex;
  flex-direction: column;
  gap: 7px;
}

.fold-head,
.fold-side-head {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  font-size: 12px;
}

.fold-side {
  display: flex;
  flex-direction: column;
  gap: 5px;
  padding-top: 6px;
  border-top: 1px dashed var(--border-edge);
}

.metric-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 6px;
}

.metric-chip {
  display: inline-flex;
  align-items: baseline;
  gap: 4px;
  padding: 1px 6px;
  border-radius: var(--radius-ui);
  background: var(--bg-elevated);
  font-size: 11px;
  line-height: 1.5;
  white-space: nowrap;
}

.metric-chip-label {
  color: var(--text-dim);
}

.metric-chip b {
  font-weight: 600;
  color: var(--text-light);
}

.metric-chip b.ok {
  color: var(--ok-text);
}

.metric-chip b.danger {
  color: var(--danger-text);
}

.rolling-cmp-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin-top: 5px;
}

.rolling-cmp-card {
  display: flex;
  flex-direction: column;
  gap: 5px;
  padding: 7px 9px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-bar);
}

.sub-details summary {
  cursor: pointer;
  font-size: 12px;
}
</style>
