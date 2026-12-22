<script setup lang="ts">
import { computed } from 'vue';
import {
  isAcceptanceMetricRow,
  metricDisplayRows,
  metricEntries,
} from '@/utils/researchDisplay';
import {
  formatCiRange,
  formatProfitFactor,
  formatRatePercent,
  formatRatio,
  formatSignedPercent,
} from '@/utils/format';

const props = withDefaults(
  defineProps<{
    metrics: unknown;
    emptyText?: string;
    maxHeight?: string;
  }>(),
  {
    emptyText: '无指标数据',
    maxHeight: '320px',
  },
);

const TIER_LABELS: Record<string, string> = {
  baseline: '基线',
  candidate: '候选',
  delta: '差值',
};

function tierLabel(tier: string): string {
  if (TIER_LABELS[tier]) return TIER_LABELS[tier];
  return /^\d+$/.test(tier) ? `${tier}%` : tier;
}

const rows = computed(() =>
  metricDisplayRows(props.metrics).map((row) => ({
    ...row,
    tierLabel: tierLabel(row.tier),
    entries: metricEntries(row.raw),
    passed: typeof row.raw.passed === 'boolean' ? row.raw.passed : null,
    isAcceptance: isAcceptanceMetricRow(row.raw),
  })),
);

const useTable = computed(() => rows.value.length > 0 && rows.value.every((r) => r.isAcceptance));

const hasRolling = computed(() =>
  rows.value.some((r) => typeof r.raw.rolling_total === 'number'),
);

function num(raw: Record<string, unknown>, key: string): number | null {
  const v = raw[key];
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}
</script>

<template>
  <div v-if="useTable" class="table-wrap" :style="{ maxHeight }">
    <table class="data-table compact-table">
      <thead>
        <tr>
          <th>档位</th>
          <th>方向</th>
          <th>命中 / 提醒</th>
          <th>命中率</th>
          <th>均收 / 累计(1x)</th>
          <th>盈亏比 / PF</th>
          <th>最大回撤</th>
          <th>95% Wilson</th>
          <th v-if="hasRolling">滚动 OOS</th>
          <th>状态</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="row in rows" :key="`${row.side}-${row.tier}`">
          <td class="mono"><b>{{ row.tierLabel }}</b></td>
          <td>
            <span
              v-if="row.side !== '—'"
              class="status-tag"
              :class="row.side === 'B' ? 'gain' : row.side === 'S' ? 'loss' : 'dim'"
            >
              {{ row.side === 'B' ? 'B 转涨' : row.side === 'S' ? 'S 转跌' : row.side }}
            </span>
            <span v-else class="dim">—</span>
          </td>
          <td class="mono">{{ num(row.raw, 'hits') ?? '—' }} / {{ num(row.raw, 'total') ?? '—' }}</td>
          <td class="mono">
            {{ (num(row.raw, 'total') ?? 0) > 0 ? formatRatePercent(num(row.raw, 'rate')) : '—' }}
          </td>
          <td
            class="mono"
            :class="
              (num(row.raw, 'total') ?? 0) === 0 || num(row.raw, 'avg_return') == null
                ? 'dim'
                : (num(row.raw, 'avg_return') ?? 0) >= 0
                  ? 'gain'
                  : 'loss'
            "
          >
            <template v-if="(num(row.raw, 'total') ?? 0) > 0 && num(row.raw, 'avg_return') != null">
              {{ formatSignedPercent(num(row.raw, 'avg_return')) }} /
              {{ formatSignedPercent(num(row.raw, 'total_return'), 1) }}
            </template>
            <template v-else>—</template>
          </td>
          <td class="mono">
            <template v-if="(num(row.raw, 'total') ?? 0) > 0 && num(row.raw, 'avg_return') != null">
              {{ formatRatio(num(row.raw, 'rr')) }} /
              {{
                formatProfitFactor(
                  num(row.raw, 'profit_factor'),
                  num(row.raw, 'hits') ?? 0,
                  num(row.raw, 'total') ?? 0,
                )
              }}
            </template>
            <template v-else>—</template>
          </td>
          <td
            class="mono"
            :class="(num(row.raw, 'total') ?? 0) > 0 && num(row.raw, 'max_drawdown') != null ? 'loss' : 'dim'"
          >
            {{
              (num(row.raw, 'total') ?? 0) > 0 && num(row.raw, 'max_drawdown') != null
                ? formatSignedPercent(num(row.raw, 'max_drawdown'), 1)
                : '—'
            }}
          </td>
          <td class="mono">
            {{
              (num(row.raw, 'total') ?? 0) > 0 &&
              num(row.raw, 'low') != null &&
              num(row.raw, 'high') != null
                ? formatCiRange(num(row.raw, 'low'), num(row.raw, 'high'))
                : '—'
            }}
          </td>
          <td v-if="hasRolling" class="mono sub">
            <template v-if="num(row.raw, 'rolling_total') != null">
              {{ num(row.raw, 'rolling_hits') ?? 0 }}/{{ num(row.raw, 'rolling_total') }}
              ({{ formatRatePercent(num(row.raw, 'rolling_rate')) }}) ·
              {{ formatSignedPercent(num(row.raw, 'rolling_avg_return')) }}
            </template>
            <template v-else>—</template>
          </td>
          <td>
            <span
              v-if="row.passed !== null"
              class="status-tag"
              :class="row.passed ? 'ok' : (num(row.raw, 'total') ?? 0) < (num(row.raw, 'min_alerts') ?? 30) ? 'gold' : 'danger'"
            >
              {{
                row.passed
                  ? '通过'
                  : (num(row.raw, 'total') ?? 0) < (num(row.raw, 'min_alerts') ?? 30)
                    ? '样本不足'
                    : '未通过'
              }}
            </span>
            <span v-else class="dim">—</span>
          </td>
        </tr>
      </tbody>
    </table>
  </div>

  <div v-else-if="rows.length > 0" class="metric-rows" :style="{ maxHeight }">
    <div v-for="row in rows" :key="`${row.side}-${row.tier}`" class="metric-row">
      <div class="metric-row-head">
        <span
          v-if="row.side !== '—'"
          class="status-tag"
          :class="row.side === 'B' ? 'gain' : row.side === 'S' ? 'loss' : 'dim'"
        >
          {{ row.side }}
        </span>
        <span v-if="row.tier !== '—'" class="metric-tier mono">{{ row.tierLabel }}</span>
        <span
          v-if="row.passed !== null"
          class="status-tag"
          :class="row.passed ? 'ok' : 'danger'"
        >
          {{ row.passed ? '通过' : '未通过' }}
        </span>
        <span v-if="row.side === '—' && row.tier === '—'" class="sub">指标明细</span>
      </div>
      <div v-if="row.entries.length > 0" class="metric-chips">
        <span v-for="entry in row.entries" :key="entry.key" class="metric-chip mono">
          <span class="metric-chip-label">{{ entry.label }}</span>
          <b :class="entry.tone">{{ entry.value }}</b>
        </span>
      </div>
      <div v-else class="dim sub">—</div>
    </div>
  </div>
  <div v-else class="dim sub">{{ emptyText }}</div>
</template>

<style scoped>
.table-wrap {
  overflow: auto;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-card);
}

.compact-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 11.5px;
}

.compact-table th,
.compact-table td {
  padding: 5px 8px;
  text-align: right;
  border-bottom: 1px solid var(--border-edge);
  white-space: nowrap;
}

.compact-table th:first-child,
.compact-table td:first-child,
.compact-table th:nth-child(2),
.compact-table td:nth-child(2) {
  text-align: left;
}

.compact-table th {
  font-size: 10.5px;
  color: var(--text-dim);
  font-weight: 600;
  background: var(--bg-bar);
  position: sticky;
  top: 0;
}

.compact-table tr:last-child td {
  border-bottom: 0;
}

.metric-rows {
  display: flex;
  flex-direction: column;
  gap: 6px;
  overflow-y: auto;
  padding-right: 2px;
}

.metric-row {
  padding: 7px 9px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-card);
}

.metric-row-head {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 5px;
  flex-wrap: wrap;
}

.metric-tier {
  font-size: 12px;
  font-weight: 600;
  color: var(--text-light);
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

.metric-chip b.gold {
  color: var(--gold);
}
</style>
