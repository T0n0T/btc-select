<script setup lang="ts">
import { computed } from 'vue';
import { metricDisplayRows, metricEntries } from '@/utils/researchDisplay';

const props = withDefaults(
  defineProps<{
    metrics: unknown;
    emptyText?: string;
    maxHeight?: string;
  }>(),
  {
    emptyText: '无指标数据',
    maxHeight: '280px',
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
  })),
);
</script>

<template>
  <div v-if="rows.length > 0" class="metric-rows" :style="{ maxHeight }">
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
