<script setup lang="ts">
import { computed } from 'vue';
import ResearchMetricsTable from '@/components/research/ResearchMetricsTable.vue';
import type { ResearchCompareResult } from '@/types/research';
import { compareFoldRows } from '@/utils/researchDisplay';
import { formatConfigValue } from '@/utils/researchFormat';

const props = defineProps<{
  result: ResearchCompareResult;
}>();

const compareFoldTable = computed(() => compareFoldRows(props.result.folds));
</script>

<template>
  <section class="detail-section compare-section">
    <div class="detail-section-head">
      <b>与基线比较</b>
      <span class="status-tag" :class="result.comparable ? 'ok' : 'danger'">
        {{ result.comparable ? '可比' : '不可比较' }}
      </span>
    </div>
    <p v-if="result.reason" class="sub" :class="{ danger: !result.comparable }">
      {{ result.reason }}
    </p>
    <div
      v-if="result.degradedSides.length > 0 || result.improvedSides.length > 0"
      class="actions-row"
    >
      <span
        v-for="side in result.degradedSides"
        :key="`deg-${side}`"
        class="status-tag danger"
      >
        {{ side }} 方向退化
      </span>
      <span
        v-for="side in result.improvedSides"
        :key="`imp-${side}`"
        class="status-tag ok"
      >
        {{ side }} 方向改善
      </span>
    </div>
    <ul v-if="result.limitations.length > 0" class="limitations-list">
      <li v-for="(item, idx) in result.limitations" :key="idx">{{ item }}</li>
    </ul>

    <div v-if="result.changes.length > 0" class="flat-table-frame">
      <div class="table-scroll">
        <table class="data-table flat-table">
          <thead>
            <tr>
              <th>配置字段</th>
              <th>基线</th>
              <th>当前候选</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="change in result.changes" :key="change.field">
              <td class="mono">{{ change.field }}</td>
              <td class="mono">{{ formatConfigValue(change.before) }}</td>
              <td class="mono">{{ formatConfigValue(change.after) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
    <p v-else class="sub">配置无差异。</p>

    <div v-if="result.metrics" class="compare-metrics">
      <b class="mini-label">分方向指标（共同折对齐）</b>
      <ResearchMetricsTable :metrics="result.metrics" max-height="320px" />
    </div>

    <div v-if="compareFoldTable.length > 0" class="compare-metrics">
      <b class="mini-label">共同折比较（{{ result.folds.length }} 折）</b>
      <div class="flat-table-frame">
        <div class="table-scroll">
          <table class="data-table flat-table">
            <thead>
              <tr>
                <th>验证区间（UTC）</th>
                <th>方向</th>
                <th>基线 命中/提醒 · 命中率</th>
                <th>候选 命中/提醒 · 命中率</th>
                <th>Δ 命中率</th>
                <th>逐折判断</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in compareFoldTable" :key="row.key">
                <td class="mono">{{ row.valStart }} ~ {{ row.valEnd }}</td>
                <td>
                  <span class="status-tag" :class="row.side === 'B' ? 'gain' : 'loss'">
                    {{ row.side }}
                  </span>
                </td>
                <td class="mono">{{ row.baselineSummary }}</td>
                <td class="mono">{{ row.candidateSummary }}</td>
                <td class="mono">{{ row.rateDelta }}</td>
                <td>
                  <span v-if="!row.paired" class="status-tag dim">未配对</span>
                  <span v-else-if="row.degraded" class="status-tag danger">退化</span>
                  <span v-else-if="row.improved" class="status-tag ok">改善</span>
                  <span v-else class="status-tag dim">持平</span>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <details v-if="result.coverage" class="sub-details">
      <summary class="sky">覆盖、重叠与未配对折信息</summary>
      <pre class="details-pre">{{ JSON.stringify(result.coverage, null, 2) }}</pre>
    </details>
    <details v-if="result.folds.length > 0" class="sub-details">
      <summary class="sky">比较原始证据 JSON</summary>
      <pre class="details-pre">{{ JSON.stringify(result.folds, null, 2) }}</pre>
    </details>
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

.mini-label {
  font-size: 11px;
  color: var(--text-dim);
  font-weight: 600;
}

.compare-metrics {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.limitations-list {
  margin: 0;
  padding-left: 18px;
  font-size: 11.5px;
  line-height: 1.5;
  color: var(--gold);
}

.sub-details summary {
  cursor: pointer;
  font-size: 12px;
}
</style>
