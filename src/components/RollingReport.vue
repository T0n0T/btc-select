<script setup lang="ts">
import { computed } from 'vue';
import type { ModelReport, TierMetric } from '@/types/ipc';
import { formatProfitFactor, formatRatePercent, formatSignedPercent } from '@/utils/format';
import { formatLabelSummary } from '@/utils/trainingOptions';

const props = defineProps<{ report: ModelReport; tier: number }>();
const sides = ['B', 'S'] as const;
const range = computed(() => props.report.data_range);
const labelText = computed(() =>
  formatLabelSummary(
    props.report.label_config,
    props.report.label_version,
    props.report.acceptance_mode,
  ),
);
const windows = computed(() => {
  const rolling = props.report.rolling_validation;
  if (!rolling) return [];
  const winRows = Object.entries(rolling.window_comparison).map(([name, item]) => ({
    label: name === 'full' ? '全部历史' : '近 ' + name.replace('y', ' 年'),
    item,
  }));
  const ablation = rolling.feature_ablation;
  if (ablation && Object.keys(ablation).length > 0) {
    const ablationRows = Object.entries(ablation).map(([key, item]) => {
      const baseLabel = item.label || key;
      const countText = item.feature_count != null ? ` (${item.feature_count} 特征)` : '';
      const selTag = item.selected ? ' · ✓ 已选' : '';
      return {
        label: `${baseLabel}${countText}${selTag}`,
        item,
      };
    });
    return [...winRows, ...ablationRows];
  }
  return [
    ...winRows,
    ...Object.entries(rolling.czsc_comparison).map(([name, item]) => ({
      label: name === 'on' ? '加入 CZSC' : '关闭 CZSC',
      item,
    })),
  ];
});

function summary(metric?: TierMetric) {
  if (!metric?.total) return '无提醒';
  const base = metric.hits + '/' + metric.total + ' · ' + formatRatePercent(metric.rate);
  if (metric.avg_return == null) return base;
  const pf = formatProfitFactor(metric.profit_factor, metric.hits, metric.total);
  return `${base} · ${formatSignedPercent(metric.avg_return)} · PF ${pf}`;
}
</script>

<template>
  <div class="rolling-report">
    <div class="rolling-meta mono sub">
      <span v-if="range">
        覆盖 {{ range.start?.slice(0, 10) }} 至 {{ range.end?.slice(0, 10) }} UTC ·
        {{ range.total_bars.toLocaleString() }} 根
      </span>
      <span v-if="report.rolling_validation?.total_folds && report.sides">
        封存起点 {{ range?.sealed_start?.slice(0, 10) }} · 滚动验证
        {{ report.rolling_validation.total_folds }} 折 ·
        <template v-if="report.feature_columns?.length">已选 {{ report.feature_columns.length }} 项特征 · </template>
        {{ report.use_czsc ? '含 CZSC' : '不含 CZSC' }}
        <template v-if="report.label_version || report.label_config"> · {{ labelText }}</template>
      </span>
    </div>

    <template v-if="report.rolling_validation?.total_folds && report.sides">
      <div class="rolling-sides mono sub">
        <span v-for="side in sides" :key="side">
          <b :class="side === 'B' ? 'gain' : 'loss'">{{ side }}</b>
          窗口 {{ report.sides[side].chosen_window ?? '不可用' }} · 训练
          {{ report.sides[side].fit_samples }} · 校准
          {{ report.sides[side].calibration_samples }} · 封存候选
          {{ report.sides[side].sealed_candidates }}
        </span>
      </div>

      <div class="flat-table-frame report-table-wrap">
        <div class="table-scroll">
          <table class="data-table flat-table">
            <thead>
              <tr>
                <th>相同验证折 · {{ tier }}%</th>
                <th>B 命中 / 提醒</th>
                <th>S 命中 / 提醒</th>
                <th>B / S 布里尔分数 ↓</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="{ label, item } in windows" :key="label">
                <td>{{ label }}</td>
                <template v-if="item.status === 'evaluated'">
                  <td v-for="side in sides" :key="side" class="mono">
                    {{ summary((item.metrics ?? item.common_metrics)?.[side]?.[tier]) }}
                  </td>
                  <td class="mono">
                    {{
                      sides.map((s) => item.calibration_brier?.[s]?.toFixed(3) ?? '—').join(' / ')
                    }}
                  </td>
                </template>
                <td v-else colspan="3" class="dim">历史不足</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <details class="rolling-details">
        <summary class="sky">各折验证区间与参数</summary>
        <p class="sub mono" style="overflow-wrap: anywhere">
          {{ JSON.stringify(report.params) }}
        </p>
        <p v-for="fold in report.folds" :key="fold.fold_index" class="sub mono">
          {{ fold.val_start.slice(0, 10) }} 至 {{ fold.val_end.slice(0, 10) }}
          <span v-for="side in sides" :key="side">
            · {{ side }} {{ fold.sides[side] ? summary(fold.sides[side]?.metrics[tier]) : '未参与' }}
          </span>
        </p>
      </details>
    </template>

    <p v-else class="gold sub">
      数据不足。至少需要连续 820 天数据，覆盖训练、滚动验证与最近一年的封存测试。
    </p>

    <details class="rolling-details">
      <summary class="sky">完整报告与版本信息</summary>
      <pre class="details-pre">{{ JSON.stringify(report, null, 2) }}</pre>
    </details>
  </div>
</template>

<style scoped>
.rolling-report {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.rolling-meta,
.rolling-sides {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 16px;
  font-size: 11.5px;
}

.report-table-wrap {
  margin: 2px 0;
}

.rolling-details summary {
  cursor: pointer;
  font-size: 12px;
  font-weight: 500;
}

.rolling-details p {
  margin: 5px 0;
  font-size: 11.5px;
}

pre {
  max-height: 300px;
  overflow: auto;
}
</style>
