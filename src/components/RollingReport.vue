<script setup lang="ts">
import { computed } from 'vue';
import type { ModelReport, TierMetric } from '@/types/ipc';
import { formatRatePercent } from '@/utils/format';

const props = defineProps<{ report: ModelReport; tier: number }>();
const sides = ['B', 'S'] as const;
const range = computed(() => props.report.data_range);
const windows = computed(() => {
  const rolling = props.report.rolling_validation;
  if (!rolling) return [];
  return [
    ...Object.entries(rolling.window_comparison).map(([name, item]) => ({
      label: name === 'full' ? '全部历史' : '近 ' + name.replace('y', ' 年'), item,
    })),
    ...Object.entries(rolling.czsc_comparison).map(([name, item]) => ({
      label: name === 'on' ? '加入 CZSC' : '关闭 CZSC', item,
    })),
  ];
});
function summary(metric?: TierMetric) {
  if (!metric?.total) return '无提醒';
  return metric.hits + '/' + metric.total + ' · ' + formatRatePercent(metric.rate);
}
</script>

<template>
  <p v-if="range" class="sub">
    数据覆盖 {{ range.start?.slice(0, 10) }} 至 {{ range.end?.slice(0, 10) }} UTC · {{ range.total_bars.toLocaleString() }} 根
  </p>
  <template v-if="report.rolling_validation?.total_folds && report.sides">
    <p class="sub">
      封存起点 {{ range?.sealed_start?.slice(0, 10) }} · 滚动验证 {{ report.rolling_validation.total_folds }} 折 ·
      {{ report.use_czsc ? '使用 CZSC' : '关闭 CZSC' }}
    </p>
    <p v-for="side in sides" :key="side" class="sub">
      <b>{{ side }}</b> · 窗口 {{ report.sides[side].chosen_window ?? '不可用' }} · 训练 {{ report.sides[side].fit_samples }} ·
      校准 {{ report.sides[side].calibration_samples }} · 封存候选 {{ report.sides[side].sealed_candidates }}
    </p>
    <div class="table-scroll">
      <table class="data-table">
        <thead><tr><th>相同验证折 · {{ tier }}%</th><th>B 命中 / 提醒</th><th>S 命中 / 提醒</th><th>B / S 布里尔分数 ↓</th></tr></thead>
        <tbody>
          <tr v-for="{ label, item } in windows" :key="label">
            <td>{{ label }}</td>
            <template v-if="item.status === 'evaluated'">
              <td v-for="side in sides" :key="side">{{ summary((item.metrics ?? item.common_metrics)?.[side]?.[tier]) }}</td>
              <td>{{ sides.map(s => item.calibration_brier?.[s]?.toFixed(3) ?? '—').join(' / ') }}</td>
            </template>
            <td v-else colspan="3" class="dim">历史不足</td>
          </tr>
        </tbody>
      </table>
    </div>
    <details>
      <summary class="sky">各折验证区间与参数</summary>
      <p class="sub" style="overflow-wrap: anywhere">{{ JSON.stringify(report.params) }}</p>
      <p v-for="fold in report.folds" :key="fold.fold_index" class="sub">
        {{ fold.val_start.slice(0, 10) }} 至 {{ fold.val_end.slice(0, 10) }}
        <span v-for="side in sides" :key="side">
          · {{ side }} {{ fold.sides[side] ? summary(fold.sides[side]?.metrics[tier]) : '未参与' }}
        </span>
      </p>
    </details>
  </template>
  <p v-else class="gold">数据不足。至少需要连续 820 天数据，覆盖训练、滚动验证与最近一年的封存测试。</p>
  <details>
    <summary class="sky">完整报告与版本信息</summary>
    <pre class="details-pre">{{ JSON.stringify(report, null, 2) }}</pre>
  </details>
</template>

<style scoped>
summary { cursor: pointer; margin-top: 12px; font-size: 13px; }
p { margin: 10px 0; }
pre { max-height: 340px; overflow: auto; }
</style>
