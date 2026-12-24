<script setup lang="ts">
import { Download, HelpCircle, ShieldCheck, Trash2 } from '@lucide/vue';
import { NPopconfirm, NPopover } from 'naive-ui';
import { computed, ref } from 'vue';
import RollingReport from '@/components/RollingReport.vue';
import { useAppStore } from '@/stores/app';
import { formatLabelSummary } from '@/utils/labelSummary';
import {
  formatCiRange,
  formatProfitFactor,
  formatRatePercent,
  formatRatio,
  formatSignedPercent,
} from '@/utils/format';
import {
  TIERS,
  type ModelInfo,
  type ModelReport,
  type TierMetric,
  type TierValue,
} from '@/types/ipc';
import TrainingFrozenB55 from './TrainingFrozenB55.vue';
import { deleteModelDisabledReason, getTierStatusInfo, modelConfigMeta } from './trainingHelpers';
import type { TierStatusInfo } from './types';

const props = defineProps<{
  currentSymbol: string;
  modelsForSymbol: ModelInfo[];
  inspectedModel: ModelInfo | null;
  report: ModelReport | null;
  metricsError: string;
  reportError: string;
  nextEvalText: string;
}>();

const emit = defineEmits<{
  (e: 'retry'): void;
  (e: 'activate-model', symbol: string, version: string): void;
  (e: 'deactivate-model', symbol: string): void;
  (e: 'deactivate-active', symbol: string): void;
  (e: 'export-model', model: ModelInfo): void;
  (e: 'delete-model', model: ModelInfo): void;
  (e: 'threshold-change', value: number): void;
}>();

const store = useAppStore();
const showEmptySide = ref(false);
const CONFIRM_POPOVER_STYLE = {
  maxWidth: 'min(400px, calc(100vw - 24px))',
} as const;

const isWaveReport = computed(
  () =>
    props.report?.acceptance_mode === 'wave' ||
    props.report?.label_config?.kind === 'atr_barrier' ||
    (props.report?.label_version ?? '').startsWith('atr-'),
);

const reportLabelSummary = computed(() =>
  props.report
    ? formatLabelSummary(
        props.report.label_config,
        props.report.label_version,
        props.report.acceptance_mode,
      )
    : '',
);

const inspectedConfigMeta = computed(() => modelConfigMeta(props.report));

const hasMetricRows = computed(() => {
  const m = props.report?.metrics;
  if (!m) return false;
  return Object.keys(m.B ?? {}).length > 0 || Object.keys(m.S ?? {}).length > 0;
});

const hasRollingReport = computed(() =>
  Boolean(props.report?.rolling_validation || props.report?.folds?.length),
);

const displayedTiers = computed<TierValue[]>(() => {
  const m = props.report?.metrics;
  if (!m) return [...TIERS];
  const present = TIERS.filter(
    (t) => Boolean(m.B?.[String(t)] || m.S?.[String(t)]) || t === store.threshold,
  );
  return present.length > 0 ? present : [...TIERS];
});

function tierMetric(side: 'B' | 'S', tier: TierValue): TierMetric | null {
  return props.report?.metrics?.[side]?.[String(tier)] ?? null;
}

function sideHasAnySample(side: 'B' | 'S'): boolean {
  const m = props.report?.metrics;
  if (!m) return true;
  return TIERS.some((t) => {
    const row = m[side]?.[String(t)];
    return Boolean(row && (row.total > 0 || (row.rolling_total ?? 0) > 0 || row.passed));
  });
}

const activeSides = computed<('B' | 'S')[]>(() => {
  const hasB = sideHasAnySample('B');
  const hasS = sideHasAnySample('S');
  if (showEmptySide.value || (hasB && hasS) || (!hasB && !hasS)) return ['B', 'S'];
  return hasB ? ['B'] : ['S'];
});

const hiddenEmptySide = computed<'B' | 'S' | null>(() => {
  if (showEmptySide.value) return null;
  const hasB = sideHasAnySample('B');
  const hasS = sideHasAnySample('S');
  if (hasB && !hasS) return 'S';
  if (hasS && !hasB) return 'B';
  return null;
});

interface TierRowSide {
  side: 'B' | 'S';
  metric: TierMetric | null;
  status: TierStatusInfo;
}

const tierRows = computed<{ tier: TierValue; sides: TierRowSide[] }[]>(() =>
  displayedTiers.value.map((tier) => ({
    tier,
    sides: activeSides.value.map((side) => {
      const metric = tierMetric(side, tier);
      return { side, metric, status: getTierStatusInfo(metric, tier) };
    }),
  })),
);

function tierOptionLabel(tier: TierValue): string {
  const model = props.inspectedModel;
  if (!model) return `${tier}%`;
  const bPass = Boolean(tierMetric('B', tier)?.passed);
  const sPass = Boolean(tierMetric('S', tier)?.passed);
  if (bPass && sPass) return `${tier}%（B/S 达标）`;
  if (bPass) return `${tier}%（B 达标）`;
  if (sPass) return `${tier}%（S 达标）`;
  return `${tier}%`;
}

function handleThresholdChange(e: Event): void {
  const value = Number((e.target as HTMLSelectElement).value);
  emit('threshold-change', value);
}
</script>

<template>
  <section class="flat-section">
    <div v-if="metricsError || reportError" class="danger-line">
      <span>{{ metricsError || reportError }}</span>
      <button type="button" class="ui-link" @click="emit('retry')">重试</button>
    </div>

    <div v-else-if="modelsForSymbol.length === 0" class="empty-inline">
      <b>暂无模型版本</b>
      <p class="sub sub-para">
        {{
          currentSymbol
            ? `合约 ${currentSymbol} 尚无模型版本。点击右上角「导入模型包」导入 .btcmodel.zip 模型包。`
            : '请先添加或选择一个合约。'
        }}
      </p>
    </div>

    <div v-else-if="inspectedModel && !report" class="sub">正在读取模型报告…</div>

    <template v-else-if="inspectedModel && report">
      <div class="flat-sec-head">
        <div class="flat-sec-title-group">
          <ShieldCheck :size="15" class="gold" aria-hidden="true" />
          <h2 class="flat-sec-title mono">
            模型详情 · {{ inspectedModel.symbol }} · {{ inspectedModel.version }}
          </h2>
          <span v-if="inspectedModel.active" class="status-tag ok">当前盯盘</span>
          <span v-else-if="inspectedModel.pending" class="status-tag gold mono">
            将在 {{ nextEvalText }} 接管
          </span>
          <span v-else class="status-tag sky">待启用</span>
          <span v-if="report.data_range?.start && report.data_range.end" class="sub mono">
            UTC {{ report.data_range.start.slice(0, 10) }} 至 {{ report.data_range.end.slice(0, 10) }}
          </span>
          <span v-if="isWaveReport || report.label_config" class="status-tag gold mono">
            {{ reportLabelSummary }}
          </span>

          <n-popover trigger="hover" placement="bottom-start" :style="{ maxWidth: '380px' }">
            <template #trigger>
              <button type="button" class="help-icon-btn" aria-label="评估参考说明">
                <HelpCircle :size="13" aria-hidden="true" />
              </button>
            </template>
            <div class="popover-note">
              <b>参考评估指标</b>
              <p v-if="isWaveReport">
                低频波段参考标准（扣双边 0.10% 手续费）：多折滚动样本外累计 ≥ 30 次且净期望为正（PF ≥ 1.02），同时最近 1 年封存集 ≥ 8 次、命中率 ≥ 对应档位且净期望为正（PF ≥ 1.05）。
              </p>
              <p v-else>
                参考标准：每个合约、方向与档位在最近 1 年封存集至少 30 次样本外提醒，实际命中率达到对应档位目标，且 95% Wilson 置信区间下限至少 50%。
              </p>
              <p style="margin-top: 4px">
                以上指标基于历史数据，仅供参考，不影响模型启用。
              </p>
            </div>
          </n-popover>
        </div>

        <div class="actions-row">
          <label class="field-inline">
            <span class="sub">提醒门槛</span>
            <select
              :value="store.threshold"
              class="ui-select mono"
              aria-label="全局提醒门槛"
              @change="handleThresholdChange"
            >
              <option v-for="tier in TIERS" :key="tier" :value="tier">
                {{ tierOptionLabel(tier) }}
              </option>
            </select>
          </label>

          <n-popconfirm
            v-if="!inspectedModel.active && !inspectedModel.pending"
            positive-text="确认启用"
            negative-text="取消"
            :style="CONFIRM_POPOVER_STYLE"
            @positive-click="emit('activate-model', inspectedModel.symbol, inspectedModel.version)"
          >
            <template #trigger>
              <button
                type="button"
                class="ui-btn strong"
                :disabled="store.isBusy(`activate:${inspectedModel.symbol}:${inspectedModel.version}`)"
                title="确认后将在下一根 15 分钟 K 线收盘接管"
              >
                启用版本
              </button>
            </template>
            <span class="confirm-copy">
              确认启用 {{ inspectedModel.symbol }} {{ inspectedModel.version }}？将在下一根 15
              分钟 K 线收盘（{{ nextEvalText }}）按当前提醒门槛（{{ store.threshold }}%）接管盯盘。
            </span>
          </n-popconfirm>

          <n-popconfirm
            v-if="inspectedModel.pending"
            positive-text="确认取消待接管"
            negative-text="保留"
            :style="CONFIRM_POPOVER_STYLE"
            @positive-click="emit('deactivate-model', inspectedModel.symbol)"
          >
            <template #trigger>
              <button
                type="button"
                class="ui-btn"
                :disabled="store.isBusy(`deactivate:${inspectedModel.symbol}`)"
              >
                取消待接管
              </button>
            </template>
            <span class="confirm-copy">
              确认取消 {{ inspectedModel.symbol }} {{ inspectedModel.version }}
              的待接管安排？当前正在盯盘的版本不受影响。
            </span>
          </n-popconfirm>

          <n-popconfirm
            v-if="inspectedModel.active"
            positive-text="确认停用盯盘"
            negative-text="取消"
            :style="CONFIRM_POPOVER_STYLE"
            @positive-click="emit('deactivate-active', inspectedModel.symbol)"
          >
            <template #trigger>
              <button
                type="button"
                class="ui-btn subtle-danger"
                :disabled="store.isBusy(`deactivate:${inspectedModel.symbol}`)"
              >
                停用盯盘
              </button>
            </template>
            <span class="confirm-copy">
              确认停用 {{ inspectedModel.symbol }} {{ inspectedModel.version }}？
              将在下一根 15 分钟 K 线收盘（{{ nextEvalText }}
              ）生效，之后仅恢复基线趋势预览且不再触发 B/S 信号。
            </span>
          </n-popconfirm>

          <button
            type="button"
            class="ui-btn"
            :disabled="
              store.isBusy(
                `export_model:${inspectedModel.symbol}:${inspectedModel.version}`,
              ) || store.isBusy('import_model')
            "
            title="导出当前模型版本为可迁移的 .btcmodel.zip 模型包（不含行情历史数据）"
            @click="emit('export-model', inspectedModel)"
          >
            <Download :size="12" aria-hidden="true" />
            <span>
              {{
                store.isBusy(
                  `export_model:${inspectedModel.symbol}:${inspectedModel.version}`,
                )
                  ? '导出中…'
                  : '导出模型'
              }}
            </span>
          </button>

          <n-popconfirm
            v-if="inspectedModel.deletable"
            positive-text="确认删除"
            negative-text="取消"
            :style="CONFIRM_POPOVER_STYLE"
            @positive-click="emit('delete-model', inspectedModel)"
          >
            <template #trigger>
              <button
                type="button"
                class="ui-btn subtle-danger"
                :disabled="
                  store.isBusy(`delete_model:${inspectedModel.symbol}:${inspectedModel.version}`)
                "
                title="删除该模型版本及其磁盘文件，操作不可撤销"
              >
                <Trash2 :size="12" aria-hidden="true" />
                <span>删除版本</span>
              </button>
            </template>
            <span class="confirm-copy">
              确认删除模型版本 {{ inspectedModel.symbol }} {{ inspectedModel.version }}？
              将同时清理 models/{{ inspectedModel.version }} 磁盘目录，操作不可撤销。
            </span>
          </n-popconfirm>
          <n-popover
            v-else
            trigger="hover"
            placement="top"
            :style="{ maxWidth: '300px' }"
          >
            <template #trigger>
              <span
                class="disabled-tip"
                :title="deleteModelDisabledReason(inspectedModel)"
              >
                <button type="button" class="ui-btn subtle-danger" disabled>
                  <Trash2 :size="12" aria-hidden="true" />
                  <span>删除版本</span>
                </button>
              </span>
            </template>
            <span>{{ deleteModelDisabledReason(inspectedModel) }}</span>
          </n-popover>
        </div>
      </div>

      <details v-if="inspectedConfigMeta" class="model-config-details">
        <summary class="sub">
          模型配置摘要 · {{ inspectedModel.strategy }} · {{ inspectedConfigMeta.windows }} · CZSC {{ inspectedConfigMeta.czsc }}
          <template v-if="inspectedConfigMeta.featureCount">
            · {{ inspectedConfigMeta.featureCount }} 维特征
          </template>
        </summary>
        <div class="model-config-body mono">
          <div><span class="dim">策略参数：</span>{{ inspectedConfigMeta.paramsText }}</div>
          <div v-if="inspectedConfigMeta.features.length > 0" class="model-config-feats">
            <span class="dim">特征清单：</span>
            <span>{{ inspectedConfigMeta.features.join(', ') }}</span>
          </div>
        </div>
      </details>

      <TrainingFrozenB55 v-if="report.offline_b55" :report="report.offline_b55" />

      <template v-else-if="hasMetricRows">
        <div class="metrics-caption-row sub">
          参考评估指标（仅基于历史数据，仅供参考，不影响模型启用）
        </div>

        <div v-if="hiddenEmptySide" class="single-side-strip sub">
          <span>
            单方向模型：<b>{{ hiddenEmptySide === 'S' ? 'S 转跌' : 'B 转涨' }}</b> 在全部档位均无样本（0 / 0），已默认折叠。
          </span>
          <button type="button" class="ui-link" @click="showEmptySide = true">
            显示无信号方向
          </button>
        </div>
        <div v-else-if="showEmptySide && (!sideHasAnySample('B') || !sideHasAnySample('S'))" class="single-side-strip sub">
          <span>当前正在显示无信号方向。</span>
          <button type="button" class="ui-link" @click="showEmptySide = false">
            重新折叠
          </button>
        </div>

        <div class="flat-table-frame">
          <div class="table-scroll">
            <table class="data-table flat-table">
              <thead>
                <tr>
                  <th>档位</th>
                  <th>方向</th>
                  <th>命中 / 提醒</th>
                  <th>实际命中率</th>
                  <th>均收 / 累计(1x)</th>
                  <th>盈亏比 / PF</th>
                  <th>最大回撤</th>
                  <th>95% Wilson</th>
                  <th>参考状态</th>
                </tr>
              </thead>
              <tbody>
                <template v-for="row in tierRows" :key="row.tier">
                  <tr
                    v-for="(cell, idx) in row.sides"
                    :key="`${row.tier}-${cell.side}`"
                    :class="{ chosen: row.tier === store.threshold }"
                  >
                    <td v-if="idx === 0" :rowspan="row.sides.length" style="vertical-align: middle">
                      <b>{{ row.tier }}%</b>
                      <span
                        v-if="row.tier === store.threshold"
                        class="status-tag gold"
                        style="margin-left: 6px"
                      >
                        当前
                      </span>
                    </td>
                    <td :class="cell.side === 'B' ? 'gain' : 'loss'" style="text-align: right">
                      <b>{{ cell.side === 'B' ? 'B 转涨' : 'S 转跌' }}</b>
                    </td>
                    <template v-if="cell.metric">
                      <td
                        :title="
                          cell.metric.rolling_total != null
                            ? `滚动 OOS: ${cell.metric.rolling_hits}/${cell.metric.rolling_total} (${formatRatePercent(cell.metric.rolling_rate)}), 均收 ${formatSignedPercent(cell.metric.rolling_avg_return)}`
                            : undefined
                        "
                      >
                        {{ cell.metric.hits }} / {{ cell.metric.total }}
                      </td>
                      <td>
                        {{
                          cell.metric.total ? formatRatePercent(cell.metric.rate) : '—'
                        }}
                      </td>
                      <td
                        v-if="!cell.metric.total || cell.metric.avg_return == null"
                        class="dim"
                      >
                        —
                      </td>
                      <td
                        v-else
                        :class="(cell.metric.avg_return ?? 0) >= 0 ? 'gain' : 'loss'"
                      >
                        {{ formatSignedPercent(cell.metric.avg_return) }} /
                        {{ formatSignedPercent(cell.metric.total_return, 1) }}
                      </td>
                      <td
                        v-if="!cell.metric.total || cell.metric.avg_return == null"
                        class="dim"
                      >
                        —
                      </td>
                      <td v-else>
                        {{ formatRatio(cell.metric.rr) }} /
                        {{
                          formatProfitFactor(
                            cell.metric.profit_factor,
                            cell.metric.hits,
                            cell.metric.total,
                          )
                        }}
                      </td>
                      <td
                        v-if="!cell.metric.total || cell.metric.max_drawdown == null"
                        class="dim"
                      >
                        —
                      </td>
                      <td v-else class="loss">
                        {{ formatSignedPercent(cell.metric.max_drawdown, 1) }}
                      </td>
                      <td v-if="!cell.metric.total">—</td>
                      <td v-else>
                        {{ formatCiRange(cell.metric.low, cell.metric.high) }}
                      </td>
                      <td :title="cell.status.reason">
                        <span class="status-tag" :class="cell.status.tone">
                          {{ cell.status.label }}
                        </span>
                      </td>
                    </template>
                    <template v-else>
                      <td class="dim">—</td>
                      <td class="dim">—</td>
                      <td class="dim">—</td>
                      <td class="dim">—</td>
                      <td class="dim">—</td>
                      <td class="dim">—</td>
                      <td><span class="status-tag dim">无数据</span></td>
                    </template>
                  </tr>
                </template>
              </tbody>
            </table>
          </div>
        </div>
      </template>

      <div v-if="hasRollingReport" class="model-rolling-block">
        <div class="flat-sec-subhead">
          <h3 class="flat-sec-subtitle">滚动验证与窗口对比</h3>
          <span class="sub mono">
            策略：{{ inspectedModel.strategy }} · 版本：{{ inspectedModel.version }}
          </span>
        </div>
        <RollingReport :report="report" :tier="store.threshold" />
      </div>
    </template>
  </section>
</template>

<style scoped>
.model-config-details {
  margin-bottom: 8px;
  padding: 6px 10px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-bar);
}

.model-config-details summary {
  cursor: pointer;
  font-size: 11.5px;
}

.model-config-body {
  margin-top: 6px;
  font-size: 11px;
  line-height: 1.5;
  display: flex;
  flex-direction: column;
  gap: 4px;
  word-break: break-word;
}

.metrics-caption-row {
  margin-bottom: 6px;
  font-size: 11.5px;
}

.single-side-strip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 6px;
  font-size: 11.5px;
}

.model-rolling-block {
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid var(--border-edge);
}

.flat-sec-subhead {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 8px;
}

.flat-sec-subtitle {
  margin: 0;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--text-light);
}

.disabled-tip {
  display: inline-flex;
  cursor: not-allowed;
}

.disabled-tip button {
  pointer-events: none;
}

.danger-line {
  display: flex;
  align-items: center;
  gap: 10px;
  color: var(--danger);
  font-size: 12.5px;
}

.empty-inline {
  padding: 8px 0;
}

.field-inline {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.confirm-copy {
  display: block;
  flex: 1 1 auto;
  min-width: 0;
  white-space: normal;
  overflow-wrap: anywhere;
  line-height: 1.6;
}
</style>
