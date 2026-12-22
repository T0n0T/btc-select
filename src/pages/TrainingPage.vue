<script setup lang="ts">
import {
  AlertTriangle,
  ArrowRight,
  ChevronDown,
  ChevronUp,
  Download,
  FlaskConical,
  HelpCircle,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Square,
  Trash2,
  Upload,
} from '@lucide/vue';
import { NInputNumber, NPopconfirm, NPopover } from 'naive-ui';
import { computed, nextTick, reactive, ref, shallowRef, watch } from 'vue';
import { formatIpcError, ipcRequest, pickModelPackage } from '@/api/ipc';
import CoinBadge from '@/components/CoinBadge.vue';
import ResearchPanel from '@/components/ResearchPanel.vue';
import RollingReport from '@/components/RollingReport.vue';
import TrainingHistory from '@/components/TrainingHistory.vue';
import TrainingOptionsPanel from '@/components/TrainingOptionsPanel.vue';
import { useAppStore } from '@/stores/app';
import { historyPreview } from '@/utils/researchConfig';
import {
  createDefaultTrainingOptionsForm,
  formatLabelSummary,
  summarizeTrainingOptions,
  syncDefaultsFromStrategyMeta,
  validateAndBuildTrainOptions,
} from '@/utils/trainingOptions';
import {
  TIERS,
  type Metrics,
  type ModelExportResult,
  type ModelInfo,
  type ModelReport,
  type ModelTransferInfo,
  type StrategyMeta,
  type TierMetric,
  type TierValue,
} from '@/types/ipc';
import {
  clampProgress,
  findTrainingJob,
  formatBeijingTime,
  formatCiRange,
  formatProfitFactor,
  formatRatePercent,
  formatRatio,
  formatSignedPercent,
  getJobState,
  nextQuarterHourMs,
} from '@/utils/format';

const store = useAppStore();

const fileInputRef = ref<HTMLInputElement | null>(null);
const pickedModelPath = ref<string>('');
const pickingModel = ref(false);
const inspectedVersion = ref<string>('');
const cancelDiscardCheckpoint = ref(false);
const pendingStrategyOverwrite = ref<{
  name: string;
  source: string;
  filename: string;
} | null>(null);
const modelTransferInfo = ref<ModelTransferInfo | null>(null);
const importPanelOpen = ref(false);
const selectedImportPath = ref('');
const allowModelOverwrite = ref(false);
const importWarnings = ref<string[]>([]);
const lastExport = ref<ModelExportResult | null>(null);
const researchOpen = ref(false);
const optionsOpen = ref(false);
const strategyMeta = shallowRef<StrategyMeta | null>(null);
const strategyMetaLoading = ref(false);
const strategyMetaError = ref('');
const optionsForm = reactive(createDefaultTrainingOptionsForm());

watch(
  [() => store.selectedStrategy, () => store.strategies.join(','), () => store.generation],
  async ([strategy], [prevStrategy], onCleanup) => {
    let stale = false;
    onCleanup(() => {
      stale = true;
    });
    strategyMetaError.value = '';
    if (strategy !== prevStrategy) {
      optionsForm.whitelist = [];
    }
    if (!strategy || !store.strategies.includes(strategy)) {
      strategyMeta.value = null;
      return;
    }
    strategyMetaLoading.value = true;
    try {
      const meta = await store.fetchStrategyMeta(strategy);
      if (stale) return;
      strategyMeta.value = meta;
      syncDefaultsFromStrategyMeta(optionsForm, meta);
    } catch (err) {
      if (!stale) strategyMetaError.value = formatIpcError(err);
    } finally {
      if (!stale) strategyMetaLoading.value = false;
    }
  },
  { immediate: true },
);

const optionsSummaryText = computed(() =>
  summarizeTrainingOptions(optionsForm, strategyMeta.value),
);

const symbolOptions = computed(() => {
  return Array.from(
    new Set([
      ...store.watchlist,
      ...store.models.map((m) => m.symbol),
      ...Object.keys(store.dataMap),
    ]),
  );
});

const currentSymbol = computed({
  get: () => store.reportSymbol,
  set: (val: string) => {
    store.reportSymbol = val;
  },
});

const symbolData = computed(() =>
  currentSymbol.value ? store.dataMap[currentSymbol.value] : undefined,
);

const hasLocalData = computed(() => (symbolData.value?.count ?? 0) > 0);

const modelsForSymbol = computed<ModelInfo[]>(() => {
  if (!currentSymbol.value) return [];
  return store.models
    .filter((m) => m.symbol === currentSymbol.value)
    .slice()
    .sort((a, b) => b.created - a.created);
});

const activeModel = computed(() => modelsForSymbol.value.find((m) => m.active) ?? null);
const pendingModel = computed(() => modelsForSymbol.value.find((m) => m.pending) ?? null);

watch(
  [currentSymbol, modelsForSymbol],
  () => {
    const list = modelsForSymbol.value;
    if (list.length === 0) {
      inspectedVersion.value = '';
      return;
    }
    if (!inspectedVersion.value || !list.some((m) => m.version === inspectedVersion.value)) {
      const preferred =
        list.find((m) => !m.active) ?? pendingModel.value ?? activeModel.value ?? list[0];
      inspectedVersion.value = preferred.version;
    }
  },
  { immediate: true },
);

const inspectedModel = computed<ModelInfo | null>(() => {
  if (modelsForSymbol.value.length === 0) return null;
  return (
    modelsForSymbol.value.find((m) => m.version === inspectedVersion.value) ??
    modelsForSymbol.value[0]
  );
});

// Only the selected contract needs tier summaries. Fetch a single immutable
// report for inspection. A late reply from a previous selection is discarded.
const metrics = shallowRef<Record<string, Metrics>>({});
const report = shallowRef<ModelReport | null>(null);
const metricsError = ref('');
const reportError = ref('');
const retry = ref(0);

watch(
  [
    currentSymbol,
    () => modelsForSymbol.value.map((m) => m.version).join(','),
    () => store.generation,
    retry,
  ],
  async ([symbol, versions], _, onCleanup) => {
    let stale = false;
    onCleanup(() => {
      stale = true;
    });
    metrics.value = {};
    metricsError.value = '';
    if (!versions) return;
    try {
      const data = await ipcRequest('model_metrics', { symbol });
      if (!stale) metrics.value = data;
    } catch (err) {
      if (!stale) metricsError.value = formatIpcError(err);
    }
  },
  { immediate: true },
);

watch(
  [() => inspectedModel.value?.version, () => store.generation, retry],
  async ([version], _, onCleanup) => {
    let stale = false;
    onCleanup(() => {
      stale = true;
    });
    report.value = null;
    reportError.value = '';
    if (!version) return;
    try {
      const data = await ipcRequest('model_report', { version });
      if (!stale) report.value = data;
    } catch (err) {
      if (!stale) reportError.value = formatIpcError(err);
    }
  },
  { immediate: true },
);

const trainingJobEntry = computed(() =>
  currentSymbol.value ? findTrainingJob(store.jobs, currentSymbol.value) : null,
);

const trainingJobState = computed(() =>
  trainingJobEntry.value ? getJobState(trainingJobEntry.value.job.status) : 'idle',
);

const isResumableJob = computed(() => {
  const entry = trainingJobEntry.value;
  if (!entry) return false;
  return (
    trainingJobState.value === 'interrupted' ||
    (trainingJobState.value === 'error' && Boolean(entry.job.resumable))
  );
});

const otherActiveJobs = computed(() => {
  const currentKey = trainingJobEntry.value?.key;
  return Object.entries(store.jobs)
    .filter(([key, job]) => {
      if (key === currentKey) return false;
      if (key.toLowerCase().startsWith('sync')) return false;
      const st = getJobState(job.status);
      return st === 'running' || st === 'paused';
    })
    .map(([key, job]) => ({ key, job, state: getJobState(job.status) }));
});

function getSymbolAsideBadge(sym: string): { text: string; tone: string } {
  const jobEntry = findTrainingJob(store.jobs, sym);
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
  const active = store.models.find((m) => m.symbol === sym && m.active);
  if (active) return { text: active.version, tone: 'ok' };
  const pending = store.models.find((m) => m.symbol === sym && m.pending);
  if (pending) return { text: pending.version, tone: 'gold' };
  if ((store.dataMap[sym]?.count ?? 0) === 0) return { text: '未同步', tone: 'dim' };
  return { text: '—', tone: 'dim' };
}

const isWaveReport = computed(
  () =>
    report.value?.acceptance_mode === 'wave' ||
    report.value?.label_config?.kind === 'atr_barrier' ||
    (report.value?.label_version ?? '').startsWith('atr-'),
);

const reportLabelSummary = computed(() =>
  report.value
    ? formatLabelSummary(
        report.value.label_config,
        report.value.label_version,
        report.value.acceptance_mode,
      )
    : '',
);

const displayedTiers = computed<TierValue[]>(() => {
  const m = report.value?.metrics;
  if (!m) return [...TIERS];
  const present = TIERS.filter(
    (t) => Boolean(m.B?.[String(t)] || m.S?.[String(t)]) || t === store.threshold,
  );
  return present.length > 0 ? present : [...TIERS];
});

function getTierMetric(
  model: ModelInfo | null,
  side: 'B' | 'S',
  tier: TierValue,
): TierMetric | null {
  if (!model) return null;
  const source =
    model.version === inspectedModel.value?.version
      ? report.value?.metrics
      : metrics.value[model.version];
  return source?.[side]?.[String(tier)] ?? null;
}

function getTierStatusInfo(
  metric: TierMetric | null,
  tier: TierValue,
): {
  label: string;
  tone: 'ok' | 'gold' | 'danger' | 'dim';
  reason: string;
} {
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

function anyDirectionPassedAtThreshold(model: ModelInfo | null, tier: number): boolean {
  const t = tier as TierValue;
  const b = getTierMetric(model, 'B', t);
  const s = getTierMetric(model, 'S', t);
  return Boolean(b?.passed || s?.passed);
}

const showEmptySide = ref(false);

const sideHasAnySample = (side: 'B' | 'S'): boolean => {
  const m = report.value?.metrics;
  if (!m) return true;
  return TIERS.some((t) => {
    const row = m[side]?.[String(t)];
    return Boolean(row && (row.total > 0 || (row.rolling_total ?? 0) > 0 || row.passed));
  });
};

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

function tierOptionLabel(model: ModelInfo | null, tier: TierValue): string {
  if (!model) return `${tier}%`;
  const bPass = Boolean(getTierMetric(model, 'B', tier)?.passed);
  const sPass = Boolean(getTierMetric(model, 'S', tier)?.passed);
  if (bPass && sPass) return `${tier}%（B/S 通过）`;
  if (bPass) return `${tier}%（B 通过）`;
  if (sPass) return `${tier}%（S 通过）`;
  return `${tier}%`;
}

function modelConfigMeta(rep: ModelReport | null): {
  windows: string;
  czsc: string;
  featureCount: number;
  features: string[];
  paramsText: string;
} | null {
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

const inspectedConfigMeta = computed(() => modelConfigMeta(report.value));

function modelPassedTiersSummary(model: ModelInfo): string {
  const src = metrics.value[model.version];
  if (!src) return '';
  const passed = TIERS.filter((t) => src.B?.[String(t)]?.passed || src.S?.[String(t)]?.passed);
  return passed.length > 0 ? `通过档位 ${passed.map((t) => `${t}%`).join('/')}` : '';
}

function formatVersionSummary(model: ModelInfo): string {
  const t = store.threshold;
  const b = metrics.value[model.version]?.B?.[String(t)];
  const s = metrics.value[model.version]?.S?.[String(t)];
  const fmtSide = (name: string, m?: TierMetric) => {
    if (!m) return `${name} —`;
    if (m.passed) return `${name} 通过(${m.hits}/${m.total})`;
    const minAlerts = m.min_alerts ?? 30;
    if (m.total < minAlerts) return `${name} ${m.total}次`;
    return `${name} 未达(${m.hits}/${m.total})`;
  };
  const extra = modelPassedTiersSummary(model);
  return `${fmtSide('B', b)} · ${fmtSide('S', s)}${extra ? ` · ${extra}` : ''}`;
}

const nextEvalText = computed(() => {
  const base = Math.max(store.latestQuoteAt, store.nowTickMs);
  return formatBeijingTime(nextQuarterHourMs(base), 'HH:mm');
});

async function handleStartTrain() {
  if (!currentSymbol.value || !store.selectedStrategy) return;
  const built = validateAndBuildTrainOptions(optionsForm, strategyMeta.value);
  if (!built.ok) {
    store.setFeedback(built.error, 'warning');
    optionsOpen.value = true;
    return;
  }
  await store.startTrain(
    currentSymbol.value,
    store.selectedStrategy,
    optionsForm.searchMode === 'fixed' ? Math.max(1, store.trainTrials || 1) : store.trainTrials,
    store.trainThreads,
    built.options,
  );
}

async function handleThresholdChange(e: Event) {
  const value = Number((e.target as HTMLSelectElement).value);
  await store.setThreshold(value);
}

function triggerImportClick() {
  fileInputRef.value?.click();
}

async function handleStrategyFileSelected(e: Event) {
  const input = e.target as HTMLInputElement;
  const file = input.files?.[0];
  if (!file) return;
  try {
    const source = await file.text();
    const baseName = file.name.replace(/\.py$/i, '');
    if (
      store.strategies.includes(baseName) &&
      !store.builtinStrategies.includes(baseName)
    ) {
      pendingStrategyOverwrite.value = { name: baseName, source, filename: file.name };
      return;
    }
    await applyImportedStrategy(source, file.name);
  } finally {
    input.value = '';
  }
}

async function applyImportedStrategy(
  source: string,
  filename: string,
  overwrite = false,
): Promise<void> {
  const ok = await store.importStrategy(source, filename, overwrite);
  if (ok) {
    store.selectedStrategy = filename.replace(/\.py$/i, '');
  }
}

async function confirmStrategyOverwrite(): Promise<void> {
  const pending = pendingStrategyOverwrite.value;
  pendingStrategyOverwrite.value = null;
  if (pending) {
    await applyImportedStrategy(pending.source, pending.filename, true);
  }
}

function deleteModelDisabledReason(model: ModelInfo): string {
  if (model.active) return '当前正在盯盘的版本不可删除，请先停用盯盘';
  if (model.pending) return '待接管的版本不可删除，请先取消待接管';
  if (!model.deletable) return '该版本存在历史激活或信号记录，不可删除';
  return '删除该模型版本及其磁盘文件，操作不可撤销';
}

async function handleDeleteModel(model: ModelInfo): Promise<void> {
  const wasInspected = inspectedVersion.value === model.version;
  const list = modelsForSymbol.value;
  const index = list.findIndex((item) => item.version === model.version);
  const remaining = list.filter((item) => item.version !== model.version);
  const ok = await store.deleteModel(model.symbol, model.version);
  if (!ok || !wasInspected) return;
  const next = remaining[Math.min(Math.max(index, 0), remaining.length - 1)];
  inspectedVersion.value = next?.version ?? '';
}

function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

async function refreshModelTransferInfo(): Promise<void> {
  try {
    const info = await ipcRequest('model_transfer_info', {});
    modelTransferInfo.value = info;
    const files = info.importFiles;
    if (!files.some((file) => file.path === selectedImportPath.value)) {
      selectedImportPath.value = files[0]?.path ?? '';
    }
  } catch (err) {
    store.setFeedback(formatIpcError(err), 'error');
  }
}

async function handleModelImportPanel(show: boolean): Promise<void> {
  importPanelOpen.value = show;
  if (show) {
    allowModelOverwrite.value = false;
    pickedModelPath.value = '';
    await refreshModelTransferInfo();
  }
}

function basenameOfPath(path: string): string {
  const parts = path.split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

async function handlePickModelPackage(): Promise<void> {
  if (pickingModel.value) return;
  pickingModel.value = true;
  try {
    const path = await pickModelPackage();
    if (!path) return;
    if (!path.toLowerCase().endsWith('.zip')) {
      store.setFeedback('请选择 .btcmodel.zip 或 .zip 模型包文件', 'warning');
      return;
    }
    pickedModelPath.value = path;
  } catch (err) {
    store.setFeedback(formatIpcError(err), 'error');
  } finally {
    pickingModel.value = false;
  }
}

function clearPickedModelPath(): void {
  pickedModelPath.value = '';
}

async function handleExportModel(model: ModelInfo): Promise<void> {
  const result = await store.exportModel(model.symbol, model.version);
  if (result) lastExport.value = result;
}

async function handleImportModel(): Promise<void> {
  const targetPath = pickedModelPath.value || selectedImportPath.value;
  if (!targetPath) {
    store.setFeedback('请先选择本地 .zip 模型包文件', 'warning');
    return;
  }
  const result = await store.importModel(targetPath, allowModelOverwrite.value);
  if (!result) return;
  importWarnings.value = result.warnings;
  inspectedVersion.value = result.version;
  importPanelOpen.value = false;
  allowModelOverwrite.value = false;
  pickedModelPath.value = '';
  await nextTick();
  inspectedVersion.value = result.version;
  await refreshModelTransferInfo();
}

async function handleDeactivateActive(symbol: string): Promise<void> {
  if (pendingModel.value) {
    const cleared = await store.deactivateModel(symbol);
    if (!cleared) return;
  }
  await store.deactivateModel(symbol);
}

function onCancelTrainShow(show: boolean): void {
  if (show) cancelDiscardCheckpoint.value = false;
}

async function handleCancelTrain(): Promise<void> {
  if (!currentSymbol.value) return;
  const discard = cancelDiscardCheckpoint.value;
  cancelDiscardCheckpoint.value = false;
  await store.cancelTrain(currentSymbol.value, discard);
}
</script>

<template>
  <div class="split-page training-page">
    <!-- Left Sidebar: Contracts + Model Versions -->
    <aside class="split-aside train-aside" aria-label="合约与模型版本导航">
      <div class="aside-pane contracts-pane">
        <div class="aside-pane-head">
          <span>合约列表</span>
          <span class="mono">{{ symbolOptions.length }}</span>
        </div>
        <div class="aside-pane-scroll">
          <button
            v-for="sym in symbolOptions"
            :key="sym"
            type="button"
            class="aside-row-btn"
            :class="{ active: sym === currentSymbol }"
            @click="currentSymbol = sym"
          >
            <CoinBadge :symbol="sym" :size="16" />
            <span class="aside-row-meta mono" :class="getSymbolAsideBadge(sym).tone">
              {{ getSymbolAsideBadge(sym).text }}
            </span>
          </button>
          <div v-if="symbolOptions.length === 0" class="aside-empty dim">暂无合约</div>
        </div>
      </div>

      <div class="aside-pane versions-pane">
        <div class="aside-pane-head">
          <span>模型版本</span>
          <span class="mono">{{ modelsForSymbol.length }}</span>
        </div>
        <div class="aside-pane-scroll">
          <button
            v-for="m in modelsForSymbol"
            :key="m.version"
            type="button"
            class="version-item"
            :class="{ active: inspectedModel?.version === m.version }"
            @click="inspectedVersion = m.version"
          >
            <div class="version-top">
              <b class="mono version-name" :title="m.version">{{ m.version }}</b>
              <span v-if="m.active" class="status-tag ok version-badge">已启用</span>
              <span v-else-if="m.pending" class="status-tag gold version-badge">待接管</span>
              <span v-else class="status-tag sky version-badge">待审核</span>
            </div>
            <div class="version-sub dim mono">
              <span class="version-strategy">
                {{ m.strategy }}
                <span v-if="m.version.startsWith('eval_')" class="status-tag dim" style="margin-left: 3px; padding: 0 4px; font-size: 9.5px">研究</span>
              </span>
              <span class="version-time">{{ formatBeijingTime(m.created, 'MM/DD HH:mm') }}</span>
            </div>
            <div v-if="metrics[m.version]" class="version-metric dim mono">
              {{ store.threshold }}%: {{ formatVersionSummary(m) }}
            </div>
          </button>
          <div v-if="modelsForSymbol.length === 0" class="aside-empty dim">
            {{ currentSymbol ? '暂无训练版本' : '请先选择合约' }}
          </div>
        </div>
      </div>
    </aside>

    <!-- Right Workspace: Command Bar + Sealed Acceptance + Rolling Report -->
    <div class="split-main">
      <!-- 1. Compact Single-Row Training Command Bar -->
      <section class="flat-section train-cmd-section">
        <div class="train-cmd-row">
          <div class="actions-row train-cmd-left">
            <CoinBadge v-if="currentSymbol" :symbol="currentSymbol" :size="18" />

            <label class="field-inline">
              <span class="sub">策略</span>
              <select v-model="store.selectedStrategy" class="ui-select" aria-label="策略插件">
                <option v-if="store.strategies.length === 0" value="">暂无策略</option>
                <option v-for="st in store.strategies" :key="st" :value="st">{{ st }}</option>
              </select>
            </label>

            <div class="field-inline">
              <span class="sub">历史</span>
              <TrainingHistory v-model="store.trainHistoryDays" @update:model-value="store.saveTrainPrefs" />
            </div>

            <label
              class="field-inline"
              :title="
                optionsForm.searchMode === 'fixed'
                  ? '已在「训练选项 → 精确复现」中关闭搜索（0 次试验）'
                  : '自动化搜索最大试验上限；收敛后自动早停'
              "
            >
              <span class="sub">试验上限</span>
              <n-input-number
                v-model:value="store.trainTrials"
                size="small"
                :min="1"
                :max="500"
                :step="5"
                :disabled="optionsForm.searchMode === 'fixed'"
                style="width: 78px"
                @update:value="store.saveTrainPrefs"
              />
            </label>

            <label class="field-inline">
              <span class="sub">线程</span>
              <n-input-number
                v-model:value="store.trainThreads"
                size="small"
                :min="1"
                :max="32"
                :step="1"
                style="width: 72px"
                @update:value="store.saveTrainPrefs"
              />
            </label>

            <button
              type="button"
              class="ui-btn"
              :class="{ active: optionsOpen }"
              title="配置标签/退出条件与特征白名单或自动消融"
              @click="optionsOpen = !optionsOpen"
            >
              <SlidersHorizontal :size="12" aria-hidden="true" />
              <span>训练选项</span>
              <ChevronUp v-if="optionsOpen" :size="12" aria-hidden="true" />
              <ChevronDown v-else :size="12" aria-hidden="true" />
            </button>

            <n-popover trigger="hover" placement="bottom-start" :style="{ maxWidth: '340px' }">
              <template #trigger>
                <button type="button" class="help-icon-btn" aria-label="训练规则说明">
                  <HelpCircle :size="13" aria-hidden="true" />
                </button>
              </template>
              <div class="popover-note">
                <b>FreqAI · CPU · 盯盘优先</b>
                <p>
                  默认近 3 年，可自定至少 820 天。历史范围包含训练、滚动验证和封存。断点续训沿用原区间。基线策略会比较加入 CZSC 前后的表现。每折验证 90 天，最近 365 天封存验收。训练进度会独立保存到对应版本的断点库与检查点，退出或中断后支持断点续训。策略提供入场候选、特征与趋势，训练按策略声明使用 24 小时方向或 72 小时 ATR 波段标签，不执行策略文件中的出场规则。退出净收益与杠杆风险仍在独立研究回放中验证。导入的 Python 文件会以当前用户身份执行，请只导入可信策略。
                </p>
              </div>
            </n-popover>
          </div>

          <div class="actions-row train-cmd-right">
            <button
              type="button"
              class="ui-btn"
              title="创建研究、授权外部 Agent、查看实验与人工发起冻结验收"
              @click="researchOpen = true"
            >
              <FlaskConical :size="12" aria-hidden="true" />
              <span>研究工作台</span>
            </button>
            <input
              ref="fileInputRef"
              type="file"
              accept=".py"
              style="display: none"
              @change="handleStrategyFileSelected"
            />
            <n-popconfirm
              trigger="manual"
              :show="pendingStrategyOverwrite !== null"
              positive-text="覆盖更新"
              negative-text="取消"
              @positive-click="confirmStrategyOverwrite"
              @negative-click="pendingStrategyOverwrite = null"
              @update:show="(show: boolean) => { if (!show) pendingStrategyOverwrite = null; }"
            >
              <template #trigger>
                <button
                  type="button"
                  class="ui-btn"
                  :disabled="store.isBusy('import_strategy', true)"
                  @click="triggerImportClick"
                >
                  <Upload :size="12" aria-hidden="true" />
                  <span>导入策略</span>
                </button>
              </template>
              <span v-if="pendingStrategyOverwrite">
                同名自定义策略 {{ pendingStrategyOverwrite.name }}
                已存在。覆盖前会重新校验，验证失败不会修改原文件，确认覆盖更新？
              </span>
            </n-popconfirm>

            <n-popover
              trigger="click"
              placement="bottom-end"
              :show="importPanelOpen"
              :style="{ maxWidth: '500px' }"
              @update:show="handleModelImportPanel"
            >
              <template #trigger>
                <button
                  type="button"
                  class="ui-btn"
                  :disabled="store.isBusy('import_model') || store.isBusy('export_model', true)"
                >
                  <Upload :size="12" aria-hidden="true" />
                  <span>导入模型包</span>
                </button>
              </template>
              <div class="model-import-panel">
                <div class="line-between">
                  <b>导入模型包</b>
                  <button
                    type="button"
                    class="ui-link dim"
                    @click="importPanelOpen = false"
                  >
                    关闭
                  </button>
                </div>
                <p class="model-trust-note">
                  模型包内策略快照是 Python 代码，只应导入可信来源。
                </p>
                <p class="sub">
                  仅支持新版 CPU 可移植模型包（<span class="mono">.btcmodel.zip</span>）。导入与启用前会验证特征处理和预测概率，旧模型需重新训练。
                </p>
                <div class="model-local-picker">
                  <button
                    type="button"
                    class="ui-btn"
                    :disabled="store.isBusy('import_model') || pickingModel"
                    @click="handlePickModelPackage"
                  >
                    <Upload :size="12" aria-hidden="true" />
                    <span>
                      {{
                        pickingModel
                          ? '打开中…'
                          : pickedModelPath
                            ? '重新选择文件'
                            : '选择模型包 (.zip)'
                      }}
                    </span>
                  </button>
                  <template v-if="pickedModelPath">
                    <span class="model-local-name mono" :title="pickedModelPath">
                      {{ basenameOfPath(pickedModelPath) }}
                    </span>
                    <button
                      type="button"
                      class="ui-link dim"
                      @click="clearPickedModelPath"
                    >
                      清除
                    </button>
                  </template>
                </div>
                <code v-if="pickedModelPath" class="model-path">{{ pickedModelPath }}</code>
                <details class="model-dir-fallback">
                  <summary class="sub">或从默认导入目录选择</summary>
                  <div class="model-dir-body">
                    <code class="model-path">{{ modelTransferInfo?.importsDir || '正在读取导入目录…' }}</code>
                    <div class="actions-row" style="justify-content: space-between">
                      <button
                        type="button"
                        class="ui-link"
                        @click="refreshModelTransferInfo"
                      >
                        <RotateCcw :size="11" aria-hidden="true" />
                        刷新文件列表
                      </button>
                      <span class="sub mono">{{ modelTransferInfo?.importFiles.length ?? 0 }} 个文件</span>
                    </div>
                    <select
                      v-model="selectedImportPath"
                      class="ui-select model-path-select"
                      aria-label="选择模型包文件"
                      @change="pickedModelPath = ''"
                    >
                      <option v-if="!modelTransferInfo?.importFiles.length" value="">
                        导入目录中暂无 .zip 模型包
                      </option>
                      <option
                        v-for="file in modelTransferInfo?.importFiles ?? []"
                        :key="file.path"
                        :value="file.path"
                      >
                        {{ file.filename }} ({{ formatFileSize(file.size) }})
                      </option>
                    </select>
                  </div>
                </details>
                <label class="model-overwrite-check">
                  <input v-model="allowModelOverwrite" type="checkbox" />
                  <span>
                    允许覆盖同版本（仅可删除的空闲版本允许覆盖；active、pending
                    或存在历史激活/信号引用时请先手动处理）
                  </span>
                </label>
                <p class="sub model-note">
                  导入后不会自动激活模型，仍需自行同步对应合约的 15m 历史数据才能回放和实时计算。
                  <br />
                  默认导出目录：
                  <span class="mono">{{ modelTransferInfo?.exportsDir || '加载中…' }}</span>
                </p>
                <div class="actions-row" style="justify-content: flex-end">
                  <button
                    type="button"
                    class="ui-btn strong"
                    :disabled="
                      store.isBusy('import_model') ||
                      (!pickedModelPath && !selectedImportPath)
                    "
                    @click="handleImportModel"
                  >
                    <Upload :size="12" aria-hidden="true" />
                    <span>{{ store.isBusy('import_model') ? '导入中…' : '导入所选模型包' }}</span>
                  </button>
                </div>
              </div>
            </n-popover>

            <template
              v-if="
                (trainingJobState === 'running' || trainingJobState === 'paused') &&
                currentSymbol
              "
            >
              <button
                v-if="trainingJobState === 'running'"
                type="button"
                class="ui-btn"
                :disabled="
                  store.isBusy(`pause_train:${currentSymbol}`) ||
                  store.isBusy(`cancel_train:${currentSymbol}`)
                "
                @click="store.pauseTrain(currentSymbol)"
              >
                <Pause :size="12" aria-hidden="true" />
                <span>暂停训练</span>
              </button>
              <button
                v-else
                type="button"
                class="ui-btn strong"
                :disabled="
                  store.isBusy(`resume_train:${currentSymbol}`) ||
                  store.isBusy(`cancel_train:${currentSymbol}`)
                "
                @click="store.resumeTrain(currentSymbol)"
              >
                <Play :size="12" aria-hidden="true" />
                <span>继续训练</span>
              </button>
              <n-popconfirm
                positive-text="确认停止"
                negative-text="取消"
                @positive-click="handleCancelTrain"
                @update:show="onCancelTrainShow"
              >
                <template #trigger>
                  <button
                    type="button"
                    class="ui-btn subtle-danger"
                    :disabled="
                      store.isBusy(`pause_train:${currentSymbol}`) ||
                      store.isBusy(`resume_train:${currentSymbol}`) ||
                      store.isBusy(`cancel_train:${currentSymbol}`)
                    "
                  >
                    <Square :size="12" aria-hidden="true" />
                    <span>停止训练</span>
                  </button>
                </template>
                <div class="cancel-train-confirm">
                  <p>确认停止 {{ currentSymbol }} 当前的训练任务？</p>
                  <label class="check-row">
                    <input v-model="cancelDiscardCheckpoint" type="checkbox" />
                    <span>同时放弃未完成断点（会清理未完成版本目录，无法续训）</span>
                  </label>
                  <p class="sub">
                    不勾选时仅停止训练并保留断点，之后可点击「断点续训」继续。
                  </p>
                </div>
              </n-popconfirm>
            </template>
            <template v-else-if="isResumableJob && currentSymbol">
              <button
                type="button"
                class="ui-btn"
                :disabled="
                  store.isBusy(`discard_train:${currentSymbol}`) ||
                  store.isBusy(`resume_train:${currentSymbol}`)
                "
                title="删除未完成的断点目录并清空续训状态"
                @click="store.discardTrain(currentSymbol)"
              >
                <Trash2 :size="12" aria-hidden="true" />
                <span>放弃断点</span>
              </button>
              <button
                type="button"
                class="ui-btn strong"
                :disabled="
                  !hasLocalData ||
                  store.isBusy(`resume_train:${currentSymbol}`) ||
                  store.isBusy(`discard_train:${currentSymbol}`)
                "
                @click="store.resumeTrain(currentSymbol, store.trainThreads)"
              >
                <Play :size="12" aria-hidden="true" />
                <span>断点续训</span>
              </button>
            </template>
            <button
              v-else
              type="button"
              class="ui-btn strong"
              :disabled="
                !currentSymbol ||
                !store.selectedStrategy ||
                !hasLocalData ||
                store.isBusy(`train:${currentSymbol}`)
              "
              @click="handleStartTrain"
            >
              <RotateCcw v-if="trainingJobState === 'error'" :size="12" aria-hidden="true" />
              <Play v-else :size="12" aria-hidden="true" />
              <span>{{ trainingJobState === 'error' ? '重新训练' : '启动训练' }}</span>
            </button>
          </div>
        </div>

        <div v-if="hasLocalData && !isResumableJob && symbolData?.end" class="sub" style="margin-top: 7px">
          新训练预计范围 · {{ historyPreview(symbolData, store.trainHistoryDays) }} · {{ optionsSummaryText }}
        </div>
        <TrainingOptionsPanel
          v-if="optionsOpen"
          :form="optionsForm"
          :meta="strategyMeta"
          :loading="strategyMetaLoading"
          :error="strategyMetaError"
        />
        <div v-if="currentSymbol && !hasLocalData" class="warn-strip">
          <span class="gold actions-row" style="gap: 6px">
            <AlertTriangle :size="13" aria-hidden="true" />
            <span>{{ currentSymbol }} 尚未同步本地历史 K 线，无法启动训练。</span>
          </span>
          <button type="button" class="ui-link" @click="store.jumpToManageData(currentSymbol)">
            前往数据管理下载
            <ArrowRight :size="12" aria-hidden="true" />
          </button>
        </div>
        <div v-else-if="symbolData && symbolData.gaps > 0" class="warn-strip">
          <span class="gold">
            {{ currentSymbol }} 全部历史缺少 {{ symbolData.gaps }} 根 K 线。仅当所选区间内有缺口时需补齐。
          </span>
        </div>
        <div
          v-else-if="symbolData?.end && store.nowTickMs - symbolData.end > 1800000"
          class="warn-strip gold"
        >
          最近一次收盘数据已过期，请先补齐历史再训练。
        </div>
        <div
          v-if="activeModel && store.nowTickMs - activeModel.created > 90 * 86400000"
          class="warn-strip gold"
        >
          已启用模型训练于 90 天前，可手动重新训练并比较报告。当前版本继续盯盘。
        </div>
        <div v-if="lastExport" class="warn-strip">
          <span class="mono actions-row" style="gap: 6px; align-items: flex-start">
            <Download :size="13" aria-hidden="true" />
            <span>最近导出：{{ lastExport.path }}</span>
          </span>
          <button type="button" class="ui-link dim" @click="lastExport = null">关闭</button>
        </div>
        <div v-if="importWarnings.length > 0" class="warn-strip gold">
          <span class="actions-row" style="gap: 6px; align-items: flex-start">
            <AlertTriangle :size="13" aria-hidden="true" />
            <span>
              <b>模型兼容性警告：</b>
              <span class="sub block-note">
                <span v-for="(warning, idx) in importWarnings" :key="idx">
                  {{ idx > 0 ? '；' : '' }}{{ warning }}
                </span>
              </span>
            </span>
          </span>
          <button type="button" class="ui-link dim" @click="importWarnings = []">关闭</button>
        </div>

        <div v-if="trainingJobEntry && trainingJobState !== 'idle'" class="job-strip">
          <div class="line-between">
            <span class="mono actions-row" style="gap: 8px">
              <span
                class="status-tag"
                :class="
                  trainingJobState === 'running' || trainingJobState === 'interrupted'
                    ? 'gold'
                    : trainingJobState === 'paused'
                      ? 'sky'
                      : trainingJobState === 'error'
                        ? 'danger'
                        : 'ok'
                "
              >
                {{
                  trainingJobState === 'running'
                    ? '训练中'
                    : trainingJobState === 'paused'
                      ? '已暂停'
                      : trainingJobState === 'interrupted'
                        ? '可续训'
                        : trainingJobState === 'error'
                          ? '训练异常'
                          : '训练完成'
                }}
              </span>
              <span>
                {{
                  Math.round(clampProgress(trainingJobEntry.job.progress, trainingJobState === 'done'))
                }}%
              </span>
              <span
                v-if="trainingJobEntry.job.strategy && trainingJobEntry.job.trials"
                class="sub"
              >
                {{ trainingJobEntry.job.strategy }} · {{ trainingJobEntry.job.trials }} 试验
                <template v-if="trainingJobEntry.job.history_days">
                  · {{ trainingJobEntry.job.history_days === 'full' ? '全部历史' : '近 ' + trainingJobEntry.job.history_days + ' 天' }}
                </template>
              </span>
              <span
                v-if="trainingJobEntry.job.message"
                class="sub"
                :class="{ danger: trainingJobState === 'error' }"
              >
                {{ trainingJobEntry.job.message }}
              </span>
            </span>
            <span class="progress-track" style="width: 140px">
              <i
                class="progress-fill"
                :style="{
                  width: `${clampProgress(trainingJobEntry.job.progress, trainingJobState === 'done')}%`,
                }"
              />
            </span>
          </div>
        </div>

        <div v-if="otherActiveJobs.length > 0" class="other-jobs sub">
          其他后台训练：
          <span v-for="(item, idx) in otherActiveJobs" :key="item.key" class="mono">
            {{ idx > 0 ? ' · ' : '' }}{{ item.key }} ({{
              item.state === 'paused' ? '已暂停' : '运行中'
            }}
            {{ Math.round(clampProgress(item.job.progress, item.state === 'done')) }}%)
          </span>
        </div>
      </section>

      <!-- 2. Sealed Validation Table -->
      <section class="flat-section">
        <div v-if="metricsError || reportError" class="danger-line">
          <span>{{ metricsError || reportError }}</span>
          <button type="button" class="ui-link" @click="retry++">重试</button>
        </div>

        <div v-else-if="modelsForSymbol.length === 0" class="empty-inline">
          <b>暂无已训练模型版本</b>
          <p class="sub sub-para">
            {{
              currentSymbol
                ? `合约 ${currentSymbol} 尚无训练完成的模型与封存验证报告。完成历史数据同步后，选择策略并点击「启动训练」。`
                : '请先添加或选择一个合约。'
            }}
          </p>
        </div>

        <div v-else-if="inspectedModel && !report" class="sub">正在读取验证报告…</div>

        <template v-else-if="inspectedModel && report">
          <div class="flat-sec-head">
            <div class="flat-sec-title-group">
              <ShieldCheck :size="15" class="gold" aria-hidden="true" />
              <h2 class="flat-sec-title mono">
                封存测试验收 · {{ inspectedModel.symbol }} · {{ inspectedModel.version }}
              </h2>
              <span v-if="inspectedModel.active" class="status-tag ok">当前盯盘</span>
              <span v-else-if="inspectedModel.pending" class="status-tag gold mono">
                将在 {{ nextEvalText }} 接管
              </span>
              <span v-else class="status-tag sky">待审核</span>
              <span v-if="report.data_range?.start && report.data_range.end" class="sub mono">
                UTC {{ report.data_range.start.slice(0, 10) }} 至 {{ report.data_range.end.slice(0, 10) }}
              </span>
              <span v-if="isWaveReport || report.label_config" class="status-tag gold mono">
                {{ reportLabelSummary }}
              </span>

              <n-popover trigger="hover" placement="bottom-start" :style="{ maxWidth: '380px' }">
                <template #trigger>
                  <button type="button" class="help-icon-btn" aria-label="验收标准说明">
                    <HelpCircle :size="13" aria-hidden="true" />
                  </button>
                </template>
                <div class="popover-note">
                  <b>封存测试验收标准</b>
                  <p v-if="isWaveReport">
                    低频波段联合验收（扣双边 0.10% 手续费）：多折滚动样本外累计 ≥ 30 次且净期望为正（PF ≥ 1.02），同时最近 1 年封存集 ≥ 8 次、命中率 ≥ 对应档位且净期望为正（PF ≥ 1.05）。
                  </p>
                  <p v-else>
                    标准验收：每个合约、方向与档位在最近 1 年封存集至少需要 30 次样本外提醒，实际命中率达到对应档位目标，且 95% Wilson 置信区间下限至少 50%。未达标方向仅显示行情与趋势，不触发 B/S 提醒。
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
                    {{ tierOptionLabel(inspectedModel, tier) }}
                  </option>
                </select>
              </label>

              <n-popconfirm
                v-if="!inspectedModel.active && !inspectedModel.pending"
                positive-text="确认下次收盘启用"
                negative-text="取消"
                @positive-click="store.activateModel(inspectedModel.symbol, inspectedModel.version)"
              >
                <template #trigger>
                  <button
                    type="button"
                    class="ui-btn strong"
                    :disabled="
                      store.isBusy(`activate:${inspectedModel.symbol}:${inspectedModel.version}`) ||
                      !anyDirectionPassedAtThreshold(inspectedModel, store.threshold)
                    "
                    :title="
                      anyDirectionPassedAtThreshold(inspectedModel, store.threshold)
                        ? '确认后将在下一根 15 分钟 K 线收盘接管'
                        : `该版本在 ${store.threshold}% 档位没有通过验收的方向，无法启用`
                    "
                  >
                    启用版本
                  </button>
                </template>
                <span>
                  确认启用 {{ inspectedModel.symbol }} {{ inspectedModel.version }}？将在下一根 15
                  分钟 K 线收盘（{{ nextEvalText }}）接管盯盘。
                </span>
              </n-popconfirm>

              <n-popconfirm
                v-if="inspectedModel.pending"
                positive-text="确认取消待接管"
                negative-text="保留"
                @positive-click="store.deactivateModel(inspectedModel.symbol)"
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
                <span>
                  确认取消 {{ inspectedModel.symbol }} {{ inspectedModel.version }}
                  的待接管安排？当前正在盯盘的版本不受影响。
                </span>
              </n-popconfirm>

              <n-popconfirm
                v-if="inspectedModel.active"
                positive-text="确认停用盯盘"
                negative-text="取消"
                @positive-click="handleDeactivateActive(inspectedModel.symbol)"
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
                <span>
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
                @click="handleExportModel(inspectedModel)"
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
                @positive-click="handleDeleteModel(inspectedModel)"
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
                <span>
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
                    <th>验收状态</th>
                  </tr>
                </thead>
                <tbody>
                  <template v-for="tier in displayedTiers" :key="tier">
                    <tr
                      v-for="(side, idx) in activeSides"
                      :key="`${tier}-${side}`"
                      :class="{ chosen: tier === store.threshold }"
                    >
                      <td v-if="idx === 0" :rowspan="activeSides.length" style="vertical-align: middle">
                        <b>{{ tier }}%</b>
                        <span
                          v-if="tier === store.threshold"
                          class="status-tag gold"
                          style="margin-left: 6px"
                        >
                          当前
                        </span>
                      </td>
                      <td :class="side === 'B' ? 'gain' : 'loss'" style="text-align: right">
                        <b>{{ side === 'B' ? 'B 转涨' : 'S 转跌' }}</b>
                      </td>
                      <template v-if="getTierMetric(inspectedModel, side, tier)">
                        <td
                          :title="
                            getTierMetric(inspectedModel, side, tier)!.rolling_total != null
                              ? `滚动 OOS: ${getTierMetric(inspectedModel, side, tier)!.rolling_hits}/${getTierMetric(inspectedModel, side, tier)!.rolling_total} (${formatRatePercent(getTierMetric(inspectedModel, side, tier)!.rolling_rate)}), 均收 ${formatSignedPercent(getTierMetric(inspectedModel, side, tier)!.rolling_avg_return)}`
                              : undefined
                          "
                        >
                          {{ getTierMetric(inspectedModel, side, tier)!.hits }} /
                          {{ getTierMetric(inspectedModel, side, tier)!.total }}
                        </td>
                        <td>
                          {{
                            getTierMetric(inspectedModel, side, tier)!.total
                              ? formatRatePercent(getTierMetric(inspectedModel, side, tier)!.rate)
                              : '—'
                          }}
                        </td>
                        <td
                          v-if="
                            !getTierMetric(inspectedModel, side, tier)!.total ||
                            getTierMetric(inspectedModel, side, tier)!.avg_return == null
                          "
                          class="dim"
                        >
                          —
                        </td>
                        <td
                          v-else
                          :class="
                            (getTierMetric(inspectedModel, side, tier)!.avg_return ?? 0) >= 0
                              ? 'gain'
                              : 'loss'
                          "
                        >
                          {{
                            formatSignedPercent(
                              getTierMetric(inspectedModel, side, tier)!.avg_return,
                            )
                          }}
                          /
                          {{
                            formatSignedPercent(
                              getTierMetric(inspectedModel, side, tier)!.total_return,
                              1,
                            )
                          }}
                        </td>
                        <td
                          v-if="
                            !getTierMetric(inspectedModel, side, tier)!.total ||
                            getTierMetric(inspectedModel, side, tier)!.avg_return == null
                          "
                          class="dim"
                        >
                          —
                        </td>
                        <td v-else>
                          {{ formatRatio(getTierMetric(inspectedModel, side, tier)!.rr) }} /
                          {{
                            formatProfitFactor(
                              getTierMetric(inspectedModel, side, tier)!.profit_factor,
                              getTierMetric(inspectedModel, side, tier)!.hits,
                              getTierMetric(inspectedModel, side, tier)!.total,
                            )
                          }}
                        </td>
                        <td
                          v-if="
                            !getTierMetric(inspectedModel, side, tier)!.total ||
                            getTierMetric(inspectedModel, side, tier)!.max_drawdown == null
                          "
                          class="dim"
                        >
                          —
                        </td>
                        <td v-else class="loss">
                          {{
                            formatSignedPercent(
                              getTierMetric(inspectedModel, side, tier)!.max_drawdown,
                              1,
                            )
                          }}
                        </td>
                        <td v-if="!getTierMetric(inspectedModel, side, tier)!.total">—</td>
                        <td v-else>
                          {{
                            formatCiRange(
                              getTierMetric(inspectedModel, side, tier)!.low,
                              getTierMetric(inspectedModel, side, tier)!.high,
                            )
                          }}
                        </td>
                        <td
                          :title="
                            getTierStatusInfo(getTierMetric(inspectedModel, side, tier), tier)
                              .reason
                          "
                        >
                          <span
                            class="status-tag"
                            :class="
                              getTierStatusInfo(getTierMetric(inspectedModel, side, tier), tier)
                                .tone
                            "
                          >
                            {{
                              getTierStatusInfo(getTierMetric(inspectedModel, side, tier), tier)
                                .label
                            }}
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
      </section>

      <!-- 3. Rolling Validation Details -->
      <section v-if="inspectedModel && report && report.details" class="flat-section">
        <div class="flat-sec-head">
          <h2 class="flat-sec-title">滚动验证与窗口对比</h2>
          <span class="sub mono">
            策略：{{ inspectedModel.strategy }} · 版本：{{ inspectedModel.version }}
          </span>
        </div>
        <RollingReport :report="report" :tier="store.threshold" />
      </section>
    </div>
    <ResearchPanel v-model:open="researchOpen" />
  </div>
</template>

<style scoped>
.train-aside {
  width: 196px;
}

.aside-pane {
  display: flex;
  flex-direction: column;
  min-height: 0;
}

.contracts-pane {
  flex: 1 1 50%;
  border-bottom: 1px solid var(--border-edge);
}

.versions-pane {
  flex: 1 1 50%;
}

.aside-pane-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 8px 12px;
  font-size: 11px;
  font-weight: 600;
  color: var(--text-muted);
  border-bottom: 1px solid var(--border-edge);
  flex: none;
}

.aside-pane-scroll {
  flex: 1 1 auto;
  overflow-y: auto;
  padding: 4px 6px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.aside-row-btn {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  width: 100%;
  padding: 6px 8px;
  border-radius: var(--radius-ui);
  color: var(--text-light);
  font-size: 12px;
  text-align: left;
}

.aside-row-btn:hover {
  background: var(--bg-row-hover);
}

.aside-row-btn.active {
  background: var(--bg-row-chosen);
  box-shadow: inset 2px 0 0 var(--cta-bg);
}

.aside-row-meta {
  font-size: 11px;
  white-space: nowrap;
}

.version-item {
  display: flex;
  flex-direction: column;
  gap: 3px;
  width: 100%;
  padding: 7px 8px;
  border-radius: var(--radius-ui);
  text-align: left;
  color: var(--text-light);
}

.version-item:hover {
  background: var(--bg-row-hover);
}

.version-item.active {
  background: var(--bg-row-chosen);
  box-shadow: inset 2px 0 0 var(--cta-bg);
}

.version-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 12px;
  min-width: 0;
}

.version-name {
  min-width: 0;
  flex: 1 1 auto;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.version-badge {
  flex-shrink: 0;
  white-space: nowrap;
}

.version-sub {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 10.5px;
  min-width: 0;
}

.version-strategy {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.version-time {
  flex-shrink: 0;
  white-space: nowrap;
}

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

.single-side-strip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 6px;
  font-size: 11.5px;
}

.version-metric {
  font-size: 10.5px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.aside-empty {
  padding: 14px 8px;
  font-size: 11.5px;
  text-align: center;
}

.train-cmd-section {
  padding-top: 12px;
  padding-bottom: 12px;
}

.train-cmd-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

.train-cmd-left {
  flex-wrap: wrap;
  gap: 10px;
}

.train-cmd-right {
  gap: 8px;
}

.disabled-tip {
  display: inline-flex;
  cursor: not-allowed;
}

.disabled-tip button {
  pointer-events: none;
}

.cancel-train-confirm {
  display: flex;
  flex-direction: column;
  gap: 8px;
  max-width: 320px;
  font-size: 12px;
}

.cancel-train-confirm p {
  margin: 0;
}

.model-import-panel {
  display: flex;
  flex-direction: column;
  gap: 10px;
  width: min(460px, 78vw);
  font-size: 12px;
}

.model-import-panel p {
  margin: 0;
}

.model-trust-note {
  padding: 7px 9px;
  border: 1px solid var(--danger-border);
  border-radius: var(--radius-ui);
  background: var(--danger-bg);
  color: var(--danger-text);
  line-height: 1.5;
}

.model-path {
  display: block;
  padding: 7px 9px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-code);
  color: var(--text-light);
  white-space: pre-wrap;
  word-break: break-all;
  font-size: 11px;
}

.model-path-select {
  width: 100%;
}

.model-local-picker {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.model-local-name {
  flex: 1 1 160px;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-size: 11px;
  color: var(--text-light);
}

.model-dir-fallback summary {
  cursor: pointer;
  user-select: none;
}

.model-dir-body {
  display: flex;
  flex-direction: column;
  gap: 7px;
  margin-top: 7px;
}

.model-overwrite-check {
  display: flex;
  align-items: flex-start;
  gap: 7px;
  color: var(--text-light);
  line-height: 1.45;
  cursor: pointer;
}

.model-overwrite-check input {
  margin: 2px 0 0;
  accent-color: var(--gold);
}

.model-note {
  line-height: 1.5;
}

.block-note {
  display: block;
  margin-top: 2px;
  line-height: 1.5;
}

.field-inline {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.warn-strip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  margin-top: 9px;
  padding-top: 8px;
  border-top: 1px solid var(--border-edge);
  font-size: 12px;
}

.job-strip {
  margin-top: 9px;
  padding-top: 8px;
  border-top: 1px solid var(--border-edge);
}

.other-jobs {
  margin-top: 7px;
  font-size: 11.5px;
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

@media (max-width: 780px) {
  .train-aside {
    width: 100%;
    max-height: 180px;
    flex-direction: row;
    border-right: 0;
    border-bottom: 1px solid var(--border-edge);
  }
  .contracts-pane {
    border-bottom: 0;
    border-right: 1px solid var(--border-edge);
  }
}
</style>
