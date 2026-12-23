<script setup lang="ts">
import { computed, nextTick, reactive, ref, shallowRef, watch } from 'vue';
import { formatIpcError, ipcRequest, pickModelPackage } from '@/api/ipc';
import ResearchPanel from '@/components/ResearchPanel.vue';
import RollingReport from '@/components/RollingReport.vue';
import TrainingCommandBar from '@/components/training/TrainingCommandBar.vue';
import TrainingSealedReport from '@/components/training/TrainingSealedReport.vue';
import TrainingSidebar from '@/components/training/TrainingSidebar.vue';
import {
  formatVersionSummary,
  getSymbolAsideBadge,
} from '@/components/training/trainingHelpers';
import type { OtherActiveJob, SidebarBadge } from '@/components/training/types';
import { useAppStore } from '@/stores/app';
import {
  createDefaultTrainingOptionsForm,
  summarizeTrainingOptions,
  syncDefaultsFromStrategyMeta,
  validateAndBuildTrainOptions,
} from '@/utils/trainingOptions';
import type {
  Metrics,
  ModelExportResult,
  ModelInfo,
  ModelReport,
  ModelTransferInfo,
  StrategyMeta,
} from '@/types/ipc';
import { findTrainingJob, formatBeijingTime, getJobState, nextQuarterHourMs } from '@/utils/format';

const store = useAppStore();

const inspectedVersion = ref<string>('');
const modelTransferInfo = ref<ModelTransferInfo | null>(null);
const importPanelOpen = ref(false);
const pickedModelPath = ref<string>('');
const pickingModel = ref(false);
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

const otherActiveJobs = computed<OtherActiveJob[]>(() => {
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

function symbolBadge(sym: string): SidebarBadge {
  return getSymbolAsideBadge(store.jobs, store.models, store.dataMap, sym);
}

function versionSummary(model: ModelInfo): string {
  return formatVersionSummary(metrics.value, store.threshold, model);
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

async function handleThresholdChange(value: number): Promise<void> {
  await store.setThreshold(value);
}

async function handleActivateModel(symbol: string, version: string): Promise<void> {
  await store.activateModel(symbol, version);
}

async function handleDeactivateModel(symbol: string): Promise<void> {
  await store.deactivateModel(symbol);
}

async function handleDeactivateActive(symbol: string): Promise<void> {
  if (pendingModel.value) {
    const cleared = await store.deactivateModel(symbol);
    if (!cleared) return;
  }
  await store.deactivateModel(symbol);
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

async function handleExportModel(model: ModelInfo): Promise<void> {
  const result = await store.exportModel(model.symbol, model.version);
  if (result) lastExport.value = result;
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

watch(importPanelOpen, async (show) => {
  if (!show) return;
  allowModelOverwrite.value = false;
  pickedModelPath.value = '';
  await refreshModelTransferInfo();
});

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
</script>

<template>
  <div class="split-page training-page">
    <TrainingSidebar
      v-model:current-symbol="currentSymbol"
      v-model:inspected-version="inspectedVersion"
      :symbols="symbolOptions"
      :models-for-symbol="modelsForSymbol"
      :threshold="store.threshold"
      :metrics="metrics"
      :symbol-badge="symbolBadge"
      :version-summary="versionSummary"
    />

    <div class="split-main">
      <TrainingCommandBar
        v-model:options-open="optionsOpen"
        v-model:research-open="researchOpen"
        v-model:import-panel-open="importPanelOpen"
        v-model:picked-model-path="pickedModelPath"
        v-model:selected-import-path="selectedImportPath"
        v-model:allow-model-overwrite="allowModelOverwrite"
        v-model:import-warnings="importWarnings"
        v-model:last-export="lastExport"
        :current-symbol="currentSymbol"
        :symbol-data="symbolData"
        :has-local-data="hasLocalData"
        :active-model="activeModel"
        :training-job-entry="trainingJobEntry"
        :training-job-state="trainingJobState"
        :is-resumable-job="isResumableJob"
        :other-active-jobs="otherActiveJobs"
        :options-summary-text="optionsSummaryText"
        :options-form="optionsForm"
        :strategy-meta="strategyMeta"
        :strategy-meta-loading="strategyMetaLoading"
        :strategy-meta-error="strategyMetaError"
        :model-transfer-info="modelTransferInfo"
        :picking-model="pickingModel"
        @start-train="handleStartTrain"
        @pick-model-package="handlePickModelPackage"
        @clear-picked-model-path="clearPickedModelPath"
        @refresh-transfer-info="refreshModelTransferInfo"
        @import-model="handleImportModel"
      />

      <TrainingSealedReport
        :current-symbol="currentSymbol"
        :models-for-symbol="modelsForSymbol"
        :inspected-model="inspectedModel"
        :report="report"
        :metrics-error="metricsError"
        :report-error="reportError"
        :next-eval-text="nextEvalText"
        @retry="retry++"
        @activate-model="handleActivateModel"
        @deactivate-model="handleDeactivateModel"
        @deactivate-active="handleDeactivateActive"
        @export-model="handleExportModel"
        @delete-model="handleDeleteModel"
        @threshold-change="handleThresholdChange"
      />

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
