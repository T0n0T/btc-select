<script setup lang="ts">
import {
  AlertTriangle,
  ListChecks,
  Plus,
  RefreshCw,
  Send,
} from '@lucide/vue';
import { computed, ref, watch } from 'vue';
import {
  getExperimentReport,
  listExperiments,
  submitExperiment,
} from '@/api/research';
import { formatIpcError } from '@/api/ipc';
import { useAppStore } from '@/stores/app';
import ResearchRunDetail from '@/components/research/ResearchRunDetail.vue';
import type {
  ResearchConfig,
  ResearchRun,
  ResearchStudy,
} from '@/types/research';
import {
  DEFAULT_RUN_PAGE_SIZE,
  makeRequestId,
  parseJsonObject,
} from '@/utils/researchConfig';
import { asRecord } from '@/utils/researchNormalize';
import { normalizePageInfo, runControlState } from '@/utils/researchFormat';
import { formatBeijingTime } from '@/utils/format';

const props = defineProps<{
  study: ResearchStudy;
  pollTick?: number;
}>();

const emit = defineEmits<{
  changed: [];
}>();

const store = useAppStore();
const rootRef = ref<HTMLElement | null>(null);

const runs = ref<ResearchRun[]>([]);
const runsTotal = ref(0);
const runsPage = ref(1);
const runsLoading = ref(false);
const runsError = ref('');
const runsSeq = ref(0);
const runLimit = DEFAULT_RUN_PAGE_SIZE;

const selectedRunId = ref('');
const selectedRunSnapshot = ref<ResearchRun | null>(null);

const variantOpen = ref(false);
const variantHypothesis = ref('');
const variantConfigJson = ref('{}');
const variantBusy = ref(false);
const variantError = ref('');
const variantLoadingBaseline = ref(false);
const submitRequestId = ref('');

const runsPager = computed(() =>
  normalizePageInfo(runsTotal.value, (runsPage.value - 1) * runLimit, runLimit),
);
const selectedRun = computed<ResearchRun | null>(() => {
  if (!selectedRunId.value) return null;
  const fresh = runs.value.find((run) => run.run_id === selectedRunId.value);
  if (fresh) return fresh;
  const snapshot = selectedRunSnapshot.value;
  return snapshot && snapshot.run_id === selectedRunId.value ? snapshot : null;
});

async function loadRuns(page = runsPage.value, quiet = false): Promise<void> {
  if (!quiet) {
    runsLoading.value = true;
    runsError.value = '';
  }
  const seq = runsSeq.value + 1;
  runsSeq.value = seq;
  const safePage = Math.max(1, page);
  const offset = (safePage - 1) * runLimit;
  try {
    const data = await listExperiments(props.study.study_id, offset, runLimit);
    if (seq !== runsSeq.value) return;
    runs.value = data.items;
    runsTotal.value = data.total;
    const pager = normalizePageInfo(data.total, offset, runLimit);
    if (pager.page !== safePage && data.total > 0) {
      runsPage.value = pager.page;
      void loadRuns(pager.page, quiet);
      return;
    }
    runsPage.value = safePage;
    if (!quiet) runsError.value = '';
  } catch (err) {
    if (seq !== runsSeq.value) return;
    if (!quiet) runsError.value = formatIpcError(err);
  } finally {
    if (seq === runsSeq.value) runsLoading.value = false;
  }
}

function changeRunsPage(delta: number): void {
  const next = Math.max(1, Math.min(runsPager.value.totalPages, runsPage.value + delta));
  if (next === runsPage.value) return;
  void loadRuns(next);
}

function handleRefresh(): void {
  void loadRuns(runsPage.value);
  emit('changed');
}

function selectRun(run: ResearchRun): void {
  selectedRunId.value = run.run_id;
  selectedRunSnapshot.value = run;
}

function selectRunById(runId: string, createdAt = 0): void {
  const found = runs.value.find((run) => run.run_id === runId);
  if (found) {
    selectRun(found);
  } else {
    selectRun({
      run_id: runId,
      status: 'completed',
      progress: 100,
      message: '',
      hypothesis: '',
      config: null,
      created: createdAt,
      resumable: false,
      source: '推荐候选',
    });
  }
  rootRef.value?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

function handleRunChanged(): void {
  void loadRuns(runsPage.value, true);
  emit('changed');
}

function resetRunsState(): void {
  runsSeq.value += 1;
  runs.value = [];
  runsTotal.value = 0;
  runsPage.value = 1;
  runsLoading.value = false;
  runsError.value = '';
  selectedRunId.value = '';
  selectedRunSnapshot.value = null;
  variantOpen.value = false;
  variantError.value = '';
  variantHypothesis.value = '';
  variantConfigJson.value = '{}';
  submitRequestId.value = '';
  void loadRuns(1);
}

watch(
  () => props.study.study_id,
  () => {
    resetRunsState();
  },
  { immediate: true },
);

watch(
  () => props.pollTick,
  () => {
    void loadRuns(runsPage.value, true);
  },
);

watch([variantConfigJson, variantHypothesis], () => {
  submitRequestId.value = '';
});

async function openVariantForm(): Promise<void> {
  variantOpen.value = !variantOpen.value;
  variantError.value = '';
  if (variantOpen.value && variantConfigJson.value.trim() === '{}') {
    await fillVariantFromBaseline(true);
  }
}

async function fillVariantFromBaseline(silent = false): Promise<void> {
  if (variantLoadingBaseline.value) return;
  variantError.value = '';
  const baselineId = props.study.baseline_id;
  if (!baselineId) {
    variantError.value = '该研究尚无基线实验，无法填入基线配置';
    return;
  }
  const loaded = runs.value.find((run) => run.run_id === baselineId);
  let config: ResearchConfig | null = loaded?.config ?? null;
  if (!config) {
    variantLoadingBaseline.value = true;
    try {
      const report = await getExperimentReport(props.study.study_id, baselineId, 0, 1);
      config = report?.config ?? null;
    } catch (err) {
      if (!silent) variantError.value = formatIpcError(err);
      return;
    } finally {
      variantLoadingBaseline.value = false;
    }
  }
  if (!config) {
    if (!silent) variantError.value = '未读取到基线配置，请手动填写 JSON';
    return;
  }
  variantConfigJson.value = JSON.stringify(config, null, 2);
  submitRequestId.value = '';
}

async function handleSubmitVariant(): Promise<void> {
  if (variantBusy.value) return;
  const parsed = parseJsonObject(variantConfigJson.value);
  if (!parsed.ok) {
    variantError.value = parsed.error;
    return;
  }
  if (Object.keys(parsed.value).length === 0) {
    variantError.value = '变体配置不能为空对象，请复制基线配置后修改';
    return;
  }
  if (!submitRequestId.value) {
    submitRequestId.value = makeRequestId(`submit-${props.study.study_id}`);
  }
  variantError.value = '';
  variantBusy.value = true;
  try {
    const result = await submitExperiment({
      study_id: props.study.study_id,
      config: parsed.value as ResearchConfig,
      request_id: submitRequestId.value,
      hypothesis: variantHypothesis.value.trim(),
    });
    const resultObj = asRecord(result);
    const runId = typeof resultObj?.run_id === 'string' ? resultObj.run_id : '';
    store.setFeedback(runId ? `变体实验已提交：${runId}` : '变体实验已提交', 'success');
    variantHypothesis.value = '';
    submitRequestId.value = '';
    variantOpen.value = false;
    await loadRuns(1, true);
    emit('changed');
  } catch (err) {
    const text = formatIpcError(err);
    variantError.value = text;
    store.setFeedback(text, 'error');
  } finally {
    variantBusy.value = false;
  }
}

defineExpose({ selectRunById });
</script>

<template>
  <div ref="rootRef" class="runs-wrap">
    <section class="study-card">
      <div class="section-head">
        <b class="actions-row" style="gap: 6px">
          <ListChecks :size="13" aria-hidden="true" />
          基线与实验列表
        </b>
        <div class="actions-row">
          <span class="sub mono">共 {{ runsTotal }} 条</span>
          <button type="button" class="ui-btn" @click="handleRefresh">
            <RefreshCw :size="12" :class="{ spin: runsLoading }" aria-hidden="true" />
            <span>刷新列表</span>
          </button>
          <button type="button" class="ui-btn" :disabled="study.status !== 'open'" @click="openVariantForm">
            <Plus :size="12" aria-hidden="true" />
            <span>{{ variantOpen ? '收起变体提交' : '提交变体' }}</span>
          </button>
        </div>
      </div>

      <div v-if="variantOpen" class="variant-form">
        <div class="line-between">
          <b class="mini-title">桌面发起变体实验（experiment.submit）</b>
          <button
            type="button"
            class="ui-link"
            :disabled="variantLoadingBaseline"
            @click="fillVariantFromBaseline(false)"
          >
            {{ variantLoadingBaseline ? '读取中…' : '填入基线配置（从基线复制后修改）' }}
          </button>
        </div>
        <label class="form-field">
          <span class="form-label">假设说明</span>
          <input
            v-model="variantHypothesis"
            type="text"
            class="ui-input"
            placeholder="例如：限制树深后 B 方向各折概率误差更小"
          />
        </label>
        <label class="form-field">
          <span class="form-label">变体配置 JSON（只需写入改动字段，配置变化会创建新实验）</span>
          <span class="sub">可用 history_days 缩短历史区间，最少 820 天，full 表示本研究的整个快照。</span>
          <textarea
            v-model="variantConfigJson"
            class="ui-input code-area mono"
            rows="8"
            spellcheck="false"
          ></textarea>
        </label>
        <div v-if="variantError" class="inline-alert danger">
          <AlertTriangle :size="13" aria-hidden="true" />
          <span>{{ variantError }}</span>
        </div>
        <div class="actions-row">
          <button
            type="button"
            class="ui-btn strong"
            :disabled="variantBusy"
            @click="handleSubmitVariant"
          >
            <Send :size="12" aria-hidden="true" />
            <span>{{ variantBusy ? '提交中…' : '提交变体实验' }}</span>
          </button>
          <span v-if="submitRequestId" class="sub mono">请求 ID：{{ submitRequestId }}</span>
        </div>
      </div>

      <div v-if="runsError" class="inline-alert danger">
        <AlertTriangle :size="13" aria-hidden="true" />
        <span>{{ runsError }}</span>
        <button type="button" class="ui-link" @click="loadRuns(runsPage)">重试</button>
      </div>
      <div v-else-if="runsLoading && runs.length === 0" class="sub">正在读取实验列表…</div>
      <div v-else-if="runs.length === 0" class="sub empty-line">
        尚无实验记录。创建研究后引擎会登记基线实验，或点击「提交变体」发起新实验。
      </div>

      <div v-else class="run-list">
        <button
          v-for="run in runs"
          :key="run.run_id"
          type="button"
          class="run-row"
          :class="{ active: selectedRunId === run.run_id }"
          @click="selectRun(run)"
        >
          <div class="run-row-head">
            <div class="actions-row">
              <span
                class="status-tag"
                :class="runControlState(run.status, run.resumable).tone"
              >
                {{ runControlState(run.status, run.resumable).label }}
              </span>
              <b class="mono">{{ run.run_id }}</b>
              <span v-if="study.baseline_id === run.run_id" class="status-tag sky">基线</span>
              <span
                v-if="study.recommendations.some((rec) => rec.candidate_id === run.run_id)"
                class="status-tag gold"
              >
                推荐
              </span>
              <span v-if="run.resumable" class="status-tag gold">可续训</span>
            </div>
            <span class="sub mono">{{ formatBeijingTime(run.created, 'MM/DD HH:mm') }}</span>
          </div>
          <div class="run-row-body">
            <span v-if="run.hypothesis" class="run-hypothesis-text">{{ run.hypothesis }}</span>
            <span v-else class="dim sub">（无假设说明）</span>
            <span v-if="run.source" class="sub mono">{{ run.source }}</span>
          </div>
          <div v-if="runControlState(run.status, run.resumable).isActive" class="run-row-progress">
            <span class="progress-track" style="width: 120px">
              <i class="progress-fill" :style="{ width: `${run.progress}%` }" />
            </span>
            <span class="sub mono">{{ Math.round(run.progress) }}%</span>
            <span v-if="run.message" class="sub">{{ run.message }}</span>
          </div>
          <div v-else-if="run.message" class="sub run-row-message">{{ run.message }}</div>
        </button>
      </div>

      <div v-if="runsTotal > runLimit" class="pager-row">
        <span class="sub mono">
          第 {{ runsPager.page }} / {{ runsPager.totalPages }} 页 ·
          {{ runsPager.rangeStart }}–{{ runsPager.rangeEnd }} / {{ runsTotal }}
        </span>
        <div class="actions-row">
          <button
            type="button"
            class="ui-btn"
            :disabled="!runsPager.hasPrev || runsLoading"
            @click="changeRunsPage(-1)"
          >
            上一页
          </button>
          <button
            type="button"
            class="ui-btn"
            :disabled="!runsPager.hasNext || runsLoading"
            @click="changeRunsPage(1)"
          >
            下一页
          </button>
        </div>
      </div>
    </section>

    <ResearchRunDetail
      v-if="selectedRun"
      :study="study"
      :run="selectedRun"
      :poll-tick="pollTick"
      @changed="handleRunChanged"
      @close="selectedRunId = ''"
    />
  </div>
</template>

<style scoped>
.runs-wrap {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.study-card {
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  padding: 10px 12px;
  background: var(--bg-card);
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.section-head {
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

.empty-line {
  padding: 4px 0;
}

.mini-title {
  font-size: 12px;
}

.variant-form {
  padding: 7px 9px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-bar);
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.variant-form .form-field {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.form-label {
  font-size: 11px;
  color: var(--text-dim);
}

.code-area {
  width: 100%;
  min-height: 120px;
  resize: vertical;
  font-size: 11.5px;
  line-height: 1.45;
  white-space: pre;
  overflow: auto;
}

.run-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.run-row {
  display: flex;
  flex-direction: column;
  gap: 5px;
  width: 100%;
  text-align: left;
  padding: 8px 9px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-bar);
  color: var(--text-light);
}

.run-row:hover {
  background: var(--bg-row-hover);
  border-color: var(--border-ctrl);
}

.run-row.active {
  border-color: var(--accent-border);
  background: var(--bg-row-chosen);
  box-shadow: inset 2px 0 0 var(--cta-bg);
}

.run-row-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  font-size: 12px;
}

.run-row-body {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  font-size: 11.5px;
}

.run-hypothesis-text {
  color: var(--text-body);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  max-width: 100%;
  flex: 1 1 240px;
  min-width: 0;
}

.run-row-progress {
  display: flex;
  align-items: center;
  gap: 7px;
  flex-wrap: wrap;
}

.run-row-message {
  white-space: pre-wrap;
  word-break: break-word;
}

.pager-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  padding-top: 4px;
  border-top: 1px solid var(--border-edge);
}
</style>
