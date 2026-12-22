<script setup lang="ts">
import {
  AlertTriangle,
  CircleCheck,
  GitCompare,
  Pause,
  Play,
  RefreshCw,
  ShieldCheck,
  Square,
  Target,
  X,
} from '@lucide/vue';
import { NPopconfirm } from 'naive-ui';
import { computed, ref, watch } from 'vue';
import {
  cancelExperiment,
  compareExperiments,
  getExperimentReport,
  pauseExperiment,
  resumeExperiment,
  startEvaluation,
} from '@/api/research';
import { formatIpcError } from '@/api/ipc';
import { useAppStore } from '@/stores/app';
import ResearchCompareSection from '@/components/research/ResearchCompareSection.vue';
import ResearchReportSection from '@/components/research/ResearchReportSection.vue';
import type {
  ResearchCompareResult,
  ResearchEvaluation,
  ResearchEvaluationStarted,
  ResearchRecommendation,
  ResearchReport,
  ResearchRun,
  ResearchStudy,
} from '@/types/research';
import { DEFAULT_REPORT_PAGE_SIZE, makeRequestId } from '@/utils/researchConfig';
import {
  evaluationStatusDisplay,
  findEvaluationsForRun,
  findRecommendationForRun,
  risksToLines,
  runControlState,
  shouldPollReportStatus,
} from '@/utils/researchFormat';
import { formatBeijingTime } from '@/utils/format';

const props = defineProps<{
  study: ResearchStudy;
  run: ResearchRun;
  pollTick?: number;
}>();

const emit = defineEmits<{
  changed: [];
  close: [];
}>();

const store = useAppStore();

const report = ref<ResearchReport | null>(null);
const reportLoading = ref(false);
const reportError = ref('');
const reportPage = ref(1);
const reportLimit = DEFAULT_REPORT_PAGE_SIZE;
const reportSeq = ref(0);

const compareResult = ref<ResearchCompareResult | null>(null);
const compareError = ref('');
const comparing = ref(false);

const actionBusy = ref('');
const evaluationRequestId = ref('');
const lastEvaluation = ref<ResearchEvaluationStarted | null>(null);
const evaluationError = ref('');

const control = computed(() => runControlState(props.run.status, props.run.resumable));
const isBaseline = computed(
  () => Boolean(props.study.baseline_id) && props.run.run_id === props.study.baseline_id,
);
const recommendation = computed<ResearchRecommendation | null>(() =>
  findRecommendationForRun(props.study, props.run.run_id),
);
const riskLines = computed(() => risksToLines(recommendation.value?.risks));
const runEvaluations = computed<ResearchEvaluation[]>(() =>
  findEvaluationsForRun(props.study, props.run.run_id),
);

async function loadReport(page = reportPage.value, quiet = false): Promise<void> {
  if (props.run.status !== 'completed') {
    report.value = null; reportError.value = ''; return;
  }
  if (!quiet) {
    reportLoading.value = true;
    reportError.value = '';
  }
  const seq = reportSeq.value + 1;
  reportSeq.value = seq;
  const offset = Math.max(0, (page - 1) * reportLimit);
  try {
    const data = await getExperimentReport(
      props.study.study_id,
      props.run.run_id,
      offset,
      reportLimit,
    );
    if (seq !== reportSeq.value) return;
    report.value = data;
    reportPage.value = page;
    if (!quiet) reportError.value = data ? '' : '该实验暂无研究报告';
  } catch (err) {
    if (seq !== reportSeq.value) return;
    if (!quiet) reportError.value = formatIpcError(err);
  } finally {
    if (seq === reportSeq.value) reportLoading.value = false;
  }
}

function changeReportPage(delta: number): void {
  const next = Math.max(1, reportPage.value + delta);
  void loadReport(next);
}

function resetRunState(): void {
  reportSeq.value++;
  reportLoading.value = false;
  report.value = null;
  reportError.value = '';
  reportPage.value = 1;
  compareResult.value = null;
  compareError.value = '';
  evaluationRequestId.value = '';
  lastEvaluation.value = null;
  evaluationError.value = '';
  void loadReport(1);
}

watch(
  [() => props.study.study_id, () => props.run.run_id, () => props.run.status],
  () => {
    resetRunState();
  },
  { immediate: true },
);

watch(
  () => props.pollTick,
  () => {
    if (report.value || reportLoading.value || !shouldPollReportStatus(props.run.status)) return;
    void loadReport(reportPage.value);
  },
);

async function handleRunAction(kind: 'pause' | 'resume' | 'cancel'): Promise<void> {
  if (actionBusy.value) return;
  actionBusy.value = kind;
  try {
    if (kind === 'pause') {
      await pauseExperiment(props.study.study_id, props.run.run_id);
      store.setFeedback(`已暂停实验 ${props.run.run_id}`, 'success');
    } else if (kind === 'resume') {
      await resumeExperiment(props.study.study_id, props.run.run_id);
      store.setFeedback(`已恢复实验 ${props.run.run_id}`, 'success');
    } else {
      await cancelExperiment(props.study.study_id, props.run.run_id);
      store.setFeedback(`已取消实验 ${props.run.run_id}，可用断点保留`, 'success');
    }
    emit('changed');
    void loadReport(reportPage.value, true);
  } catch (err) {
    store.setFeedback(formatIpcError(err), 'error');
  } finally {
    actionBusy.value = '';
  }
}

const compareDisabledReason = computed(() => {
  if (!props.study.baseline_id) return '该研究暂无基线实验';
  if (isBaseline.value) return '当前实验即基线，无需与自身比较';
  if (!control.value.canEvaluate) return '实验完整完成后才可比较';
  return '';
});

async function handleCompare(): Promise<void> {
  if (comparing.value || !props.study.baseline_id) return;
  compareError.value = '';
  comparing.value = true;
  try {
    compareResult.value = await compareExperiments(
      props.study.study_id,
      props.study.baseline_id,
      props.run.run_id,
    );
  } catch (err) {
    compareError.value = formatIpcError(err);
    compareResult.value = null;
  } finally {
    comparing.value = false;
  }
}

function prepareEvaluation(): void {
  if (!evaluationRequestId.value) {
    evaluationRequestId.value = makeRequestId(`eval-${props.study.study_id}-${props.run.run_id}`);
  }
}

async function handleStartEvaluation(): Promise<void> {
  if (actionBusy.value) return;
  if (!evaluationRequestId.value) prepareEvaluation();
  actionBusy.value = 'evaluate';
  evaluationError.value = '';
  try {
    const result = await startEvaluation(
      props.study.study_id,
      props.run.run_id,
      evaluationRequestId.value,
    );
    lastEvaluation.value = result;
    evaluationRequestId.value = '';
    store.setFeedback(
      result.diagnostic
        ? `验收 ${result.evaluation_id} 已提交（同区间历史已评估，结束后仍将登记入模型列表并标记为探索性）`
        : `验收 ${result.evaluation_id} 已提交，结束后将登记入模型列表供手动启用`,
      'success',
    );
    emit('changed');
  } catch (err) {
    const text = formatIpcError(err);
    evaluationError.value = text;
    store.setFeedback(text, 'error');
  } finally {
    actionBusy.value = '';
  }
}
</script>

<template>
  <div class="run-detail">
    <div class="run-detail-head">
      <div class="run-detail-title-group">
        <h3 class="run-detail-title mono">
          <span
            class="status-tag"
            :class="run.status === 'completed' || run.status === 'done' ? 'ok' : control.tone"
          >
            {{ control.label }}
          </span>
          <span>{{ run.run_id }}</span>
          <span v-if="isBaseline" class="status-tag sky">基线</span>
          <span v-if="recommendation" class="status-tag gold">已推荐</span>
        </h3>
        <span class="sub mono">
          {{ run.source || '来源未知' }}
          <template v-if="run.created">
            · {{ formatBeijingTime(run.created, 'YYYY-MM-DD HH:mm') }}
          </template>
        </span>
      </div>
      <div class="actions-row">
        <button
          type="button"
          class="ui-btn"
          :disabled="reportLoading"
          @click="loadReport(reportPage)"
        >
          <RefreshCw :size="12" :class="{ spin: reportLoading }" aria-hidden="true" />
          <span>刷新报告</span>
        </button>
        <button type="button" class="ui-btn" @click="emit('close')">
          <X :size="12" aria-hidden="true" />
          <span>收起</span>
        </button>
      </div>
    </div>

    <div v-if="run.hypothesis" class="run-hypothesis">
      <span class="mini-label">假设</span>
      <p>{{ run.hypothesis }}</p>
    </div>

    <div v-if="run.status === 'running' || run.status === 'queued'" class="run-progress-line">
      <span class="progress-track" style="width: 180px">
        <i class="progress-fill" :style="{ width: `${run.progress}%` }" />
      </span>
      <span class="mono sub">{{ Math.round(run.progress) }}%</span>
      <span v-if="run.message" class="sub">{{ run.message }}</span>
    </div>
    <div v-else-if="run.message" class="sub run-message">{{ run.message }}</div>

    <div class="run-action-bar">
      <button
        v-if="control.canPause"
        type="button"
        class="ui-btn"
        :disabled="Boolean(actionBusy)"
        @click="handleRunAction('pause')"
      >
        <Pause :size="12" aria-hidden="true" />
        <span>{{ actionBusy === 'pause' ? '暂停中…' : '暂停' }}</span>
      </button>
      <button
        v-if="control.canResume"
        type="button"
        class="ui-btn strong"
        :disabled="Boolean(actionBusy)"
        @click="handleRunAction('resume')"
      >
        <Play :size="12" aria-hidden="true" />
        <span>{{ actionBusy === 'resume' ? '恢复中…' : '续训' }}</span>
      </button>
      <n-popconfirm
        v-if="control.canCancel"
        positive-text="确认取消"
        negative-text="保留"
        @positive-click="handleRunAction('cancel')"
      >
        <template #trigger>
          <button type="button" class="ui-btn subtle-danger" :disabled="Boolean(actionBusy)">
            <Square :size="12" aria-hidden="true" />
            <span>{{ actionBusy === 'cancel' ? '取消中…' : '取消实验' }}</span>
          </button>
        </template>
        <div class="confirm-text">
          确认取消实验 {{ run.run_id }}？默认保留可用断点以便后续续训，已消耗预算不退回。
        </div>
      </n-popconfirm>

      <button
        type="button"
        class="ui-btn"
        :disabled="comparing || Boolean(compareDisabledReason)"
        :title="compareDisabledReason || '与基线实验比较配置差异和共同折指标'"
        @click="handleCompare"
      >
        <GitCompare :size="12" aria-hidden="true" />
        <span>{{ comparing ? '比较中…' : '与基线比较' }}</span>
      </button>

      <n-popconfirm
        v-if="control.canEvaluate && !['closed', 'cleaned'].includes(study.status)"
        positive-text="确认冻结并验收"
        negative-text="取消"
        @positive-click="handleStartEvaluation"
      >
        <template #trigger>
          <button
            type="button"
            class="ui-btn strong"
            :disabled="Boolean(actionBusy)"
            @click="prepareEvaluation"
          >
            <ShieldCheck :size="12" aria-hidden="true" />
            <span>{{ actionBusy === 'evaluate' ? '提交中…' : '发起冻结验收' }}</span>
          </button>
        </template>
        <div class="confirm-text">
          将冻结当前配置与模型摘要并评分封存集，完成后登记到左侧「模型版本」列表（不会自动启用）。
          <template v-if="study.holdout_status !== 'unused'">
            <br />
            <span class="gold">
              提示：同区间历史已评估
              {{ study.holdout_info?.count ?? '若干' }} 次<template v-if="study.holdout_info?.sources?.length">（{{ study.holdout_info.sources.slice(0, 3).join('、') }}）</template>，本次结果仍会正常入库，但将标记为「探索性」，请结合新行情前瞻观察。
            </span>
          </template>
        </div>
      </n-popconfirm>
    </div>

    <div v-if="evaluationError" class="inline-alert danger">
      <AlertTriangle :size="13" aria-hidden="true" />
      <span>{{ evaluationError }}</span>
    </div>

    <div v-if="lastEvaluation" class="inline-note">
      <CircleCheck :size="13" class="ok" aria-hidden="true" />
      <span>
        验收已登记：<b class="mono">{{ lastEvaluation.evaluation_id }}</b>
        （{{ evaluationStatusDisplay(lastEvaluation.status).label }}）
        <span v-if="lastEvaluation.diagnostic" class="gold">
          已标记为探索性回测（同区间历史曾评估），结束后仍登记入模型列表
        </span>
      </span>
    </div>

    <div v-if="compareError" class="inline-alert danger">
      <AlertTriangle :size="13" aria-hidden="true" />
      <span>{{ compareError }}</span>
    </div>

    <ResearchCompareSection v-if="compareResult" :result="compareResult" />

    <section v-if="recommendation" class="detail-section recommendation-section">
      <div class="detail-section-head">
        <b class="actions-row" style="gap: 6px">
          <Target :size="13" class="gold" aria-hidden="true" />
          推荐说明
        </b>
        <span class="sub mono">
          {{ formatBeijingTime(recommendation.created, 'YYYY-MM-DD HH:mm') }}
        </span>
      </div>
      <p class="recommendation-summary">{{ recommendation.summary }}</p>
      <div v-if="riskLines.length > 0" class="risk-list">
        <span class="mini-label gold">风险与未解决项</span>
        <ul>
          <li v-for="(line, idx) in riskLines" :key="idx">{{ line }}</li>
        </ul>
      </div>
      <p class="sub">推荐仅进入桌面审核，不会改变当前盯盘模型或在线状态。</p>
    </section>

    <section v-if="runEvaluations.length > 0" class="detail-section">
      <div class="detail-section-head">
        <b>封存验收记录</b>
        <span class="sub mono">{{ runEvaluations.length }} 条</span>
      </div>
      <div class="eval-list">
        <div v-for="item in runEvaluations" :key="item.evaluation_id" class="eval-row">
          <div class="actions-row">
            <span class="status-tag" :class="evaluationStatusDisplay(item.status).tone">
              {{ evaluationStatusDisplay(item.status).label }}
            </span>
            <b class="mono">{{ item.evaluation_id }}</b>
            <span
              v-if="item.diagnostic"
              class="status-tag gold"
              :title="item.overlap_sources?.length ? `同区间历史来源：${item.overlap_sources.join('、')}` : '同区间此前已被评估过，属探索性回测'"
            >
              探索性<template v-if="item.overlap_count"> · 历史 {{ item.overlap_count }} 次</template>
            </span>
            <span v-else class="status-tag sky">首次评估</span>
            <span v-if="item.version" class="sub mono">模型 {{ item.version }}</span>
          </div>
          <p v-if="item.message" class="sub">{{ item.message }}</p>
        </div>
      </div>
    </section>

    <ResearchReportSection
      :report="report"
      :loading="reportLoading"
      :error="reportError"
      :page="reportPage"
      :limit="reportLimit"
      @page-change="changeReportPage"
      @retry="loadReport(reportPage)"
    />
  </div>
</template>

<style scoped>
.run-detail {
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding: 12px 14px;
  border: 1px solid var(--border-ctrl);
  border-radius: var(--radius-ui);
  background: var(--bg-card);
}

.run-detail-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

.run-detail-title-group {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}

.run-detail-title {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  margin: 0;
  font-size: 13px;
  font-weight: 600;
}

.run-hypothesis {
  padding: 7px 9px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-bar);
}

.run-hypothesis p {
  margin: 3px 0 0;
  font-size: 12px;
  color: var(--text-body);
  line-height: 1.5;
  white-space: pre-wrap;
  word-break: break-word;
}

.mini-label {
  font-size: 11px;
  color: var(--text-dim);
  font-weight: 600;
}

.run-progress-line {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.run-message {
  white-space: pre-wrap;
  word-break: break-word;
}

.run-action-bar {
  display: flex;
  align-items: center;
  gap: 7px;
  flex-wrap: wrap;
}

.confirm-text {
  max-width: 320px;
  font-size: 12px;
  line-height: 1.5;
}

.inline-alert,
.inline-note {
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

.inline-note {
  background: var(--bg-bar);
}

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

.recommendation-summary {
  margin: 0;
  font-size: 12px;
  color: var(--text-body);
  line-height: 1.55;
  white-space: pre-wrap;
  word-break: break-word;
}

.risk-list {
  padding: 7px 9px;
  border: 1px solid var(--accent-border);
  border-radius: var(--radius-ui);
  background: var(--accent-soft);
}

.risk-list ul {
  margin: 4px 0 0;
  padding-left: 18px;
  font-size: 12px;
  line-height: 1.55;
  color: var(--text-body);
}

.eval-list {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.eval-row {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 6px 8px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-bar);
}
</style>
