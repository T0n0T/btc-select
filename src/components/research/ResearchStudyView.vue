<script setup lang="ts">
import { RefreshCw, ShieldCheck, Target } from '@lucide/vue';
import { NPopconfirm } from 'naive-ui';
import { changeStudy, resumeEvaluation, updateBudget } from '@/api/research';
import { formatIpcError } from '@/api/ipc';
import { useAppStore } from '@/stores/app';
import ResearchMetricsTable from '@/components/research/ResearchMetricsTable.vue';
import { makeRequestId } from '@/utils/researchConfig';
import { computed, ref } from 'vue';
import ResearchGrantSection from '@/components/research/ResearchGrantSection.vue';
import ResearchRunsSection from '@/components/research/ResearchRunsSection.vue';
import type { ResearchStudy } from '@/types/research';
import {
  budgetRows,
  holdoutStatusDisplay,
  evaluationStatusDisplay,
  risksToLines,
  studyStatusDisplay,
} from '@/utils/researchFormat';
import { formatBeijingTime } from '@/utils/format';

const props = defineProps<{
  study: ResearchStudy;
  pollTick?: number;
}>();

const emit = defineEmits<{
  changed: [];
}>();

const runsSectionRef = ref<{
  selectRunById: (runId: string, createdAt?: number) => void;
} | null>(null);

const statusDisplay = computed(() => studyStatusDisplay(props.study.status));
const budget = computed(() => budgetRows(props.study.budget, props.study.usage));

const activeTab = ref<'runs' | 'evaluations' | 'grants' | 'budget'>('runs');

const activeGrantCount = computed(() => {
  const now = store.nowTickMs || Date.now();
  return props.study.grants.filter((g) => !g.revoked && g.expires_at > now).length;
});

function openRun(runId: string, createdAt = 0): void {
  activeTab.value = 'runs';
  window.setTimeout(() => runsSectionRef.value?.selectRunById(runId, createdAt), 0);
}

function riskLinesOf(risks: unknown): string[] {
  return risksToLines(risks);
}
const store = useAppStore();
const busy = ref(false);
const budgetOpen = ref(false);
const budgetJson = ref('');
const resumeRequests = new Map<string, string>();
async function withFeedback(work: () => Promise<unknown>): Promise<void> {
  if (busy.value) return;
  busy.value = true;
  try { await work(); emit('changed'); }
  catch (error) { store.setFeedback(formatIpcError(error), 'error'); }
  finally { busy.value = false; }
}
function studyAction(action: 'pause' | 'resume' | 'close' | 'cleanup'): void {
  void withFeedback(() => changeStudy(props.study.study_id, action));
}
function resume(evaluationId: string, runId: string): void {
  const request = resumeRequests.get(evaluationId) ?? makeRequestId('resume_eval');
  resumeRequests.set(evaluationId, request);
  void withFeedback(() => resumeEvaluation(props.study.study_id, runId, evaluationId, request));
}
function editBudget(): void {
  budgetJson.value = JSON.stringify(props.study.budget, null, 2);
  budgetOpen.value = !budgetOpen.value;
}
function saveBudget(): void {
  void withFeedback(async () => {
    await updateBudget(props.study.study_id, JSON.parse(budgetJson.value));
    budgetOpen.value = false;
  });
}
</script>

<template>
  <div class="study-view">
    <div class="study-head">
      <div class="study-title-group">
        <h2 class="study-title">
          <span class="mono">{{ study.symbol }}</span>
          <span class="mono dim">/</span>
          <span class="mono">{{ study.strategy }}</span>
          <span class="status-tag" :class="statusDisplay.tone">{{ statusDisplay.label }}</span>
          <span class="status-tag dim mono">{{ study.tier }}% 主档位</span>
        </h2>
        <div class="study-meta sub mono">
          <span>研究 ID：{{ study.study_id }}</span>
          <span v-if="study.baseline_id">基线：{{ study.baseline_id }}</span>
          <span v-else class="gold">等待基线生成</span>
          <span v-if="study.history_days">
            历史上限 {{ study.history_days === 'full' ? '全部历史' : study.history_days + ' 天' }}
          </span>
          <span v-if="study.created">
            创建：{{ formatBeijingTime(study.created, 'YYYY-MM-DD HH:mm') }}
          </span>
          <span v-if="study.allowed_strategies?.length">
            允许策略：{{ study.allowed_strategies.join('、') }}
          </span>
        </div>
      </div>
      <div class="actions-row">
        <button v-if="study.status === 'open'" class="ui-btn" :disabled="busy" @click="studyAction('pause')">暂停研究</button>
        <button v-if="study.status === 'paused'" class="ui-btn" :disabled="busy" @click="studyAction('resume')">恢复研究</button>
        <NPopconfirm v-if="['open', 'paused'].includes(study.status)" @positive-click="studyAction('close')">
          <template #trigger><button class="ui-btn" :disabled="busy">关闭研究</button></template>
          关闭后停止研究实验并撤销授权，验收任务保留。关闭后无法重新开放。
        </NPopconfirm>
        <NPopconfirm v-if="study.status === 'closed'" @positive-click="studyAction('cleanup')">
          <template #trigger><button class="ui-btn" :disabled="busy">清理研究产物</button></template>
          删除实验文件与未被其他研究引用的快照，保留正式模型和封存验收使用史。此操作无法撤回。
        </NPopconfirm>
        <button type="button" class="ui-btn" @click="emit('changed')">
          <RefreshCw :size="12" aria-hidden="true" />
          <span>刷新研究</span>
        </button>
      </div>
    </div>

    <div class="study-tabs" role="tablist" aria-label="研究工作区切换">
      <button
        type="button"
        role="tab"
        :aria-selected="activeTab === 'runs'"
        class="study-tab"
        :class="{ active: activeTab === 'runs' }"
        @click="activeTab = 'runs'"
      >
        <span>实验与对比</span>
      </button>
      <button
        type="button"
        role="tab"
        :aria-selected="activeTab === 'evaluations'"
        class="study-tab"
        :class="{ active: activeTab === 'evaluations' }"
        @click="activeTab = 'evaluations'"
      >
        <span>封存验收</span>
        <span class="tab-count mono">{{ study.evaluations.length }}</span>
      </button>
      <button
        type="button"
        role="tab"
        :aria-selected="activeTab === 'grants'"
        class="study-tab"
        :class="{ active: activeTab === 'grants' }"
        @click="activeTab = 'grants'"
      >
        <span>Agent 授权</span>
        <span class="tab-count mono">{{ activeGrantCount }}</span>
      </button>
      <button
        type="button"
        role="tab"
        :aria-selected="activeTab === 'budget'"
        class="study-tab"
        :class="{ active: activeTab === 'budget' }"
        @click="activeTab = 'budget'"
      >
        <span>预算与配置</span>
      </button>
    </div>

    <div v-if="activeTab === 'budget'" class="tab-pane">
      <div v-if="study.holdout_status" class="holdout-strip">
        <ShieldCheck :size="13" class="gold" aria-hidden="true" />
        <span>
          <b>封存区间状态：</b>{{ holdoutStatusDisplay(study.holdout_status, study.holdout_info) }}
        </span>
      </div>

      <section class="study-card">
        <div class="section-head">
          <b>预算与已消耗</b>
          <span class="sub mono">线程上限 {{ study.budget.max_threads ?? '—' }}</span>
          <button v-if="!['closed', 'cleaned'].includes(study.status)" class="ui-link" @click="editBudget">调整预算</button>
        </div>
        <div v-if="budgetOpen">
          <textarea v-model="budgetJson" class="ui-input mono" rows="8" aria-label="研究总预算 JSON" style="width: 100%" />
          <button class="ui-btn" :disabled="busy" @click="saveBudget">保存预算</button>
          <p class="sub">调整总额度不会修改已有实验的单次时限，也不会清零已经消耗的额度。</p>
        </div>
        <div class="budget-grid">
          <div v-for="row in budget" :key="row.key" class="budget-item">
            <div class="budget-top">
              <span class="sub">{{ row.label }}</span>
              <span class="mono">
                <b>{{ row.usedText }}</b>
                <span class="dim"> / {{ row.limitText }}</span>
              </span>
            </div>
            <span class="progress-track budget-track">
              <i
                class="progress-fill"
                :class="{ warn: (row.percent ?? 0) >= 80 }"
                :style="{ width: `${row.percent ?? 0}%` }"
              />
            </span>
          </div>
        </div>
      </section>
    </div>

    <div v-else-if="activeTab === 'grants'" class="tab-pane">
      <ResearchGrantSection :study="study" @changed="emit('changed')" />
    </div>

    <div v-else-if="activeTab === 'evaluations'" class="tab-pane">
      <div v-if="study.holdout_status" class="holdout-strip">
        <ShieldCheck :size="13" class="gold" aria-hidden="true" />
        <span>
          <b>封存区间状态：</b>{{ holdoutStatusDisplay(study.holdout_status, study.holdout_info) }}
        </span>
      </div>

      <section class="study-card">
        <div class="section-head">
          <b class="actions-row" style="gap: 6px">
            <ShieldCheck :size="13" aria-hidden="true" />
            封存验收记录
          </b>
          <span class="sub mono">{{ study.evaluations.length }} 条</span>
        </div>
        <div v-if="study.evaluations.length === 0" class="sub empty-line">
          尚未发起冻结验收。请在「实验与对比」标签页中选择已完成实验并点击「发起冻结验收」；验收通过后会自动登记到左侧「模型版本」列表（仍需手动启用）。
        </div>
        <div v-else class="eval-list">
          <div v-for="item in study.evaluations" :key="item.evaluation_id" class="eval-row">
            <div class="actions-row">
              <span class="status-tag" :class="evaluationStatusDisplay(item.status).tone">
                {{ evaluationStatusDisplay(item.status).label }}
              </span>
              <b class="mono">{{ item.evaluation_id }}</b>
              <span class="sub mono">候选 {{ item.run_id }}</span>
              <span
                v-if="item.diagnostic"
                class="status-tag gold"
                :title="item.overlap_sources?.length ? `同区间历史来源：${item.overlap_sources.join('、')}` : '同区间此前已被评估过，属探索性回测'"
              >
                探索性<template v-if="item.overlap_count"> · 历史 {{ item.overlap_count }} 次</template>
              </span>
              <span v-else class="status-tag sky">首次评估</span>
              <span v-if="item.version" class="sub mono">模型版本 {{ item.version }}</span>
              <button type="button" class="ui-link" @click="openRun(item.run_id)">查看实验</button>
            </div>
            <button v-if="['failed', 'interrupted'].includes(item.status) && !['closed', 'cleaned'].includes(study.status)" class="ui-link" :disabled="busy" @click="resume(item.evaluation_id, item.run_id)">恢复原冻结验收</button>
            <ResearchMetricsTable v-if="item.metrics" :metrics="item.metrics" />
            <p v-if="item.message" class="sub">{{ item.message }}</p>
          </div>
        </div>
      </section>
    </div>

    <div v-show="activeTab === 'runs'" class="tab-pane">
      <section v-if="study.recommendations.length > 0" class="study-card">
        <div class="section-head">
          <b class="actions-row" style="gap: 6px">
            <Target :size="13" class="gold" aria-hidden="true" />
            推荐与风险
          </b>
          <span class="sub mono">{{ study.recommendations.length }} 条</span>
        </div>
        <div class="rec-list">
          <div v-for="rec in study.recommendations" :key="rec.candidate_id" class="rec-card">
            <div class="line-between">
              <div class="actions-row">
                <b class="mono">{{ rec.candidate_id }}</b>
                <span class="sub mono">{{ formatBeijingTime(rec.created, 'YYYY-MM-DD HH:mm') }}</span>
              </div>
              <button
                type="button"
                class="ui-link"
                @click="openRun(rec.candidate_id, rec.created)"
              >
                查看候选
              </button>
            </div>
            <p class="rec-summary">{{ rec.summary || '（无说明）' }}</p>
            <div v-if="riskLinesOf(rec.risks).length > 0" class="risk-block">
              <span class="sub gold">风险与未解决项</span>
              <ul>
                <li v-for="(line, idx) in riskLinesOf(rec.risks)" :key="idx">{{ line }}</li>
              </ul>
            </div>
          </div>
        </div>
      </section>

      <ResearchRunsSection
        ref="runsSectionRef"
        :study="study"
        :poll-tick="pollTick"
        @changed="emit('changed')"
      />
    </div>
  </div>
</template>

<style scoped>
.study-view {
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding: 12px 14px;
}

.study-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

.study-title-group {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.study-title {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  margin: 0;
  font-size: 14px;
  font-weight: 600;
}

.study-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 14px;
  font-size: 11.5px;
}

.study-tabs {
  display: flex;
  align-items: center;
  gap: 4px;
  border-bottom: 1px solid var(--border-edge);
  padding-bottom: 0;
  flex-wrap: wrap;
}

.study-tab {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 6px 12px;
  font-size: 12px;
  color: var(--text-dim);
  border-bottom: 2px solid transparent;
  margin-bottom: -1px;
  border-radius: var(--radius-ui) var(--radius-ui) 0 0;
}

.study-tab:hover {
  color: var(--text-light);
  background: var(--bg-row-hover);
}

.study-tab.active {
  color: var(--text-light);
  font-weight: 600;
  border-bottom-color: var(--cta-bg);
}

.tab-count {
  padding: 0 5px;
  border-radius: 999px;
  background: var(--bg-elevated);
  font-size: 10.5px;
  color: var(--text-muted);
}

.tab-pane {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.holdout-strip {
  display: flex;
  align-items: center;
  gap: 7px;
  flex-wrap: wrap;
  padding: 7px 10px;
  border: 1px solid var(--accent-border);
  border-radius: var(--radius-ui);
  background: var(--accent-soft);
  font-size: 12px;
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

.budget-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 8px 12px;
}

.budget-item {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.budget-top {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  font-size: 11.5px;
}

.budget-track {
  width: 100%;
}

.progress-fill.warn {
  background: var(--danger);
}

.rec-list,
.eval-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.rec-card,
.eval-row {
  padding: 7px 9px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-bar);
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.rec-summary {
  margin: 0;
  font-size: 12px;
  color: var(--text-body);
  line-height: 1.5;
  white-space: pre-wrap;
  word-break: break-word;
}

.risk-block {
  padding: 6px 8px;
  border-radius: var(--radius-ui);
  background: var(--accent-soft);
}

.risk-block ul {
  margin: 3px 0 0;
  padding-left: 18px;
  font-size: 11.5px;
  line-height: 1.5;
  color: var(--text-body);
}

.empty-line {
  padding: 4px 0;
}
</style>
