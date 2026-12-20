<script setup lang="ts">
import {
  AlertTriangle,
  FlaskConical,
  Plus,
  RefreshCw,
  X,
} from '@lucide/vue';
import { computed, onBeforeUnmount, ref, watch } from 'vue';
import { getStudy, listStudies } from '@/api/research';
import { formatIpcError } from '@/api/ipc';
import ResearchStudyCreate from '@/components/research/ResearchStudyCreate.vue';
import ResearchStudyView from '@/components/research/ResearchStudyView.vue';
import { useAppStore } from '@/stores/app';
import type { ResearchStudy } from '@/types/research';
import { RESEARCH_POLL_INTERVAL_MS } from '@/utils/researchConfig';
import { studyStatusDisplay } from '@/utils/researchFormat';
import { formatBeijingTime } from '@/utils/format';

const props = defineProps<{
  open: boolean;
}>();

const emit = defineEmits<{
  'update:open': [value: boolean];
}>();

const store = useAppStore();

const studies = ref<ResearchStudy[]>([]);
const selectedStudyId = ref('');
const loading = ref(false);
const loadError = ref('');
const creating = ref(false);
const pollTick = ref(0);

let listSeq = 0;
let studySeq = 0;
let pollTimer: number | null = null;
let refreshing = false;
let previousFocus: HTMLElement | null = null;

const selectedStudy = computed<ResearchStudy | null>(() => {
  if (!selectedStudyId.value) return null;
  return studies.value.find((item) => item.study_id === selectedStudyId.value) ?? null;
});

const symbolOptions = computed(() =>
  Array.from(
    new Set([
      ...store.watchlist,
      ...store.models.map((m) => m.symbol),
      ...Object.keys(store.dataMap),
    ]),
  ).filter(Boolean),
);

function close(): void {
  emit('update:open', false);
}

function handleKeydown(event: KeyboardEvent): void {
  if (event.key === 'Escape') {
    event.preventDefault();
    close();
  }
}

function mergeStudy(study: ResearchStudy): void {
  const idx = studies.value.findIndex((item) => item.study_id === study.study_id);
  if (idx >= 0) {
    studies.value = studies.value.map((item, index) => (index === idx ? study : item));
  } else {
    studies.value = [study, ...studies.value];
  }
}

async function refreshSelected(quiet = false): Promise<void> {
  const studyId = selectedStudyId.value;
  if (!studyId) return;
  if (!quiet) {
    loadError.value = '';
  }
  const seq = studySeq + 1;
  studySeq = seq;
  try {
    const study = await getStudy(studyId);
    if (seq !== studySeq || studyId !== selectedStudyId.value) return;
    mergeStudy(study);
  } catch (err) {
    if (seq !== studySeq) return;
    if (!quiet) loadError.value = formatIpcError(err);
  }
}

async function refreshStudies(selectId?: string): Promise<void> {
  const seq = listSeq + 1;
  listSeq = seq;
  loading.value = true;
  loadError.value = '';
  try {
    const result = await listStudies();
    if (seq !== listSeq) return;
    studies.value = result.items;
    const desired =
      selectId ??
      (studies.value.some((item) => item.study_id === selectedStudyId.value)
        ? selectedStudyId.value
        : studies.value[0]?.study_id ?? '');
    selectedStudyId.value = desired;
    if (desired) await refreshSelected(true);
  } catch (err) {
    if (seq !== listSeq) return;
    loadError.value = formatIpcError(err);
  } finally {
    if (seq === listSeq) loading.value = false;
  }
}

function startPolling(): void {
  stopPolling();
  pollTimer = window.setInterval(() => {
    if (!props.open || refreshing) return;
    if (typeof document !== 'undefined' && document.hidden) return;
    if (!selectedStudyId.value) return;
    refreshing = true;
    pollTick.value += 1;
    void refreshSelected(true).finally(() => {
      refreshing = false;
    });
  }, RESEARCH_POLL_INTERVAL_MS);
}

function stopPolling(): void {
  if (pollTimer !== null) {
    window.clearInterval(pollTimer);
    pollTimer = null;
  }
}

function handleRefreshClick(): void {
  pollTick.value += 1;
  void refreshStudies(selectedStudyId.value || undefined);
}

function selectStudy(studyId: string): void {
  if (selectedStudyId.value === studyId && !creating.value) return;
  creating.value = false;
  selectedStudyId.value = studyId;
  loadError.value = '';
  void refreshSelected();
}

function openCreate(): void {
  creating.value = true;
  loadError.value = '';
}

function handleCreated(study: ResearchStudy): void {
  mergeStudy(study);
  selectedStudyId.value = study.study_id;
  creating.value = false;
  void refreshStudies(study.study_id);
}

watch(
  () => props.open,
  (isOpen) => {
    if (isOpen) {
      previousFocus =
        typeof document !== 'undefined' && document.activeElement instanceof HTMLElement
          ? document.activeElement
          : null;
      window.addEventListener('keydown', handleKeydown);
      creating.value = false;
      void refreshStudies();
      startPolling();
    } else {
      stopPolling();
      window.removeEventListener('keydown', handleKeydown);
      if (previousFocus && document.contains(previousFocus)) {
        previousFocus.focus();
      }
      previousFocus = null;
    }
  },
);

onBeforeUnmount(() => {
  stopPolling();
  window.removeEventListener('keydown', handleKeydown);
});
</script>

<template>
  <Teleport to="body">
    <div v-if="open" class="research-backdrop" @click.self="close">
      <div
        class="research-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="research-panel-title"
      >
        <header class="research-head">
          <div class="research-title-group">
            <FlaskConical :size="16" class="gold" aria-hidden="true" />
            <h2 id="research-panel-title" class="research-title">研究 / Agent 授权</h2>
            <span class="status-tag sky">仅桌面操作</span>
            <span class="sub">研究结果不直接启用模型 · 验收与启用分开人工确认</span>
          </div>
          <div class="actions-row">
            <button
              type="button"
              class="ui-btn"
              :disabled="loading"
              @click="handleRefreshClick"
            >
              <RefreshCw :size="12" :class="{ spin: loading }" aria-hidden="true" />
              <span>刷新</span>
            </button>
            <button type="button" class="modal-close-btn" aria-label="关闭研究面板" @click="close">
              <X :size="14" aria-hidden="true" />
            </button>
          </div>
        </header>

        <div class="research-body">
          <aside class="research-aside" aria-label="研究列表">
            <div class="aside-head">
              <span>研究列表</span>
              <span class="mono">{{ studies.length }}</span>
            </div>
            <div class="aside-actions">
              <button type="button" class="ui-btn strong" @click="openCreate">
                <Plus :size="12" aria-hidden="true" />
                <span>新建研究</span>
              </button>
            </div>
            <div class="aside-scroll">
              <button
                v-for="study in studies"
                :key="study.study_id"
                type="button"
                class="study-item"
                :class="{ active: !creating && study.study_id === selectedStudyId }"
                @click="selectStudy(study.study_id)"
              >
                <div class="study-item-top">
                  <b class="mono">{{ study.symbol || '—' }} · {{ study.strategy || '—' }}</b>
                  <span class="status-tag" :class="studyStatusDisplay(study.status).tone">
                    {{ studyStatusDisplay(study.status).label }}
                  </span>
                </div>
                <div class="study-item-id mono dim">{{ study.study_id }}</div>
                <div class="study-item-meta sub mono">
                  <span>{{ study.tier }}%</span>
                  <span>{{ formatBeijingTime(study.created, 'MM/DD HH:mm') }}</span>
                </div>
              </button>
              <div v-if="studies.length === 0 && !loading" class="aside-empty dim">
                暂无研究记录
              </div>
            </div>
          </aside>

          <main class="research-main">
            <div v-if="loadError" class="error-banner">
              <AlertTriangle :size="13" aria-hidden="true" />
              <span>{{ loadError }}</span>
              <button type="button" class="ui-link" @click="handleRefreshClick">重试</button>
            </div>

            <ResearchStudyCreate
              v-if="creating"
              :symbols="symbolOptions"
              :strategies="store.strategies"
              :default-symbol="store.reportSymbol"
              :default-strategy="store.selectedStrategy"
              :default-tier="store.threshold"
              @created="handleCreated"
              @cancel="creating = false"
            />

            <div v-else-if="selectedStudy" class="study-view-wrap">
              <ResearchStudyView
                :study="selectedStudy"
                :poll-tick="pollTick"
                @changed="refreshSelected(true)"
              />
            </div>

            <div v-else-if="loading" class="main-empty sub">正在读取研究列表…</div>

            <div v-else class="main-empty">
              <FlaskConical :size="26" class="dim" aria-hidden="true" />
              <b>尚未创建研究</b>
              <p class="sub">
                创建研究后由桌面引擎固定数据快照与基线，再授权可信本机 Agent
                在预算内提交实验与推荐。研究不会自动修改模型列表或盯盘状态。
              </p>
              <button type="button" class="ui-btn strong" @click="openCreate">
                <Plus :size="12" aria-hidden="true" />
                <span>创建第一个研究</span>
              </button>
            </div>
          </main>
        </div>
      </div>
    </div>
  </Teleport>
</template>

<style scoped>
.research-backdrop {
  position: fixed;
  inset: 0;
  z-index: 60;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 20px 16px;
  background: var(--overlay-bg, rgba(0, 0, 0, 0.72));
}

.research-dialog {
  width: min(1120px, 100%);
  height: min(880px, calc(100vh - 40px));
  display: flex;
  flex-direction: column;
  background: var(--bg-card);
  border: 1px solid var(--border-ctrl);
  border-radius: var(--radius-ui);
  overflow: hidden;
}

.research-head {
  flex: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  padding: 7px 12px;
  background: var(--bg-bar);
  border-bottom: 1px solid var(--border-edge);
}

.research-title-group {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  min-width: 0;
}

.research-title {
  margin: 0;
  font-size: 13.5px;
  font-weight: 600;
  color: var(--text-light);
}

.modal-close-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  border-radius: var(--radius-ui);
  color: var(--text-dim);
  border: 1px solid transparent;
}

.modal-close-btn:hover {
  color: var(--text-light);
  background: var(--bg-hover);
  border-color: var(--border-ctrl);
}

.research-body {
  flex: 1 1 auto;
  min-height: 0;
  display: flex;
  overflow: hidden;
}

.research-aside {
  flex: none;
  width: 226px;
  display: flex;
  flex-direction: column;
  min-height: 0;
  background: var(--bg-aside);
  border-right: 1px solid var(--border-edge);
}

.aside-head {
  flex: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 8px 12px;
  font-size: 11px;
  font-weight: 600;
  color: var(--text-muted);
  border-bottom: 1px solid var(--border-edge);
}

.aside-actions {
  flex: none;
  padding: 8px 10px;
  border-bottom: 1px solid var(--border-edge);
}

.aside-actions .ui-btn {
  width: 100%;
}

.aside-scroll {
  flex: 1 1 auto;
  min-height: 0;
  overflow-y: auto;
  padding: 5px 6px;
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.study-item {
  display: flex;
  flex-direction: column;
  gap: 3px;
  width: 100%;
  text-align: left;
  padding: 7px 8px;
  border-radius: var(--radius-ui);
  color: var(--text-light);
}

.study-item:hover {
  background: var(--bg-row-hover);
}

.study-item.active {
  background: var(--bg-row-chosen);
  box-shadow: inset 2px 0 0 var(--cta-bg);
}

.study-item-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 11.5px;
}

.study-item-top b {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  min-width: 0;
}

.study-item-id {
  font-size: 10.5px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.study-item-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 10.5px;
}

.aside-empty {
  padding: 16px 8px;
  text-align: center;
  font-size: 11.5px;
}

.research-main {
  flex: 1 1 auto;
  min-width: 0;
  min-height: 0;
  overflow-y: auto;
  background: var(--bg-card);
}

.study-view-wrap {
  min-height: 100%;
}

.error-banner {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 7px 14px;
  background: var(--danger-bg);
  border-bottom: 1px solid var(--danger-border);
  color: var(--danger-text);
  font-size: 12px;
}

.main-empty {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 8px;
  text-align: center;
  padding: 48px 24px;
  color: var(--text-light);
}

.main-empty p {
  max-width: 430px;
  line-height: 1.55;
}

@media (max-width: 760px) {
  .research-backdrop {
    padding: 8px;
  }
  .research-dialog {
    height: calc(100vh - 16px);
  }
  .research-body {
    flex-direction: column;
  }
  .research-aside {
    width: 100%;
    max-height: 180px;
    border-right: 0;
    border-bottom: 1px solid var(--border-edge);
  }
}
</style>
