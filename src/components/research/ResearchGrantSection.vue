<script setup lang="ts">
import { AlertTriangle, Copy, KeyRound, Plus, Terminal } from '@lucide/vue';
import { NPopconfirm } from 'naive-ui';
import { ref, watch } from 'vue';
import { createGrant, revokeGrant } from '@/api/research';
import { formatIpcError } from '@/api/ipc';
import { useAppStore } from '@/stores/app';
import type {
  ResearchGrant,
  ResearchGrantCreated,
  ResearchStudy,
} from '@/types/research';
import { DEFAULT_GRANT_HOURS } from '@/utils/researchConfig';
import { buildAgentLaunchPrompt } from '@/utils/researchFormat';
import { formatBeijingTime } from '@/utils/format';

const props = defineProps<{
  study: ResearchStudy;
}>();

const emit = defineEmits<{
  changed: [];
}>();

const store = useAppStore();

const grantHours = ref<number>(DEFAULT_GRANT_HOURS);
const grantBusy = ref(false);
const grantError = ref('');
const lastGrant = ref<ResearchGrantCreated | null>(null);

function grantDisplay(grant: ResearchGrant): { label: string; tone: string } {
  const now = store.nowTickMs || Date.now();
  if (grant.revoked) return { label: '已撤销', tone: 'dim' };
  if (!(grant.expires_at > now)) return { label: '已过期', tone: 'danger' };
  return { label: '有效', tone: 'ok' };
}

function grantTimeLeft(expiresAt: number): string {
  const now = store.nowTickMs || Date.now();
  const diff = expiresAt - now;
  if (!Number.isFinite(diff)) return '—';
  if (diff <= 0) return '已过期';
  const hours = Math.floor(diff / 3600000);
  const minutes = Math.floor((diff % 3600000) / 60000);
  if (hours > 0) return `剩余 ${hours} 小时 ${minutes} 分`;
  return `剩余 ${Math.max(1, minutes)} 分`;
}

async function copyText(text: string, label: string): Promise<void> {
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    store.setFeedback(`${label}已复制到剪贴板`, 'success');
  } catch (err) {
    store.setFeedback(`复制失败：${formatIpcError(err)}`, 'error');
  }
}

async function copyAgentPrompt(path: string): Promise<void> {
  if (!path) return;
  await copyText(buildAgentLaunchPrompt(props.study, path), 'Agent 启动提示');
}

async function handleCreateGrant(): Promise<void> {
  if (grantBusy.value) return;
  const hours = Number(grantHours.value);
  if (!Number.isFinite(hours) || hours <= 0 || hours > 720) {
    grantError.value = '有效期必须大于 0 且不超过 720 小时';
    return;
  }
  grantError.value = '';
  grantBusy.value = true;
  try {
    const created = await createGrant(props.study.study_id, hours);
    lastGrant.value = created;
    store.setFeedback(`已创建授权 ${created.grant_id}，${hours} 小时内有效`, 'success');
    emit('changed');
  } catch (err) {
    const text = formatIpcError(err);
    grantError.value = text;
    store.setFeedback(text, 'error');
  } finally {
    grantBusy.value = false;
  }
}

async function handleRevokeGrant(grant: ResearchGrant): Promise<void> {
  try {
    await revokeGrant(props.study.study_id, grant.grant_id);
    if (lastGrant.value?.grant_id === grant.grant_id) lastGrant.value = null;
    store.setFeedback(`已撤销授权 ${grant.grant_id}，新写操作将被拒绝`, 'success');
    emit('changed');
  } catch (err) {
    store.setFeedback(formatIpcError(err), 'error');
  }
}

watch(
  () => props.study.study_id,
  () => {
    lastGrant.value = null;
    grantError.value = '';
  },
);
</script>

<template>
  <section class="study-card">
    <div class="section-head">
      <b class="actions-row" style="gap: 6px">
        <KeyRound :size="13" aria-hidden="true" />
        外部 Agent 授权
      </b>
      <span class="sub">授权研究与启用模型分开操作</span>
    </div>
    <div class="grant-create-row">
      <label class="inline-field">
        <span class="sub">有效期（小时）</span>
        <input
          v-model.number="grantHours"
          type="number"
          min="1"
          max="720"
          step="1"
          class="ui-input mono grant-hours-input"
          aria-label="授权有效小时数"
        />
      </label>
      <button
        type="button"
        class="ui-btn strong"
        :disabled="grantBusy || study.status !== 'open'"
        @click="handleCreateGrant"
      >
        <Plus :size="12" aria-hidden="true" />
        <span>{{ grantBusy ? '创建中…' : '创建授权' }}</span>
      </button>
      <span class="sub">
        创建后在本机凭据文件写入访问令牌（路径见下方），到期或撤销后拒绝新写请求；最长 720 小时。
      </span>
    </div>
    <div v-if="grantError" class="inline-alert danger">
      <AlertTriangle :size="13" aria-hidden="true" />
      <span>{{ grantError }}</span>
    </div>
    <div v-if="lastGrant" class="grant-created-box">
      <div class="line-between">
        <b class="mono">新授权：{{ lastGrant.grant_id }}</b>
        <span class="sub mono">
          到期 {{ formatBeijingTime(lastGrant.expires_at, 'YYYY-MM-DD HH:mm') }}
        </span>
      </div>
      <div class="grant-path-row">
        <code class="grant-path mono">{{ lastGrant.path || '—' }}</code>
        <button
          type="button"
          class="ui-link"
          :disabled="!lastGrant.path"
          @click="copyText(lastGrant.path, '授权文件路径')"
        >
          <Copy :size="11" aria-hidden="true" />
          复制路径
        </button>
        <button
          type="button"
          class="ui-btn"
          :disabled="!lastGrant.path"
          title="复制包含授权路径与 btc-select-research Skill 指引的启动提示（不含令牌正文）"
          @click="copyAgentPrompt(lastGrant.path)"
        >
          <Terminal :size="11" aria-hidden="true" />
          <span>复制 Agent 启动提示</span>
        </button>
      </div>
      <p class="sub grant-note">
        凭据正文不会显示或复制到提示中；可将启动提示直接粘贴给支持终端与 Skill 的本机 Agent（如 T3 Code / Claude Code / Codex）。
      </p>
    </div>

    <div v-if="study.grants.length === 0" class="sub empty-line">
      尚未创建授权，外部 Agent 无法读写该研究。
    </div>
    <div v-else class="grant-list">
      <div v-for="grant in study.grants" :key="grant.grant_id" class="grant-row">
        <div class="grant-row-main">
          <div class="actions-row">
            <span class="status-tag" :class="grantDisplay(grant).tone">
              {{ grantDisplay(grant).label }}
            </span>
            <b class="mono">{{ grant.grant_id }}</b>
            <span class="sub mono">
              到期 {{ formatBeijingTime(grant.expires_at, 'YYYY-MM-DD HH:mm') }}
              <template v-if="!grant.revoked"> · {{ grantTimeLeft(grant.expires_at) }}</template>
            </span>
          </div>
          <div class="grant-path-row">
            <code class="grant-path mono">{{ grant.path || '—' }}</code>
            <button
              type="button"
              class="ui-link dim"
              :disabled="!grant.path"
              title="复制授权文件路径"
              @click="copyText(grant.path, '授权文件路径')"
            >
              <Copy :size="11" aria-hidden="true" />
            </button>
            <button
              v-if="grantDisplay(grant).label === '有效'"
              type="button"
              class="ui-link"
              :disabled="!grant.path"
              title="复制带授权路径与 btc-select-research Skill 指引的 Agent 启动提示"
              @click="copyAgentPrompt(grant.path)"
            >
              <Terminal :size="11" aria-hidden="true" />
              启动提示
            </button>
          </div>
        </div>
        <n-popconfirm
          v-if="grantDisplay(grant).label === '有效'"
          positive-text="确认撤销"
          negative-text="保留"
          @positive-click="handleRevokeGrant(grant)"
        >
          <template #trigger>
            <button type="button" class="ui-btn subtle-danger">撤销</button>
          </template>
          <span>确认撤销授权 {{ grant.grant_id }}？关联的新写操作将立即被拒绝。</span>
        </n-popconfirm>
      </div>
    </div>
  </section>
</template>

<style scoped>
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

.grant-create-row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.inline-field {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.grant-hours-input {
  width: 84px;
}

.grant-created-box,
.grant-row {
  padding: 7px 9px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-bar);
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.grant-created-box {
  border-color: var(--accent-border);
}

.grant-path-row {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.grant-path {
  flex: 1 1 auto;
  min-width: 120px;
  padding: 3px 7px;
  border-radius: var(--radius-ui);
  background: var(--bg-code);
  border: 1px solid var(--border-edge);
  font-size: 11px;
  word-break: break-all;
}

.grant-note {
  line-height: 1.45;
}

.grant-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.grant-row {
  flex-direction: row;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}

.grant-row-main {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
  flex: 1 1 auto;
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
</style>
