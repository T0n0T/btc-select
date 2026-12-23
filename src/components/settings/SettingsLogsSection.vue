<script setup lang="ts">
import { Copy, FolderOpen, RotateCcw } from '@lucide/vue';
import { NPopconfirm } from 'naive-ui';
import { onMounted, ref } from 'vue';
import {
  clearLog,
  formatIpcError,
  getLogsInfo,
  openLogsDir,
  readLogTail,
  type LogStreamName,
  type LogsInfo,
} from '@/api/ipc';
import { useAppStore } from '@/stores/app';

const store = useAppStore();
const logsInfo = ref<LogsInfo | null>(null);
const activeLogName = ref<LogStreamName>('desktop');
const logContent = ref('');
const logSize = ref(0);
const logLoading = ref(false);
const logError = ref('');

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

async function refreshLogs(target: LogStreamName = activeLogName.value): Promise<void> {
  activeLogName.value = target;
  logLoading.value = true;
  logError.value = '';
  try {
    const [info, tail] = await Promise.all([getLogsInfo(), readLogTail(target, 250)]);
    logsInfo.value = info;
    logContent.value = tail.content;
    logSize.value = tail.size;
  } catch (err) {
    logError.value = formatIpcError(err);
  } finally {
    logLoading.value = false;
  }
}

async function handleOpenLogsDir(): Promise<void> {
  try {
    await openLogsDir();
  } catch (err) {
    store.setFeedback(formatIpcError(err), 'error');
  }
}

async function handleCopyText(text: string, label: string): Promise<void> {
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    store.setFeedback(`已复制${label}`, 'success');
  } catch (err) {
    store.setFeedback(`复制失败：${formatIpcError(err)}`, 'error');
  }
}

async function handleClearLog(): Promise<void> {
  try {
    await clearLog(activeLogName.value);
    store.setFeedback(`已清空 ${activeLogName.value}.log`, 'success');
    await refreshLogs(activeLogName.value);
  } catch (err) {
    store.setFeedback(formatIpcError(err), 'error');
  }
}

onMounted(() => {
  void refreshLogs('desktop');
});
</script>

<template>
  <div class="flat-sec-head">
    <div class="flat-sec-title-group">
      <h2 class="flat-sec-title">日志与诊断</h2>
      <span class="sub">自动轮转（单文件 5 MB，最多保留 2 份备份），不记录令牌与高频行情</span>
    </div>
    <div class="actions-row">
      <button type="button" class="ui-btn" :disabled="logLoading" @click="refreshLogs(activeLogName)">
        <RotateCcw :size="12" aria-hidden="true" />
        <span>刷新</span>
      </button>
      <button type="button" class="ui-btn" @click="handleOpenLogsDir">
        <FolderOpen :size="12" aria-hidden="true" />
        <span>打开日志目录</span>
      </button>
    </div>
  </div>

  <div class="logs-meta-row">
    <code class="logs-dir mono">{{ logsInfo?.dir || '正在读取日志目录…' }}</code>
    <button
      type="button"
      class="ui-link"
      :disabled="!logsInfo?.dir"
      @click="handleCopyText(logsInfo?.dir || '', '日志目录路径')"
    >
      <Copy :size="11" aria-hidden="true" />
      <span>复制路径</span>
    </button>
  </div>

  <div class="logs-toolbar">
    <div class="actions-row" style="gap: 6px">
      <button
        type="button"
        class="ui-btn"
        :class="{ active: activeLogName === 'desktop' }"
        @click="refreshLogs('desktop')"
      >
        <span>desktop.log</span>
        <span class="sub mono">桌面/IPC</span>
      </button>
      <button
        type="button"
        class="ui-btn"
        :class="{ active: activeLogName === 'engine' }"
        @click="refreshLogs('engine')"
      >
        <span>engine.log</span>
        <span class="sub mono">Python 引擎</span>
      </button>
      <span class="sub mono">{{ formatBytes(logSize) }} · 最近 250 行</span>
    </div>
    <div class="actions-row" style="gap: 8px">
      <button
        type="button"
        class="ui-link"
        :disabled="!logContent"
        @click="handleCopyText(logContent, '当前日志内容')"
      >
        <Copy :size="11" aria-hidden="true" />
        <span>复制内容</span>
      </button>
      <n-popconfirm positive-text="确认清空" negative-text="取消" @positive-click="handleClearLog">
        <template #trigger>
          <button type="button" class="ui-link danger">清空</button>
        </template>
        <span>确认清空 {{ activeLogName }}.log 及其轮转备份？此操作无法撤销。</span>
      </n-popconfirm>
    </div>
  </div>

  <div v-if="logError" class="sub danger">{{ logError }}</div>
  <pre v-else class="logs-viewer mono">{{ logContent || (logLoading ? '正在读取日志…' : '暂无日志记录') }}</pre>
</template>

<style scoped>
.logs-meta-row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 8px;
}

.logs-dir {
  flex: 1 1 240px;
  min-width: 0;
  padding: 5px 8px;
  border-radius: var(--radius-ui);
  border: 1px solid var(--border-edge);
  background: var(--bg-code);
  font-size: 11px;
  word-break: break-all;
}

.logs-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 8px;
}

.logs-viewer {
  margin: 0;
  padding: 10px 12px;
  max-height: 280px;
  overflow: auto;
  border-radius: var(--radius-ui);
  border: 1px solid var(--border-edge);
  background: var(--bg-code);
  color: var(--text-light);
  font-size: 11px;
  line-height: 1.5;
  white-space: pre-wrap;
  word-break: break-all;
}
</style>
