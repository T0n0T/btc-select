<script setup lang="ts">
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  HelpCircle,
  Loader2,
  Pause,
  PauseCircle,
  Play,
  RotateCcw,
  Trash2,
} from '@lucide/vue';
import { NPopover } from 'naive-ui';
import { computed, onBeforeUnmount, ref } from 'vue';
import CoinBadge from '@/components/CoinBadge.vue';
import { useAppStore } from '@/stores/app';
import { clampProgress, formatUtcDate, getDataState } from '@/utils/format';

const store = useAppStore();
const confirmDeleteSymbol = ref<string>('');
let confirmTimer: number | null = null;

const allDataSymbols = computed(() => {
  return Array.from(new Set([...store.watchlist, ...Object.keys(store.dataMap)]));
});

const syncableCount = computed(() => store.checkedSymbols.size);

function isCheckDisabled(symbol: string): boolean {
  if (!store.watchlist.includes(symbol)) return true;
  const st = getDataState(store.dataMap[symbol]);
  return st === 'syncing' || st === 'paused';
}

function requestDeleteConfirm(symbol: string) {
  confirmDeleteSymbol.value = symbol;
  if (confirmTimer !== null) window.clearTimeout(confirmTimer);
  confirmTimer = window.setTimeout(() => {
    confirmDeleteSymbol.value = '';
  }, 4500);
}

async function confirmDelete(symbol: string) {
  confirmDeleteSymbol.value = '';
  if (confirmTimer !== null) {
    window.clearTimeout(confirmTimer);
    confirmTimer = null;
  }
  await store.deleteSymbolData(symbol);
}

onBeforeUnmount(() => {
  if (confirmTimer !== null) window.clearTimeout(confirmTimer);
});

async function handleSyncSelected() {
  const list = Array.from(store.checkedSymbols);
  await store.syncSymbols(list);
}
</script>

<template>
  <div class="flat-sec-head">
    <div class="flat-sec-title-group">
      <h2 class="flat-sec-title">数据管理</h2>
      <span class="sub">OKX 15 分钟 OHLCV · 本地聚合 4 小时与日线</span>
      <n-popover trigger="hover" placement="bottom-start" :style="{ maxWidth: '340px' }">
        <template #trigger>
          <button type="button" class="help-icon-btn" aria-label="本地历史数据说明">
            <HelpCircle :size="13" aria-hidden="true" />
          </button>
        </template>
        <div class="popover-note">
          <b>本地历史数据说明</b>
          <p>
            未下载历史数据的合约在联网时仍可直接在线预览各周期 K 线（不写入本地缓存）。勾选合约并同步后，将拉取 OKX 可获得的完整 15 分钟历史并本地聚合 4 小时与日线，用于离线看盘、信号回放与模型训练。移除自选只停止盯盘并从悬浮条隐藏，本地数据仍保留在此管理。
          </p>
        </div>
      </n-popover>
    </div>

    <div class="actions-row">
      <button type="button" class="ui-link dim" @click="store.selectAllSyncable">全选可同步</button>
      <button v-if="syncableCount > 0" type="button" class="ui-link dim" @click="store.clearChecked">
        清空
      </button>
      <button
        type="button"
        class="ui-btn strong"
        :disabled="syncableCount === 0 || store.isBusy('sync')"
        @click="handleSyncSelected"
      >
        <Download :size="12" aria-hidden="true" />
        <span>同步所选 (<span class="mono">{{ syncableCount }}</span>)</span>
      </button>
    </div>
  </div>

  <div v-if="allDataSymbols.length > 0" class="flat-table-frame">
    <div class="table-scroll">
      <table class="data-table flat-table">
        <thead>
          <tr>
            <th>选择合约</th>
            <th class="extra-col">本地覆盖范围 (UTC)</th>
            <th>缺口</th>
            <th>同步进度 / 状态</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="sym in allDataSymbols" :key="sym">
            <td>
              <label class="check-row">
                <input
                  type="checkbox"
                  :checked="store.checkedSymbols.has(sym)"
                  :disabled="isCheckDisabled(sym)"
                  @change="
                    (e) => store.toggleChecked(sym, (e.target as HTMLInputElement).checked)
                  "
                />
                <CoinBadge :symbol="sym" :size="17" />
                <span v-if="!store.watchlist.includes(sym)" class="status-tag dim">
                  已移出自选
                </span>
              </label>
            </td>
            <td class="extra-col dim">
              <template v-if="store.dataMap[sym]?.start && store.dataMap[sym]?.end">
                {{ formatUtcDate(store.dataMap[sym].start) }} 至
                {{ formatUtcDate(store.dataMap[sym].end) }}
                <span class="minor">({{ store.dataMap[sym].count.toLocaleString() }} 根)</span>
              </template>
              <span v-else-if="(store.dataMap[sym]?.count ?? 0) > 0">
                {{ store.dataMap[sym].count.toLocaleString() }} 根
              </span>
              <span v-else>—</span>
            </td>
            <td>
              <template v-if="(store.dataMap[sym]?.count ?? 0) > 0">
                <span :class="store.dataMap[sym].gaps > 0 ? 'gold' : 'dim'">
                  {{ store.dataMap[sym].gaps }}
                </span>
              </template>
              <span v-else class="dim">—</span>
            </td>
            <td>
              <template v-if="getDataState(store.dataMap[sym]) === 'syncing'">
                <div class="progress-cell">
                  <span class="gold status-inline mono">
                    <Loader2 :size="12" class="spin" aria-hidden="true" />
                    同步中 {{ Math.round(clampProgress(store.dataMap[sym]?.progress)) }}%
                  </span>
                  <span class="progress-track">
                    <i
                      class="progress-fill"
                      :style="{ width: `${clampProgress(store.dataMap[sym]?.progress)}%` }"
                    />
                  </span>
                </div>
              </template>
              <template v-else-if="getDataState(store.dataMap[sym]) === 'paused'">
                <div class="progress-cell">
                  <span class="sky status-inline mono">
                    <PauseCircle :size="12" aria-hidden="true" />
                    已暂停 {{ Math.round(clampProgress(store.dataMap[sym]?.progress)) }}%
                  </span>
                  <span class="progress-track">
                    <i
                      class="progress-fill"
                      :style="{ width: `${clampProgress(store.dataMap[sym]?.progress)}%` }"
                    />
                  </span>
                </div>
              </template>
              <template v-else-if="getDataState(store.dataMap[sym]) === 'error'">
                <span class="danger status-inline" :title="store.dataMap[sym]?.error">
                  <AlertTriangle :size="12" aria-hidden="true" />
                  同步失败{{ store.dataMap[sym]?.error ? `：${store.dataMap[sym].error}` : '' }}
                </span>
              </template>
              <template v-else-if="getDataState(store.dataMap[sym]) === 'synced'">
                <span class="status-tag ok">
                  <CheckCircle2 :size="11" aria-hidden="true" />
                  已同步
                </span>
              </template>
              <template v-else>
                <span class="dim">待下载</span>
              </template>
            </td>
            <td>
              <div class="actions-row" style="justify-content: flex-end">
                <button
                  v-if="getDataState(store.dataMap[sym]) === 'syncing'"
                  type="button"
                  class="ui-link"
                  :disabled="store.isBusy(`pause_sync:${sym}`)"
                  @click="store.pauseSync(sym)"
                >
                  <Pause :size="12" aria-hidden="true" />
                  暂停
                </button>
                <button
                  v-else-if="getDataState(store.dataMap[sym]) === 'paused'"
                  type="button"
                  class="ui-link"
                  :disabled="store.isBusy(`resume_sync:${sym}`)"
                  @click="store.resumeSync(sym)"
                >
                  <Play :size="12" aria-hidden="true" />
                  续传
                </button>
                <button
                  v-else-if="getDataState(store.dataMap[sym]) === 'error'"
                  type="button"
                  class="ui-link gold"
                  :disabled="store.isBusy('sync')"
                  @click="store.syncSymbols([sym])"
                >
                  <RotateCcw :size="12" aria-hidden="true" />
                  重试
                </button>

                <template
                  v-if="
                    (store.dataMap[sym]?.count ?? 0) > 0 &&
                    getDataState(store.dataMap[sym]) !== 'syncing' &&
                    getDataState(store.dataMap[sym]) !== 'paused'
                  "
                >
                  <button
                    v-if="confirmDeleteSymbol === sym"
                    type="button"
                    class="ui-link danger"
                    :disabled="store.isBusy(`delete_data:${sym}`)"
                    @click="confirmDelete(sym)"
                  >
                    <Trash2 :size="12" aria-hidden="true" />
                    确认删除历史（保留研究快照）
                  </button>
                  <button
                    v-else
                    type="button"
                    class="ui-link dim"
                    @click="requestDeleteConfirm(sym)"
                  >
                    <Trash2 :size="12" aria-hidden="true" />
                    删除数据
                  </button>
                </template>
                <span v-else-if="getDataState(store.dataMap[sym]) === 'empty'" class="dim"> — </span>
              </div>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>

  <p v-else class="sub">暂无可管理的历史数据，请先在「自选看盘」中添加至少一个合约。</p>
</template>

<style scoped>
.check-row {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  cursor: pointer;
}

.check-row input[type='checkbox'] {
  accent-color: var(--gold);
  margin: 0;
  cursor: pointer;
}

.status-inline {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.progress-cell {
  display: inline-flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 4px;
}
</style>
