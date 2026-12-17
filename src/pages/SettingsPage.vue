<script setup lang="ts">
import { NInputNumber, NSwitch } from 'naive-ui';
import { computed, onBeforeUnmount, ref } from 'vue';
import CoinBadge from '@/components/CoinBadge.vue';
import { useAppStore } from '@/stores/app';
import { TIERS } from '@/types/ipc';
import { clampProgress, formatUtcDate, getDataState } from '@/utils/format';

const store = useAppStore();

const confirmDeleteSymbol = ref<string>('');
const fileInputRef = ref<HTMLInputElement | null>(null);
let confirmTimer: number | null = null;

const allDataSymbols = computed(() => {
  return Array.from(
    new Set([...store.watchlist, ...Object.keys(store.dataMap)]),
  );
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

async function handleThresholdChange(e: Event) {
  const val = Number((e.target as HTMLSelectElement).value);
  await store.setThreshold(val);
}

async function handleStrategyFileSelected(e: Event) {
  const input = e.target as HTMLInputElement;
  const file = input.files?.[0];
  if (!file) return;
  try {
    const source = await file.text();
    await store.importStrategy(source, file.name);
  } finally {
    input.value = '';
  }
}
</script>

<template>
  <div class="page-stack">
    <div class="page-title-row">
      <div class="page-title">
        <span class="dim">设置 /</span>
        <span>数据管理</span>
      </div>

      <div class="actions-row">
        <button class="ui-link dim" @click="store.selectAllSyncable">全选可同步</button>
        <button
          v-if="syncableCount > 0"
          class="ui-link dim"
          @click="store.clearChecked"
        >
          清空
        </button>
        <button
          class="ui-btn strong"
          :disabled="syncableCount === 0 || store.isBusy('sync')"
          @click="handleSyncSelected"
        >
          同步所选 ({{ syncableCount }})
        </button>
      </div>
    </div>

    <div class="summary-bar sub">
      <span>OKX · 15 分钟 OHLCV</span>
      <span>本地聚合 4 小时与日线 · UTC</span>
    </div>

    <div v-if="allDataSymbols.length > 0" class="group-card">
      <div class="table-scroll">
        <table class="data-table">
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
                    @change="(e) => store.toggleChecked(sym, (e.target as HTMLInputElement).checked)"
                  />
                  <CoinBadge :symbol="sym" :size="18" />
                  <span v-if="!store.watchlist.includes(sym)" class="status-tag dim">已移出自选</span>
                </label>
              </td>
              <td class="extra-col dim">
                <template v-if="store.dataMap[sym]?.start && store.dataMap[sym]?.end">
                  {{ formatUtcDate(store.dataMap[sym].start) }} 至 {{ formatUtcDate(store.dataMap[sym].end) }}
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
                    <span class="gold">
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
                    <span class="sky">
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
                  <span class="loss" :title="store.dataMap[sym]?.error">
                    同步失败{{ store.dataMap[sym]?.error ? `：${store.dataMap[sym].error}` : '' }}
                  </span>
                </template>
                <template v-else-if="getDataState(store.dataMap[sym]) === 'synced'">
                  <span class="gain">已同步</span>
                </template>
                <template v-else>
                  <span class="dim">待下载</span>
                </template>
              </td>
              <td>
                <div class="actions-row" style="justify-content: flex-end">
                  <button
                    v-if="getDataState(store.dataMap[sym]) === 'syncing'"
                    class="ui-link"
                    :disabled="store.isBusy(`pause_sync:${sym}`)"
                    @click="store.pauseSync(sym)"
                  >
                    暂停
                  </button>
                  <button
                    v-else-if="getDataState(store.dataMap[sym]) === 'paused'"
                    class="ui-link"
                    :disabled="store.isBusy(`resume_sync:${sym}`)"
                    @click="store.resumeSync(sym)"
                  >
                    续传
                  </button>
                  <button
                    v-else-if="getDataState(store.dataMap[sym]) === 'error'"
                    class="ui-link gold"
                    :disabled="store.isBusy('sync')"
                    @click="store.syncSymbols([sym])"
                  >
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
                      class="ui-link loss"
                      :disabled="store.isBusy(`delete_data:${sym}`)"
                      @click="confirmDelete(sym)"
                    >
                      确认删除
                    </button>
                    <button
                      v-else
                      class="ui-link dim"
                      @click="requestDeleteConfirm(sym)"
                    >
                      删除数据
                    </button>
                  </template>
                  <span
                    v-else-if="
                      getDataState(store.dataMap[sym]) === 'empty'
                    "
                    class="dim"
                  >
                    —
                  </span>
                </div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div v-else class="panel-card">
      <b>暂无可管理的历史数据</b>
      <p class="sub sub-para">请先在“自选合约”中添加至少一个合约。</p>
    </div>

    <!-- System & Runtime Preferences -->
    <div class="settings-grid">
      <div class="panel-card">
        <div class="line-between">
          <b>悬浮条与提醒设置</b>
        </div>
        <div class="pref-list">
          <div class="line-between">
            <span class="sub">桌面悬浮行情条窗口</span>
            <n-switch
              :value="store.tickerVisible"
              size="small"
              :loading="store.isBusy('set_ticker')"
              @update:value="(val: boolean) => store.toggleTickerWindow(val)"
            >
              <template #checked>显示中</template>
              <template #unchecked>已隐藏</template>
            </n-switch>
          </div>
          <div class="line-between">
            <span class="sub">全局 B/S 提醒门槛</span>
            <select
              :value="store.threshold"
              class="ui-select"
              aria-label="设置提醒门槛"
              @change="handleThresholdChange"
            >
              <option v-for="tier in TIERS" :key="tier" :value="tier">{{ tier }}%</option>
            </select>
          </div>
        </div>
      </div>

      <div class="panel-card">
        <div class="line-between">
          <b>CPU 训练与策略插件</b>
          <div>
            <input
              ref="fileInputRef"
              type="file"
              accept=".py"
              style="display: none"
              @change="handleStrategyFileSelected"
            />
            <button
              class="ui-link"
              :disabled="store.isBusy('import_strategy', true)"
              @click="fileInputRef?.click()"
            >
              ＋ 导入可信 Python 策略 (.py)
            </button>
          </div>
        </div>
        <div class="pref-list">
          <div class="line-between">
            <span class="sub">默认 CPU 线程限制</span>
            <n-input-number
              v-model:value="store.trainThreads"
              size="small"
              :min="1"
              :max="32"
              style="width: 96px"
              @update:value="store.saveTrainPrefs"
            />
          </div>
          <div class="line-between">
            <span class="sub">默认调参试验次数</span>
            <n-input-number
              v-model:value="store.trainTrials"
              size="small"
              :min="1"
              :max="500"
              :step="5"
              style="width: 96px"
              @update:value="store.saveTrainPrefs"
            />
          </div>
          <div class="strategies-row">
            <span class="sub">已加载策略：</span>
            <span v-for="st in store.strategies" :key="st" class="status-tag dim">{{ st }}</span>
            <span v-if="store.strategies.length === 0" class="sub">暂无</span>
          </div>
        </div>
      </div>
    </div>

    <div class="panel-card">
      <b>本地历史数据说明</b>
      <p class="sub sub-para">
        勾选合约后同步 OKX 可获得的完整 15 分钟历史数据并本地聚合 4 小时与日线。已下载合约仅补齐缺口和最新 K 线；移除自选只停止盯盘并从悬浮条隐藏，本地数据仍可在此继续管理或显式删除。
      </p>
    </div>
  </div>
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

.progress-cell {
  display: inline-flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 4px;
}

.settings-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 12px;
}

.pref-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin-top: 10px;
}

.strategies-row {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
</style>
