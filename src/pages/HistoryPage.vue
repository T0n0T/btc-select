<script setup lang="ts">
import {
  CandlestickChart,
  ChevronLeft,
  ChevronRight,
  HelpCircle,
  RefreshCw,
} from '@lucide/vue';
import { NPopover } from 'naive-ui';
import { computed, ref, shallowRef, watch } from 'vue';
import { formatIpcError, ipcRequest } from '@/api/ipc';
import CoinBadge from '@/components/CoinBadge.vue';
import SegmentedControl from '@/components/SegmentedControl.vue';
import { useAppStore } from '@/stores/app';
import type { SignalPage, SignalResult } from '@/types/ipc';
import {
  formatBeijingTime,
  formatPrice,
  formatProbabilityPercent,
  formatRatePercent,
} from '@/utils/format';

type ResultFilter = 'ALL' | SignalResult;

const RESULT_OPTIONS: readonly { value: ResultFilter; label: string }[] = [
  { value: 'ALL', label: '全部' },
  { value: 'pending', label: '跟踪中' },
  { value: 'hit', label: '命中' },
  { value: 'miss', label: '未命中' },
];

const store = useAppStore();

const filterSymbol = ref<string>('ALL');
const filterResult = ref<ResultFilter>('ALL');

const limit = 50;
const page = ref(1);
const response = shallowRef<SignalPage | null>(null);
const loading = ref(false);
const error = ref('');
const retry = ref(0);

const symbolChoices = computed(() =>
  Array.from(new Set([...store.watchlist, ...(response.value?.symbols ?? [])])),
);
const sortedSignals = computed(() => response.value?.items ?? []);
const pages = computed(() => Math.ceil((response.value?.total ?? 0) / limit));

watch([filterSymbol, filterResult], () => {
  page.value = 1;
});

watch(
  [filterSymbol, filterResult, page, () => store.generation, () => store.signalRevision, retry],
  async ([symbol, result, current], _, onCleanup) => {
    let stale = false;
    onCleanup(() => {
      stale = true;
    });
    loading.value = true;
    error.value = '';
    try {
      const data = await ipcRequest('signal_page', {
        symbol: symbol === 'ALL' ? undefined : symbol,
        result: result === 'ALL' ? undefined : result,
        page: current,
        limit,
      });
      if (stale) return;
      response.value = data;
      page.value = data.page;
    } catch (err) {
      if (!stale) error.value = formatIpcError(err);
    } finally {
      if (!stale) loading.value = false;
    }
  },
  { immediate: true },
);

const summaryStats = computed(() => {
  const { hit = 0, miss = 0, pending = 0 } = response.value?.counts ?? {};
  const settled = hit + miss;
  return {
    total: response.value?.total ?? 0,
    pending,
    hit,
    miss,
    hitRate: settled > 0 ? hit / settled : null,
  };
});

function resultLabel(result: SignalResult): { text: string; tone: string } {
  if (result === 'hit') return { text: '命中', tone: 'ok' };
  if (result === 'miss') return { text: '未命中', tone: 'danger' };
  return { text: '跟踪中', tone: 'sky' };
}
</script>

<template>
  <div class="flat-page history-page">
    <!-- Unified Filter + Inline KPI Toolbar -->
    <div class="view-toolbar history-toolbar">
      <div class="toolbar-left">
        <SegmentedControl
          :model-value="filterResult"
          :options="RESULT_OPTIONS"
          label="筛选状态"
          small
          @update:model-value="(val: ResultFilter) => (filterResult = val)"
        />

        <select v-model="filterSymbol" class="ui-select" aria-label="筛选合约">
          <option value="ALL">全部合约</option>
          <option v-for="sym in symbolChoices" :key="sym" :value="sym">{{ sym }}</option>
        </select>

        <n-popover trigger="hover" placement="bottom-start" :style="{ maxWidth: '340px' }">
          <template #trigger>
            <button type="button" class="help-icon-btn" aria-label="转折成功判定规则">
              <HelpCircle :size="13" aria-hidden="true" />
            </button>
          </template>
          <div class="popover-note">
            <b>如何判断转折成功（24 小时结算）</b>
            <p>
              以 15 分钟信号收盘价为基准，在后续 24 小时（6 根 4 小时线）中，至少 4 根收在有利方向，且第 6 根较信号价有利移动至少 0.5 倍信号当时的 4 小时 ATR。
            </p>
          </div>
        </n-popover>
      </div>

      <div v-if="!loading && !error" class="history-kpis mono">
        <span class="kpi-item">
          <span class="dim">共</span>
          <b>{{ summaryStats.total }}</b>
        </span>
        <span class="kpi-sep" aria-hidden="true" />
        <span class="kpi-item">
          <span class="dim">跟踪</span>
          <b class="sky">{{ summaryStats.pending }}</b>
        </span>
        <span class="kpi-sep" aria-hidden="true" />
        <span class="kpi-item">
          <span class="dim">命中</span>
          <b class="ok">{{ summaryStats.hit }}</b>
        </span>
        <span class="kpi-sep" aria-hidden="true" />
        <span class="kpi-item">
          <span class="dim">未命中</span>
          <b class="danger">{{ summaryStats.miss }}</b>
        </span>
        <template v-if="summaryStats.hitRate !== null">
          <span class="kpi-sep" aria-hidden="true" />
          <span class="kpi-item">
            <span class="dim">命中率</span>
            <b :class="summaryStats.hitRate >= 0.5 ? 'ok' : 'gold'">
              {{ formatRatePercent(summaryStats.hitRate) }}
            </b>
          </span>
        </template>
      </div>
    </div>

    <!-- Main Ledger Body -->
    <div v-if="loading" class="view-empty">
      <span class="sub">读取信号记录中…</span>
    </div>

    <div v-else-if="error" class="view-empty">
      <div class="view-empty-inner">
        <span class="danger">{{ error }}</span>
        <button type="button" class="ui-link" style="margin-left: 8px" @click="retry++">
          <RefreshCw :size="12" aria-hidden="true" />
          重试
        </button>
      </div>
    </div>

    <div v-else-if="sortedSignals.length > 0" class="view-scroll">
      <table class="data-table flat-table history-table">
        <thead>
          <tr>
            <th>合约</th>
            <th>触发时间 (北京)</th>
            <th>预测</th>
            <th class="extra-col">信号价</th>
            <th class="extra-col">版本</th>
            <th>来源</th>
            <th>结果</th>
            <th>图表</th>
          </tr>
        </thead>
        <tbody>
          <tr
            v-for="(sig, idx) in sortedSignals"
            :key="`${sig.symbol}-${sig.time}-${sig.side}-${idx}`"
          >
            <td>
              <button
                type="button"
                class="coin-row-btn"
                :title="`打开 ${sig.symbol} K 线`"
                @click="store.openChartModal(sig.symbol)"
              >
                <CoinBadge :symbol="sig.symbol" :size="17" />
              </button>
            </td>
            <td class="mono" :title="formatBeijingTime(sig.time, 'YYYY-MM-DD HH:mm:ss')">
              {{ formatBeijingTime(sig.time, 'MM/DD HH:mm') }}
            </td>
            <td class="mono" :class="sig.side === 'B' ? 'gain' : 'loss'">
              <b>{{ sig.side }} {{ formatProbabilityPercent(sig.probability) }}</b>
            </td>
            <td class="extra-col mono">{{ formatPrice(sig.symbol, sig.price) }}</td>
            <td class="extra-col dim mono">{{ sig.version || '—' }}</td>
            <td>
              <span v-if="sig.offline" class="status-tag gold">离线补算</span>
              <span v-else class="dim">在线</span>
            </td>
            <td>
              <span class="status-tag" :class="resultLabel(sig.result).tone">
                {{ resultLabel(sig.result).text }}
              </span>
            </td>
            <td>
              <button
                type="button"
                class="ui-btn row-kline-btn"
                :title="`查看 ${sig.symbol} K 线`"
                @click="store.openChartModal(sig.symbol)"
              >
                <CandlestickChart :size="12" aria-hidden="true" />
                <span>K线</span>
              </button>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-else class="view-empty">
      <div class="view-empty-inner">
        <b>暂无信号记录</b>
        <p class="sub sub-para">
          {{
            !response?.symbols.length
              ? '已启用且通过封存验证的模型会在每根 15 分钟 K 线收盘时评估候选；同一轮趋势仅提醒一次，离线恢复后按时间顺序补算。'
              : '当前筛选条件下没有匹配的信号记录。'
          }}
        </p>
      </div>
    </div>

    <!-- Slim Pagination Footer -->
    <div v-if="!loading && !error && pages > 1" class="view-pagination">
      <span class="sub mono">共 {{ summaryStats.total }} 条 · 第 {{ page }} / {{ pages }} 页</span>
      <div class="actions-row">
        <button type="button" class="ui-btn" :disabled="page <= 1" @click="page--">
          <ChevronLeft :size="13" aria-hidden="true" />
          <span>上一页</span>
        </button>
        <button type="button" class="ui-btn" :disabled="page >= pages" @click="page++">
          <span>下一页</span>
          <ChevronRight :size="13" aria-hidden="true" />
        </button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.history-toolbar {
  min-height: 44px;
}

.history-kpis {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  font-size: 12px;
  flex-wrap: wrap;
}

.kpi-item {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.kpi-sep {
  width: 1px;
  height: 11px;
  background: var(--border-ctrl);
}

.history-table th,
.history-table td {
  padding: 8px 14px;
  font-size: 12.5px;
}

.history-table th {
  padding: 7px 14px;
  font-size: 11px;
}

.coin-row-btn {
  display: inline-flex;
  align-items: center;
}

.row-kline-btn {
  padding: 2px 7px;
  font-size: 11.5px;
  gap: 4px;
}

.view-pagination {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 6px 16px;
  min-height: 36px;
  background: var(--bg-bar);
  border-top: 1px solid var(--border-edge);
  flex: none;
}

@media (max-width: 920px) {
  .history-table th,
  .history-table td {
    padding: 7px 10px;
  }
}
</style>
