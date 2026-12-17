<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue';
import CoinBadge from '@/components/CoinBadge.vue';
import KlineChart from '@/components/KlineChart.vue';
import { useAppStore } from '@/stores/app';
import type { Period } from '@/types/ipc';
import {
  clampProgress,
  formatChange,
  formatPrice,
  formatProbabilityPercent,
  getActiveTickerSignal,
  getDataState,
  getTrendDisplay,
} from '@/utils/format';

const store = useAppStore();

const searching = ref(false);
const query = ref('');
const searchInputRef = ref<HTMLInputElement | null>(null);

const PERIODS: { value: Period; label: string }[] = [
  { value: '15m', label: '15 分钟' },
  { value: '4h', label: '4 小时' },
  { value: '1d', label: '日线' },
];

const atCapacity = computed(
  () => store.capacity > 0 && store.watchlist.length >= store.capacity,
);

const matchingMarkets = computed(() => {
  const q = query.value.trim().toUpperCase();
  const watchSet = new Set(store.watchlist);
  return store.markets.filter((sym) => {
    if (watchSet.has(sym)) return false;
    return !q || sym.toUpperCase().includes(q);
  });
});

const visibleMarkets = computed(() => matchingMarkets.value.slice(0, 30));

watch(searching, async (open) => {
  if (open) {
    query.value = '';
    await nextTick();
    searchInputRef.value?.focus();
  }
});

function getModelSummary(symbol: string): { text: string; pendingText: string } {
  const list = store.models.filter((m) => m.symbol === symbol);
  const active = list.find((m) => m.active);
  const pending = list.find((m) => m.pending);
  if (!active && !pending) return { text: '—', pendingText: '' };
  const text = active ? `${active.strategy} ${active.version}` : `${pending!.strategy} ${pending!.version}`;
  const pendingText = active && pending ? `→ ${pending.version}` : pending ? '待接管' : '';
  return { text, pendingText };
}

function getDataCell(symbol: string) {
  const d = store.dataMap[symbol];
  const state = getDataState(d);
  const pct = Math.round(clampProgress(d?.progress));
  if (state === 'syncing') return { kind: 'syncing' as const, label: `同步中 ${pct}%` };
  if (state === 'paused') return { kind: 'paused' as const, label: `已暂停 ${pct}%` };
  if (state === 'error') return { kind: 'error' as const, label: '同步失败 ↗' };
  if (state === 'synced') {
    if (d && d.gaps > 0) return { kind: 'gaps' as const, label: `缺 ${d.gaps} 处 ↗` };
    return { kind: 'synced' as const, label: '已同步' };
  }
  return { kind: 'empty' as const, label: '待下载 ↗' };
}

async function handleAdd(symbol: string) {
  const ok = await store.addSymbol(symbol);
  if (ok) {
    searching.value = false;
  }
}

const selectedData = computed(() =>
  store.selectedSymbol ? store.dataMap[store.selectedSymbol] : undefined,
);

const selectedActiveSignal = computed(() => {
  if (!store.selectedSymbol) return null;
  return getActiveTickerSignal(
    store.selectedSymbol,
    store.signals,
    store.threshold,
    store.nowTickMs,
  );
});
</script>

<template>
  <div class="page-stack">
    <div class="page-title-row">
      <div class="page-title">
        <span>自选合约</span>
        <span class="sub mono">
          {{ store.capacity > 0 ? `${store.watchlist.length} / ${store.capacity}` : `${store.watchlist.length} 个` }}
        </span>
      </div>
      <button class="ui-btn strong" @click="searching = !searching">
        {{ searching ? '收起搜索' : '＋ 添加自选' }}
      </button>
    </div>

    <div v-if="searching" class="search-panel">
      <div class="search-top">
        <input
          ref="searchInputRef"
          v-model="query"
          type="search"
          class="ui-input"
          placeholder="搜索 OKX 永续币种（如 SOL、DOGE）"
          aria-label="搜索币种"
        />
        <span v-if="atCapacity" class="gold sub">
          已达悬浮条屏幕上限（{{ store.capacity }} 个），请先移除已有合约再添加。
        </span>
        <span v-else class="sub">
          搜索 OKX USDT 永续合约，新增后先显示实时行情，不自动下载完整历史。
        </span>
      </div>

      <div class="market-chips">
        <button
          v-for="sym in visibleMarkets"
          :key="sym"
          class="ui-btn"
          :disabled="atCapacity || store.isBusy(`add:${sym}`)"
          @click="handleAdd(sym)"
        >
          ＋ {{ sym }}
        </button>
        <span v-if="visibleMarkets.length === 0" class="sub">
          {{ store.markets.length === 0 ? '暂无可搜索合约列表，等待快照同步…' : '没有匹配的未关注合约' }}
        </span>
        <span v-else-if="matchingMarkets.length > visibleMarkets.length" class="sub">
          仅显示前 {{ visibleMarkets.length }} 个，共 {{ matchingMarkets.length }} 个匹配（请继续输入关键词筛选）
        </span>
      </div>
    </div>

    <div v-if="store.watchlist.length > 0" class="group-card">
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>合约</th>
              <th>最新价</th>
              <th>24h</th>
              <th>趋势</th>
              <th class="extra-col">策略版本</th>
              <th>历史数据</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="sym in store.watchlist"
              :key="sym"
              :class="{ chosen: sym === store.selectedSymbol }"
              @click="store.selectedSymbol = sym"
            >
              <td>
                <button class="coin-row-btn" @click.stop="store.selectedSymbol = sym">
                  <CoinBadge :symbol="sym" />
                </button>
              </td>
              <td>
                <template v-if="store.quotes[sym]">
                  <span>{{ formatPrice(sym, store.quotes[sym].price) }}</span>
                  <span v-if="store.ipcError || !store.quotes[sym].online" class="status-tag gold" style="margin-left: 5px">
                    离线
                  </span>
                </template>
                <span v-else class="dim">—</span>
              </td>
              <td>
                <span
                  v-if="store.quotes[sym]"
                  :class="
                    store.quotes[sym].change > 0
                      ? 'gain'
                      : store.quotes[sym].change < 0
                        ? 'loss'
                        : 'dim'
                  "
                >
                  {{ formatChange(store.quotes[sym].change) }}
                </span>
                <span v-else class="dim">—</span>
              </td>
              <td>
                <template v-if="getTrendDisplay(store.trends[sym], (store.dataMap[sym]?.count ?? 0) > 0)">
                  <span :class="getTrendDisplay(store.trends[sym], true)!.tone">
                    {{ getTrendDisplay(store.trends[sym], true)!.arrow }}
                    {{ getTrendDisplay(store.trends[sym], true)!.label }}
                  </span>
                </template>
                <span v-else class="dim">—</span>
              </td>
              <td class="extra-col">
                <span class="dim">{{ getModelSummary(sym).text }}</span>
                <span v-if="getModelSummary(sym).pendingText" class="gold minor" style="margin-left: 4px">
                  {{ getModelSummary(sym).pendingText }}
                </span>
              </td>
              <td>
                <span v-if="getDataCell(sym).kind === 'synced'" class="gain">已同步</span>
                <button
                  v-else
                  class="ui-link"
                  :class="{
                    gold: getDataCell(sym).kind === 'syncing' || getDataCell(sym).kind === 'paused' || getDataCell(sym).kind === 'gaps',
                    loss: getDataCell(sym).kind === 'error',
                  }"
                  @click.stop="store.jumpToManageData(sym)"
                >
                  {{ getDataCell(sym).label }}
                </button>
              </td>
              <td>
                <button
                  class="ui-link dim"
                  :disabled="store.isBusy(`remove:${sym}`)"
                  @click.stop="store.removeSymbol(sym)"
                >
                  移除
                </button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div v-else class="panel-card">
      <div class="line-between">
        <div>
          <b>暂无自选合约</b>
          <p class="sub sub-para">搜索 OKX USDT 永续合约，添加第一条自选即可开始实时盯盘。</p>
        </div>
        <button class="ui-btn strong" @click="searching = true">＋ 添加自选</button>
      </div>
    </div>

    <div v-if="store.selectedSymbol" class="chart-section">
      <div class="line-between" style="margin-bottom: 6px">
        <div class="actions-row">
          <b>{{ store.selectedSymbol }} / USDT</b>
          <span class="dim minor">永续</span>
          <span
            v-if="selectedActiveSignal"
            class="signal-pill"
            :class="selectedActiveSignal.side === 'B' ? 'gain' : 'loss'"
          >
            {{ selectedActiveSignal.side }} {{ formatProbabilityPercent(selectedActiveSignal.probability) }}
          </span>
        </div>

        <div class="period-tabs" role="tablist" aria-label="K线周期">
          <button
            v-for="p in PERIODS"
            :key="p.value"
            :class="{ on: store.selectedPeriod === p.value }"
            @click="store.selectedPeriod = p.value"
          >
            {{ p.label }}
          </button>
        </div>
      </div>

      <KlineChart
        :key="store.generation"
        :symbol="store.selectedSymbol"
        :period="store.selectedPeriod"
        :data-end="selectedData?.end ?? null"
        :data-count="selectedData?.count ?? 0"
        @manage="store.jumpToManageData"
      />
    </div>
  </div>
</template>

<style scoped>
.coin-row-btn {
  display: inline-flex;
  align-items: center;
}

.chart-section {
  display: flex;
  flex-direction: column;
}
</style>
