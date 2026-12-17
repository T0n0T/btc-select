<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted } from 'vue';
import { resizeTickerWindow, startWindowDragging } from '@/api/ipc';
import CoinBadge from '@/components/CoinBadge.vue';
import { useAppStore } from '@/stores/app';
import {
  formatBeijingTime,
  formatChange,
  formatPrice,
  formatProbabilityPercent,
  getActiveTickerSignal,
  getTrendDisplay,
} from '@/utils/format';

const store = useAppStore();
let observer: ResizeObserver | undefined;

onMounted(() => {
  void store.connect('ticker');
  observer = new ResizeObserver(() => {
    if (!store.snapshot || !store.capacity) return;
    const rows = Math.max(1, store.watchlist.length);
    const height = 8 + 38 * Math.min(rows, store.capacity);
    if (window.innerWidth !== 435 || window.innerHeight !== height) {
      void resizeTickerWindow(rows);
    }
  });
  observer.observe(document.documentElement);
});

onBeforeUnmount(() => {
  store.disconnect();
  observer?.disconnect();
});

const referenceNowMs = computed(() =>
  Math.max(store.nowTickMs, store.latestQuoteAt || 0),
);

function handleGripDrag() {
  void startWindowDragging();
}

function getRowData(symbol: string) {
  const quote = store.quotes[symbol];
  const hasData = Boolean(store.trends[symbol]);
  const trend = getTrendDisplay(store.trends[symbol], hasData);
  const activeSignal = getActiveTickerSignal(
    symbol,
    store.signals,
    store.threshold,
    referenceNowMs.value,
  );
  const rowOnline = Boolean(quote?.online) && !store.ipcError;
  return { symbol, quote, trend, activeSignal, rowOnline };
}

const rows = computed(() => store.watchlist.map(getRowData));
</script>

<template>
  <div class="ticker-shell" role="region" aria-label="BTC Select 悬浮行情条">
    <span
      class="ticker-grip"
      title="拖动悬浮条"
      @pointerdown.left.prevent="handleGripDrag"
    />

    <template v-if="store.watchlist.length > 0">
      <button
        v-for="row in rows"
        :key="row.symbol"
        class="ticker-row"
        :title="
          row.quote && !row.rowOnline
            ? `离线 · 最后更新 ${formatBeijingTime(row.quote.at, 'HH:mm:ss')}`
            : `点击在主窗口查看 ${row.symbol}`
        "
        @click="store.openMainFromTicker(row.symbol)"
      >
        <CoinBadge :symbol="row.symbol" :size="20" />

        <b>{{ formatPrice(row.symbol, row.quote?.price) }}</b>

        <span
          :class="
            !row.quote
              ? 'dim'
              : row.quote.change > 0
                ? 'gain'
                : row.quote.change < 0
                  ? 'loss'
                  : 'dim'
          "
        >
          {{ formatChange(row.quote?.change) }}
        </span>

        <span v-if="!row.quote" class="dim">等待</span>
        <span v-else-if="!row.rowOnline" class="gold">离线</span>
        <span
          v-else-if="row.trend"
          :class="row.trend.tone"
        >
          {{ row.trend.arrow }} {{ row.trend.label }}
        </span>
        <span v-else class="dim">—</span>

        <span class="sigbox">
          <span
            v-if="row.activeSignal"
            class="signal-pill"
            :class="row.activeSignal.side === 'B' ? 'gain' : 'loss'"
            :title="
              row.activeSignal.offline
                ? '离线补算有效信号'
                : '当前 15 分钟有效转折预测'
            "
          >
            {{ row.activeSignal.side }}
            {{ formatProbabilityPercent(row.activeSignal.probability) }}
          </span>
          <span
            v-else-if="row.quote && !row.rowOnline"
            class="gold minor"
          >
            {{ formatBeijingTime(row.quote.at, 'HH:mm') }}
          </span>
          <span v-else class="dim">—</span>
        </span>
      </button>
    </template>

    <button
      v-else-if="store.ipcError && !store.snapshot"
      class="ticker-empty"
      @click="store.openMainFromTicker()"
    >
      未连接服务 · 点击打开主窗口
    </button>

    <button
      v-else
      class="ticker-empty"
      @click="store.openMainFromTicker()"
    >
      ＋ 添加自选合约
    </button>
  </div>
</template>

<style scoped>
.sigbox {
  display: inline-flex;
  justify-content: flex-end;
  align-items: center;
}
</style>
