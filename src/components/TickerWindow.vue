<script setup lang="ts">
import { Plus, Star, WifiOff } from '@lucide/vue';
import { computed, onBeforeUnmount, onMounted } from 'vue';
import {
  resizeTickerWindow,
  showTickerContextMenu,
  startWindowDragging,
} from '@/api/ipc';
import CoinBadge from '@/components/CoinBadge.vue';
import { useAppStore } from '@/stores/app';
import { usePrefsStore } from '@/stores/prefs';
import {
  formatBeijingTime,
  formatChange,
  formatPrice,
  formatProbabilityPercent,
  getActiveTickerSignal,
  getTrendDisplay,
} from '@/utils/format';

const DRAG_THRESHOLD_PX = 6;
const TICKER_WIDTH = 276;
const TICKER_ROW_HEIGHT = 24;
const TICKER_VERTICAL_PADDING = 4;

const store = useAppStore();
const prefs = usePrefsStore();

let observer: ResizeObserver | undefined;
let stopMouseTracking: (() => void) | null = null;
let isDragging = false;

onMounted(() => {
  void store.connect('ticker');
  observer = new ResizeObserver(() => {
    if (!store.snapshot || !store.capacity) return;
    const rows = Math.max(1, store.tickerSymbols.length);
    const height = TICKER_VERTICAL_PADDING + TICKER_ROW_HEIGHT * Math.min(rows, store.capacity);
    if (
      Math.abs(window.innerWidth - TICKER_WIDTH) > 1 ||
      Math.abs(window.innerHeight - height) > 1
    ) {
      void resizeTickerWindow(rows);
    }
  });
  observer.observe(document.documentElement);
});

onBeforeUnmount(() => {
  stopMouseTracking?.();
  store.disconnect();
  observer?.disconnect();
});

const referenceNowMs = computed(() =>
  Math.max(store.nowTickMs, store.latestQuoteAt || 0),
);

function handleGripDrag() {
  stopMouseTracking?.();
  isDragging = true;
  void startWindowDragging().finally(() => {
    isDragging = false;
  });
}

function handleShellMouseDown(event: MouseEvent) {
  if (event.button !== 0) return;
  event.preventDefault();
  (event.currentTarget as HTMLElement | null)?.blur();
  stopMouseTracking?.();
  isDragging = false;

  const startX = event.clientX;
  const startY = event.clientY;

  function cleanup() {
    document.removeEventListener('mousemove', onMouseMove);
    document.removeEventListener('mouseup', cleanup);
    window.removeEventListener('blur', cleanup);
    stopMouseTracking = null;
  }

  function onMouseMove(ev: MouseEvent) {
    if (!(ev.buttons & 1)) {
      cleanup();
      return;
    }
    if (isDragging) return;
    if (
      Math.abs(ev.clientX - startX) > DRAG_THRESHOLD_PX ||
      Math.abs(ev.clientY - startY) > DRAG_THRESHOLD_PX
    ) {
      isDragging = true;
      cleanup();
      void startWindowDragging().finally(() => {
        window.setTimeout(() => {
          isDragging = false;
        }, 0);
      });
    }
  }

  stopMouseTracking = cleanup;
  document.addEventListener('mousemove', onMouseMove);
  document.addEventListener('mouseup', cleanup);
  window.addEventListener('blur', cleanup);
}

function handleRowClick(symbol?: string) {
  if (isDragging) return;
  void store.openMainFromTicker(symbol);
}

function handleContextMenu() {
  stopMouseTracking?.();
  void showTickerContextMenu();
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

const rows = computed(() => store.tickerSymbols.map(getRowData));
</script>

<template>
  <div
    class="ticker-shell"
    :class="{ 'is-transparent': prefs.tickerTransparent }"
    role="region"
    aria-label="BTC Select 悬浮行情条"
    @mousedown="handleShellMouseDown"
    @contextmenu.prevent.stop="handleContextMenu"
  >
    <span
      class="ticker-grip"
      title="拖动悬浮条（右键切换样式或隐藏）"
      @mousedown.stop
      @pointerdown.left.prevent.stop="handleGripDrag"
    />

    <template v-if="store.tickerSymbols.length > 0">
      <button
        v-for="row in rows"
        :key="row.symbol"
        class="ticker-row"
        :title="
          row.quote && !row.rowOnline
            ? `离线 · 最后更新 ${formatBeijingTime(row.quote.at, 'HH:mm:ss')}（右键隐藏）`
            : `点击在主窗口查看 ${row.symbol}（拖动移动，右键隐藏）`
        "
        @click="handleRowClick(row.symbol)"
      >
        <CoinBadge :symbol="row.symbol" :size="13" />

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
        <span v-else-if="row.trend" :class="row.trend.tone">
          {{ row.trend.arrow }} {{ row.trend.label }}
        </span>
        <span v-else-if="store.trendRule.mode !== 'hidden'" class="dim">—</span>
        <span v-else />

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
          <span v-else-if="row.quote && !row.rowOnline" class="gold minor">
            {{ formatBeijingTime(row.quote.at, 'HH:mm') }}
          </span>
          <span v-else class="dim">—</span>
        </span>
      </button>
    </template>

    <button
      v-else-if="store.ipcError && !store.snapshot"
      class="ticker-empty"
      @click="handleRowClick()"
    >
      <WifiOff :size="11" aria-hidden="true" />
      <span>未连接服务 · 点击打开主窗口</span>
    </button>

    <button v-else class="ticker-empty" @click="handleRowClick()">
      <Star v-if="store.watchlist.length > 0" :size="11" aria-hidden="true" />
      <Plus v-else :size="11" aria-hidden="true" />
      <span>{{ store.watchlist.length > 0 ? '悬浮条暂无合约 · 点击添加' : '添加自选合约' }}</span>
    </button>
  </div>
</template>

<style scoped>
.sigbox {
  display: inline-flex;
  justify-content: flex-end;
  align-items: center;
}

.ticker-row :deep(.coin-badge) {
  gap: 3px;
}
</style>
