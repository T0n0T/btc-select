<script setup lang="ts">
import {
  Check,
  ChevronDown,
  Download,
  Globe,
  HardDrive,
  Loader2,
  Plus,
  RefreshCw,
  X,
} from '@lucide/vue';
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue';
import CoinBadge from '@/components/CoinBadge.vue';
import KlineChart from '@/components/KlineChart.vue';
import SegmentedControl from '@/components/SegmentedControl.vue';
import { useAppStore } from '@/stores/app';
import type { Period } from '@/types/ipc';
import {
  formatChange,
  formatPrice,
  formatProbabilityPercent,
  getActiveTickerSignal,
} from '@/utils/format';

const store = useAppStore();

const PERIODS: readonly { value: Period; label: string }[] = [
  { value: '15m', label: '15分钟' },
  { value: '1h', label: '1小时' },
  { value: '4h', label: '4小时' },
  { value: '1d', label: '日线' },
];

const chartRefreshToken = ref(0);
const chartLoading = ref(false);
const switcherOpen = ref(false);
const switcherRef = ref<HTMLElement | null>(null);
const closeBtnRef = ref<HTMLButtonElement | null>(null);
let previousFocus: HTMLElement | null = null;

const symbol = computed(() => store.chartModalSymbol);

const currentData = computed(() => (symbol.value ? store.dataMap[symbol.value] : undefined));
const currentQuote = computed(() => (symbol.value ? store.quotes[symbol.value] : undefined));

const isWatched = computed(() =>
  Boolean(symbol.value && store.watchlist.includes(symbol.value)),
);

const atCapacity = computed(
  () => store.capacity > 0 && store.watchlist.length >= store.capacity,
);

const isSymbolOnline = computed(() => {
  if (!symbol.value || store.ipcError) return false;
  if (currentQuote.value) return Boolean(currentQuote.value.online);
  return store.isOnline;
});

const activeSignal = computed(() => {
  if (!symbol.value) return null;
  return getActiveTickerSignal(
    symbol.value,
    store.signals,
    store.threshold,
    store.nowTickMs,
  );
});

const canSwitch = computed(() => store.watchlist.length > 0);

function closeModal() {
  switcherOpen.value = false;
  store.closeChartModal();
}

function toggleSwitcher() {
  if (!canSwitch.value && isWatched.value) return;
  switcherOpen.value = !switcherOpen.value;
}

function selectSymbol(sym: string) {
  store.chartModalSymbol = sym;
  store.selectedSymbol = sym;
  switcherOpen.value = false;
}

async function handleAddCurrent() {
  if (!symbol.value) return;
  await store.addSymbol(symbol.value);
}

function handleKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape') {
    event.preventDefault();
    if (switcherOpen.value) {
      switcherOpen.value = false;
      return;
    }
    closeModal();
  }
}

function handleDocumentMousedown(event: MouseEvent) {
  if (!switcherOpen.value) return;
  const target = event.target as Node | null;
  if (switcherRef.value && target && !switcherRef.value.contains(target)) {
    switcherOpen.value = false;
  }
}

watch(
  () => store.chartModalOpen,
  async (isOpen) => {
    if (isOpen) {
      switcherOpen.value = false;
      previousFocus =
        document.activeElement instanceof HTMLElement ? document.activeElement : null;
      window.addEventListener('keydown', handleKeydown);
      window.addEventListener('mousedown', handleDocumentMousedown);
      await nextTick();
      closeBtnRef.value?.focus();
    } else {
      switcherOpen.value = false;
      window.removeEventListener('keydown', handleKeydown);
      window.removeEventListener('mousedown', handleDocumentMousedown);
      if (previousFocus && document.contains(previousFocus)) {
        previousFocus.focus();
      }
      previousFocus = null;
    }
  },
);

onBeforeUnmount(() => {
  window.removeEventListener('keydown', handleKeydown);
  window.removeEventListener('mousedown', handleDocumentMousedown);
});
</script>

<template>
  <Teleport to="body">
    <div
      v-if="store.chartModalOpen && symbol"
      class="kline-modal-backdrop"
      @click.self="closeModal"
    >
      <div
        class="kline-modal-dialog"
        role="dialog"
        aria-modal="true"
        :aria-label="`${symbol} / USDT 永续 K 线看盘`"
      >
        <header class="kline-modal-head">
          <div class="kline-modal-left">
            <div ref="switcherRef" class="symbol-switcher">
              <button
                type="button"
                class="symbol-switcher-btn"
                :class="{ open: switcherOpen, clickable: canSwitch }"
                :aria-expanded="switcherOpen"
                aria-haspopup="listbox"
                :title="canSwitch ? '点击快速切换自选合约' : `${symbol} / USDT`"
                @click="toggleSwitcher"
              >
                <CoinBadge :symbol="symbol" :size="19" />
                <span class="pair-suffix dim">/ USDT</span>
                <ChevronDown
                  v-if="canSwitch"
                  :size="13"
                  class="switcher-chevron"
                  :class="{ open: switcherOpen }"
                  aria-hidden="true"
                />
              </button>

              <div
                v-if="switcherOpen"
                class="symbol-dropdown"
                role="listbox"
                aria-label="快速切换合约"
              >
                <div class="symbol-dropdown-head">
                  <span>自选合约</span>
                  <span class="mono">{{ store.watchlist.length }}</span>
                </div>

                <div
                  v-if="!isWatched"
                  class="symbol-dropdown-item current-preview"
                  role="option"
                  aria-selected="true"
                  @click="switcherOpen = false"
                >
                  <div class="sd-left">
                    <CoinBadge :symbol="symbol" :size="17" />
                    <span class="status-tag sky">预览中</span>
                  </div>
                  <Check :size="13" class="sd-check" aria-hidden="true" />
                </div>

                <div v-if="!isWatched && store.watchlist.length > 0" class="symbol-dropdown-sep" />

                <div class="symbol-dropdown-list">
                  <button
                    v-for="sym in store.watchlist"
                    :key="sym"
                    type="button"
                    role="option"
                    class="symbol-dropdown-item"
                    :class="{ active: sym === symbol }"
                    :aria-selected="sym === symbol"
                    @click="selectSymbol(sym)"
                  >
                    <div class="sd-left">
                      <CoinBadge :symbol="sym" :size="17" />
                    </div>
                    <div class="sd-right mono">
                      <span v-if="store.quotes[sym]" class="sd-price">
                        {{ formatPrice(sym, store.quotes[sym].price) }}
                      </span>
                      <span
                        v-if="store.quotes[sym]"
                        class="sd-chg"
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
                      <Check
                        v-if="sym === symbol"
                        :size="13"
                        class="sd-check"
                        aria-hidden="true"
                      />
                    </div>
                  </button>
                </div>
              </div>
            </div>

            <span class="status-tag dim">永续</span>

            <template v-if="currentQuote">
              <span
                class="kline-live-price mono"
                :class="
                  currentQuote.change > 0
                    ? 'gain'
                    : currentQuote.change < 0
                      ? 'loss'
                      : ''
                "
              >
                {{ formatPrice(symbol, currentQuote.price) }}
              </span>
              <span
                class="status-tag mono"
                :class="
                  currentQuote.change > 0
                    ? 'gain'
                    : currentQuote.change < 0
                      ? 'loss'
                      : 'dim'
                "
              >
                {{ formatChange(currentQuote.change) }}
              </span>
            </template>

            <span
              v-if="activeSignal"
              class="signal-pill"
              :class="activeSignal.side === 'B' ? 'gain' : 'loss'"
            >
              {{ activeSignal.side }}
              {{ formatProbabilityPercent(activeSignal.probability) }}
            </span>

            <span
              v-if="currentData?.initialized"
              class="status-tag ok"
              title="优先使用本地已同步的完整 15 分钟历史并拼接最新实时 K 线"
            >
              <HardDrive :size="11" aria-hidden="true" />
              本地历史
            </span>
            <span
              v-else
              class="status-tag sky"
              title="未下载完整本地历史，当前展示 OKX 在线行情预览（不写入训练数据）"
            >
              <Globe :size="11" aria-hidden="true" />
              在线预览
            </span>

            <button
              v-if="!isWatched"
              type="button"
              class="ui-btn strong kline-inline-btn"
              :disabled="atCapacity || store.isBusy(`add:${symbol}`)"
              @click="handleAddCurrent"
            >
              <Loader2
                v-if="store.isBusy(`add:${symbol}`)"
                :size="11"
                class="spin"
                aria-hidden="true"
              />
              <Plus v-else :size="11" aria-hidden="true" />
              <span>加入自选</span>
            </button>
            <button
              v-else-if="!currentData?.initialized"
              type="button"
              class="ui-link dim kline-download-link"
              title="前往设置下载完整历史用于离线查看与训练"
              @click="store.jumpToManageData(symbol)"
            >
              <Download :size="11" aria-hidden="true" />
              <span>下载历史</span>
            </button>
          </div>

          <div class="kline-modal-right">
            <SegmentedControl
              :model-value="store.selectedPeriod"
              :options="PERIODS"
              label="K 线周期"
              small
              @update:model-value="(val: Period) => (store.selectedPeriod = val)"
            />
            <button
              type="button"
              class="ui-btn icon-only"
              :disabled="chartLoading"
              title="刷新 K 线"
              aria-label="刷新 K 线"
              @click="chartRefreshToken += 1"
            >
              <RefreshCw :size="13" :class="{ spin: chartLoading }" aria-hidden="true" />
            </button>
            <button
              ref="closeBtnRef"
              type="button"
              class="modal-close-btn"
              title="关闭 (Esc)"
              aria-label="关闭 K 线弹窗"
              @click="closeModal"
            >
              <X :size="15" aria-hidden="true" />
            </button>
          </div>
        </header>

        <div class="kline-modal-body">
          <KlineChart
            :key="store.generation"
            :symbol="symbol"
            :period="store.selectedPeriod"
            :data-end="currentData?.end ?? null"
            :data-count="currentData?.count ?? 0"
            :data-initialized="Boolean(currentData?.initialized)"
            :online="isSymbolOnline"
            :live-price="currentQuote?.price ?? null"
            :live-at="currentQuote?.at ?? null"
            :now-tick-ms="store.nowTickMs"
            :refresh-token="chartRefreshToken"
            @manage="store.jumpToManageData"
            @loading-change="(val: boolean) => (chartLoading = val)"
          />
        </div>

        <footer class="kline-modal-foot">
          <span class="dim">← 向左拖动图表连续加载更早历史 · 时间基准 UTC · 拖拽中线调整副图高度</span>
          <a
            class="kline-credit"
            href="https://www.tradingview.com/"
            target="_blank"
            rel="noopener noreferrer"
          >
            TradingView Lightweight Charts™ · Copyright (c) 2026 TradingView, Inc.
          </a>
        </footer>
      </div>
    </div>
  </Teleport>
</template>

<style scoped>
.kline-modal-backdrop {
  position: fixed;
  inset: 0;
  z-index: 50;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 18px;
  background: var(--overlay-bg);
}

.kline-modal-dialog {
  width: min(1120px, 94vw);
  height: min(720px, 88vh);
  min-height: 460px;
  display: flex;
  flex-direction: column;
  background: var(--bg-card);
  border: 1px solid var(--border-ctrl);
  border-radius: var(--radius-ui);
  overflow: hidden;
}

.kline-modal-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  min-height: 44px;
  padding: 6px 12px;
  background: var(--bg-bar);
  border-bottom: 1px solid var(--border-edge);
  flex: none;
}

.kline-modal-left {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  min-width: 0;
}

.kline-modal-right {
  display: flex;
  align-items: center;
  gap: 6px;
  flex: none;
}

.symbol-switcher {
  position: relative;
}

.symbol-switcher-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 7px 3px 5px;
  border-radius: var(--radius-ui);
  border: 1px solid transparent;
  color: var(--text-light);
}

.symbol-switcher-btn.clickable:hover,
.symbol-switcher-btn.open {
  background: var(--bg-elevated);
  border-color: var(--border-ctrl);
}

.pair-suffix {
  font-size: 12px;
  margin-left: -2px;
}

.switcher-chevron {
  color: var(--text-dim);
  transition: transform 0.14s ease;
}

.switcher-chevron.open {
  transform: rotate(180deg);
}

.symbol-dropdown {
  position: absolute;
  top: calc(100% + 5px);
  left: 0;
  z-index: 60;
  min-width: 248px;
  max-width: 300px;
  background: var(--bg-card);
  border: 1px solid var(--border-ctrl);
  border-radius: var(--radius-ui);
  overflow: hidden;
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
}

.symbol-dropdown-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 6px 10px;
  font-size: 11px;
  font-weight: 600;
  color: var(--text-dim);
  background: var(--bg-thead);
  border-bottom: 1px solid var(--border-edge);
}

.symbol-dropdown-list {
  max-height: 280px;
  overflow-y: auto;
}

.symbol-dropdown-sep {
  height: 1px;
  background: var(--border-edge);
}

.symbol-dropdown-item {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 7px 10px;
  font-size: 12px;
  color: var(--text-light);
  border-bottom: 1px solid var(--border-edge);
  text-align: left;
}

.symbol-dropdown-item:last-child {
  border-bottom: 0;
}

.symbol-dropdown-item:hover {
  background: var(--bg-hover);
}

.symbol-dropdown-item.active,
.symbol-dropdown-item.current-preview {
  background: var(--bg-row-chosen);
}

.sd-left {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}

.sd-right {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  flex: none;
  font-size: 11.5px;
}

.sd-price {
  color: var(--text-light);
  font-weight: 600;
}

.sd-chg {
  min-width: 50px;
  text-align: right;
  font-weight: 500;
}

.sd-check {
  color: var(--text-light);
  flex: none;
}

.kline-live-price {
  font-size: 15px;
  font-weight: 700;
  letter-spacing: -0.01em;
}

.kline-inline-btn {
  padding: 3px 8px;
  font-size: 11.5px;
}

.kline-download-link {
  font-size: 11.5px;
}

.modal-close-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  border-radius: var(--radius-ui);
  color: var(--text-dim);
  border: 1px solid transparent;
}

.modal-close-btn:hover {
  color: var(--text-light);
  background: var(--bg-hover);
  border-color: var(--border-ctrl);
}

.kline-modal-body {
  flex: 1 1 auto;
  min-height: 0;
  display: flex;
  flex-direction: column;
  background: var(--bg-code);
}

.kline-modal-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  padding: 4px 12px;
  min-height: 24px;
  background: var(--bg-bar);
  border-top: 1px solid var(--border-edge);
  font-size: 10.5px;
  flex: none;
}

.kline-credit {
  color: var(--text-muted);
  text-decoration: none;
}

.kline-credit:hover {
  color: var(--text-dim);
  text-decoration: underline;
}

@media (max-width: 820px) {
  .kline-modal-backdrop {
    padding: 8px;
  }
  .kline-modal-dialog {
    width: 100%;
    height: calc(100vh - 16px);
  }
}
</style>
