<script setup lang="ts">
import { Loader2, Search, Star, X } from '@lucide/vue';
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue';
import CoinBadge from '@/components/CoinBadge.vue';
import { useAppStore } from '@/stores/app';

const props = defineProps<{
  open: boolean;
}>();

const emit = defineEmits<{
  'update:open': [value: boolean];
}>();

const store = useAppStore();

const query = ref('');
const searchInputRef = ref<HTMLInputElement | null>(null);
let previousFocus: HTMLElement | null = null;
let skipFocusRestore = false;

const atCapacity = computed(
  () => store.capacity > 0 && store.watchlist.length >= store.capacity,
);

const watchSet = computed(() => new Set(store.watchlist));
const pinnedSet = computed(() => new Set(store.tickerSymbols));

const matchingMarkets = computed(() => {
  const q = query.value.trim().toUpperCase();
  const watched: string[] = [];
  const unwatched: string[] = [];
  for (const sym of store.markets) {
    if (q && !sym.toUpperCase().includes(q)) continue;
    if (watchSet.value.has(sym)) {
      watched.push(sym);
    } else {
      unwatched.push(sym);
    }
  }
  return [...unwatched, ...watched];
});

const visibleMarkets = computed(() => matchingMarkets.value.slice(0, 60));

const capacityText = computed(() =>
  store.capacity > 0
    ? `${store.watchlist.length} / ${store.capacity}`
    : `${store.watchlist.length}`,
);

function close() {
  emit('update:open', false);
}

function handleKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape') {
    event.preventDefault();
    close();
  }
}

watch(
  () => props.open,
  async (isOpen) => {
    if (isOpen) {
      previousFocus =
        document.activeElement instanceof HTMLElement ? document.activeElement : null;
      query.value = '';
      window.addEventListener('keydown', handleKeydown);
      await nextTick();
      searchInputRef.value?.focus();
    } else {
      window.removeEventListener('keydown', handleKeydown);
      if (!skipFocusRestore && previousFocus && document.contains(previousFocus)) {
        previousFocus.focus();
      }
      skipFocusRestore = false;
      previousFocus = null;
    }
  },
);

onBeforeUnmount(() => {
  window.removeEventListener('keydown', handleKeydown);
});

function handlePreview(symbol: string) {
  skipFocusRestore = true;
  close();
  store.openChartModal(symbol);
}

function tickerToggleTitle(symbol: string): string {
  if (pinnedSet.value.has(symbol)) return `将 ${symbol} 从悬浮条移除（仍保留在自选）`;
  if (watchSet.value.has(symbol)) return `将 ${symbol} 加入悬浮条`;
  if (atCapacity.value) return `已达自选上限 (${store.capacity})`;
  return `将 ${symbol} 加入自选并显示在悬浮条`;
}

function tickerToggleLabel(symbol: string): string {
  if (pinnedSet.value.has(symbol)) return `${symbol} 已显示在悬浮条，点击移除`;
  if (watchSet.value.has(symbol)) return `${symbol} 未显示在悬浮条，点击加入`;
  return `将 ${symbol} 加入自选和悬浮条`;
}

async function handleTickerToggle(symbol: string) {
  if (watchSet.value.has(symbol)) {
    await store.setTickerSymbol(symbol, !pinnedSet.value.has(symbol));
    return;
  }
  const ok = await store.addSymbol(symbol);
  if (ok) {
    close();
  }
}
</script>

<template>
  <Teleport to="body">
    <div v-if="open" class="modal-backdrop" @click.self="close">
      <div
        class="modal-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="contract-search-title"
      >
        <div class="modal-head">
          <div class="modal-title-group">
            <h2 id="contract-search-title" class="modal-title">查找合约</h2>
            <span class="count-pill mono" :class="{ 'is-full': atCapacity }">
              {{ capacityText }}
            </span>
          </div>
          <button
            type="button"
            class="modal-close-btn"
            aria-label="关闭弹窗"
            @click="close"
          >
            <X :size="14" aria-hidden="true" />
          </button>
        </div>

        <div class="modal-search-bar">
          <div class="modal-search-wrap">
            <Search :size="13" class="modal-search-icon" aria-hidden="true" />
            <input
              ref="searchInputRef"
              v-model="query"
              type="search"
              class="ui-input modal-search-input"
              placeholder="搜索币种 · 点击名称预览 K 线"
              aria-label="搜索合约币种"
            />
          </div>
          <p v-if="atCapacity" class="modal-hint gold">
            已达自选上限（{{ store.capacity }}），可点击合约名预览 K 线
          </p>
        </div>

        <div class="modal-list">
          <div v-if="visibleMarkets.length === 0" class="modal-empty sub">
            {{
              store.markets.length === 0
                ? '等待合约列表同步…'
                : '没有匹配的 USDT 永续合约'
            }}
          </div>

          <div
            v-for="sym in visibleMarkets"
            :key="sym"
            class="market-row"
          >
            <button
              type="button"
              class="market-row-trigger"
              :title="`预览 ${sym} K 线`"
              @click="handlePreview(sym)"
            >
              <CoinBadge :symbol="sym" :size="18" />
              <span class="market-pair dim">/ USDT</span>
            </button>

            <button
              type="button"
              class="market-add-icon"
              :class="{ watched: watchSet.has(sym), pinned: pinnedSet.has(sym) }"
              :disabled="
                (atCapacity && !watchSet.has(sym)) ||
                store.isBusy(`add:${sym}`) ||
                store.isBusy(`ticker_symbol:${sym}`)
              "
              :title="tickerToggleTitle(sym)"
              :aria-label="tickerToggleLabel(sym)"
              @click.stop="handleTickerToggle(sym)"
            >
              <Loader2
                v-if="store.isBusy(`add:${sym}`) || store.isBusy(`ticker_symbol:${sym}`)"
                :size="13"
                class="spin"
                aria-hidden="true"
              />
              <Star
                v-else
                :size="14"
                :fill="pinnedSet.has(sym) ? 'currentColor' : 'none'"
                aria-hidden="true"
              />
            </button>
          </div>

          <div v-if="matchingMarkets.length > visibleMarkets.length" class="modal-more sub mono">
            显示前 {{ visibleMarkets.length }} / {{ matchingMarkets.length }} 个，输入关键词筛选
          </div>
        </div>
      </div>
    </div>
  </Teleport>
</template>

<style scoped>
.modal-backdrop {
  position: fixed;
  inset: 0;
  z-index: 45;
  display: flex;
  align-items: flex-start;
  justify-content: center;
  padding: 68px 16px 24px;
  background: var(--overlay-bg, rgba(0, 0, 0, 0.72));
}

.modal-dialog {
  width: 100%;
  max-width: 396px;
  max-height: calc(100vh - 104px);
  display: flex;
  flex-direction: column;
  background: var(--bg-card);
  border: 1px solid var(--border-ctrl);
  border-radius: var(--radius-ui, 4px);
  overflow: hidden;
}

.modal-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 8px 12px;
  background: var(--bg-bar);
  border-bottom: 1px solid var(--border-edge);
}

.modal-title-group {
  display: flex;
  align-items: center;
  gap: 7px;
  min-width: 0;
}

.modal-title {
  margin: 0;
  font-size: 13px;
  font-weight: 600;
  color: var(--text-light);
}

.count-pill.is-full {
  color: var(--gold);
  border-color: var(--accent-border);
  background: var(--accent-soft);
}

.modal-close-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  border-radius: var(--radius-ui, 4px);
  color: var(--text-dim);
  border: 1px solid transparent;
}

.modal-close-btn:hover {
  color: var(--text-light);
  background: var(--bg-hover);
  border-color: var(--border-ctrl);
}

.modal-search-bar {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 8px 12px;
  border-bottom: 1px solid var(--border-edge);
  background: var(--bg-card);
}

.modal-search-wrap {
  position: relative;
  display: flex;
  align-items: center;
}

.modal-search-icon {
  position: absolute;
  left: 9px;
  color: var(--text-muted);
  pointer-events: none;
}

.modal-search-input {
  width: 100%;
  padding: 5px 9px 5px 28px;
  border-radius: var(--radius-ui, 4px);
  font-size: 12px;
}

.modal-hint {
  font-size: 11px;
  line-height: 1.35;
}

.modal-list {
  flex: 1 1 auto;
  overflow-y: auto;
  max-height: min(400px, 56vh);
}

.modal-empty {
  padding: 24px 12px;
  text-align: center;
  font-size: 12px;
}

.market-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 0 10px 0 0;
  border-bottom: 1px solid var(--border-edge);
  transition: background-color 0.12s ease;
}

.market-row:last-child {
  border-bottom: 0;
}

.market-row:hover {
  background: var(--bg-hover);
}

.market-row-trigger {
  flex: 1 1 auto;
  min-width: 0;
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 7px 8px 7px 12px;
  text-align: left;
  color: var(--text-light);
}

.market-row-trigger:focus-visible {
  outline-offset: -2px;
}

.market-pair {
  font-size: 11px;
  white-space: nowrap;
}

.market-add-icon {
  flex: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  padding: 0;
  border-radius: var(--radius-ui, 4px);
  background: transparent;
  border: 1px solid var(--border-ctrl);
  color: var(--text-dim);
  transition:
    color 0.12s ease,
    background-color 0.12s ease,
    border-color 0.12s ease;
}

.market-add-icon:hover:not(:disabled) {
  background: var(--accent-soft);
  border-color: var(--accent-border);
  color: var(--gold);
}

.market-add-icon.watched {
  color: var(--text-light);
}

.market-add-icon.pinned {
  background: var(--accent-soft);
  border-color: var(--accent-border);
  color: var(--gold);
}

.market-add-icon.pinned:hover:not(:disabled) {
  background: var(--accent-border);
  color: var(--gold-hover);
}

.market-add-icon:disabled {
  opacity: 0.45;
}

.modal-more {
  padding: 7px 12px;
  text-align: center;
  border-top: 1px solid var(--border-edge);
  background: var(--bg-bar);
  font-size: 11px;
}
</style>
