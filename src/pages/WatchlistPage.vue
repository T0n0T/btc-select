<script setup lang="ts">
import {
  AlertTriangle,
  CheckCircle2,
  CloudDownload,
  Eye,
  EyeOff,
  Loader2,
  PauseCircle,
  Plus,
  Star,
} from '@lucide/vue';
import { computed, ref } from 'vue';
import CoinBadge from '@/components/CoinBadge.vue';
import ContractSearchModal from '@/components/ContractSearchModal.vue';
import { useAppStore } from '@/stores/app';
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
const tickerSymbolSet = computed(() => new Set(store.tickerSymbols));

function isTickerPinned(symbol: string): boolean {
  return tickerSymbolSet.value.has(symbol);
}

function getModelSummary(symbol: string): { text: string; pendingText: string } {
  const list = store.models.filter((m) => m.symbol === symbol);
  const active = list.find((m) => m.active);
  const pending = list.find((m) => m.pending);
  if (!active && !pending) return { text: '—', pendingText: '' };
  const text = active
    ? `${active.strategy} ${active.version}`
    : `${pending!.strategy} ${pending!.version}`;
  const pendingText = active && pending ? `→ ${pending.version}` : pending ? '待接管' : '';
  return { text, pendingText };
}

function getDataCell(symbol: string) {
  const d = store.dataMap[symbol];
  const state = getDataState(d);
  const pct = Math.round(clampProgress(d?.progress));
  if (state === 'syncing') return { kind: 'syncing' as const, label: `同步中 ${pct}%` };
  if (state === 'paused') return { kind: 'paused' as const, label: `已暂停 ${pct}%` };
  if (state === 'error') return { kind: 'error' as const, label: '同步失败' };
  if (state === 'synced') {
    if (d && d.gaps > 0) return { kind: 'gaps' as const, label: `缺 ${d.gaps} 处` };
    return { kind: 'synced' as const, label: '已同步' };
  }
  return { kind: 'empty' as const, label: '待下载' };
}

function getRowSignal(symbol: string) {
  return getActiveTickerSignal(symbol, store.signals, store.threshold, store.nowTickMs);
}
</script>

<template>
  <div class="flat-page watchlist-page">
    <div class="view-toolbar">
      <div class="toolbar-left">
        <Star :size="14" class="page-title-icon" aria-hidden="true" />
        <span class="toolbar-title">自选合约</span>
        <span class="count-pill mono">
          {{
            store.capacity > 0
              ? `${store.watchlist.length} / ${store.capacity}`
              : `${store.watchlist.length} 个`
          }}
        </span>
        <span class="toolbar-hint dim">点击任意合约打开 K 线看盘弹窗 · 星标控制悬浮条</span>
      </div>

      <div class="actions-row">
        <button
          type="button"
          class="ui-btn"
          :class="{ active: store.tickerVisible }"
          :aria-pressed="store.tickerVisible"
          :disabled="store.isBusy('set_ticker')"
          :title="store.tickerVisible ? '隐藏桌面悬浮行情条' : '显示桌面悬浮行情条'"
          @click="store.toggleTickerWindow()"
        >
          <EyeOff v-if="store.tickerVisible" :size="13" aria-hidden="true" />
          <Eye v-else :size="13" aria-hidden="true" />
          <span>{{ store.tickerVisible ? '隐藏行情条' : '显示行情条' }}</span>
        </button>

        <button class="ui-btn strong" @click="searching = true">
          <Plus :size="13" aria-hidden="true" />
          <span>添加 / 查找合约</span>
        </button>
      </div>
    </div>

    <ContractSearchModal v-model:open="searching" />

    <div v-if="store.watchlist.length > 0" class="view-scroll">
      <table class="data-table flat-table watch-table">
        <thead>
          <tr>
            <th
              class="ticker-pin-col"
              scope="col"
              title="悬浮条显示状态"
              aria-label="悬浮条显示状态"
            >
              <Star :size="12" aria-hidden="true" />
            </th>
            <th>合约</th>
            <th>最新价 (USDT)</th>
            <th>24h 涨跌</th>
            <th>行情状态</th>
            <th>有效信号</th>
            <th class="extra-col">策略版本</th>
            <th>历史数据</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr
            v-for="sym in store.watchlist"
            :key="sym"
            class="watch-row"
            :class="{ chosen: sym === store.selectedSymbol }"
            @click="store.openChartModal(sym)"
          >
            <td class="ticker-pin-col">
              <button
                type="button"
                class="ticker-pin-btn"
                :class="{ pinned: isTickerPinned(sym) }"
                :aria-pressed="isTickerPinned(sym)"
                :aria-label="
                  isTickerPinned(sym)
                    ? `将 ${sym} 从悬浮条移除`
                    : `将 ${sym} 加入悬浮条`
                "
                :title="
                  isTickerPinned(sym)
                    ? `从悬浮条移除 ${sym}（仍保留在自选）`
                    : `将 ${sym} 加入悬浮条`
                "
                :disabled="store.isBusy(`ticker_symbol:${sym}`)"
                @click.stop="store.setTickerSymbol(sym, !isTickerPinned(sym))"
              >
                <Loader2
                  v-if="store.isBusy(`ticker_symbol:${sym}`)"
                  :size="12"
                  class="spin"
                  aria-hidden="true"
                />
                <Star
                  v-else
                  :size="14"
                  :fill="isTickerPinned(sym) ? 'currentColor' : 'none'"
                  aria-hidden="true"
                />
              </button>
            </td>
            <td>
              <div class="coin-cell">
                <CoinBadge :symbol="sym" :size="18" />
                <span class="pair-sub dim">/ USDT</span>
              </div>
            </td>
            <td>
              <template v-if="store.quotes[sym]">
                <span class="price-text mono">{{ formatPrice(sym, store.quotes[sym].price) }}</span>
                <span
                  v-if="store.ipcError || !store.quotes[sym].online"
                  class="status-tag gold"
                  style="margin-left: 6px"
                >
                  离线
                </span>
              </template>
              <span v-else-if="store.trendRule.mode !== 'hidden'" class="dim">—</span>
              <span v-else aria-label="行情状态已隐藏" />
            </td>
            <td>
              <span
                v-if="store.quotes[sym]"
                class="change-pill mono"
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
              <template
                v-if="getTrendDisplay(store.trends[sym], (store.dataMap[sym]?.count ?? 0) > 0)"
              >
                <span :class="getTrendDisplay(store.trends[sym], true)!.tone">
                  {{ getTrendDisplay(store.trends[sym], true)!.arrow }}
                  {{ getTrendDisplay(store.trends[sym], true)!.label }}
                </span>
              </template>
              <span v-else class="dim">—</span>
            </td>
            <td>
              <span
                v-if="getRowSignal(sym)"
                class="signal-pill mono"
                :class="getRowSignal(sym)!.side === 'B' ? 'gain' : 'loss'"
              >
                {{ getRowSignal(sym)!.side }}
                {{ formatProbabilityPercent(getRowSignal(sym)!.probability) }}
              </span>
              <span v-else class="dim">—</span>
            </td>
            <td class="extra-col">
              <span class="dim mono">{{ getModelSummary(sym).text }}</span>
              <span
                v-if="getModelSummary(sym).pendingText"
                class="gold minor mono"
                style="margin-left: 4px"
              >
                {{ getModelSummary(sym).pendingText }}
              </span>
            </td>
            <td>
              <span v-if="getDataCell(sym).kind === 'synced'" class="status-tag ok">
                <CheckCircle2 :size="11" aria-hidden="true" />
                已同步
              </span>
              <button
                v-else
                class="ui-link"
                :class="{
                  gold:
                    getDataCell(sym).kind === 'syncing' ||
                    getDataCell(sym).kind === 'paused' ||
                    getDataCell(sym).kind === 'gaps',
                  danger: getDataCell(sym).kind === 'error',
                }"
                @click.stop="store.jumpToManageData(sym)"
              >
                <Loader2
                  v-if="getDataCell(sym).kind === 'syncing'"
                  :size="12"
                  class="spin"
                  aria-hidden="true"
                />
                <PauseCircle
                  v-else-if="getDataCell(sym).kind === 'paused'"
                  :size="12"
                  aria-hidden="true"
                />
                <AlertTriangle
                  v-else-if="
                    getDataCell(sym).kind === 'error' || getDataCell(sym).kind === 'gaps'
                  "
                  :size="12"
                  aria-hidden="true"
                />
                <CloudDownload v-else :size="12" aria-hidden="true" />
                <span>{{ getDataCell(sym).label }}</span>
              </button>
            </td>
            <td>
              <div class="row-actions">
                <button
                  class="ui-link dim"
                  :disabled="store.isBusy(`remove:${sym}`)"
                  :title="`移出 ${sym}`"
                  @click.stop="store.removeSymbol(sym)"
                >
                  移除
                </button>
              </div>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-else class="view-empty">
      <div class="view-empty-inner">
        <b>暂无自选合约</b>
        <p class="sub sub-para">搜索 OKX USDT 永续合约，添加第一条自选即可开始实时盯盘。</p>
        <button class="ui-btn strong" style="margin-top: 12px" @click="searching = true">
          <Plus :size="13" aria-hidden="true" />
          <span>添加自选</span>
        </button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.toolbar-hint {
  font-size: 11.5px;
  margin-left: 4px;
}

.watch-table th,
.watch-table td {
  padding: 8px 14px;
  font-size: 12.5px;
}

.watch-table th {
  padding: 7px 14px;
  font-size: 11px;
}

.watch-table th.ticker-pin-col,
.watch-table td.ticker-pin-col {
  width: 34px;
  padding-left: 10px;
  padding-right: 0;
  text-align: center;
}

.watch-table th.ticker-pin-col {
  color: var(--text-muted);
}

.ticker-pin-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  padding: 0;
  border: 1px solid var(--border-ctrl);
  border-radius: 5px;
  background: transparent;
  color: var(--text-dim);
  vertical-align: middle;
  transition:
    color 0.12s ease,
    background-color 0.12s ease,
    border-color 0.12s ease;
}

.ticker-pin-btn:hover:not(:disabled) {
  color: var(--gold);
  background: var(--accent-soft);
  border-color: var(--accent-border);
}

.ticker-pin-btn.pinned {
  color: var(--gold);
  background: var(--accent-soft);
  border-color: var(--accent-border);
}

.ticker-pin-btn.pinned:hover:not(:disabled) {
  background: var(--accent-border);
  color: var(--gold-hover);
}

.ticker-pin-btn:disabled {
  opacity: 0.55;
}

.watch-row {
  cursor: pointer;
}

.coin-cell {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}

.pair-sub {
  font-size: 11px;
}

.price-text {
  font-weight: 600;
}

.change-pill {
  display: inline-flex;
  align-items: center;
  justify-content: flex-end;
  min-width: 62px;
  font-weight: 600;
}

.row-actions {
  display: inline-flex;
  align-items: center;
  justify-content: flex-end;
  gap: 10px;
}

@media (max-width: 920px) {
  .toolbar-hint {
    display: none;
  }
  .watch-table th,
  .watch-table td {
    padding: 7px 10px;
  }
}
</style>
