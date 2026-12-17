<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted } from 'vue';
import { listenFocusSymbol } from '@/api/ipc';
import HistoryPage from '@/pages/HistoryPage.vue';
import SettingsPage from '@/pages/SettingsPage.vue';
import TrainingPage from '@/pages/TrainingPage.vue';
import WatchlistPage from '@/pages/WatchlistPage.vue';
import { useAppStore, type MainTab } from '@/stores/app';
import { formatBeijingTime, nextQuarterHourMs } from '@/utils/format';

const store = useAppStore();

const TABS: { key: MainTab; label: string }[] = [
  { key: 'watchlist', label: '自选合约' },
  { key: 'training', label: '训练验证' },
  { key: 'history', label: '信号记录' },
  { key: 'settings', label: '设置' },
];

let unlistenFocus: (() => void) | null = null;

onMounted(async () => {
  void store.connect('main');
  unlistenFocus = await listenFocusSymbol((symbol) => {
    store.jumpToChart(symbol);
  });
});

onBeforeUnmount(() => {
  store.disconnect();
  unlistenFocus?.();
  unlistenFocus = null;
});

const statusTimestampText = computed(() => {
  if (store.ipcError) return '未连接桌面服务';
  if (store.loadingInitial && !store.snapshot) return '正在连接本地行情服务…';
  if (store.latestQuoteAt > 0) {
    if (store.isOnline) {
      const updated = formatBeijingTime(store.latestQuoteAt, 'HH:mm:ss');
      const nextEval = formatBeijingTime(nextQuarterHourMs(store.latestQuoteAt), 'HH:mm');
      return `${updated} 更新  ·  ${nextEval} 评估`;
    }
    return `离线 · 最后更新 ${formatBeijingTime(store.latestQuoteAt, 'HH:mm:ss')}`;
  }
  return store.isOnline ? '在线 · 等待行情快照' : '离线 · 等待行情恢复';
});

const rightFooterStatus = computed(() => {
  const parts: string[] = [];
  if (store.activeSyncCount > 0) parts.push(`同步中 ${store.activeSyncCount}`);
  if (store.activeTrainCount > 0) parts.push(`训练中 ${store.activeTrainCount}`);
  if (parts.length === 0) parts.push(`门槛 ${store.threshold}%`);
  return parts.join(' · ');
});

const alertMessage = computed(() => {
  if (store.ipcError) return store.ipcError;
  if (store.backendError) return store.backendError;
  return '';
});
</script>

<template>
  <div class="desk-shell">
    <header class="desk-head">
      <div class="desk-brand">
        <svg viewBox="0 0 28 28" aria-hidden="true">
          <rect width="28" height="28" rx="7" fill="#ffca6c" />
          <path
            d="M5 18L11 10L16 17L23 7M17 7H23V13"
            fill="none"
            stroke="#20212a"
            stroke-width="2.5"
            stroke-linejoin="round"
          />
        </svg>
        <span>BTC Select</span>
      </div>

      <nav class="desk-tabs" aria-label="主导航">
        <button
          v-for="tab in TABS"
          :key="tab.key"
          :class="{ on: store.activeTab === tab.key }"
          @click="store.activeTab = tab.key"
        >
          <span>{{ tab.label }}</span>
          <span
            v-if="tab.key === 'training' && store.activeTrainCount > 0"
            class="tab-dot"
            title="有训练任务运行中"
          />
          <span
            v-else-if="tab.key === 'settings' && store.activeSyncCount > 0"
            class="tab-dot"
            title="有历史数据正在同步"
          />
        </button>
      </nav>

      <div class="desk-head-right">
        <button
          class="ticker-toggle"
          :class="{ active: store.tickerVisible }"
          :disabled="store.isBusy('set_ticker')"
          title="显示或隐藏桌面悬浮行情条"
          @click="store.toggleTickerWindow()"
        >
          <i class="led" :class="store.tickerVisible ? 'gold' : 'dim'" />
          <span>{{ store.tickerVisible ? '悬浮条开' : '悬浮条关' }}</span>
        </button>

        <span class="net-pill" :class="store.isOnline ? 'gain' : 'gold'">
          <i class="led" />
          {{ store.isOnline ? '在线' : '离线' }}
        </span>
      </div>
    </header>

    <div v-if="alertMessage" class="desk-alert-strip" role="alert">
      <span>{{ alertMessage }}</span>
      <button class="ui-link" style="color: #ffd7dc" @click="store.retry()">重试刷新</button>
    </div>

    <main class="desk-body">
      <div v-if="store.loadingInitial && !store.snapshot" class="panel-card" style="max-width: 520px; margin: 40px auto">
        <b>正在初始化 BTC Select…</b>
        <p class="sub sub-para">正在读取自选列表、本地行情缓存与模型状态。</p>
      </div>

      <template v-else>
        <WatchlistPage v-if="store.activeTab === 'watchlist'" />
        <TrainingPage v-else-if="store.activeTab === 'training'" />
        <HistoryPage v-else-if="store.activeTab === 'history'" />
        <SettingsPage v-else />
      </template>
    </main>

    <div v-if="store.feedback" class="desk-feedback" :class="`tone-${store.feedback.tone}`" role="status">
      <span>{{ store.feedback.text }}</span>
      <button class="ui-link dim" @click="store.clearFeedback">关闭</button>
    </div>

    <footer class="desk-foot">
      <span>{{ statusTimestampText }}</span>
      <span>OKX 永续 · USDT</span>
      <span>{{ rightFooterStatus }}</span>
    </footer>
  </div>
</template>
