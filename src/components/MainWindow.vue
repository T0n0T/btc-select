<script setup lang="ts">
import {
  AlertTriangle,
  BellRing,
  CandlestickChart,
  CheckCircle2,
  Cpu,
  Globe,
  Info,
  Loader2,
  RefreshCw,
  Settings,
  ShieldCheck,
  X,
} from '@lucide/vue';
import { type Component, computed, onBeforeUnmount, onMounted, ref } from 'vue';
import {
  closeMainWindow,
  isDesktopRuntime,
  isMainWindowMaximized,
  listenFocusSymbol,
  listenOpenSettings,
  listenWindowResized,
  minimizeMainWindow,
  toggleMaximizeMainWindow,
} from '@/api/ipc';
import KlineChartModal from '@/components/KlineChartModal.vue';
import HistoryPage from '@/pages/HistoryPage.vue';
import SettingsPage from '@/pages/SettingsPage.vue';
import TrainingPage from '@/pages/TrainingPage.vue';
import WatchlistPage from '@/pages/WatchlistPage.vue';
import { type MainTab, useAppStore } from '@/stores/app';
import { formatBeijingTime, nextQuarterHourMs } from '@/utils/format';

const store = useAppStore();

const TABS: { key: MainTab; label: string; icon: Component }[] = [
  { key: 'watchlist', label: '自选看盘', icon: CandlestickChart },
  { key: 'training', label: '训练验证', icon: Cpu },
  { key: 'history', label: '信号记录', icon: BellRing },
  { key: 'settings', label: '设置', icon: Settings },
];

const desktopRuntime = isDesktopRuntime();
const isMaximized = ref(false);

let unlistenFocus: (() => void) | null = null;
let unlistenSettings: (() => void) | null = null;
let unlistenResized: (() => void) | null = null;

async function syncMaximizedState() {
  if (!desktopRuntime) return;
  isMaximized.value = await isMainWindowMaximized();
}

async function handleMinimize() {
  await minimizeMainWindow();
}

async function handleToggleMaximize() {
  isMaximized.value = await toggleMaximizeMainWindow();
}

async function handleCloseToTray() {
  await closeMainWindow();
}

onMounted(async () => {
  void store.connect('main');
  void syncMaximizedState();
  unlistenFocus = await listenFocusSymbol((symbol) => {
    store.jumpToChart(symbol);
  });
  unlistenSettings = await listenOpenSettings(() => {
    store.closeChartModal();
    store.activeTab = 'settings';
  });
  unlistenResized = await listenWindowResized(() => {
    void syncMaximizedState();
  });
});

onBeforeUnmount(() => {
  store.disconnect();
  unlistenFocus?.();
  unlistenFocus = null;
  unlistenSettings?.();
  unlistenSettings = null;
  unlistenResized?.();
  unlistenResized = null;
});

const statusTimestampText = computed(() => {
  if (store.ipcError) return '未连接桌面服务';
  if (store.loadingInitial && !store.snapshot) return '正在连接本地行情服务…';
  if (store.latestQuoteAt > 0) {
    if (store.isOnline) {
      const updated = formatBeijingTime(store.latestQuoteAt, 'HH:mm:ss');
      const nextEval = formatBeijingTime(nextQuarterHourMs(store.latestQuoteAt), 'HH:mm');
      return `${updated} 更新 · 下次评估 ${nextEval}`;
    }
    return `最后更新 ${formatBeijingTime(store.latestQuoteAt, 'HH:mm:ss')}`;
  }
  return store.isOnline ? '等待行情快照' : '等待行情恢复';
});

const rightFooterStatus = computed(() => {
  const parts: string[] = [];
  if (store.activeSyncCount > 0) parts.push(`同步中 ${store.activeSyncCount}`);
  if (store.activeTrainCount > 0) parts.push(`训练中 ${store.activeTrainCount}`);
  if (parts.length === 0) parts.push(`提醒门槛 ${store.threshold}%`);
  return parts.join(' · ');
});

const alertMessage = computed(() => {
  if (store.ipcError) return store.ipcError;
  if (store.backendError) return store.backendError;
  return '';
});

const feedbackIcon = computed(() => {
  const tone = store.feedback?.tone;
  if (tone === 'success') return CheckCircle2;
  if (tone === 'warning' || tone === 'error') return AlertTriangle;
  return Info;
});
</script>

<template>
  <div class="desk-shell" :class="{ 'is-maximized': isMaximized }">
    <header class="desk-head" data-tauri-drag-region>
      <div class="desk-brand" data-tauri-drag-region>
        <svg class="desk-brand-mark" viewBox="0 0 28 28" aria-hidden="true">
          <defs>
            <linearGradient id="btcSelectLogoGrad" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#ffd574" />
              <stop offset="100%" stop-color="#e59a16" />
            </linearGradient>
          </defs>
          <rect width="28" height="28" rx="4" fill="url(#btcSelectLogoGrad)" />
          <path
            d="M8.5 7v14M14 9v10M19.5 6v14"
            stroke="#241806"
            stroke-width="1.6"
            stroke-linecap="round"
            opacity="0.55"
          />
          <rect x="6.6" y="12.5" width="3.8" height="6" rx="1" fill="#241806" />
          <rect x="12.1" y="10.5" width="3.8" height="5.5" rx="1" fill="#241806" />
          <rect x="17.6" y="8" width="3.8" height="7" rx="1" fill="#241806" />
        </svg>
        <span>BTC Select</span>
        <span class="desk-brand-badge">PERP</span>
      </div>

      <nav class="desk-tabs" aria-label="主导航" data-tauri-drag-region>
        <button
          v-for="tab in TABS"
          :key="tab.key"
          :class="{ on: store.activeTab === tab.key }"
          :aria-current="store.activeTab === tab.key ? 'page' : undefined"
          @click="store.activeTab = tab.key"
        >
          <component :is="tab.icon" :size="14" aria-hidden="true" />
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

      <div class="desk-head-right" data-tauri-drag-region>
        <div v-if="desktopRuntime" class="win-controls" aria-label="窗口控制">
          <button
            type="button"
            class="win-ctrl-btn"
            title="最小化"
            aria-label="最小化窗口"
            @click="handleMinimize"
          >
            <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
              <path d="M1 5.5h8" stroke="currentColor" stroke-width="1.15" />
            </svg>
          </button>

          <button
            type="button"
            class="win-ctrl-btn"
            :title="isMaximized ? '向下还原' : '最大化'"
            :aria-label="isMaximized ? '还原窗口' : '最大化窗口'"
            @click="handleToggleMaximize"
          >
            <svg v-if="isMaximized" width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
              <path
                d="M2.5 3.5h5v5h-5zM3.8 3.5V2h4.7v4.7H7.5"
                fill="none"
                stroke="currentColor"
                stroke-width="1.1"
              />
            </svg>
            <svg v-else width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
              <rect
                x="1.5"
                y="1.5"
                width="7"
                height="7"
                fill="none"
                stroke="currentColor"
                stroke-width="1.15"
              />
            </svg>
          </button>

          <button
            type="button"
            class="win-ctrl-btn win-close"
            title="隐藏到系统托盘"
            aria-label="关闭到系统托盘"
            @click="handleCloseToTray"
          >
            <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
              <path
                d="M1.5 1.5l7 7M8.5 1.5l-7 7"
                stroke="currentColor"
                stroke-width="1.2"
                stroke-linecap="round"
              />
            </svg>
          </button>
        </div>
      </div>
    </header>

    <div v-if="alertMessage" class="desk-alert-strip" role="alert">
      <span class="desk-alert-left">
        <AlertTriangle :size="14" aria-hidden="true" />
        <span>{{ alertMessage }}</span>
      </span>
      <button class="ui-link danger" @click="store.retry()">
        <RefreshCw :size="12" aria-hidden="true" />
        重试刷新
      </button>
    </div>

    <main class="desk-body">
      <div
        v-if="store.loadingInitial && !store.snapshot"
        class="desk-loading-wrap"
      >
        <div class="panel-card desk-loading-card">
          <Loader2 :size="20" class="spin gold" aria-hidden="true" />
          <div>
            <b>正在初始化 BTC Select…</b>
            <p class="sub sub-para">正在读取自选列表、本地行情缓存与模型状态。</p>
          </div>
        </div>
      </div>

      <template v-else>
        <WatchlistPage v-if="store.activeTab === 'watchlist'" />
        <TrainingPage v-else-if="store.activeTab === 'training'" />
        <HistoryPage v-else-if="store.activeTab === 'history'" />
        <SettingsPage v-else />
      </template>
    </main>

    <div
      v-if="store.feedback"
      class="desk-feedback"
      :class="`tone-${store.feedback.tone}`"
      role="status"
    >
      <span class="desk-feedback-left">
        <component :is="feedbackIcon" :size="14" aria-hidden="true" />
        <span>{{ store.feedback.text }}</span>
      </span>
      <button class="ui-link dim" aria-label="关闭提示" @click="store.clearFeedback">
        <X :size="14" aria-hidden="true" />
      </button>
    </div>

    <footer class="desk-foot">
      <div class="foot-group">
        <span
          class="foot-status"
          :class="store.isOnline ? 'ok' : 'gold'"
          :title="statusTimestampText"
        >
          <i class="led" aria-hidden="true" />
          <span>{{ store.isOnline ? '在线' : '离线' }}</span>
        </span>
        <span class="foot-sep" aria-hidden="true" />
        <span class="foot-item mono">{{ statusTimestampText }}</span>
      </div>

      <div class="foot-group">
        <span class="foot-item">
          <Globe :size="11" aria-hidden="true" />
          <span>OKX USDT 永续合约</span>
        </span>
        <span class="foot-sep" aria-hidden="true" />
        <span class="foot-item mono">
          <ShieldCheck :size="11" aria-hidden="true" />
          <span>{{ rightFooterStatus }}</span>
        </span>
      </div>
    </footer>

    <KlineChartModal />
  </div>
</template>
