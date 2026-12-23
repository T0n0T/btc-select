<script setup lang="ts">
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  Loader2,
  RefreshCw,
  WifiOff,
} from '@lucide/vue';
import type { Period } from '@/types/ipc';

withDefaults(
  defineProps<{
    variant: 'loading' | 'status' | 'empty';
    loading?: boolean;
    hasCandles?: boolean;
    loadingOlder?: boolean;
    reachedEarliest?: boolean;
    errorMsg?: string;
    dataCount?: number;
    online?: boolean;
    symbol?: string;
    period?: Period;
  }>(),
  {
    loading: false,
    hasCandles: false,
    loadingOlder: false,
    reachedEarliest: false,
    errorMsg: '',
    dataCount: 0,
    online: false,
    symbol: '',
    period: '15m',
  },
);

const emit = defineEmits<{
  retry: [];
  manage: [symbol: string];
}>();
</script>

<template>
  <template v-if="variant === 'loading'">
    <div v-if="loading && !hasCandles" class="chart-overlay sub">
      <Loader2 :size="18" class="spin gold" aria-hidden="true" />
      <span>正在加载 {{ symbol }} {{ period }} K 线…</span>
    </div>
  </template>

  <template v-else-if="variant === 'status'">
    <span v-if="loadingOlder" class="sub-load-status sky">
      <Loader2 :size="11" class="spin" aria-hidden="true" />
      加载更早历史…
    </span>
    <span v-else-if="reachedEarliest" class="sub-load-status dim">
      已到最早历史
    </span>
  </template>

  <template v-else>
    <div v-if="errorMsg" class="chart-empty">
      <div class="chart-empty-body">
        <AlertTriangle :size="20" class="danger" aria-hidden="true" />
        <div>
          <b class="danger">加载 K 线失败</b>
          <p class="sub sub-para">{{ errorMsg }}</p>
        </div>
      </div>
      <div class="actions-row">
        <button class="ui-btn" @click="emit('retry')">
          <RefreshCw :size="13" aria-hidden="true" />
          重试
        </button>
        <button v-if="dataCount === 0" class="ui-link" @click="emit('manage', symbol)">
          前往设置下载历史
          <ArrowRight :size="13" aria-hidden="true" />
        </button>
      </div>
    </div>

    <div v-else class="chart-empty">
      <div class="chart-empty-body">
        <WifiOff v-if="!online" :size="20" class="gold" aria-hidden="true" />
        <BarChart3 v-else :size="20" class="dim" aria-hidden="true" />
        <div>
          <b>{{ !online ? '等待连接 OKX 实时行情' : '当前周期暂无 K 线数据' }}</b>
          <p class="sub sub-para">
            {{
              !online
                ? '本地尚未缓存该合约历史数据，连接 OKX 后将自动加载各周期在线 K 线预览；也可前往设置下载完整历史用于离线看盘与训练。'
                : 'OKX 暂未返回该合约当前周期的 K 线，请稍后重试或前往设置同步完整历史数据。'
            }}
          </p>
        </div>
      </div>
      <div class="actions-row">
        <button class="ui-btn" @click="emit('retry')">
          <RefreshCw :size="13" aria-hidden="true" />
          立即拉取
        </button>
        <button class="ui-link" @click="emit('manage', symbol)">
          数据管理
          <ArrowRight :size="13" aria-hidden="true" />
        </button>
      </div>
    </div>
  </template>
</template>

<style scoped>
.chart-overlay {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  background: var(--overlay-bg);
}

.sub-load-status {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}

.chart-empty {
  flex: 1 1 auto;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 16px;
  padding: 28px 18px;
}

.chart-empty-body {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  max-width: 640px;
}

.chart-empty-body svg {
  flex: none;
  margin-top: 2px;
}
</style>
