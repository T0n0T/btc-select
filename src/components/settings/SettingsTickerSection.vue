<script setup lang="ts">
import { NSwitch } from 'naive-ui';
import CoinBadge from '@/components/CoinBadge.vue';
import { useAppStore } from '@/stores/app';
import { usePrefsStore } from '@/stores/prefs';
import { TIERS } from '@/types/ipc';

const store = useAppStore();
const prefs = usePrefsStore();

async function handleThresholdChange(e: Event) {
  const val = Number((e.target as HTMLSelectElement).value);
  await store.setThreshold(val);
}
</script>

<template>
  <div class="flat-sec-head">
    <h2 class="flat-sec-title">悬浮条与提醒</h2>
  </div>

  <div class="flat-pref-list">
    <div class="flat-pref-row">
      <div class="pref-label">
        <span class="pref-title">显示悬浮行情条</span>
        <span class="pref-desc">与托盘菜单的「显示/隐藏悬浮条」保持同步</span>
      </div>
      <div class="pref-control">
        <n-switch
          :value="store.tickerVisible"
          size="small"
          :loading="store.isBusy('set_ticker')"
          aria-label="显示悬浮行情条"
          @update:value="(val: boolean) => store.toggleTickerWindow(val)"
        />
      </div>
    </div>

    <div class="flat-pref-row">
      <div class="pref-label">
        <span class="pref-title">悬浮条透明背景</span>
        <span class="pref-desc">开启后隐藏圆角底板与边框，仅保留文字浮于桌面</span>
      </div>
      <div class="pref-control">
        <n-switch
          :value="prefs.tickerTransparent"
          size="small"
          aria-label="悬浮条透明背景"
          @update:value="(val: boolean) => prefs.setTickerTransparent(val)"
        />
      </div>
    </div>

    <div class="ticker-preview-strip">
      <div class="ticker-preview-canvas">
        <div class="ticker-preview-pill mono" :class="{ bare: prefs.tickerTransparent }">
          <div class="tp-row">
            <CoinBadge symbol="BTC" :size="14" />
            <b>96,420.5</b>
            <span class="gain">+2.48%</span>
            <span class="gain">↑ 上涨</span>
          </div>
          <div class="tp-row">
            <CoinBadge symbol="ETH" :size="14" />
            <b>3,412.80</b>
            <span class="loss">-1.36%</span>
            <span class="loss">↓ 下跌</span>
          </div>
        </div>
      </div>
    </div>

    <div class="flat-pref-row">
      <div class="pref-label">
        <span class="pref-title">全局 B/S 提醒门槛</span>
        <span class="pref-desc">仅达到所选命中率档位且通过验收的方向会触发提醒</span>
      </div>
      <div class="pref-control">
        <select
          :value="store.threshold"
          class="ui-select mono"
          aria-label="设置提醒门槛"
          @change="handleThresholdChange"
        >
          <option v-for="tier in TIERS" :key="tier" :value="tier">{{ tier }}%</option>
        </select>
      </div>
    </div>
  </div>

  <p class="flat-footnote">
    提示：右键悬浮条可快速切换透明/不透明样式或隐藏；左键托盘图标唤起或隐藏主界面，右键托盘开关悬浮条或退出。
  </p>
</template>

<style scoped src="./settings-shared.css"></style>
<style scoped>
.ticker-preview-strip {
  padding: 0 0 10px;
}

.ticker-preview-canvas {
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 8px 12px;
  border-radius: var(--radius-ui);
  border: 1px solid var(--border-edge);
  background-color: var(--bg-elevated);
  background-image:
    linear-gradient(45deg, var(--bg-thead) 25%, transparent 25%),
    linear-gradient(-45deg, var(--bg-thead) 25%, transparent 25%),
    linear-gradient(45deg, transparent 75%, var(--bg-thead) 75%),
    linear-gradient(-45deg, transparent 75%, var(--bg-thead) 75%);
  background-size: 12px 12px;
  background-position: 0 0, 0 6px, 6px -6px, -6px 0;
}

.ticker-preview-pill {
  width: 100%;
  max-width: 310px;
  padding: 3px 11px;
  border-radius: 8px;
  background: var(--ticker-bg);
  border: 1px solid var(--ticker-border);
  font-size: 11.5px;
  color: var(--text-light);
  transition: background-color 0.14s ease, border-color 0.14s ease;
}

.ticker-preview-pill.bare {
  background: transparent;
  border-color: transparent;
  border-radius: 0;
  text-shadow: var(--ticker-shadow);
}

.tp-row {
  display: grid;
  grid-template-columns: 1fr auto auto auto;
  align-items: center;
  gap: 10px;
  height: 22px;
  text-align: right;
}

.tp-row + .tp-row {
  border-top: 1px solid var(--ticker-divider);
}

.ticker-preview-pill.bare .tp-row + .tp-row {
  border-top-color: transparent;
}

.flat-footnote {
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px solid var(--border-edge);
  font-size: 11px;
  color: var(--text-muted);
}
</style>
