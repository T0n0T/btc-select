<script setup lang="ts">
import { ExternalLink } from '@lucide/vue';
import { getVersion } from '@tauri-apps/api/app';
import { isTauri } from '@tauri-apps/api/core';
import { onMounted, ref } from 'vue';

const appVersion = ref('—');

onMounted(async () => {
  if (!isTauri()) return;
  try {
    appVersion.value = `v${await getVersion()}`;
  } catch {
    appVersion.value = '未知';
  }
});
</script>

<template>
  <div class="flat-sec-head">
    <div class="flat-sec-title-group">
      <h2 class="flat-sec-title">关于</h2>
      <span class="sub">版本信息与第三方署名</span>
    </div>
  </div>

  <div class="flat-pref-list">
    <div class="flat-pref-row">
      <div class="pref-label">
        <span class="pref-title">BTC Select</span>
        <span class="pref-desc">面向 OKX USDT 本位永续合约的桌面盯盘与离线模型研究工具</span>
      </div>
      <div class="pref-control">
        <span class="about-version mono">{{ appVersion }}</span>
      </div>
    </div>

    <div class="flat-pref-row">
      <div class="pref-label">
        <span class="pref-title">图表库署名</span>
        <span class="pref-desc">
          TradingView Lightweight Charts™ · Copyright (c) 2026 TradingView, Inc. · Apache License 2.0
        </span>
      </div>
      <div class="pref-control">
        <a
          class="ui-link about-link"
          href="https://www.tradingview.com/"
          target="_blank"
          rel="noopener noreferrer"
        >
          <span>Powered by TradingView</span>
          <ExternalLink :size="11" aria-hidden="true" />
        </a>
      </div>
    </div>
  </div>
</template>

<style scoped>
.about-version {
  font-size: 12px;
  color: var(--text-dim);
}

.about-link {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
</style>

<style scoped src="./settings-shared.css"></style>
