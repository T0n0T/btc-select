<script setup lang="ts">
import { NSwitch } from 'naive-ui';
import CoinBadge from '@/components/CoinBadge.vue';
import { useAppStore } from '@/stores/app';
import { usePrefsStore } from '@/stores/prefs';
import {
  TIERS,
  type TrendDisplayMode,
  type TrendDisplayPeriod,
  type TrendDisplayRule,
} from '@/types/ipc';

const store = useAppStore();
const prefs = usePrefsStore();

async function handleThresholdChange(e: Event) {
  const val = Number((e.target as HTMLSelectElement).value);
  await store.setThreshold(val);
}

function updateTrendRule(patch: Partial<TrendDisplayRule>) {
  void store.setTrendRule({ ...store.trendRule, ...patch });
}

function describeTrendRule() {
  const rule = store.trendRule;
  if (rule.mode === 'hidden') return '不显示状态。B/S 候选和提醒照常按各自策略处理。';
  if (rule.mode === 'strategy') {
    return '沿用每个合约的策略状态。该状态仅用于显示及策略内部方向资格，不表示已验证的未来预测。';
  }
  const period = { '15m': '15 分钟', '1h': '1 小时', '4h': '4 小时', '1d': '日线' }[rule.period];
  if (rule.mode === 'macd_engulf') {
    return `使用已收盘的 ${period} K 线运行状态机：MACD 柱体数值变大且出现阳包阴（含至少 2 根连续阳线放量反包上一组至少 2 根连续阴线）转为上涨；上涨中收盘实体跌破跟踪阳包阴实体底价转为震荡；上涨中出现图表「卖出」标志转为下跌；下跌中回落至上涨波段中点上方 8% 误差内且连续 2 根不创新低，或出现阳包阴，均转为震荡。`;
  }
  return `每个自选合约分别计算已收盘的 ${period} SMA${rule.fast}/SMA${rule.slow}。短线高于长线超过 ${rule.neutralBps} bp 显示上涨，低于长线超过该宽度显示下跌，其余显示震荡。没有滞回记忆。`;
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

    <div class="flat-pref-row trend-rule-row">
      <div class="pref-label">
        <span class="pref-title">行情状态显示规则</span>
        <span class="pref-desc">{{ describeTrendRule() }}</span>
      </div>
      <div class="pref-control trend-rule-control">
        <select
          :value="store.trendRule.mode"
          class="ui-select"
          aria-label="行情状态显示规则"
          :disabled="store.isBusy('trend_rule')"
          @change="
            updateTrendRule({
              mode: ($event.target as HTMLSelectElement).value as TrendDisplayMode,
            })
          "
        >
          <option value="strategy">策略当前状态</option>
          <option value="ma">自定义均线</option>
          <option value="macd_engulf">MACD + 阳包阴</option>
          <option value="hidden">不显示</option>
        </select>
        <template v-if="store.trendRule.mode === 'ma' || store.trendRule.mode === 'macd_engulf'">
          <select
            :value="store.trendRule.period"
            class="ui-select"
            aria-label="行情状态周期"
            :disabled="store.isBusy('trend_rule')"
            @change="
              updateTrendRule({ period: ($event.target as HTMLSelectElement).value as TrendDisplayPeriod })
            "
          >
            <option value="15m">15 分钟</option>
            <option value="1h">1 小时</option>
            <option value="4h">4 小时</option>
            <option value="1d">日线</option>
          </select>
          <template v-if="store.trendRule.mode === 'ma'">
            <label class="trend-number">
              短均
              <input
                :value="store.trendRule.fast"
                class="ui-input"
                type="number"
                min="1"
                max="249"
                step="1"
                aria-label="短均线长度"
                :disabled="store.isBusy('trend_rule')"
                @change="updateTrendRule({ fast: Number(($event.target as HTMLInputElement).value) })"
              />
            </label>
            <label class="trend-number">
              长均
              <input
                :value="store.trendRule.slow"
                class="ui-input"
                type="number"
                min="2"
                max="250"
                step="1"
                aria-label="长均线长度"
                :disabled="store.isBusy('trend_rule')"
                @change="updateTrendRule({ slow: Number(($event.target as HTMLInputElement).value) })"
              />
            </label>
            <label class="trend-number">
              中性区 bp
              <input
                :value="store.trendRule.neutralBps"
                class="ui-input"
                type="number"
                min="0"
                max="1000"
                step="1"
                aria-label="均线中性区宽度"
                :disabled="store.isBusy('trend_rule')"
                @change="
                  updateTrendRule({ neutralBps: Number(($event.target as HTMLInputElement).value) })
                "
              />
            </label>
          </template>
        </template>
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

.trend-rule-control {
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-end;
  gap: 6px;
}

.trend-number {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  color: var(--text-dim);
  font-size: 11px;
}

.trend-number .ui-input {
  width: 68px;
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
