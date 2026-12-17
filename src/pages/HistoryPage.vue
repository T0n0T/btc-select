<script setup lang="ts">
import { computed, ref, shallowRef, watch } from 'vue';
import CoinBadge from '@/components/CoinBadge.vue';
import { useAppStore } from '@/stores/app';
import { formatIpcError, ipcRequest } from '@/api/ipc';
import type { SignalPage, SignalResult } from '@/types/ipc';
import {
  formatBeijingTime,
  formatPrice,
  formatProbabilityPercent,
  formatRatePercent,
} from '@/utils/format';

const store = useAppStore();

const filterSymbol = ref<string>('ALL');
const filterResult = ref<'ALL' | SignalResult>('ALL');

const limit = 50;
const page = ref(1);
const response = shallowRef<SignalPage | null>(null);
const loading = ref(false);
const error = ref('');
const retry = ref(0);
const symbolChoices = computed(() =>
  Array.from(new Set([...store.watchlist, ...(response.value?.symbols ?? [])])),
);
const sortedSignals = computed(() => response.value?.items ?? []);
const pages = computed(() => Math.ceil((response.value?.total ?? 0) / limit));

watch([filterSymbol, filterResult], () => { page.value = 1; });
watch(
  [filterSymbol, filterResult, page, () => store.generation, () => store.signalRevision, retry],
  async ([symbol, result, current], _, onCleanup) => {
    let stale = false;
    onCleanup(() => { stale = true; });
    loading.value = true;
    error.value = '';
    try {
      const data = await ipcRequest('signal_page', {
        symbol: symbol === 'ALL' ? undefined : symbol,
        result: result === 'ALL' ? undefined : result,
        page: current,
        limit,
      });
      if (stale) return;
      response.value = data;
      page.value = data.page;
    } catch (err) {
      if (!stale) error.value = formatIpcError(err);
    } finally {
      if (!stale) loading.value = false;
    }
  },
  { immediate: true },
);

const summaryStats = computed(() => {
  const { hit = 0, miss = 0, pending = 0 } = response.value?.counts ?? {};
  const settled = hit + miss;
  return {
    total: response.value?.total ?? 0, pending, hit, miss,
    hitRate: settled > 0 ? hit / settled : null,
  };
});

function resultLabel(result: SignalResult): { text: string; tone: string } {
  if (result === 'hit') return { text: '命中', tone: 'gain' };
  if (result === 'miss') return { text: '未命中', tone: 'loss' };
  return { text: '跟踪中', tone: 'sky' };
}
</script>

<template>
  <div class="page-stack">
    <div class="page-title-row">
      <div class="page-title">
        <span>信号记录</span>
        <span class="sub">24 小时结果跟踪 · 北京时间</span>
      </div>

      <div class="actions-row">
        <select v-model="filterSymbol" class="ui-select" aria-label="筛选合约">
          <option value="ALL">全部合约</option>
          <option v-for="sym in symbolChoices" :key="sym" :value="sym">{{ sym }}</option>
        </select>
        <select v-model="filterResult" class="ui-select" aria-label="筛选结果">
          <option value="ALL">全部状态</option>
          <option value="pending">跟踪中</option>
          <option value="hit">命中</option>
          <option value="miss">未命中</option>
        </select>
      </div>
    </div>

    <div v-if="!loading && !error && summaryStats.total > 0" class="summary-bar sub mono">
      <span>
        共 {{ summaryStats.total }} 条 · 跟踪中 {{ summaryStats.pending }} · 命中 {{ summaryStats.hit }} · 未命中 {{ summaryStats.miss }}
      </span>
      <span v-if="summaryStats.hitRate !== null">
        已结算命中率：<b :class="summaryStats.hitRate >= 0.5 ? 'gain' : 'gold'">{{ formatRatePercent(summaryStats.hitRate) }}</b>
      </span>
    </div>

    <div v-if="loading" class="panel-card">读取信号记录中…</div>
    <div v-else-if="error" class="panel-card loss">
      {{ error }} <button class="ui-link" @click="retry++">重试</button>
    </div>
    <div v-else-if="sortedSignals.length > 0" class="group-card">
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>合约</th>
              <th>触发时间</th>
              <th>预测</th>
              <th class="extra-col">信号价</th>
              <th class="extra-col">版本</th>
              <th>来源</th>
              <th>结果</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(sig, idx) in sortedSignals" :key="`${sig.symbol}-${sig.time}-${sig.side}-${idx}`">
              <td>
                <button class="coin-row-btn" @click="store.jumpToChart(sig.symbol)">
                  <CoinBadge :symbol="sig.symbol" />
                </button>
              </td>
              <td :title="formatBeijingTime(sig.time, 'YYYY-MM-DD HH:mm:ss')">
                {{ formatBeijingTime(sig.time, 'MM/DD HH:mm') }}
              </td>
              <td :class="sig.side === 'B' ? 'gain' : 'loss'">
                <b>{{ sig.side }} {{ formatProbabilityPercent(sig.probability) }}</b>
              </td>
              <td class="extra-col">{{ formatPrice(sig.symbol, sig.price) }}</td>
              <td class="extra-col dim">{{ sig.version || '—' }}</td>
              <td>
                <span v-if="sig.offline" class="status-tag gold">离线补算</span>
                <span v-else class="dim">在线</span>
              </td>
              <td>
                <span class="status-tag" :class="resultLabel(sig.result).tone">
                  {{ resultLabel(sig.result).text }}
                </span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div v-else class="panel-card">
      <b>暂无信号记录</b>
      <p class="sub sub-para">
        {{
          !response?.symbols.length
            ? '已启用且通过封存验证的模型会在每根 15 分钟 K 线收盘时评估候选；同一轮趋势仅提醒一次，离线恢复后按时间顺序补算。'
            : '当前筛选条件下没有匹配的信号记录。'
        }}
      </p>
    </div>

    <div v-if="!loading && !error && pages > 1" class="actions-row">
      <button class="ui-btn" :disabled="page <= 1" @click="page--">上一页</button>
      <span class="sub">第 {{ page }} / {{ pages }} 页</span>
      <button class="ui-btn" :disabled="page >= pages" @click="page++">下一页</button>
    </div>

    <div class="panel-card">
      <b>如何判断转折成功</b>
      <p class="sub sub-para">
        以 15 分钟信号收盘价为基准，在后续 24 小时（6 根 4 小时线）中，至少 4 根收在有利方向，且第 6 根较信号价有利移动至少 0.5 倍信号当时的 4 小时 ATR。
      </p>
    </div>
  </div>
</template>

<style scoped>
.coin-row-btn {
  display: inline-flex;
  align-items: center;
}
</style>
