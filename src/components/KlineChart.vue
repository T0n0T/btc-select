<script setup lang="ts">
import {
  CandlestickSeries,
  createChart,
  HistogramSeries,
  type CandlestickData,
  type HistogramData,
  type IChartApi,
  type ISeriesApi,
  type MouseEventParams,
  type Time,
  type UTCTimestamp,
} from 'lightweight-charts';
import { onBeforeUnmount, onMounted, ref, watch } from 'vue';
import { useAppStore } from '@/stores/app';
import type { Candle, Period } from '@/types/ipc';
import { formatIpcError } from '@/api/ipc';
import { formatPrice, formatUtcDateTime, getPriceDigits } from '@/utils/format';

const props = defineProps<{
  symbol: string;
  period: Period;
  dataEnd: number | null;
  dataCount: number;
}>();

const emit = defineEmits<{
  manage: [symbol: string];
}>();

const store = useAppStore();

const plotRef = ref<HTMLDivElement | null>(null);
const loading = ref(false);
const errorMsg = ref('');
const hasCandles = ref(false);
const hoveredBar = ref<{
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
} | null>(null);
const latestBar = ref<Candle | null>(null);

let chart: IChartApi | null = null;
let candleSeries: ISeriesApi<'Candlestick'> | null = null;
let volumeSeries: ISeriesApi<'Histogram'> | null = null;
let resizeObserver: ResizeObserver | null = null;
let requestSeq = 0;
let currentSeriesKey = '';
let cachedCandlesByTime = new Map<number, Candle>();

const RISE_COLOR = '#50cda6';
const FALL_COLOR = '#f27686';
const GRID_COLOR = '#26303e';

function applyPriceAndTimeOptions(samplePrice?: number) {
  if (!chart || !candleSeries) return;
  const digits = getPriceDigits(props.symbol, samplePrice);
  const minMove = Number((1 / Math.pow(10, digits)).toFixed(digits));

  candleSeries.applyOptions({
    priceFormat: {
      type: 'custom',
      minMove,
      formatter: (value: number) => formatPrice(props.symbol, value),
    },
  });

  chart.timeScale().applyOptions({
    timeVisible: props.period !== '1d',
    secondsVisible: false,
    borderColor: GRID_COLOR,
  });
}

function handleCrosshairMove(param: MouseEventParams<Time>) {
  if (!param.time || typeof param.time !== 'number') {
    hoveredBar.value = null;
    return;
  }
  const bar = cachedCandlesByTime.get(param.time);
  hoveredBar.value = bar ?? null;
}

function initChart() {
  if (!plotRef.value || chart) return;

  chart = createChart(plotRef.value, {
    autoSize: true,
    layout: {
      background: { color: '#11161e' },
      textColor: '#a6b5c8',
      fontSize: 11,
    },
    grid: {
      vertLines: { color: GRID_COLOR },
      horzLines: { color: GRID_COLOR },
    },
    rightPriceScale: {
      borderVisible: false,
      scaleMargins: { top: 0.08, bottom: 0.28 },
    },
    timeScale: {
      timeVisible: props.period !== '1d',
      secondsVisible: false,
      borderColor: GRID_COLOR,
    },
    localization: {
      locale: 'zh-CN',
    },
    crosshair: {
      vertLine: { labelBackgroundColor: '#2c3747' },
      horzLine: { labelBackgroundColor: '#2c3747' },
    },
  });

  candleSeries = chart.addSeries(CandlestickSeries, {
    upColor: RISE_COLOR,
    downColor: FALL_COLOR,
    wickUpColor: RISE_COLOR,
    wickDownColor: FALL_COLOR,
    borderVisible: false,
  });

  volumeSeries = chart.addSeries(HistogramSeries, {
    priceScaleId: 'volume',
    priceFormat: { type: 'volume' },
    lastValueVisible: false,
    priceLineVisible: false,
  });
  volumeSeries.priceScale().applyOptions({
    scaleMargins: { top: 0.82, bottom: 0 },
  });

  chart.subscribeCrosshairMove(handleCrosshairMove);

  resizeObserver = new ResizeObserver(() => {
    if (chart && plotRef.value && plotRef.value.clientWidth > 0 && plotRef.value.clientHeight > 0) {
      chart.resize(plotRef.value.clientWidth, plotRef.value.clientHeight);
    }
  });
  resizeObserver.observe(plotRef.value);
}

function normalizeCandles(raw: Candle[]): Candle[] {
  const dedup = new Map<number, Candle>();
  for (const bar of raw) {
    if (!Number.isFinite(bar.time)) continue;
    dedup.set(bar.time, bar);
  }
  return Array.from(dedup.values()).sort((a, b) => a.time - b.time);
}

async function loadCandles(isSeriesSwitch: boolean) {
  if (!props.symbol) return;

  const seq = ++requestSeq;
  if (isSeriesSwitch) {
    loading.value = true;
    errorMsg.value = '';
  }

  try {
    const raw = await store.fetchCandles(props.symbol, props.period);
    if (seq !== requestSeq) return;

    const sorted = normalizeCandles(raw ?? []);
    cachedCandlesByTime = new Map(sorted.map((c) => [c.time, c]));
    hasCandles.value = sorted.length > 0;
    latestBar.value = sorted.length > 0 ? sorted[sorted.length - 1] : null;
    errorMsg.value = '';

    if (!chart || !candleSeries || !volumeSeries) {
      initChart();
    }
    if (!chart || !candleSeries || !volumeSeries) return;

    const samplePrice = latestBar.value?.close;
    applyPriceAndTimeOptions(samplePrice);

    const prevRange = !isSeriesSwitch ? chart.timeScale().getVisibleLogicalRange() : null;

    const candleData: CandlestickData<UTCTimestamp>[] = sorted.map((c) => ({
      time: c.time as UTCTimestamp,
      open: c.open,
      high: c.high,
      low: c.low,
      close: c.close,
    }));

    const volumeData: HistogramData<UTCTimestamp>[] = sorted.map((c) => ({
      time: c.time as UTCTimestamp,
      value: c.volume,
      color: c.close >= c.open ? `${RISE_COLOR}80` : `${FALL_COLOR}80`,
    }));

    candleSeries.setData(candleData);
    volumeSeries.setData(volumeData);

    if (isSeriesSwitch || !prevRange) {
      chart.timeScale().setVisibleLogicalRange({ from: Math.max(0, sorted.length - 160), to: sorted.length + 3 });
    } else {
      chart.timeScale().setVisibleLogicalRange(prevRange);
    }
  } catch (err) {
    if (seq !== requestSeq) return;
    errorMsg.value = formatIpcError(err);
    if (isSeriesSwitch) {
      hasCandles.value = false;
      latestBar.value = null;
      cachedCandlesByTime.clear();
      candleSeries?.setData([]);
      volumeSeries?.setData([]);
    }
  } finally {
    if (seq === requestSeq) {
      loading.value = false;
    }
  }
}

watch(
  () => [props.symbol, props.period, props.dataEnd, props.dataCount] as const,
  ([sym, period, , count], oldVal) => {
    const nextKey = `${sym}:${period}`;
    const isSeriesSwitch = nextKey !== currentSeriesKey;
    currentSeriesKey = nextKey;

    if (!sym || count <= 0) {
      if (isSeriesSwitch) {
        hasCandles.value = false;
        latestBar.value = null;
        errorMsg.value = '';
        cachedCandlesByTime.clear();
        candleSeries?.setData([]);
        volumeSeries?.setData([]);
      }
      return;
    }

    const prevCount = oldVal?.[3] ?? 0;
    const prevEnd = oldVal?.[2] ?? null;
    if (isSeriesSwitch || count !== prevCount || props.dataEnd !== prevEnd) {
      void loadCandles(isSeriesSwitch);
    }
  },
  { immediate: true },
);

onMounted(() => {
  initChart();
});

onBeforeUnmount(() => {
  requestSeq += 1;
  resizeObserver?.disconnect();
  resizeObserver = null;
  if (chart) {
    chart.unsubscribeCrosshairMove(handleCrosshairMove);
    chart.remove();
    chart = null;
  }
  candleSeries = null;
  volumeSeries = null;
});

function formatVol(v: number): string {
  if (!Number.isFinite(v)) return '—';
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
  if (v >= 1_000) return `${(v / 1_000).toFixed(2)}K`;
  return v.toFixed(2);
}

const displayBar = () => hoveredBar.value ?? latestBar.value;
</script>

<template>
  <div class="kline-wrap">
    <div v-if="dataCount > 0 && (hasCandles || loading)" class="ohlc-bar mono sub">
      <template v-if="displayBar()">
        <span>{{ formatUtcDateTime(displayBar()!.time, period !== '1d') }}</span>
        <span>开 <b>{{ formatPrice(symbol, displayBar()!.open) }}</b></span>
        <span>高 <b class="gain">{{ formatPrice(symbol, displayBar()!.high) }}</b></span>
        <span>低 <b class="loss">{{ formatPrice(symbol, displayBar()!.low) }}</b></span>
        <span>
          收
          <b :class="displayBar()!.close >= displayBar()!.open ? 'gain' : 'loss'">
            {{ formatPrice(symbol, displayBar()!.close) }}
          </b>
        </span>
        <span>量 <b>{{ formatVol(displayBar()!.volume) }}</b></span>
      </template>
      <span v-else-if="loading">正在加载本地 {{ period }} K 线…</span>
    </div>

    <div v-show="dataCount > 0 && (hasCandles || loading)" class="chart-stage">
      <div ref="plotRef" class="chart-canvas" :aria-label="`${symbol} ${period} 本地 K 线与成交量，时间为 UTC`" />
      <div v-if="loading && !hasCandles" class="chart-overlay sub">正在加载 K 线…</div>
    </div>

    <div v-if="dataCount > 0 && errorMsg && !hasCandles && !loading" class="panel-card">
      <div class="line-between">
        <div>
          <b class="loss">加载本地 K 线失败</b>
          <p class="sub sub-para">{{ errorMsg }}</p>
        </div>
        <button class="ui-btn" @click="loadCandles(true)">重试</button>
      </div>
    </div>

    <div v-else-if="dataCount === 0 || (!hasCandles && !loading)" class="panel-card">
      <div class="line-between">
        <div>
          <b>{{ dataCount > 0 ? '当前周期暂无已收盘 K 线' : '已加入实时行情' }}</b>
          <p class="sub sub-para">
            {{
              dataCount > 0
                ? '本地已缓存部分 15 分钟数据，但尚未聚合出足够完整的该周期已收盘 K 线。'
                : '尚未下载历史 K 线数据。本地保存 15 分钟数据后可查看 15 分钟、4 小时与日线图表（离线亦可查看）。'
            }}
          </p>
        </div>
        <button class="ui-link" @click="emit('manage', symbol)">前往设置下载历史数据 →</button>
      </div>
    </div>

    <a
      v-if="dataCount > 0 && hasCandles"
      class="chart-credit"
      href="https://www.tradingview.com/"
      target="_blank"
      rel="noopener noreferrer"
    >
      UTC · TradingView Lightweight Charts™ · Copyright (c) 2026 TradingView, Inc.
    </a>
  </div>
</template>

<style scoped>
.kline-wrap {
  display: flex;
  flex-direction: column;
}

.ohlc-bar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  font-size: 11px;
  padding: 2px 0 6px;
}

.ohlc-bar b {
  font-weight: 600;
  color: var(--text-light);
}

.ohlc-bar b.gain {
  color: var(--gain);
}

.ohlc-bar b.loss {
  color: var(--loss);
}

.chart-stage {
  position: relative;
  width: 100%;
  height: clamp(220px, 34vh, 340px);
  border: 1px solid var(--border-edge);
  border-radius: 6px;
  overflow: hidden;
  background: #11161e;
}

.chart-canvas {
  width: 100%;
  height: 100%;
}

.chart-overlay {
  position: absolute;
  inset: 0;
  display: grid;
  place-items: center;
  background: rgba(17, 22, 30, 0.72);
}
</style>
