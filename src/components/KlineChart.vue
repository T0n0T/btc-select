<script setup lang="ts">
import {
  CandlestickSeries,
  createChart,
  HistogramSeries,
  type IChartApi,
  type IPaneApi,
  type ISeriesApi,
  LineSeries,
  type MouseEventParams,
  type Time,
  type UTCTimestamp,
} from 'lightweight-charts';
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import KlineOverlay from '@/components/kline/KlineOverlay.vue';
import KlineToolbar from '@/components/kline/KlineToolbar.vue';
import {
  buildCandlestickData,
  buildChartThemeOptions,
  buildKdjLineData,
  buildMacdHistData,
  buildMacdHistPoint,
  buildMacdLineData,
  buildMacdLinePoint,
  buildMaLineData,
  buildMaLinePoint,
  buildPriceFormat,
  buildVolumeData,
  buildVolumePoint,
  KDJ_PRICE_FORMAT,
  upsertMacdHistSeries,
  upsertMacdLineSeries,
} from '@/components/kline/chartHelpers';
import {
  useKlineData,
  type KlineDataHooks,
  type LiveTickSeriesUpdate,
} from '@/composables/useKlineData';
import { useKlineImportedIndicators } from '@/composables/useKlineImportedIndicators';
import { usePrefsStore } from '@/stores/prefs';
import type { Candle, Period } from '@/types/ipc';
import {
  computeKdj,
  computeMovingAverage,
  getMacdPrecision,
  type KdjPoint,
  type MaPoint,
} from '@/utils/indicators';
import { type ChartPalette, getChartPalette } from '@/utils/theme';

const props = withDefaults(
  defineProps<{
    symbol: string;
    period: Period;
    dataEnd: number | null;
    dataCount: number;
    dataInitialized?: boolean;
    online?: boolean;
    livePrice?: number | null;
    liveAt?: number | null;
    nowTickMs?: number;
    refreshToken?: number;
  }>(),
  {
    dataInitialized: false,
    online: false,
    livePrice: null,
    liveAt: null,
    nowTickMs: 0,
    refreshToken: 0,
  },
);

const emit = defineEmits<{
  manage: [symbol: string];
  loadingChange: [loading: boolean];
}>();

const prefs = usePrefsStore();

const plotRef = ref<HTMLDivElement | null>(null);
const maDataVersion = ref(0);

let chart: IChartApi | null = null;
let candleSeries: ISeriesApi<'Candlestick'> | null = null;
let volumePane: IPaneApi<Time> | null = null;
let macdPane: IPaneApi<Time> | null = null;
let kdjPane: IPaneApi<Time> | null = null;
let volumeSeries: ISeriesApi<'Histogram'> | null = null;
let macdHistSeries: ISeriesApi<'Histogram'> | null = null;
let macdDifSeries: ISeriesApi<'Line'> | null = null;
let macdDeaSeries: ISeriesApi<'Line'> | null = null;
let kdjKSeries: ISeriesApi<'Line'> | null = null;
let kdjDSeries: ISeriesApi<'Line'> | null = null;
let kdjJSeries: ISeriesApi<'Line'> | null = null;
let kdjPoints: KdjPoint[] = [];
const kdjByTimeMap = new Map<number, KdjPoint>();
const kdjVersion = ref(0);
let appliedSubPaneLayoutKey = '';
let resizeObserver: ResizeObserver | null = null;
const maSeriesMap = new Map<string, ISeriesApi<'Line'>>();
const maPointsMap = new Map<string, MaPoint[]>();
const maByTimeMap = new Map<string, Map<number, number>>();

let data!: ReturnType<typeof useKlineData>;
const imported = useKlineImportedIndicators(
  () => data.getSortedCandles(),
  () => {
    const palette = currentPalette();
    return { up: palette.rise, down: palette.fall };
  },
);

const dataHooks: KlineDataHooks = {
  onLoadingChange: (val) => emit('loadingChange', val),
  isChartReady: () => Boolean(chart && candleSeries),
  ensureChartReady: () => {
    if (!chart || !candleSeries) {
      initChart();
    }
    return Boolean(chart && candleSeries);
  },
  getVisibleRange: () => chart?.timeScale().getVisibleLogicalRange() ?? null,
  setVisibleRange: (range) => chart?.timeScale().setVisibleLogicalRange(range),
  applyPriceAndTimeOptions,
  recomputeMaCache,
  syncAllSeries,
  clearChartData,
  resetImportedRenderer: () => imported.resetImportedRenderer(),
  applyLiveTickToSeries,
};

data = useKlineData(props, dataHooks);

const {
  loading,
  loadingOlder,
  reachedEarliest,
  errorMsg,
  hasCandles,
  hoveredBar,
  latestBar,
  hoveredMacd,
  latestMacd,
  getSortedCandles,
  getMacdPoints,
  findCandle,
  findMacd,
  getRequestSeq,
  getCurrentSeriesKey,
  beginRangeSuppression,
  releaseRangeSuppressionAndRecheck,
  handleVisibleLogicalRangeChange,
  retry,
  dispose: disposeData,
} = data;

const {
  formulaPopoverOpen,
  formulaPicking,
  formulaImportError,
  formulaRuntimeError,
  pickFormulaFile,
  handleFormulaFileChange,
  activateImportedIndicator,
  deactivateImportedIndicator,
  removeImportedIndicator,
  bindLayer,
  disposeLayer,
  renderImportedIndicator,
} = imported;

const displayBar = computed(() => hoveredBar.value ?? latestBar.value);
const displayMacd = computed(() => (hoveredBar.value ? hoveredMacd.value : latestMacd.value));
const displayKdj = computed(() => {
  void kdjVersion.value;
  const bar = displayBar.value;
  if (bar) return kdjByTimeMap.get(bar.time) ?? null;
  return kdjPoints.length > 0 ? kdjPoints[kdjPoints.length - 1] : null;
});

const maLegendItems = computed(() => {
  void maDataVersion.value;
  const refBar = displayBar.value;
  return prefs.maLines.map((cfg) => ({
    cfg,
    label: `${cfg.type}${cfg.period}`,
    value:
      cfg.enabled && refBar
        ? (maByTimeMap.get(cfg.id)?.get(refBar.time) ?? null)
        : null,
  }));
});

function currentPalette(): ChartPalette {
  return getChartPalette(prefs.resolvedTheme, prefs.colorScheme);
}

function applyPriceAndTimeOptions(samplePrice?: number) {
  if (!chart || !candleSeries) return;
  const palette = currentPalette();
  const priceFormat = buildPriceFormat(props.symbol, samplePrice);

  candleSeries.applyOptions({
    upColor: palette.rise,
    downColor: palette.fall,
    wickUpColor: palette.rise,
    wickDownColor: palette.fall,
    priceFormat,
  });

  for (const series of maSeriesMap.values()) {
    series.applyOptions({ priceFormat });
  }

  chart.timeScale().applyOptions({
    timeVisible: props.period !== '1d',
    secondsVisible: false,
    borderColor: palette.border,
  });
}

function clearMaSeries() {
  if (!chart) {
    maSeriesMap.clear();
    return;
  }
  for (const series of maSeriesMap.values()) {
    chart.removeSeries(series);
  }
  maSeriesMap.clear();
}

function recomputeMaCache() {
  maPointsMap.clear();
  maByTimeMap.clear();
  const candles = getSortedCandles();
  for (const cfg of prefs.maLines) {
    if (!cfg.enabled) continue;
    const pts = computeMovingAverage(candles, cfg.type, cfg.period);
    maPointsMap.set(cfg.id, pts);
    maByTimeMap.set(cfg.id, new Map(pts.map((pt) => [pt.time, pt.value])));
  }
  maDataVersion.value += 1;
}

function syncMaSeriesData(recreate = false) {
  if (!chart) return;
  if (recreate) {
    clearMaSeries();
  }

  const enabledLines = prefs.maLines.filter((line) => line.enabled);
  const enabledIds = new Set(enabledLines.map((line) => line.id));

  for (const [id, series] of Array.from(maSeriesMap.entries())) {
    if (!enabledIds.has(id)) {
      chart.removeSeries(series);
      maSeriesMap.delete(id);
    }
  }

  const priceFormat = buildPriceFormat(props.symbol, latestBar.value?.close);
  for (const cfg of enabledLines) {
    let series = maSeriesMap.get(cfg.id);
    if (!series) {
      series = chart.addSeries(
        LineSeries,
        {
          color: cfg.color,
          lineWidth: 1,
          priceFormat,
          lastValueVisible: false,
          priceLineVisible: false,
          crosshairMarkerVisible: false,
        },
        0,
      );
      maSeriesMap.set(cfg.id, series);
    } else {
      series.applyOptions({
        color: cfg.color,
        priceFormat,
      });
    }

    const pts = maPointsMap.get(cfg.id) ?? [];
    series.setData(buildMaLineData(pts));
  }
}

function ensureSubPanes() {
  if (!chart) return;
  if (!volumePane) {
    volumePane = chart.addPane(true);
    volumePane.setPreserveEmptyPane(true);
  }
  if (!macdPane) {
    macdPane = chart.addPane(true);
    macdPane.setPreserveEmptyPane(true);
  }
  if (!kdjPane) {
    kdjPane = chart.addPane(true);
    kdjPane.setPreserveEmptyPane(true);
  }
}

function applySubPaneLayout() {
  if (!chart || !volumePane || !macdPane || !kdjPane) return;
  const enabled = prefs.subIndicators;
  volumePane.setVisible(enabled.includes('VOL'));
  macdPane.setVisible(enabled.includes('MACD'));
  kdjPane.setVisible(enabled.includes('KDJ'));

  const layoutKey = enabled.join(',');
  if (layoutKey === appliedSubPaneLayoutKey) return;
  appliedSubPaneLayoutKey = layoutKey;
  chart.panes()[0]?.setStretchFactor(3.6);
  volumePane.setStretchFactor(1);
  macdPane.setStretchFactor(1);
  kdjPane.setStretchFactor(1);
}

function syncKdjData(candles: readonly Candle[], palette: ChartPalette) {
  if (!chart || !kdjPane) return;
  const points = computeKdj(candles, 9, 3, 3);
  kdjPoints = points;
  kdjByTimeMap.clear();
  for (const pt of points) kdjByTimeMap.set(pt.time, pt);
  kdjVersion.value += 1;

  const paneIndex = kdjPane.paneIndex();
  kdjKSeries = upsertMacdLineSeries(chart, kdjKSeries, palette.kdjK, KDJ_PRICE_FORMAT, paneIndex);
  kdjDSeries = upsertMacdLineSeries(chart, kdjDSeries, palette.kdjD, KDJ_PRICE_FORMAT, paneIndex);
  kdjJSeries = upsertMacdLineSeries(chart, kdjJSeries, palette.kdjJ, KDJ_PRICE_FORMAT, paneIndex);
  kdjKSeries.priceScale().applyOptions({
    autoScale: true,
    borderVisible: false,
    scaleMargins: { top: 0.12, bottom: 0.12 },
  });
  kdjKSeries.setData(buildKdjLineData(points, 'k'));
  kdjDSeries.setData(buildKdjLineData(points, 'd'));
  kdjJSeries.setData(buildKdjLineData(points, 'j'));
}

function syncSubSeriesData(palette: ChartPalette) {
  if (!chart) return;
  ensureSubPanes();
  applySubPaneLayout();
  if (!volumePane || !macdPane) return;
  const volumePaneIndex = volumePane.paneIndex();
  const macdPaneIndex = macdPane.paneIndex();
  const candles = getSortedCandles();
  const macdPoints = getMacdPoints();

  if (!volumeSeries) {
    volumeSeries = chart.addSeries(
      HistogramSeries,
      {
        priceFormat: { type: 'volume' },
        lastValueVisible: false,
        priceLineVisible: false,
      },
      volumePaneIndex,
    );
  }
  volumeSeries.priceScale().applyOptions({
    autoScale: true,
    borderVisible: false,
    scaleMargins: { top: 0.16, bottom: 0.04 },
  });
  volumeSeries.setData(buildVolumeData(candles, palette));

  const precision = getMacdPrecision(latestBar.value?.close);
  const minMove = Number((1 / Math.pow(10, precision)).toFixed(precision));
  const priceFormat = { type: 'price' as const, precision, minMove };

  macdHistSeries = upsertMacdHistSeries(chart, macdHistSeries, priceFormat, macdPaneIndex);
  macdHistSeries.priceScale().applyOptions({
    autoScale: true,
    borderVisible: false,
    scaleMargins: { top: 0.14, bottom: 0.12 },
  });

  macdDifSeries = upsertMacdLineSeries(
    chart,
    macdDifSeries,
    palette.macdDif,
    priceFormat,
    macdPaneIndex,
  );
  macdDeaSeries = upsertMacdLineSeries(
    chart,
    macdDeaSeries,
    palette.macdDea,
    priceFormat,
    macdPaneIndex,
  );

  macdHistSeries.setData(buildMacdHistData(macdPoints, palette));
  macdDifSeries.setData(buildMacdLineData(macdPoints, 'dif'));
  macdDeaSeries.setData(buildMacdLineData(macdPoints, 'dea'));
  syncKdjData(candles, palette);
}

function syncAllSeries() {
  if (!chart || !candleSeries) return;
  const candles = getSortedCandles();
  const palette = currentPalette();
  candleSeries.setData(buildCandlestickData(candles));
  syncMaSeriesData(false);
  syncSubSeriesData(palette);
  renderImportedIndicator();
}

function clearChartData() {
  maPointsMap.clear();
  maByTimeMap.clear();
  maDataVersion.value += 1;
  candleSeries?.setData([]);
  for (const series of maSeriesMap.values()) {
    series.setData([]);
  }
  volumeSeries?.setData([]);
  macdHistSeries?.setData([]);
  macdDifSeries?.setData([]);
  macdDeaSeries?.setData([]);
  kdjKSeries?.setData([]);
  kdjDSeries?.setData([]);
  kdjJSeries?.setData([]);
  kdjPoints = [];
  kdjByTimeMap.clear();
  kdjVersion.value += 1;
  imported.resetImportedRenderer();
}

function applyLiveTickToSeries(update: LiveTickSeriesUpdate) {
  if (!candleSeries) return;
  const palette = currentPalette();
  const bar = update.bar;

  candleSeries.update({
    time: bar.time as UTCTimestamp,
    open: bar.open,
    high: bar.high,
    low: bar.low,
    close: bar.close,
  });
  if (volumeSeries) {
    volumeSeries.update(
      buildVolumePoint(bar, update.mode === 'append' ? 0 : bar.volume, palette),
    );
  }

  const prevMaCounts = new Map<string, number>();
  for (const cfg of prefs.maLines) {
    if (cfg.enabled) {
      prevMaCounts.set(cfg.id, maPointsMap.get(cfg.id)?.length ?? 0);
    }
  }
  recomputeMaCache();
  for (const cfg of prefs.maLines) {
    if (!cfg.enabled) continue;
    const series = maSeriesMap.get(cfg.id);
    const pts = maPointsMap.get(cfg.id) ?? [];
    if (!series || pts.length === 0) continue;
    if ((prevMaCounts.get(cfg.id) ?? 0) === 0) {
      series.setData(buildMaLineData(pts));
    } else {
      series.update(buildMaLinePoint(pts[pts.length - 1]));
    }
  }

  const macdPoints = getMacdPoints();
  if (macdPoints.length > 0 && macdHistSeries && macdDifSeries && macdDeaSeries) {
    if (update.previousMacdCount === 0) {
      macdHistSeries.setData(buildMacdHistData(macdPoints, palette));
      macdDifSeries.setData(buildMacdLineData(macdPoints, 'dif'));
      macdDeaSeries.setData(buildMacdLineData(macdPoints, 'dea'));
    } else {
      const pt = macdPoints[macdPoints.length - 1];
      macdHistSeries.update(buildMacdHistPoint(pt, palette));
      macdDifSeries.update(buildMacdLinePoint(pt, 'dif'));
      macdDeaSeries.update(buildMacdLinePoint(pt, 'dea'));
    }
  }
  syncKdjData(getSortedCandles(), palette);
  renderImportedIndicator();
}

function handleCrosshairMove(param: MouseEventParams<Time>) {
  if (!param.time || typeof param.time !== 'number') {
    hoveredBar.value = null;
    hoveredMacd.value = null;
    return;
  }
  hoveredBar.value = findCandle(param.time);
  hoveredMacd.value = findMacd(param.time);
}

function initChart() {
  if (!plotRef.value || chart) return;
  const palette = currentPalette();
  const theme = buildChartThemeOptions(palette);

  chart = createChart(plotRef.value, {
    autoSize: true,
    ...theme,
    layout: { ...theme.layout, attributionLogo: false },
    rightPriceScale: {
      borderVisible: false,
      scaleMargins: { top: 0.08, bottom: 0.08 },
    },
    timeScale: {
      timeVisible: props.period !== '1d',
      secondsVisible: false,
      borderColor: palette.border,
    },
    localization: {
      locale: 'zh-CN',
    },
  });

  candleSeries = chart.addSeries(CandlestickSeries, {
    upColor: palette.rise,
    downColor: palette.fall,
    wickUpColor: palette.rise,
    wickDownColor: palette.fall,
    borderVisible: false,
  });

  ensureSubPanes();
  applySubPaneLayout();
  bindLayer(chart, candleSeries);
  chart.subscribeCrosshairMove(handleCrosshairMove);
  chart.timeScale().subscribeVisibleLogicalRangeChange(handleVisibleLogicalRangeChange);

  resizeObserver = new ResizeObserver(() => {
    if (chart && plotRef.value && plotRef.value.clientWidth > 0 && plotRef.value.clientHeight > 0) {
      chart.resize(plotRef.value.clientWidth, plotRef.value.clientHeight);
    }
  });
  resizeObserver.observe(plotRef.value);
}

function applyThemeAndColors() {
  if (!chart) return;
  const palette = currentPalette();
  const prevRange = hasCandles.value ? chart.timeScale().getVisibleLogicalRange() : null;

  chart.applyOptions(buildChartThemeOptions(palette));

  applyPriceAndTimeOptions(latestBar.value?.close);
  if (hasCandles.value) {
    beginRangeSuppression();
    syncSubSeriesData(palette);
    renderImportedIndicator();
    if (prevRange) {
      chart.timeScale().setVisibleLogicalRange(prevRange);
    }
    releaseRangeSuppressionAndRecheck(getRequestSeq(), getCurrentSeriesKey());
  }
}

function handleManage(symbolValue: string) {
  emit('manage', symbolValue);
}

watch([() => prefs.resolvedTheme, () => prefs.colorScheme], () => {
  applyThemeAndColors();
});

watch(
  () => prefs.subIndicators,
  () => {
    if (!chart) return;
    const prevRange = hasCandles.value ? chart.timeScale().getVisibleLogicalRange() : null;
    beginRangeSuppression();
    syncSubSeriesData(currentPalette());
    if (prevRange) {
      chart.timeScale().setVisibleLogicalRange(prevRange);
    }
    releaseRangeSuppressionAndRecheck(getRequestSeq(), getCurrentSeriesKey());
  },
  { deep: true },
);

watch(
  () => prefs.maLines,
  () => {
    recomputeMaCache();
    if (!chart) return;
    const prevRange = hasCandles.value ? chart.timeScale().getVisibleLogicalRange() : null;
    beginRangeSuppression();
    syncMaSeriesData(false);
    if (prevRange) {
      chart.timeScale().setVisibleLogicalRange(prevRange);
    }
    releaseRangeSuppressionAndRecheck(getRequestSeq(), getCurrentSeriesKey());
  },
  { deep: true },
);

onMounted(() => {
  initChart();
  if (getSortedCandles().length > 0 && chart && candleSeries) {
    beginRangeSuppression();
    applyThemeAndColors();
    const candles = getSortedCandles();
    candleSeries.setData(buildCandlestickData(candles));
    recomputeMaCache();
    syncMaSeriesData(true);
    syncSubSeriesData(currentPalette());
    renderImportedIndicator();
    chart.timeScale().setVisibleLogicalRange({
      from: Math.max(0, candles.length - 140),
      to: candles.length + 4,
    });
    releaseRangeSuppressionAndRecheck(getRequestSeq(), getCurrentSeriesKey());
  }
});

onBeforeUnmount(() => {
  disposeData();
  resizeObserver?.disconnect();
  resizeObserver = null;
  disposeLayer();
  if (chart) {
    chart.timeScale().unsubscribeVisibleLogicalRangeChange(handleVisibleLogicalRangeChange);
    chart.unsubscribeCrosshairMove(handleCrosshairMove);
    chart.remove();
    chart = null;
  }
  candleSeries = null;
  volumePane = null;
  macdPane = null;
  kdjPane = null;
  appliedSubPaneLayoutKey = '';
  volumeSeries = null;
  macdHistSeries = null;
  macdDifSeries = null;
  macdDeaSeries = null;
  kdjKSeries = null;
  kdjDSeries = null;
  kdjJSeries = null;
  kdjPoints = [];
  kdjByTimeMap.clear();
  kdjVersion.value += 1;
  maSeriesMap.clear();
});
</script>

<template>
  <div class="kline-wrap">
    <KlineToolbar
      v-model:formula-popover-open="formulaPopoverOpen"
      :visible="hasCandles || loading"
      :symbol="symbol"
      :period="period"
      :display-bar="displayBar"
      :ma-legend-items="maLegendItems"
      :display-macd="displayMacd"
      :display-kdj="displayKdj"
      :latest-bar="latestBar"
      :latest-macd="latestMacd"
      :picking-formula="formulaPicking"
      :formula-import-error="formulaImportError"
      :formula-runtime-error="formulaRuntimeError"
      @pick-formula="pickFormulaFile"
      @formula-file-change="handleFormulaFileChange"
      @activate-formula="activateImportedIndicator"
      @deactivate-formula="deactivateImportedIndicator"
      @remove-formula="removeImportedIndicator"
    >
      <div v-show="hasCandles || loading" class="chart-stage">
        <div
          ref="plotRef"
          class="chart-canvas"
          :aria-label="`${symbol} ${period} K 线与副图指标，时间为 UTC`"
        />
        <KlineOverlay
          variant="loading"
          :loading="loading"
          :has-candles="hasCandles"
          :symbol="symbol"
          :period="period"
        />
      </div>

      <template #status>
        <KlineOverlay
          variant="status"
          :loading-older="loadingOlder"
          :reached-earliest="reachedEarliest"
        />
      </template>
    </KlineToolbar>

    <KlineOverlay
      v-if="!hasCandles && !loading"
      variant="empty"
      :error-msg="errorMsg"
      :data-count="dataCount"
      :online="online"
      :symbol="symbol"
      @retry="retry"
      @manage="handleManage"
    />
  </div>
</template>

<style scoped>
.kline-wrap {
  flex: 1 1 auto;
  min-height: 0;
  height: 100%;
  display: flex;
  flex-direction: column;
}

.chart-stage {
  position: relative;
  width: 100%;
  flex: 1 1 auto;
  min-height: 260px;
  background: var(--bg-code);
}

.chart-canvas {
  width: 100%;
  height: 100%;
}
</style>
