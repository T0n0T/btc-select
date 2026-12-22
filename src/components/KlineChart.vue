<script setup lang="ts">
import {
  CandlestickSeries,
  createChart,
  CrosshairMode,
  HistogramSeries,
  type IChartApi,
  type IPaneApi,
  type ISeriesApi,
  LineSeries,
  type LogicalRange,
  type MouseEventParams,
  type Time,
  type UTCTimestamp,
} from 'lightweight-charts';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BarChart3,
  Eye,
  EyeOff,
  Loader2,
  Plus,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
  WifiOff,
} from '@lucide/vue';
import { NInputNumber, NPopover } from 'naive-ui';
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import { formatIpcError, isDesktopRuntime } from '@/api/ipc';
import { ImportedIndicatorLayer } from '@/charts/importedIndicatorLayer';
import { useAppStore } from '@/stores/app';
import { useImportedIndicatorsStore } from '@/stores/importedIndicators';
import { usePrefsStore } from '@/stores/prefs';
import type { Candle, Period } from '@/types/ipc';
import { mergeRecentCandles, normalizeCandles, prependCandles } from '@/utils/candles';
import { formatPrice, formatUtcDateTime, getPriceDigits } from '@/utils/format';
import {
  computeMacd,
  computeMovingAverage,
  formatIndicatorValue,
  getMacdPrecision,
  MAX_MA_LINES,
  MAX_MA_PERIOD,
  MIN_MA_PERIOD,
  pickNextMaPeriod,
  type MacdPoint,
  type MaPoint,
  type MaType,
} from '@/utils/indicators';
import { type ChartPalette, getChartPalette, type SubIndicator } from '@/utils/theme';
import {
  MAX_IMPORTED_INDICATOR_BYTES,
  type ImportedIndicatorRecord,
} from '@/utils/importedIndicators';

const PERIOD_SEC: Record<Period, number> = {
  '15m': 900,
  '1h': 3_600,
  '4h': 14_400,
  '1d': 86_400,
};

const SUB_OPTIONS: readonly { value: SubIndicator; label: string; icon: typeof BarChart3 }[] = [
  { value: 'VOL', label: '成交量', icon: BarChart3 },
  { value: 'MACD', label: 'MACD', icon: Activity },
];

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

const store = useAppStore();
const prefs = usePrefsStore();
const importedIndicators = useImportedIndicatorsStore();
importedIndicators.init();

const plotRef = ref<HTMLDivElement | null>(null);
const loading = ref(false);
const loadingOlder = ref(false);
const reachedEarliest = ref(false);
const errorMsg = ref('');
const hasCandles = ref(false);
const hoveredBar = ref<Candle | null>(null);
const latestBar = ref<Candle | null>(null);
const hoveredMacd = ref<MacdPoint | null>(null);
const latestMacd = ref<MacdPoint | null>(null);
const maDataVersion = ref(0);
const maPopoverOpen = ref(false);
const formulaPopoverOpen = ref(false);
const formulaFileInputRef = ref<HTMLInputElement | null>(null);
const formulaImportError = ref('');
const formulaRuntimeError = ref('');
const newMaType = ref<MaType>('MA');
const newMaPeriod = ref<number>(pickNextMaPeriod(prefs.maLines));

let chart: IChartApi | null = null;
let candleSeries: ISeriesApi<'Candlestick'> | null = null;
let volumePane: IPaneApi<Time> | null = null;
let macdPane: IPaneApi<Time> | null = null;
let volumeSeries: ISeriesApi<'Histogram'> | null = null;
let macdHistSeries: ISeriesApi<'Histogram'> | null = null;
let macdDifSeries: ISeriesApi<'Line'> | null = null;
let macdDeaSeries: ISeriesApi<'Line'> | null = null;
let appliedSubPaneLayoutKey = '';
let importedLayer: ImportedIndicatorLayer | null = null;
let importedLayerReady = false;
const maSeriesMap = new Map<string, ISeriesApi<'Line'>>();
const maPointsMap = new Map<string, MaPoint[]>();
const maByTimeMap = new Map<string, Map<number, number>>();
let resizeObserver: ResizeObserver | null = null;
let rolloverTimer: number | null = null;
let rangeRafId: number | null = null;
let requestSeq = 0;
let olderLoadToken = 0;
let currentSeriesKey = '';
let suppressRangeLoad = false;
let offlineStoppedAtTime: number | null = null;
let sortedCandles: Candle[] = [];
let cachedCandlesByTime = new Map<number, Candle>();
let macdPoints: MacdPoint[] = [];
let cachedMacdByTime = new Map<number, MacdPoint>();

const displayBar = computed(() => hoveredBar.value ?? latestBar.value);
const activeImportedRecord = computed(() => importedIndicators.activeRecord);
const displayMacd = computed(() =>
  hoveredBar.value ? hoveredMacd.value : latestMacd.value,
);

const displayBarPct = computed(() => {
  const bar = displayBar.value;
  if (!bar || !Number.isFinite(bar.open) || bar.open === 0) return null;
  return ((bar.close - bar.open) / bar.open) * 100;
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

const canAddMa = computed(() => prefs.maLines.length < MAX_MA_LINES);

function handleAddMa() {
  if (!canAddMa.value) return;
  const added = prefs.addMaLine(newMaPeriod.value, newMaType.value);
  if (added) {
    newMaPeriod.value = pickNextMaPeriod(prefs.maLines);
  }
}

function handleMaPeriodUpdate(id: string, value: number | null) {
  if (value === null || !Number.isFinite(value)) return;
  prefs.updateMaLine(id, { period: value });
}

function handleResetMa() {
  prefs.resetMaLines();
  newMaPeriod.value = pickNextMaPeriod(prefs.maLines);
}

function handleMaPopoverKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape' && maPopoverOpen.value) {
    event.preventDefault();
    event.stopPropagation();
    maPopoverOpen.value = false;
  }
}

watch(maPopoverOpen, (open) => {
  if (open) {
    window.addEventListener('keydown', handleMaPopoverKeydown, true);
  } else {
    window.removeEventListener('keydown', handleMaPopoverKeydown, true);
  }
});

watch(loading, (val) => {
  emit('loadingChange', val);
});

function currentPalette(): ChartPalette {
  return getChartPalette(prefs.resolvedTheme, prefs.colorScheme);
}

function clearRolloverTimer() {
  if (rolloverTimer !== null) {
    window.clearTimeout(rolloverTimer);
    rolloverTimer = null;
  }
}

function buildPriceFormat(samplePrice?: number) {
  const digits = getPriceDigits(props.symbol, samplePrice);
  const minMove = Number((1 / Math.pow(10, digits)).toFixed(digits));
  return {
    type: 'custom' as const,
    minMove,
    formatter: (value: number) => formatPrice(props.symbol, value),
  };
}

function applyPriceAndTimeOptions(samplePrice?: number) {
  if (!chart || !candleSeries) return;
  const palette = currentPalette();
  const priceFormat = buildPriceFormat(samplePrice);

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
  for (const cfg of prefs.maLines) {
    if (!cfg.enabled) continue;
    const pts = computeMovingAverage(sortedCandles, cfg.type, cfg.period);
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

  const priceFormat = buildPriceFormat(latestBar.value?.close);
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
    series.setData(
      pts.map((pt) => ({
        time: pt.time as UTCTimestamp,
        value: pt.value,
      })),
    );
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
}

function applySubPaneLayout() {
  if (!chart || !volumePane || !macdPane) return;
  const enabled = prefs.subIndicators;
  volumePane.setVisible(enabled.includes('VOL'));
  macdPane.setVisible(enabled.includes('MACD'));

  const layoutKey = enabled.join(',');
  if (layoutKey === appliedSubPaneLayoutKey) return;
  appliedSubPaneLayoutKey = layoutKey;
  chart.panes()[0]?.setStretchFactor(3.6);
  volumePane.setStretchFactor(1);
  macdPane.setStretchFactor(1);
}

function recomputeMacdCache() {
  macdPoints = computeMacd(sortedCandles, 12, 26, 9);
  cachedMacdByTime = new Map(macdPoints.map((pt) => [pt.time, pt]));
  latestMacd.value = macdPoints.length > 0 ? macdPoints[macdPoints.length - 1] : null;
  if (hoveredBar.value) {
    hoveredMacd.value = cachedMacdByTime.get(hoveredBar.value.time) ?? null;
  }
}

function syncSubSeriesData(palette: ChartPalette) {
  if (!chart) return;
  ensureSubPanes();
  applySubPaneLayout();
  if (!volumePane || !macdPane) return;
  const volumePaneIndex = volumePane.paneIndex();
  const macdPaneIndex = macdPane.paneIndex();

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
  volumeSeries.setData(
    sortedCandles.map((c) => ({
      time: c.time as UTCTimestamp,
      value: c.volume,
      color: c.close >= c.open ? palette.riseVol : palette.fallVol,
    })),
  );

  const precision = getMacdPrecision(latestBar.value?.close);
  const minMove = Number((1 / Math.pow(10, precision)).toFixed(precision));
  const priceFormat = { type: 'price' as const, precision, minMove };

  if (!macdHistSeries) {
    macdHistSeries = chart.addSeries(
      HistogramSeries,
      {
        priceFormat,
        lastValueVisible: false,
        priceLineVisible: false,
      },
      macdPaneIndex,
    );
  } else {
    macdHistSeries.applyOptions({ priceFormat });
  }
  macdHistSeries.priceScale().applyOptions({
    autoScale: true,
    borderVisible: false,
    scaleMargins: { top: 0.14, bottom: 0.12 },
  });

  if (!macdDifSeries) {
    macdDifSeries = chart.addSeries(
      LineSeries,
      {
        color: palette.macdDif,
        lineWidth: 1,
        priceFormat,
        lastValueVisible: false,
        priceLineVisible: false,
        crosshairMarkerVisible: false,
      },
      macdPaneIndex,
    );
  } else {
    macdDifSeries.applyOptions({ color: palette.macdDif, priceFormat });
  }

  if (!macdDeaSeries) {
    macdDeaSeries = chart.addSeries(
      LineSeries,
      {
        color: palette.macdDea,
        lineWidth: 1,
        priceFormat,
        lastValueVisible: false,
        priceLineVisible: false,
        crosshairMarkerVisible: false,
      },
      macdPaneIndex,
    );
  } else {
    macdDeaSeries.applyOptions({ color: palette.macdDea, priceFormat });
  }

  macdHistSeries.setData(
    macdPoints.map((pt) => ({
      time: pt.time as UTCTimestamp,
      value: pt.hist,
      color: pt.hist >= 0 ? palette.riseHist : palette.fallHist,
    })),
  );
  macdDifSeries.setData(
    macdPoints.map((pt) => ({
      time: pt.time as UTCTimestamp,
      value: pt.dif,
    })),
  );
  macdDeaSeries.setData(
    macdPoints.map((pt) => ({
      time: pt.time as UTCTimestamp,
      value: pt.dea,
    })),
  );
}

function handleCrosshairMove(param: MouseEventParams<Time>) {
  if (!param.time || typeof param.time !== 'number') {
    hoveredBar.value = null;
    hoveredMacd.value = null;
    return;
  }
  hoveredBar.value = cachedCandlesByTime.get(param.time) ?? null;
  hoveredMacd.value = cachedMacdByTime.get(param.time) ?? null;
}

function importedErrorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function currentOakBars() {
  return sortedCandles.map((bar) => ({
    time: bar.time,
    open: bar.open,
    high: bar.high,
    low: bar.low,
    close: bar.close,
    volume: bar.volume,
  }));
}

function applyActiveImportedRecord(record: ImportedIndicatorRecord | null) {
  importedLayerReady = false;
  if (!importedLayer) return;
  formulaRuntimeError.value = importedLayer.setIndicator(record) ?? '';
  importedLayerReady = formulaRuntimeError.value === '';
}

function renderImportedIndicator() {
  if (!importedLayer || !importedLayerReady) return;
  formulaRuntimeError.value = importedLayer.render() ?? '';
}

function openIndicatorFilePicker() {
  formulaImportError.value = '';
  formulaFileInputRef.value?.click();
}

async function handleFormulaFileChange(event: Event) {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  input.value = '';
  if (!file) return;

  formulaImportError.value = '';
  try {
    if (file.size > MAX_IMPORTED_INDICATOR_BYTES) {
      throw new Error(
        `指标文件超过 ${Math.round(MAX_IMPORTED_INDICATOR_BYTES / 1024)} KB 上限`,
      );
    }
    importedIndicators.importFile(file.name, await file.text());
    formulaPopoverOpen.value = false;
  } catch (error) {
    formulaImportError.value = importedErrorText(error);
    formulaPopoverOpen.value = true;
  }
}

function activateImportedIndicator(id: string) {
  formulaImportError.value = '';
  importedIndicators.setActive(id);
  formulaPopoverOpen.value = false;
}

function deactivateImportedIndicator() {
  formulaImportError.value = '';
  importedIndicators.setActive(null);
  formulaPopoverOpen.value = false;
}

function removeImportedIndicator(id: string) {
  const wasActive = importedIndicators.activeId === id;
  importedIndicators.remove(id);
  formulaImportError.value = '';
  if (wasActive) {
    formulaRuntimeError.value = '';
  }
}

function initChart() {
  if (!plotRef.value || chart) return;
  const palette = currentPalette();

  chart = createChart(plotRef.value, {
    autoSize: true,
    layout: {
      background: { color: palette.background },
      textColor: palette.text,
      fontSize: 11,
      panes: {
        enableResize: true,
        separatorColor: palette.paneSeparator,
        separatorHoverColor: palette.paneSeparatorHover,
      },
    },
    grid: {
      vertLines: { color: palette.grid },
      horzLines: { color: palette.grid },
    },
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
    crosshair: {
      mode: CrosshairMode.Normal,
      vertLine: {
        color: palette.crosshairLine,
        labelBackgroundColor: palette.crosshairLabelBg,
      },
      horzLine: {
        color: palette.crosshairLine,
        labelBackgroundColor: palette.crosshairLabelBg,
      },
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
  importedLayer = new ImportedIndicatorLayer(chart, candleSeries, currentOakBars);
  applyActiveImportedRecord(activeImportedRecord.value);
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

  chart.applyOptions({
    layout: {
      background: { color: palette.background },
      textColor: palette.text,
      panes: {
        enableResize: true,
        separatorColor: palette.paneSeparator,
        separatorHoverColor: palette.paneSeparatorHover,
      },
    },
    grid: {
      vertLines: { color: palette.grid },
      horzLines: { color: palette.grid },
    },
    timeScale: {
      borderColor: palette.border,
    },
    crosshair: {
      vertLine: {
        color: palette.crosshairLine,
        labelBackgroundColor: palette.crosshairLabelBg,
      },
      horzLine: {
        color: palette.crosshairLine,
        labelBackgroundColor: palette.crosshairLabelBg,
      },
    },
  });

  applyPriceAndTimeOptions(latestBar.value?.close);
  if (hasCandles.value) {
    suppressRangeLoad = true;
    syncSubSeriesData(palette);
    if (prevRange) {
      chart.timeScale().setVisibleLogicalRange(prevRange);
    }
    releaseRangeSuppressionAndRecheck(requestSeq, currentSeriesKey);
  }
}

function cancelPendingRangeCheck() {
  if (rangeRafId !== null) {
    window.cancelAnimationFrame(rangeRafId);
    rangeRafId = null;
  }
}

function releaseRangeSuppressionAndRecheck(expectedSeq: number, expectedSeriesKey: string) {
  cancelPendingRangeCheck();
  rangeRafId = window.requestAnimationFrame(() => {
    rangeRafId = null;
    if (expectedSeq !== requestSeq || expectedSeriesKey !== currentSeriesKey) return;
    suppressRangeLoad = false;
    const range = chart?.timeScale().getVisibleLogicalRange() ?? null;
    if (
      range !== null &&
      range.from <= 25 &&
      !loading.value &&
      !loadingOlder.value &&
      !reachedEarliest.value &&
      sortedCandles.length > 0 &&
      !(!props.online && isDesktopRuntime() && offlineStoppedAtTime === sortedCandles[0].time)
    ) {
      void loadOlderCandles();
    }
  });
}

function handleVisibleLogicalRangeChange(range: LogicalRange | null) {
  if (
    suppressRangeLoad ||
    loading.value ||
    loadingOlder.value ||
    reachedEarliest.value ||
    sortedCandles.length === 0 ||
    range === null ||
    range.from > 25
  ) {
    return;
  }
  if (!props.online && isDesktopRuntime() && offlineStoppedAtTime === sortedCandles[0].time) {
    return;
  }
  void loadOlderCandles();
}

function clearDisplayedData() {
  cancelPendingRangeCheck();
  suppressRangeLoad = false;
  loadingOlder.value = false;
  reachedEarliest.value = false;
  offlineStoppedAtTime = null;
  sortedCandles = [];
  cachedCandlesByTime.clear();
  macdPoints = [];
  cachedMacdByTime.clear();
  maPointsMap.clear();
  maByTimeMap.clear();
  maDataVersion.value += 1;
  hasCandles.value = false;
  latestBar.value = null;
  hoveredBar.value = null;
  latestMacd.value = null;
  hoveredMacd.value = null;
  candleSeries?.setData([]);
  for (const series of maSeriesMap.values()) {
    series.setData([]);
  }
  volumeSeries?.setData([]);
  macdHistSeries?.setData([]);
  macdDifSeries?.setData([]);
  macdDeaSeries?.setData([]);
  importedLayer?.resetRenderer();
}

async function loadOlderCandles() {
  if (
    !props.symbol ||
    !chart ||
    !candleSeries ||
    loading.value ||
    loadingOlder.value ||
    reachedEarliest.value ||
    sortedCandles.length === 0
  ) {
    return;
  }

  const seq = requestSeq;
  const seriesKey = currentSeriesKey;
  const oldestTime = sortedCandles[0].time;
  if (!props.online && isDesktopRuntime() && offlineStoppedAtTime === oldestTime) {
    return;
  }

  const myOlderToken = ++olderLoadToken;
  loadingOlder.value = true;

  try {
    const raw = await store.fetchCandles(props.symbol, props.period, {
      before: oldestTime,
      limit: 300,
    });
    if (seq !== requestSeq || seriesKey !== currentSeriesKey || myOlderToken !== olderLoadToken) {
      return;
    }

    const older = (raw ?? []).filter((b) => Number.isFinite(b.time) && b.time < oldestTime);
    if (older.length === 0) {
      if (props.online || !isDesktopRuntime()) {
        reachedEarliest.value = true;
      } else {
        offlineStoppedAtTime = oldestTime;
      }
      return;
    }

    const prevRange = chart.timeScale().getVisibleLogicalRange();
    const { merged, addedCount } = prependCandles(sortedCandles, older);
    if (addedCount === 0) {
      if (props.online || !isDesktopRuntime()) {
        reachedEarliest.value = true;
      } else {
        offlineStoppedAtTime = oldestTime;
      }
      return;
    }

    sortedCandles = merged;
    cachedCandlesByTime = new Map(sortedCandles.map((c) => [c.time, c]));
    hasCandles.value = sortedCandles.length > 0;
    latestBar.value = sortedCandles.length > 0 ? { ...sortedCandles[sortedCandles.length - 1] } : null;
    if (hoveredBar.value) {
      hoveredBar.value = cachedCandlesByTime.get(hoveredBar.value.time) ?? null;
    }
    offlineStoppedAtTime = null;
    recomputeMacdCache();
    recomputeMaCache();

    const palette = currentPalette();
    suppressRangeLoad = true;
    candleSeries.setData(
      sortedCandles.map((c) => ({
        time: c.time as UTCTimestamp,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      })),
    );
    syncMaSeriesData(false);
    syncSubSeriesData(palette);
    renderImportedIndicator();

    if (prevRange) {
      chart.timeScale().setVisibleLogicalRange({
        from: prevRange.from + addedCount,
        to: prevRange.to + addedCount,
      });
    }
    releaseRangeSuppressionAndRecheck(seq, seriesKey);
  } catch {
    // Keep existing chart data intact on transient pagination failures; user can scroll again to retry
  } finally {
    if (myOlderToken === olderLoadToken) {
      loadingOlder.value = false;
    }
  }
}

async function loadCandles(isSeriesSwitch: boolean, forceRefresh = false, forceRemote = false) {
  if (!props.symbol) return;

  const seq = ++requestSeq;
  const seriesKey = currentSeriesKey;
  olderLoadToken += 1;
  loadingOlder.value = false;
  cancelPendingRangeCheck();
  suppressRangeLoad = false;
  clearRolloverTimer();
  loading.value = true;
  if (isSeriesSwitch) {
    hoveredBar.value = null;
    hoveredMacd.value = null;
    reachedEarliest.value = false;
    offlineStoppedAtTime = null;
    importedLayer?.resetRenderer();
  }
  if (isSeriesSwitch || forceRefresh) {
    errorMsg.value = '';
  }

  try {
    const raw = await store.fetchCandles(props.symbol, props.period, {
      refresh: forceRefresh,
      ...(forceRemote ? { remote: true } : {}),
    });
    if (seq !== requestSeq || seriesKey !== currentSeriesKey) return;

    const sorted = normalizeCandles(raw ?? []);
    const canMergeExisting = !isSeriesSwitch && sortedCandles.length > 0;
    const prevRange = canMergeExisting && chart ? chart.timeScale().getVisibleLogicalRange() : null;
    const nextCandles = canMergeExisting ? mergeRecentCandles(sortedCandles, sorted) : sorted;

    let shiftDelta = 0;
    if (canMergeExisting && sortedCandles.length > 0 && nextCandles.length > 0) {
      const oldFirstTime = sortedCandles[0].time;
      for (const bar of nextCandles) {
        if (bar.time < oldFirstTime) shiftDelta += 1;
        else break;
      }
    }

    sortedCandles = nextCandles;
    cachedCandlesByTime = new Map(sortedCandles.map((c) => [c.time, c]));
    hasCandles.value = sortedCandles.length > 0;
    latestBar.value = sortedCandles.length > 0 ? { ...sortedCandles[sortedCandles.length - 1] } : null;
    if (hoveredBar.value) {
      hoveredBar.value = cachedCandlesByTime.get(hoveredBar.value.time) ?? null;
    }
    errorMsg.value = '';
    recomputeMacdCache();
    recomputeMaCache();

    if (!chart || !candleSeries) {
      initChart();
    }
    if (!chart || !candleSeries) return;

    const palette = currentPalette();
    suppressRangeLoad = true;
    applyPriceAndTimeOptions(latestBar.value?.close);

    candleSeries.setData(
      sortedCandles.map((c) => ({
        time: c.time as UTCTimestamp,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      })),
    );
    syncMaSeriesData(false);
    syncSubSeriesData(palette);
    renderImportedIndicator();

    if (sortedCandles.length > 0) {
      if (isSeriesSwitch || !prevRange) {
        chart.timeScale().setVisibleLogicalRange({
          from: Math.max(0, sortedCandles.length - 140),
          to: sortedCandles.length + 4,
        });
      } else {
        chart.timeScale().setVisibleLogicalRange({
          from: prevRange.from + shiftDelta,
          to: prevRange.to + shiftDelta,
        });
      }
    }
    releaseRangeSuppressionAndRecheck(seq, seriesKey);
  } catch (err) {
    if (seq !== requestSeq || seriesKey !== currentSeriesKey) return;
    errorMsg.value = formatIpcError(err);
    if (isSeriesSwitch) {
      clearDisplayedData();
    }
  } finally {
    if (seq === requestSeq) {
      loading.value = false;
    }
  }
}

function applyLiveTick(price: number, atMs: number) {
  if (!props.online || !hasCandles.value || !candleSeries || sortedCandles.length === 0) return;
  if (!Number.isFinite(price) || price <= 0) return;

  const periodSec = PERIOD_SEC[props.period];
  const refSec = Math.floor(atMs / 1000);
  if (!Number.isFinite(refSec) || refSec <= 0) return;
  const bucket = Math.floor(refSec / periodSec) * periodSec;
  const last = sortedCandles[sortedCandles.length - 1];
  const palette = currentPalette();

  if (bucket < last.time) return;

  if (bucket === last.time) {
    if (price === last.close && price <= last.high && price >= last.low) return;
    last.close = price;
    if (price > last.high) last.high = price;
    if (price < last.low) last.low = price;
    cachedCandlesByTime.set(last.time, last);
    latestBar.value = { ...last };
    if (hoveredBar.value && hoveredBar.value.time === last.time) {
      hoveredBar.value = { ...last };
    }
    candleSeries.update({
      time: last.time as UTCTimestamp,
      open: last.open,
      high: last.high,
      low: last.low,
      close: last.close,
    });
    if (volumeSeries) {
      volumeSeries.update({
        time: last.time as UTCTimestamp,
        value: last.volume,
        color: last.close >= last.open ? palette.riseVol : palette.fallVol,
      });
    }
  } else {
    const nextBar: Candle = {
      time: bucket,
      open: last.close,
      high: Math.max(last.close, price),
      low: Math.min(last.close, price),
      close: price,
      volume: 0,
    };
    sortedCandles.push(nextBar);
    cachedCandlesByTime.set(nextBar.time, nextBar);
    latestBar.value = { ...nextBar };
    if (hoveredBar.value && hoveredBar.value.time === nextBar.time) {
      hoveredBar.value = { ...nextBar };
    }
    candleSeries.update({
      time: nextBar.time as UTCTimestamp,
      open: nextBar.open,
      high: nextBar.high,
      low: nextBar.low,
      close: nextBar.close,
    });
    if (volumeSeries) {
      volumeSeries.update({
        time: nextBar.time as UTCTimestamp,
        value: 0,
        color: nextBar.close >= nextBar.open ? palette.riseVol : palette.fallVol,
      });
    }
    if (rolloverTimer === null) {
      rolloverTimer = window.setTimeout(() => {
        rolloverTimer = null;
        void loadCandles(false, true);
      }, 2500);
    }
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
      series.setData(pts.map((pt) => ({ time: pt.time as UTCTimestamp, value: pt.value })));
    } else {
      const pt = pts[pts.length - 1];
      series.update({ time: pt.time as UTCTimestamp, value: pt.value });
    }
  }

  const prevMacdCount = macdPoints.length;
  recomputeMacdCache();
  if (macdPoints.length > 0 && macdHistSeries && macdDifSeries && macdDeaSeries) {
    if (prevMacdCount === 0) {
      macdHistSeries.setData(
        macdPoints.map((pt) => ({
          time: pt.time as UTCTimestamp,
          value: pt.hist,
          color: pt.hist >= 0 ? palette.riseHist : palette.fallHist,
        })),
      );
      macdDifSeries.setData(
        macdPoints.map((pt) => ({ time: pt.time as UTCTimestamp, value: pt.dif })),
      );
      macdDeaSeries.setData(
        macdPoints.map((pt) => ({ time: pt.time as UTCTimestamp, value: pt.dea })),
      );
    } else {
      const pt = macdPoints[macdPoints.length - 1];
      macdHistSeries.update({
        time: pt.time as UTCTimestamp,
        value: pt.hist,
        color: pt.hist >= 0 ? palette.riseHist : palette.fallHist,
      });
      macdDifSeries.update({ time: pt.time as UTCTimestamp, value: pt.dif });
      macdDeaSeries.update({ time: pt.time as UTCTimestamp, value: pt.dea });
    }
  }
  renderImportedIndicator();
}

watch(
  () =>
    [
      props.symbol,
      props.period,
      props.dataEnd,
      props.dataCount,
      props.dataInitialized,
      props.online,
      props.refreshToken,
    ] as const,
  ([sym, period, end, count, initialized, online, refreshToken], oldVal) => {
    const nextKey = `${sym}:${period}`;
    const isSeriesSwitch = nextKey !== currentSeriesKey;
    currentSeriesKey = nextKey;

    if (!sym) {
      clearDisplayedData();
      errorMsg.value = '';
      return;
    }

    const prevEnd = oldVal?.[2] ?? null;
    const prevCount = oldVal?.[3] ?? 0;
    const prevInit = oldVal?.[4] ?? false;
    const prevOnline = oldVal?.[5] ?? false;
    const prevRefresh = oldVal?.[6] ?? 0;

    const dataChanged = count !== prevCount || end !== prevEnd || initialized !== prevInit;
    const becameOnline = online && !prevOnline;
    const manualRefresh = refreshToken !== prevRefresh;

    if (isSeriesSwitch) {
      reachedEarliest.value = false;
      offlineStoppedAtTime = null;
      hoveredBar.value = null;
      hoveredMacd.value = null;
    } else if (manualRefresh || becameOnline) {
      reachedEarliest.value = false;
      offlineStoppedAtTime = null;
    }

    if (isSeriesSwitch && count <= 0 && !online && !manualRefresh) {
      requestSeq += 1;
      olderLoadToken += 1;
      loading.value = false;
      errorMsg.value = '';
      clearDisplayedData();
      return;
    }

    if (
      isSeriesSwitch ||
      manualRefresh ||
      dataChanged ||
      (becameOnline && (!hasCandles.value || !initialized))
    ) {
      void loadCandles(isSeriesSwitch, manualRefresh, manualRefresh);
    } else if (
      becameOnline &&
      hasCandles.value &&
      !loading.value &&
      !loadingOlder.value &&
      !reachedEarliest.value
    ) {
      const range = chart?.timeScale().getVisibleLogicalRange() ?? null;
      if (range !== null && range.from <= 25) {
        void loadOlderCandles();
      }
    }
  },
  { immediate: true },
);

watch(
  () => [props.livePrice, props.liveAt] as const,
  ([price, at]) => {
    if (price != null && (at ?? props.nowTickMs) > 0) {
      applyLiveTick(price, at ?? props.nowTickMs);
    }
  },
);

watch([() => prefs.resolvedTheme, () => prefs.colorScheme], () => {
  applyThemeAndColors();
});

watch(
  () => prefs.subIndicators,
  () => {
    if (!chart) return;
    const prevRange = hasCandles.value ? chart.timeScale().getVisibleLogicalRange() : null;
    suppressRangeLoad = true;
    syncSubSeriesData(currentPalette());
    if (prevRange) {
      chart.timeScale().setVisibleLogicalRange(prevRange);
    }
    releaseRangeSuppressionAndRecheck(requestSeq, currentSeriesKey);
  },
  { deep: true },
);

watch(
  () => prefs.maLines,
  () => {
    recomputeMaCache();
    if (!chart) return;
    const prevRange = hasCandles.value ? chart.timeScale().getVisibleLogicalRange() : null;
    suppressRangeLoad = true;
    syncMaSeriesData(false);
    if (prevRange) {
      chart.timeScale().setVisibleLogicalRange(prevRange);
    }
    releaseRangeSuppressionAndRecheck(requestSeq, currentSeriesKey);
  },
  { deep: true },
);

watch(
  activeImportedRecord,
  (record) => {
    applyActiveImportedRecord(record);
    if (chart) {
      renderImportedIndicator();
    }
  },
  { immediate: true },
);

onMounted(() => {
  initChart();
  if (sortedCandles.length > 0 && chart && candleSeries) {
    suppressRangeLoad = true;
    applyThemeAndColors();
    candleSeries.setData(
      sortedCandles.map((c) => ({
        time: c.time as UTCTimestamp,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      })),
    );
    recomputeMaCache();
    syncMaSeriesData(true);
    syncSubSeriesData(currentPalette());
    renderImportedIndicator();
    chart.timeScale().setVisibleLogicalRange({
      from: Math.max(0, sortedCandles.length - 140),
      to: sortedCandles.length + 4,
    });
    releaseRangeSuppressionAndRecheck(requestSeq, currentSeriesKey);
  }
});

onBeforeUnmount(() => {
  window.removeEventListener('keydown', handleMaPopoverKeydown, true);
  requestSeq += 1;
  olderLoadToken += 1;
  cancelPendingRangeCheck();
  clearRolloverTimer();
  resizeObserver?.disconnect();
  resizeObserver = null;
  importedLayer?.dispose();
  importedLayer = null;
  importedLayerReady = false;
  if (chart) {
    chart.timeScale().unsubscribeVisibleLogicalRangeChange(handleVisibleLogicalRangeChange);
    chart.unsubscribeCrosshairMove(handleCrosshairMove);
    chart.remove();
    chart = null;
  }
  candleSeries = null;
  volumePane = null;
  macdPane = null;
  appliedSubPaneLayoutKey = '';
  volumeSeries = null;
  macdHistSeries = null;
  macdDifSeries = null;
  macdDeaSeries = null;
  maSeriesMap.clear();
});

function formatVol(v: number): string {
  if (!Number.isFinite(v)) return '—';
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
  if (v >= 1_000) return `${(v / 1_000).toFixed(2)}K`;
  return v.toFixed(2);
}

function handleRetry() {
  reachedEarliest.value = false;
  offlineStoppedAtTime = null;
  void loadCandles(true, true, true);
}
</script>

<template>
  <div class="kline-wrap">
    <div v-if="hasCandles || loading" class="ohlc-bar mono sub">
      <template v-if="displayBar">
        <span class="ohlc-time">{{ formatUtcDateTime(displayBar.time, period !== '1d') }}</span>
        <span>开 <b>{{ formatPrice(symbol, displayBar.open) }}</b></span>
        <span>高 <b class="gain">{{ formatPrice(symbol, displayBar.high) }}</b></span>
        <span>低 <b class="loss">{{ formatPrice(symbol, displayBar.low) }}</b></span>
        <span>
          收
          <b :class="displayBar.close >= displayBar.open ? 'gain' : 'loss'">
            {{ formatPrice(symbol, displayBar.close) }}
          </b>
        </span>
        <span
          v-if="displayBarPct !== null"
          class="ohlc-pct"
          :class="displayBarPct >= 0 ? 'gain' : 'loss'"
        >
          {{ displayBarPct >= 0 ? '+' : '' }}{{ displayBarPct.toFixed(2) }}%
        </span>
        <span>量 <b>{{ formatVol(displayBar.volume) }}</b></span>
      </template>
      <span v-else class="ohlc-loading">
        <Loader2 :size="12" class="spin" aria-hidden="true" />
        正在加载 {{ symbol }} {{ period }} K 线…
      </span>
    </div>

    <div v-if="hasCandles || loading" class="ma-bar mono">
      <div class="ma-legend-items">
        <button
          v-for="item in maLegendItems"
          :key="item.cfg.id"
          type="button"
          class="ma-chip"
          :class="{ muted: !item.cfg.enabled }"
          :title="item.cfg.enabled ? `点击隐藏 ${item.label}` : `点击显示 ${item.label}`"
          @click="prefs.updateMaLine(item.cfg.id, { enabled: !item.cfg.enabled })"
        >
          <span class="ma-dot" :style="{ background: item.cfg.color }" aria-hidden="true" />
          <span :style="{ color: item.cfg.enabled ? item.cfg.color : undefined }">
            {{ item.label }}
          </span>
          <b v-if="item.cfg.enabled" class="ma-val">
            {{ item.value !== null ? formatPrice(symbol, item.value) : '—' }}
          </b>
        </button>
        <span v-if="maLegendItems.length === 0" class="dim ma-empty-hint">无均线</span>
      </div>

      <n-popover
        v-model:show="maPopoverOpen"
        trigger="click"
        placement="bottom-end"
        :show-arrow="false"
      >
        <template #trigger>
          <button
            type="button"
            class="ma-config-btn"
            :class="{ open: maPopoverOpen }"
            title="自定义均线数量与周期"
            aria-label="均线设置"
          >
            <SlidersHorizontal :size="11" aria-hidden="true" />
            <span>均线</span>
            <span class="ma-count">{{ prefs.maLines.length }}/{{ MAX_MA_LINES }}</span>
          </button>
        </template>

        <div class="ma-popover" @keydown.escape.stop="maPopoverOpen = false">
          <div class="ma-pop-head">
            <div class="ma-pop-title">
              <b>均线指标</b>
              <span class="count-pill mono">{{ prefs.maLines.length }} / {{ MAX_MA_LINES }}</span>
            </div>
            <button
              type="button"
              class="ui-link dim ma-reset-btn"
              title="恢复默认 MA7 / MA25 / MA99"
              @click="handleResetMa"
            >
              <RotateCcw :size="11" aria-hidden="true" />
              <span>重置</span>
            </button>
          </div>

          <div v-if="prefs.maLines.length > 0" class="ma-pop-list">
            <div v-for="line in prefs.maLines" :key="line.id" class="ma-pop-row">
              <button
                type="button"
                class="ma-icon-btn"
                :class="{ off: !line.enabled }"
                :title="line.enabled ? '隐藏均线' : '显示均线'"
                :aria-label="line.enabled ? '隐藏均线' : '显示均线'"
                @click="prefs.updateMaLine(line.id, { enabled: !line.enabled })"
              >
                <Eye v-if="line.enabled" :size="13" aria-hidden="true" />
                <EyeOff v-else :size="13" aria-hidden="true" />
              </button>

              <button
                type="button"
                class="ma-color-btn"
                :style="{ background: line.color }"
                title="点击切换颜色"
                aria-label="切换均线颜色"
                @click="prefs.cycleMaColor(line.id)"
              />

              <button
                type="button"
                class="ma-type-btn mono"
                title="点击切换 MA / EMA"
                @click="prefs.updateMaLine(line.id, { type: line.type === 'MA' ? 'EMA' : 'MA' })"
              >
                {{ line.type }}
              </button>

              <n-input-number
                :value="line.period"
                size="tiny"
                :min="MIN_MA_PERIOD"
                :max="MAX_MA_PERIOD"
                :step="1"
                style="width: 82px"
                @update:value="(val: number | null) => handleMaPeriodUpdate(line.id, val)"
              />

              <button
                type="button"
                class="ma-icon-btn danger-hover"
                title="删除均线"
                aria-label="删除均线"
                @click="prefs.removeMaLine(line.id)"
              >
                <Trash2 :size="12" aria-hidden="true" />
              </button>
            </div>
          </div>
          <div v-else class="ma-pop-empty dim">暂无均线，可在下方添加</div>

          <div v-if="canAddMa" class="ma-pop-add">
            <button
              type="button"
              class="ma-type-btn mono"
              title="点击切换 MA / EMA"
              @click="newMaType = newMaType === 'MA' ? 'EMA' : 'MA'"
            >
              {{ newMaType }}
            </button>
            <n-input-number
              v-model:value="newMaPeriod"
              size="tiny"
              :min="MIN_MA_PERIOD"
              :max="MAX_MA_PERIOD"
              :step="1"
              style="width: 82px"
              @keyup.enter="handleAddMa"
            />
            <button type="button" class="ui-btn strong ma-add-submit" @click="handleAddMa">
              <Plus :size="12" aria-hidden="true" />
              <span>添加</span>
            </button>
          </div>
          <div v-else class="ma-pop-limit dim">已达上限（最多 {{ MAX_MA_LINES }} 条均线）</div>
        </div>
      </n-popover>

      <n-popover
        v-model:show="formulaPopoverOpen"
        trigger="click"
        placement="bottom-end"
        :show-arrow="false"
      >
        <template #trigger>
          <button
            type="button"
            class="ma-config-btn"
            :class="{
              open: formulaPopoverOpen,
              'has-error': Boolean(formulaRuntimeError || formulaImportError),
            }"
            :title="
              formulaRuntimeError ||
              formulaImportError ||
              '导入 Agent 生成的 JSON 指标文件，在本地计算并绘制到主图'
            "
            aria-label="主图公式"
          >
            <AlertTriangle
              v-if="formulaRuntimeError || formulaImportError"
              :size="11"
              aria-hidden="true"
            />
            <Activity v-else :size="11" aria-hidden="true" />
            <span>主图公式</span>
            <span v-if="activeImportedRecord" class="formula-active-name">
              {{ activeImportedRecord.title }}
            </span>
            <span v-else class="ma-count">未启用</span>
          </button>
        </template>

        <div class="formula-popover" @keydown.escape.stop="formulaPopoverOpen = false">
          <div class="ma-pop-head">
            <div class="ma-pop-title">
              <b>主图公式</b>
              <span class="count-pill mono">{{ importedIndicators.records.length }}</span>
            </div>
            <button
              v-if="activeImportedRecord"
              type="button"
              class="ui-link dim ma-reset-btn"
              title="停用导入公式，恢复默认 K 线"
              @click="deactivateImportedIndicator"
            >
              恢复默认
            </button>
          </div>

          <p class="formula-hint dim">
            导入 Agent 生成的 JSON 指标文件；App 本地计算并绘制到主图，不执行脚本。
          </p>

          <div v-if="importedIndicators.records.length > 0" class="formula-list">
            <div
              v-for="record in importedIndicators.records"
              :key="record.id"
              class="formula-row"
              :class="{ active: record.id === importedIndicators.activeId }"
            >
              <button
                type="button"
                class="formula-select"
                :title="record.fileName"
                @click="activateImportedIndicator(record.id)"
              >
                <span class="formula-dot" aria-hidden="true" />
                <span class="formula-info">
                  <b>{{ record.title }}</b>
                  <small>{{ record.fileName }}</small>
                </span>
              </button>
              <button
                type="button"
                class="ma-icon-btn danger-hover"
                title="删除已导入指标"
                aria-label="删除已导入指标"
                @click="removeImportedIndicator(record.id)"
              >
                <Trash2 :size="12" aria-hidden="true" />
              </button>
            </div>
          </div>
          <div v-else class="ma-pop-empty dim">尚未导入指标文件</div>

          <div class="formula-actions">
            <button
              type="button"
              class="ui-btn strong formula-import-btn"
              @click="openIndicatorFilePicker"
            >
              <Plus :size="12" aria-hidden="true" />
              <span>导入 JSON</span>
            </button>
            <span class="formula-scope dim">仅主图叠加</span>
          </div>
          <div v-if="formulaImportError" class="formula-error">{{ formulaImportError }}</div>
          <div v-if="formulaRuntimeError" class="formula-error">{{ formulaRuntimeError }}</div>
        </div>
      </n-popover>

      <input
        ref="formulaFileInputRef"
        class="formula-file-input"
        type="file"
        accept=".json,application/json"
        @change="handleFormulaFileChange"
      />
    </div>

    <div v-show="hasCandles || loading" class="chart-stage">
      <div
        ref="plotRef"
        class="chart-canvas"
        :aria-label="`${symbol} ${period} K 线与副图指标，时间为 UTC`"
      />
      <div v-if="loading && !hasCandles" class="chart-overlay sub">
        <Loader2 :size="18" class="spin gold" aria-hidden="true" />
        <span>正在加载 {{ symbol }} {{ period }} K 线…</span>
      </div>
    </div>

    <div v-if="hasCandles || loading" class="sub-pane-bar">
      <div class="sub-pane-left">
        <div class="indicator-picker" role="group" aria-label="副图指标（可多选）">
          <button
            v-for="opt in SUB_OPTIONS"
            :key="opt.value"
            type="button"
            class="indicator-toggle"
            :class="{ active: prefs.subIndicators.includes(opt.value) }"
            :aria-pressed="prefs.subIndicators.includes(opt.value)"
            :title="`${prefs.subIndicators.includes(opt.value) ? '隐藏' : '显示'}${opt.label}副图`"
            @click="prefs.toggleSubIndicator(opt.value)"
          >
            <component :is="opt.icon" :size="12" aria-hidden="true" />
            <span>{{ opt.label }}</span>
          </button>
        </div>
        <div class="sub-readout mono sub">
          <span v-if="prefs.subIndicators.includes('VOL')" class="sub-readout-item">
            VOL <b>{{ displayBar ? formatVol(displayBar.volume) : '—' }}</b>
          </span>
          <span v-if="prefs.subIndicators.includes('MACD')" class="sub-readout-group">
            <span class="sub-name">MACD(12,26,9)</span>
            <template v-if="displayMacd">
              <span>
                DIF <b class="macd-dif">{{ formatIndicatorValue(displayMacd.dif, latestBar?.close) }}</b>
              </span>
              <span>
                DEA <b class="macd-dea">{{ formatIndicatorValue(displayMacd.dea, latestBar?.close) }}</b>
              </span>
              <span>
                HIST
                <b :class="displayMacd.hist >= 0 ? 'gain' : 'loss'">
                  {{ formatIndicatorValue(displayMacd.hist, latestBar?.close) }}
                </b>
              </span>
            </template>
            <template v-else-if="displayBar && latestMacd">
              <span>DIF <b class="dim">—</b></span>
              <span>DEA <b class="dim">—</b></span>
              <span>HIST <b class="dim">—</b></span>
            </template>
            <span v-else class="dim">K 线不足，暂无法计算 MACD</span>
          </span>
          <span v-if="prefs.subIndicators.length === 0" class="dim">未显示副图指标</span>
        </div>
      </div>

      <div class="sub-pane-status mono">
        <span v-if="loadingOlder" class="sub-load-status sky">
          <Loader2 :size="11" class="spin" aria-hidden="true" />
          加载更早历史…
        </span>
        <span v-else-if="reachedEarliest" class="sub-load-status dim">
          已到最早历史
        </span>
      </div>
    </div>

    <div v-if="errorMsg && !hasCandles && !loading" class="chart-empty">
      <div class="chart-empty-body">
        <AlertTriangle :size="20" class="danger" aria-hidden="true" />
        <div>
          <b class="danger">加载 K 线失败</b>
          <p class="sub sub-para">{{ errorMsg }}</p>
        </div>
      </div>
      <div class="actions-row">
        <button class="ui-btn" @click="handleRetry">
          <RefreshCw :size="13" aria-hidden="true" />
          重试
        </button>
        <button v-if="dataCount === 0" class="ui-link" @click="emit('manage', symbol)">
          前往设置下载历史
          <ArrowRight :size="13" aria-hidden="true" />
        </button>
      </div>
    </div>

    <div v-else-if="!hasCandles && !loading" class="chart-empty">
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
        <button class="ui-btn" @click="handleRetry">
          <RefreshCw :size="13" aria-hidden="true" />
          立即拉取
        </button>
        <button class="ui-link" @click="emit('manage', symbol)">
          数据管理
          <ArrowRight :size="13" aria-hidden="true" />
        </button>
      </div>
    </div>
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

.ohlc-bar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 11px;
  font-size: 11.5px;
  padding: 5px 12px;
  background: var(--bg-thead);
  border-bottom: 1px solid var(--border-edge);
  min-height: 28px;
  flex: none;
}

.ohlc-time {
  color: var(--text-dim);
  font-weight: 500;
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

.ohlc-pct {
  font-weight: 600;
}

.ohlc-loading {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.ma-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 3px 12px;
  min-height: 26px;
  background: var(--bg-code);
  border-bottom: 1px solid var(--border-edge);
  font-size: 11px;
  flex: none;
}

.ma-legend-items {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 4px 10px;
  min-width: 0;
  flex: 1 1 auto;
}

.ma-chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 1px 4px;
  border-radius: 3px;
  color: var(--text-dim);
  font-size: 11px;
}

.ma-chip:hover {
  background: var(--bg-row-hover);
}

.ma-chip.muted {
  opacity: 0.45;
  text-decoration: line-through;
}

.ma-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  flex: none;
}

.ma-val {
  font-weight: 600;
  color: var(--text-light);
}

.ma-empty-hint {
  font-size: 11px;
}

.ma-config-btn {
  flex: none;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 7px;
  border-radius: var(--radius-ui);
  border: 1px solid transparent;
  background: transparent;
  color: var(--text-dim);
  font-size: 11px;
}

.ma-config-btn:hover,
.ma-config-btn.open {
  background: var(--bg-row-chosen);
  color: var(--text-light);
}

.ma-config-btn.has-error {
  color: var(--danger);
}

.formula-active-name {
  max-width: 126px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--text-light);
  font-weight: 600;
}

.ma-count {
  color: var(--text-muted);
}

.ma-popover {
  width: 264px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.ma-pop-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding-bottom: 6px;
  border-bottom: 1px solid var(--border-edge);
}

.ma-pop-title {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--text-light);
}

.ma-reset-btn {
  font-size: 11px;
}

.ma-pop-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.ma-pop-row {
  display: flex;
  align-items: center;
  gap: 6px;
}

.ma-icon-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 22px;
  height: 22px;
  border-radius: var(--radius-ui);
  background: transparent;
  color: var(--text-dim);
  flex: none;
}

.ma-icon-btn:hover {
  background: var(--bg-row-chosen);
  color: var(--text-light);
}

.ma-icon-btn.off {
  opacity: 0.45;
}

.ma-icon-btn.danger-hover:hover {
  color: var(--danger);
}

.ma-color-btn {
  width: 13px;
  height: 13px;
  border-radius: 50%;
  flex: none;
  border: 1px solid rgba(255, 255, 255, 0.22);
}

.ma-color-btn:hover {
  transform: scale(1.12);
}

.ma-type-btn {
  min-width: 38px;
  padding: 2px 6px;
  border-radius: var(--radius-ui);
  border: 1px solid var(--border-ctrl);
  background: var(--bg-elevated);
  color: var(--text-light);
  font-size: 11px;
  font-weight: 600;
  text-align: center;
}

.ma-type-btn:hover {
  border-color: var(--text-muted);
}

.ma-pop-empty {
  padding: 8px 0;
  text-align: center;
  font-size: 11.5px;
}

.ma-pop-add {
  display: flex;
  align-items: center;
  gap: 6px;
  padding-top: 8px;
  border-top: 1px solid var(--border-edge);
}

.ma-add-submit {
  margin-left: auto;
  padding: 3px 9px;
  font-size: 11.5px;
}

.ma-pop-limit {
  padding-top: 6px;
  border-top: 1px solid var(--border-edge);
  text-align: center;
  font-size: 11px;
}

.formula-popover {
  width: 322px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.formula-hint {
  margin: 0;
  font-size: 11px;
  line-height: 1.5;
}

.formula-list {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.formula-row {
  display: flex;
  align-items: center;
  gap: 3px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-elevated);
  padding: 1px 3px 1px 0;
}

.formula-row.active {
  border-color: var(--gold);
  background: var(--bg-row-chosen);
}

.formula-select {
  display: flex;
  align-items: center;
  gap: 7px;
  flex: 1 1 auto;
  min-width: 0;
  padding: 5px 6px;
  border: 0;
  border-radius: var(--radius-ui);
  background: transparent;
  color: var(--text-dim);
  text-align: left;
}

.formula-select:hover {
  color: var(--text-light);
}

.formula-dot {
  width: 7px;
  height: 7px;
  flex: none;
  border-radius: 50%;
  border: 1px solid var(--text-muted);
  background: transparent;
}

.formula-row.active .formula-dot {
  border-color: var(--gold);
  background: var(--gold);
}

.formula-info {
  display: flex;
  flex-direction: column;
  gap: 1px;
  min-width: 0;
}

.formula-info b {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--text-light);
  font-size: 12px;
  font-weight: 600;
}

.formula-info small {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--text-muted);
  font-size: 10.5px;
}

.formula-actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding-top: 8px;
  border-top: 1px solid var(--border-edge);
}

.formula-import-btn {
  padding: 3px 9px;
  font-size: 11.5px;
}

.formula-scope {
  font-size: 11px;
}

.formula-file-input {
  display: none;
}

.formula-error {
  max-height: 120px;
  overflow: auto;
  padding: 6px 7px;
  border: 1px solid var(--danger);
  border-radius: var(--radius-ui);
  background: var(--bg-elevated);
  color: var(--danger);
  font-size: 11px;
  line-height: 1.5;
  white-space: pre-wrap;
  word-break: break-word;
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

.chart-overlay {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  background: var(--overlay-bg);
}

.sub-pane-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  padding: 5px 12px;
  background: var(--bg-thead);
  border-top: 1px solid var(--border-edge);
  flex: none;
}

.sub-pane-left {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
}

.indicator-picker {
  display: inline-flex;
  align-items: center;
  gap: 2px;
  padding: 2px;
  border-radius: var(--radius-ui);
  background: var(--bg-elevated);
  border: 1px solid var(--border-edge);
}

.indicator-toggle {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 4px;
  padding: 1px 7px;
  border: 1px solid transparent;
  border-radius: 2px;
  background: transparent;
  color: var(--text-dim);
  font-size: 11.5px;
  font-weight: 500;
  line-height: 1.35;
  white-space: nowrap;
}

.indicator-toggle:hover:not(.active) {
  color: var(--text-light);
}

.indicator-toggle.active {
  background: var(--bg-card);
  border-color: var(--border-ctrl);
  color: var(--text-light);
  font-weight: 600;
}

.sub-pane-status {
  display: inline-flex;
  align-items: center;
  font-size: 11px;
}

.sub-load-status {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}

.sub-readout {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
  font-size: 11.5px;
}

.sub-readout-item,
.sub-readout-group {
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
}

.sub-name {
  color: var(--text-muted);
  font-weight: 600;
}

.sub-readout b {
  font-weight: 600;
  color: var(--text-light);
}

.sub-readout b.gain {
  color: var(--gain);
}

.sub-readout b.loss {
  color: var(--loss);
}

.macd-dif {
  color: var(--macd-dif) !important;
}

.macd-dea {
  color: var(--macd-dea) !important;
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
