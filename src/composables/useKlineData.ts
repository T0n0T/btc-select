import type { LogicalRange } from 'lightweight-charts';
import { ref, watch } from 'vue';
import { formatIpcError, isDesktopRuntime } from '@/api/ipc';
import { useAppStore } from '@/stores/app';
import type { Candle, Period } from '@/types/ipc';
import { mergeRecentCandles, normalizeCandles, prependCandles } from '@/utils/candles';
import { computeMacd, type MacdPoint } from '@/utils/indicators';

const PERIOD_SEC: Record<Period, number> = {
  '15m': 900,
  '1h': 3_600,
  '4h': 14_400,
  '1d': 86_400,
};

export interface KlineDataProps {
  symbol: string;
  period: Period;
  dataEnd: number | null;
  dataCount: number;
  dataInitialized: boolean;
  online: boolean;
  livePrice: number | null;
  liveAt: number | null;
  nowTickMs: number;
  refreshToken: number;
}

export interface LiveTickSeriesUpdate {
  mode: 'update' | 'append';
  bar: Candle;
  previousMacdCount: number;
}

export interface KlineDataHooks {
  onLoadingChange: (loading: boolean) => void;
  isChartReady: () => boolean;
  ensureChartReady: () => boolean;
  getVisibleRange: () => { from: number; to: number } | null;
  setVisibleRange: (range: { from: number; to: number }) => void;
  applyPriceAndTimeOptions: (samplePrice?: number) => void;
  recomputeMaCache: () => void;
  syncAllSeries: () => void;
  clearChartData: () => void;
  resetImportedRenderer: () => void;
  applyLiveTickToSeries: (update: LiveTickSeriesUpdate) => void;
}

export function useKlineData(props: KlineDataProps, hooks: KlineDataHooks) {
  const store = useAppStore();

  const loading = ref(false);
  const loadingOlder = ref(false);
  const reachedEarliest = ref(false);
  const errorMsg = ref('');
  const hasCandles = ref(false);
  const hoveredBar = ref<Candle | null>(null);
  const latestBar = ref<Candle | null>(null);
  const hoveredMacd = ref<MacdPoint | null>(null);
  const latestMacd = ref<MacdPoint | null>(null);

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

  watch(loading, (val) => {
    hooks.onLoadingChange(val);
  });

  function getSortedCandles(): readonly Candle[] {
    return sortedCandles;
  }

  function getMacdPoints(): readonly MacdPoint[] {
    return macdPoints;
  }

  function findCandle(time: number): Candle | null {
    return cachedCandlesByTime.get(time) ?? null;
  }

  function findMacd(time: number): MacdPoint | null {
    return cachedMacdByTime.get(time) ?? null;
  }

  function getRequestSeq(): number {
    return requestSeq;
  }

  function getCurrentSeriesKey(): string {
    return currentSeriesKey;
  }

  function beginRangeSuppression() {
    suppressRangeLoad = true;
  }

  function clearRolloverTimer() {
    if (rolloverTimer !== null) {
      window.clearTimeout(rolloverTimer);
      rolloverTimer = null;
    }
  }

  function cancelPendingRangeCheck() {
    if (rangeRafId !== null) {
      window.cancelAnimationFrame(rangeRafId);
      rangeRafId = null;
    }
  }

  function recomputeMacdCache() {
    macdPoints = computeMacd(sortedCandles, 12, 26, 9);
    cachedMacdByTime = new Map(macdPoints.map((pt) => [pt.time, pt]));
    latestMacd.value = macdPoints.length > 0 ? macdPoints[macdPoints.length - 1] : null;
    if (hoveredBar.value) {
      hoveredMacd.value = cachedMacdByTime.get(hoveredBar.value.time) ?? null;
    }
  }

  function releaseRangeSuppressionAndRecheck(expectedSeq: number, expectedSeriesKey: string) {
    cancelPendingRangeCheck();
    rangeRafId = window.requestAnimationFrame(() => {
      rangeRafId = null;
      if (expectedSeq !== requestSeq || expectedSeriesKey !== currentSeriesKey) return;
      suppressRangeLoad = false;
      const range = hooks.getVisibleRange();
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
    hooks.clearChartData();
    hasCandles.value = false;
    latestBar.value = null;
    hoveredBar.value = null;
    latestMacd.value = null;
    hoveredMacd.value = null;
  }

  async function loadOlderCandles() {
    if (
      !props.symbol ||
      !hooks.isChartReady() ||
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

      const prevRange = hooks.getVisibleRange();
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
      latestBar.value =
        sortedCandles.length > 0 ? { ...sortedCandles[sortedCandles.length - 1] } : null;
      if (hoveredBar.value) {
        hoveredBar.value = cachedCandlesByTime.get(hoveredBar.value.time) ?? null;
      }
      offlineStoppedAtTime = null;
      recomputeMacdCache();
      hooks.recomputeMaCache();

      suppressRangeLoad = true;
      hooks.syncAllSeries();

      if (prevRange) {
        hooks.setVisibleRange({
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
      hooks.resetImportedRenderer();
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
      const prevRange = canMergeExisting ? hooks.getVisibleRange() : null;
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
      latestBar.value =
        sortedCandles.length > 0 ? { ...sortedCandles[sortedCandles.length - 1] } : null;
      if (hoveredBar.value) {
        hoveredBar.value = cachedCandlesByTime.get(hoveredBar.value.time) ?? null;
      }
      errorMsg.value = '';
      recomputeMacdCache();
      hooks.recomputeMaCache();

      if (!hooks.ensureChartReady()) return;

      suppressRangeLoad = true;
      hooks.applyPriceAndTimeOptions(latestBar.value?.close);
      hooks.syncAllSeries();

      if (sortedCandles.length > 0) {
        if (isSeriesSwitch || !prevRange) {
          hooks.setVisibleRange({
            from: Math.max(0, sortedCandles.length - 140),
            to: sortedCandles.length + 4,
          });
        } else {
          hooks.setVisibleRange({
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
    if (!props.online || !hasCandles.value || !hooks.isChartReady() || sortedCandles.length === 0) {
      return;
    }
    if (!Number.isFinite(price) || price <= 0) return;

    const periodSec = PERIOD_SEC[props.period];
    const refSec = Math.floor(atMs / 1000);
    if (!Number.isFinite(refSec) || refSec <= 0) return;
    const bucket = Math.floor(refSec / periodSec) * periodSec;
    const last = sortedCandles[sortedCandles.length - 1];

    if (bucket < last.time) return;

    let mode: LiveTickSeriesUpdate['mode'];
    let affectedBar: Candle;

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
      mode = 'update';
      affectedBar = last;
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
      if (rolloverTimer === null) {
        rolloverTimer = window.setTimeout(() => {
          rolloverTimer = null;
          void loadCandles(false, true);
        }, 2500);
      }
      mode = 'append';
      affectedBar = nextBar;
    }

    const previousMacdCount = macdPoints.length;
    recomputeMacdCache();
    hooks.applyLiveTickToSeries({
      mode,
      bar: affectedBar,
      previousMacdCount,
    });
  }

  function retry() {
    reachedEarliest.value = false;
    offlineStoppedAtTime = null;
    void loadCandles(true, true, true);
  }

  function dispose() {
    requestSeq += 1;
    olderLoadToken += 1;
    cancelPendingRangeCheck();
    clearRolloverTimer();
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
        const range = hooks.getVisibleRange();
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

  return {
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
    dispose,
  };
}
