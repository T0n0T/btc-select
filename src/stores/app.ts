import { computed, ref, shallowRef } from 'vue';
import { defineStore } from 'pinia';
import {
  formatIpcError,
  getCssPixelScale,
  ipcRequest,
  isDesktopRuntime,
  listenState,
  type WindowRole,
  resizeTickerWindow,
  setTickerVisible,
  showMainWindow,
} from '@/api/ipc';
import type {
  Candle,
  ModelExportResult,
  ModelImportResult,
  Period,
  SnapshotResponse,
  StateEvent,
  TrendDisplayRule,
} from '@/types/ipc';
import { StateFrames } from './frames';
import { getDataState } from '@/utils/format';

export type MainTab = 'watchlist' | 'training' | 'history' | 'settings';

export interface FeedbackState {
  text: string;
  tone: 'info' | 'success' | 'warning' | 'error';
  at: number;
}

const DEFAULT_TREND_RULE: TrendDisplayRule = {
  mode: 'strategy',
  period: '4h',
  fast: 24,
  slow: 48,
  neutralBps: 10,
};

export const useAppStore = defineStore('app', () => {
  const snapshot = shallowRef<Partial<SnapshotResponse> | null>(null);
  const capacity = ref(0);
  const tickerVisible = ref(false);
  const generation = ref(0);
  const signalRevision = computed(() => snapshot.value?.signalRevision ?? 0);
  const loadingInitial = ref<boolean>(true);
  const ipcError = ref<string>('');
  const lastSnapshotAt = ref<number>(0);
  const nowTickMs = ref<number>(Date.now());
  const busyActions = ref(new Set<string>());
  const isBusy = (key: string, prefix = false) => prefix
    ? [...busyActions.value].some(action => action.startsWith(key))
    : busyActions.value.has(key);
  const feedback = ref<FeedbackState | null>(null);

  const activeTab = ref<MainTab>('watchlist');
  const selectedSymbol = ref<string>('');
  const selectedPeriod = ref<Period>('15m');
  const chartModalOpen = ref<boolean>(false);
  const chartModalSymbol = ref<string>('');
  const reportSymbol = ref<string>('');
  const checkedSymbols = ref<Set<string>>(new Set());

  let mode: WindowRole = 'main';
  let frames = new StateFrames();
  let unlisten: (() => void) | null = null;
  let subscription = 0;
  let refreshing = false;
  let missedRevision = false;
  let clockTimer: number | null = null;
  let lastTickerRows: number | null = null;

  function setFeedback(text: string, tone: FeedbackState['tone'] = 'info') {
    feedback.value = { text, tone, at: Date.now() };
  }

  function clearFeedback() {
    feedback.value = null;
  }

  function reconcileSelections(next: Partial<SnapshotResponse>) {
    const watch = next.watchlist ?? [];
    const marketList = next.markets ?? [];
    const localData = next.data ?? {};
    if (
      !selectedSymbol.value ||
      (!watch.includes(selectedSymbol.value) &&
        !marketList.includes(selectedSymbol.value) &&
        !(selectedSymbol.value in localData))
    ) {
      selectedSymbol.value = watch[0] ?? '';
    }

    const reportPool = Array.from(
      new Set([
        ...watch,
        ...(next.models ?? []).map((m) => m.symbol),
        ...Object.keys(next.data ?? {}),
      ]),
    );
    if (!reportSymbol.value || !reportPool.includes(reportSymbol.value)) {
      reportSymbol.value = reportPool[0] ?? '';
    }

    // Remove checked symbols that are no longer in watchlist or are actively syncing/paused
    const updatedChecked = new Set<string>();
    for (const sym of checkedSymbols.value) {
      if (!watch.includes(sym)) continue;
      const ds = getDataState(next.data?.[sym]);
      if (ds === 'syncing' || ds === 'paused') continue;
      updatedChecked.add(sym);
    }
    checkedSymbols.value = updatedChecked;
  }

  function receive(event: StateEvent) {
    const result = frames.apply(event);
    if (result === 'ignored') return;
    if (result === 'error' && 'error' in event) {
      ipcError.value = event.error;
      loadingInitial.value = false;
      return;
    }
    if (result === 'gap') {
      if (refreshing) missedRevision = true;
      else void fetchSnapshot();
      return;
    }
    if ('error' in event || !frames.data) return;
    const patch = event.data;
    snapshot.value = frames.data;
    generation.value = frames.generation;
    ipcError.value = '';
    loadingInitial.value = false;
    lastSnapshotAt.value = Date.now();
    if (mode === 'ticker') {
      if (patch.watchlist || patch.tickerSymbols) {
        void syncTickerWindowSize(tickerSymbols.value.length);
      }
    } else if (patch.watchlist || patch.models || patch.data) {
      reconcileSelections(frames.data);
    }
  }

  // Reads the shared Rust cache only at bootstrap, after a gap or on manual retry.
  async function fetchSnapshot() {
    if (refreshing) return;
    const token = subscription;
    refreshing = true;
    try {
      do {
        missedRevision = false;
        const frame = await ipcRequest('snapshot', { scale: await getCssPixelScale() });
        if (token !== subscription) return;
        if (frame.data.capacity !== undefined) capacity.value = frame.data.capacity;
        if (frame.data.ticker !== undefined) tickerVisible.value = frame.data.ticker;
        receive(frame);
      } while (missedRevision);
    } catch (err) {
      if (token === subscription) ipcError.value = formatIpcError(err);
    } finally {
      if (token === subscription) {
        refreshing = false;
        loadingInitial.value = false;
      }
    }
  }

  async function connect(role: WindowRole) {
    disconnect();
    mode = role;
    const token = subscription;
    frames = new StateFrames();
    clockTimer = window.setInterval(() => { nowTickMs.value = Date.now(); }, 1000);
    try {
      const off = await listenState(
        event => {
          if (token !== subscription) return;
          receive(event);
          if ('initial' in event && event.initial && !capacity.value) void fetchSnapshot();
        },
        rows => {
          capacity.value = rows;
          if (mode === 'ticker') {
            lastTickerRows = null;
            void syncTickerWindowSize(tickerSymbols.value.length);
          }
        },
      );
      if (token !== subscription) {
        off();
        return;
      }
      unlisten = off;
      await fetchSnapshot();
    } catch (err) {
      if (token === subscription) {
        ipcError.value = formatIpcError(err);
        loadingInitial.value = false;
      }
    }
  }

  function disconnect() {
    subscription += 1;
    refreshing = false;
    unlisten?.();
    unlisten = null;
    if (clockTimer !== null) {
      window.clearInterval(clockTimer);
      clockTimer = null;
    }
  }

  async function retry() {
    if (!unlisten) await connect(mode);
    else await fetchSnapshot();
  }

  async function syncTickerWindowSize(watchlistCount: number) {
    const rows = Math.max(1, watchlistCount);
    if (lastTickerRows === rows) return;
    lastTickerRows = rows;
    try {
      await resizeTickerWindow(rows);
    } catch (err) {
      lastTickerRows = null;
      setFeedback(formatIpcError(err), 'error');
    }
  }

  const watchlist = computed(() => snapshot.value?.watchlist ?? []);
  const tickerSymbols = computed(() => {
    const watched = watchlist.value;
    const configured = snapshot.value?.tickerSymbols;
    if (!Array.isArray(configured)) return watched;
    const allowed = new Set(watched);
    return configured.filter((symbol) => allowed.has(symbol));
  });
  const quotes = computed(() => snapshot.value?.quotes ?? {});
  const markets = computed(() => snapshot.value?.markets ?? []);
  const dataMap = computed(() => snapshot.value?.data ?? {});
  const trends = computed(() => snapshot.value?.trends ?? {});
  const signals = computed(() => snapshot.value?.signals ?? []);
  const threshold = computed(() => snapshot.value?.threshold ?? 70);
  const trendRule = computed(() => snapshot.value?.trendRule ?? DEFAULT_TREND_RULE);
  const models = computed(() => snapshot.value?.models ?? []);
  const backendError = computed(() => snapshot.value?.error ?? '');

  const isOnline = computed(() => {
    if (!isDesktopRuntime() || ipcError.value) return false;
    const list = watchlist.value;
    if (list.length === 0) return !backendError.value;
    const quoteList = list.map((s) => quotes.value[s]).filter(Boolean);
    if (quoteList.length === 0) return false;
    return quoteList.some((q) => q.online);
  });

  const latestQuoteAt = computed(() => {
    let latest = 0;
    for (const q of Object.values(quotes.value)) {
      if (q && typeof q.at === 'number' && q.at > latest) {
        latest = q.at;
      }
    }
    return latest;
  });

  const activeSyncCount = computed(() => {
    let count = 0;
    for (const d of Object.values(dataMap.value)) {
      if (getDataState(d) === 'syncing') count += 1;
    }
    return count;
  });

  async function runAction(
    actionName: string,
    fn: () => Promise<unknown>,
    successMsg?: string,
  ): Promise<boolean> {
    if (isBusy(actionName)) return false;
    busyActions.value.add(actionName);
    try {
      await fn();
      if (successMsg) {
        setFeedback(successMsg, 'success');
      }
      return true;
    } catch (err) {
      setFeedback(formatIpcError(err), 'error');
      return false;
    } finally {
      busyActions.value.delete(actionName);
    }
  }

  async function addSymbol(symbol: string): Promise<boolean> {
    if (capacity.value > 0 && watchlist.value.length >= capacity.value) {
      setFeedback(`当前屏幕最多容纳 ${capacity.value} 行自选合约，请先移除已有合约。`, 'warning');
      return false;
    }
    const hadData = (dataMap.value[symbol]?.count ?? 0) > 0;
    const ok = await runAction(
      `add:${symbol}`,
      async () => ipcRequest('add', { symbol, scale: await getCssPixelScale() }),
      hadData
        ? `已添加 ${symbol} 并加入悬浮条，同时关联本地历史数据。`
        : `已添加 ${symbol} 并加入悬浮条，可在设置中按需同步历史。`,
    );
    if (ok) {
      selectedSymbol.value = symbol;
      if (!reportSymbol.value) reportSymbol.value = symbol;
      return true;
    }
    return false;
  }

  async function removeSymbol(symbol: string): Promise<boolean> {
    const ok = await runAction(
      `remove:${symbol}`,
      () => ipcRequest('remove', { symbol }),
      `${symbol} 已移出自选并从悬浮条移除，本地历史数据保留。`,
    );
    if (ok && selectedSymbol.value === symbol) {
      selectedSymbol.value = watchlist.value.find((s) => s !== symbol) ?? '';
    }
    return ok;
  }

  const watchlistSet = computed(() => new Set(watchlist.value));
  const tickerSymbolSet = computed(() => new Set(tickerSymbols.value));

  function isWatched(symbol: string): boolean {
    return watchlistSet.value.has(symbol);
  }

  function isTickerPinned(symbol: string): boolean {
    return tickerSymbolSet.value.has(symbol);
  }

  async function toggleTickerSymbol(symbol: string): Promise<{ added: boolean; ok: boolean }> {
    if (isWatched(symbol)) {
      const ok = await setTickerSymbol(symbol, !isTickerPinned(symbol));
      return { added: false, ok };
    }
    const ok = await addSymbol(symbol);
    return { added: true, ok };
  }

  async function setTickerSymbol(symbol: string, pinned: boolean): Promise<boolean> {
    return runAction(
      `ticker_symbol:${symbol}`,
      async () =>
        ipcRequest('set_ticker_symbol', {
          symbol,
          pinned,
          scale: await getCssPixelScale(),
        }),
      pinned
        ? `已将 ${symbol} 加入悬浮条。`
        : `已将 ${symbol} 从悬浮条移除，仍保留在自选。`,
    );
  }

  async function deleteSymbolData(symbol: string): Promise<boolean> {
    const ok = await runAction(
      `delete_data:${symbol}`,
      () => ipcRequest('delete_data', { symbol }),
      `已删除 ${symbol} 的本地历史数据。`,
    );
    return ok;
  }

  async function syncSymbols(symbols: string[]): Promise<boolean> {
    if (symbols.length === 0) return false;
    const ok = await runAction(
      'sync',
      () => ipcRequest('sync', { symbols }),
      `已提交 ${symbols.join('、')} 历史同步任务。`,
    );
    if (ok) {
      checkedSymbols.value = new Set();
      return true;
    }
    return false;
  }

  async function pauseSync(symbol: string): Promise<boolean> {
    const ok = await runAction(
      `pause_sync:${symbol}`,
      () => ipcRequest('pause_sync', { symbol }),
      `已暂停 ${symbol} 历史同步。`,
    );
    return ok;
  }

  async function resumeSync(symbol: string): Promise<boolean> {
    const ok = await runAction(
      `resume_sync:${symbol}`,
      () => ipcRequest('resume_sync', { symbol }),
      `已继续 ${symbol} 历史同步。`,
    );
    return ok;
  }

  async function fetchCandles(
    symbol: string,
    period: Period,
    options?: { refresh?: boolean; remote?: boolean; before?: number; limit?: number },
  ): Promise<Candle[]> {
    return ipcRequest('candles', {
      symbol,
      period,
      ...(options?.refresh ? { refresh: true } : {}),
      ...(options?.remote !== undefined ? { remote: options.remote } : {}),
      ...(options?.before !== undefined ? { before: options.before } : {}),
      ...(options?.limit !== undefined ? { limit: options.limit } : {}),
    });
  }

  async function activateModel(symbol: string, version: string): Promise<boolean> {
    const ok = await runAction(
      `activate:${symbol}:${version}`,
      () => ipcRequest('activate', { symbol, version }),
      `已启用 ${symbol} 版本 ${version}，将在下一根 15 分钟线收盘接管。`,
    );
    return ok;
  }

  async function deactivateModel(symbol: string): Promise<boolean> {
    const ok = await runAction(
      `deactivate:${symbol}`,
      () => ipcRequest('deactivate', { symbol }),
      `已更新 ${symbol} 的盯盘状态。`,
    );
    return ok;
  }

  async function deleteModel(symbol: string, version: string): Promise<boolean> {
    const ok = await runAction(
      `delete_model:${symbol}:${version}`,
      () => ipcRequest('delete_model', { symbol, version }),
      `已删除模型版本 ${version}。`,
    );
    return ok;
  }

  async function exportModel(
    symbol: string,
    version: string,
    path?: string,
  ): Promise<ModelExportResult | null> {
    const actionName = `export_model:${symbol}:${version}`;
    if (isBusy(actionName)) return null;
    busyActions.value.add(actionName);
    try {
      const result = await ipcRequest('export_model', {
        symbol,
        version,
        ...(path ? { path } : {}),
      });
      setFeedback(`已导出模型包 ${result.filename}：${result.path}`, 'success');
      return result;
    } catch (err) {
      setFeedback(formatIpcError(err), 'error');
      return null;
    } finally {
      busyActions.value.delete(actionName);
    }
  }

  async function importModel(
    path: string,
    overwrite = false,
  ): Promise<ModelImportResult | null> {
    const actionName = 'import_model';
    if (isBusy(actionName)) return null;
    busyActions.value.add(actionName);
    try {
      const result = await ipcRequest('import_model', {
        path,
        ...(overwrite ? { overwrite: true } : {}),
      });
      reportSymbol.value = result.symbol;
      selectedSymbol.value = result.symbol;
      await fetchSnapshot();
      if (result.warnings.length > 0) {
        setFeedback(
          `已导入模型版本 ${result.version}（${result.symbol}），存在兼容性警告：${result.warnings.join('；')}`,
          'warning',
        );
      } else {
        setFeedback(
          `已导入模型版本 ${result.version}（${result.symbol}），未自动启用。`,
          'success',
        );
      }
      return result;
    } catch (err) {
      setFeedback(formatIpcError(err), 'error');
      return null;
    } finally {
      busyActions.value.delete(actionName);
    }
  }

  async function setThreshold(value: number): Promise<boolean> {
    const ok = await runAction(
      `threshold:${value}`,
      () => ipcRequest('threshold', { value }),
      `提醒门槛已切换为 ${value}%，悬浮条与验收状态已按新档位更新。`,
    );
    return ok;
  }

  async function setTrendRule(value: TrendDisplayRule): Promise<boolean> {
    return runAction(
      'trend_rule',
      () => ipcRequest('trend_rule', { value }),
      '行情状态显示规则已更新。该规则仅定义价格状态，不预测未来趋势。',
    );
  }

  async function toggleTickerWindow(visible?: boolean): Promise<void> {
    const nextVisible = visible ?? !tickerVisible.value;
    const ok = await runAction(
      'set_ticker',
      () => setTickerVisible(nextVisible),
      nextVisible ? '已打开桌面悬浮行情条。' : '已隐藏桌面悬浮行情条。',
    );
    if (ok) tickerVisible.value = nextVisible;
  }

  async function openMainFromTicker(symbol?: string): Promise<void> {
    try {
      await showMainWindow(symbol);
    } catch (err) {
      setFeedback(formatIpcError(err), 'error');
    }
  }

  function jumpToManageData(symbol?: string) {
    chartModalOpen.value = false;
    if (symbol && watchlist.value.includes(symbol)) {
      const ds = getDataState(dataMap.value[symbol]);
      if (ds !== 'syncing' && ds !== 'paused') {
        checkedSymbols.value = new Set([symbol]);
      }
    }
    activeTab.value = 'settings';
  }

  function jumpToChart(symbol: string) {
    chartModalOpen.value = false;
    selectedSymbol.value = symbol;
    activeTab.value = 'watchlist';
  }

  function openChartModal(symbol: string) {
    if (!symbol) return;
    chartModalSymbol.value = symbol;
    selectedSymbol.value = symbol;
    chartModalOpen.value = true;
  }

  function closeChartModal() {
    chartModalOpen.value = false;
  }

  function toggleChecked(symbol: string, checked: boolean) {
    const next = new Set(checkedSymbols.value);
    if (checked) next.add(symbol);
    else next.delete(symbol);
    checkedSymbols.value = next;
  }

  function selectAllSyncable() {
    const next = new Set<string>();
    for (const sym of watchlist.value) {
      const ds = getDataState(dataMap.value[sym]);
      if (ds !== 'syncing' && ds !== 'paused') {
        next.add(sym);
      }
    }
    checkedSymbols.value = next;
  }

  function clearChecked() {
    checkedSymbols.value = new Set();
  }

  return {
    snapshot,
    loadingInitial,
    ipcError,
    lastSnapshotAt,
    nowTickMs,
    isBusy,
    feedback,
    activeTab,
    selectedSymbol,
    selectedPeriod,
    chartModalOpen,
    chartModalSymbol,
    reportSymbol,
    checkedSymbols,
    watchlist,
    tickerSymbols,
    capacity,
    quotes,
    markets,
    dataMap,
    trends,
    signals,
    threshold,
    trendRule,
    models,
    backendError,
    tickerVisible,
    isOnline,
    latestQuoteAt,
    activeSyncCount,
    setFeedback,
    clearFeedback,
    generation,
    signalRevision,
    retry,
    connect,
    disconnect,
    addSymbol,
    removeSymbol,
    isWatched,
    isTickerPinned,
    setTickerSymbol,
    toggleTickerSymbol,
    deleteSymbolData,
    syncSymbols,
    pauseSync,
    resumeSync,
    fetchCandles,
    activateModel,
    deactivateModel,
    deleteModel,
    exportModel,
    importModel,
    setThreshold,
    setTrendRule,
    toggleTickerWindow,
    openMainFromTicker,
    jumpToManageData,
    jumpToChart,
    openChartModal,
    closeChartModal,
    toggleChecked,
    selectAllSyncable,
    clearChecked,
  };
});
