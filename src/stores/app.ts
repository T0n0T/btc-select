import { computed, ref, shallowRef } from 'vue';
import { defineStore } from 'pinia';
import {
  formatIpcError,
  importModelFile,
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
  StrategyMeta,
  TrainOptions,
} from '@/types/ipc';
import { StateFrames } from './frames';
import { findTrainingJob, getDataState, getJobState } from '@/utils/format';

export type MainTab = 'watchlist' | 'training' | 'history' | 'settings';

export interface FeedbackState {
  text: string;
  tone: 'info' | 'success' | 'warning' | 'error';
  at: number;
}

const TRAIN_PREF_KEY = 'btc-select:train-prefs:v1';

type TrainPrefs = { trials: number; threads: number; history_days: number | 'full' };
function loadTrainPrefs(): TrainPrefs {
  const defaultThreads = Math.max(
    1,
    Math.min(4, Math.floor((typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4) / 2)),
  );
  try {
    const raw = localStorage.getItem(TRAIN_PREF_KEY);
    if (!raw) return { trials: 20, threads: defaultThreads, history_days: 1095 };
    const parsed = JSON.parse(raw) as Partial<TrainPrefs>;
    return {
      history_days: parsed.history_days === 'full' || (typeof parsed.history_days === 'number' &&
        Number.isSafeInteger(parsed.history_days) && parsed.history_days >= 820) ? parsed.history_days : 1095,
      trials: typeof parsed.trials === 'number' && parsed.trials >= 1 ? Math.round(parsed.trials) : 20,
      threads: typeof parsed.threads === 'number' && parsed.threads >= 1 ? Math.round(parsed.threads) : defaultThreads,
    };
  } catch {
    return { trials: 20, threads: defaultThreads, history_days: 1095 };
  }
}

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

  const initialPrefs = loadTrainPrefs();
  const trainTrials = ref<number>(initialPrefs.trials);
  const trainThreads = ref<number>(initialPrefs.threads);
  const trainHistoryDays = ref(initialPrefs.history_days);
  const selectedStrategy = ref<string>('');

  let mode: WindowRole = 'main';
  let frames = new StateFrames();
  let unlisten: (() => void) | null = null;
  let subscription = 0;
  let refreshing = false;
  let missedRevision = false;
  let clockTimer: number | null = null;
  let lastTickerRows: number | null = null;

  function saveTrainPrefs() {
    try {
      localStorage.setItem(
        TRAIN_PREF_KEY,
        JSON.stringify({ trials: trainTrials.value, threads: trainThreads.value, history_days: trainHistoryDays.value }),
      );
    } catch {
      // Ignore storage errors
    }
  }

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

    const strategies = next.strategies ?? [];
    if (!selectedStrategy.value || !strategies.includes(selectedStrategy.value)) {
      selectedStrategy.value = strategies[0] ?? '';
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
      if (patch.watchlist) void syncTickerWindowSize(patch.watchlist.length);
    } else if (patch.watchlist || patch.models || patch.strategies || patch.data) {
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
        const frame = await ipcRequest('snapshot', {});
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
            void syncTickerWindowSize(watchlist.value.length);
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
  const quotes = computed(() => snapshot.value?.quotes ?? {});
  const markets = computed(() => snapshot.value?.markets ?? []);
  const dataMap = computed(() => snapshot.value?.data ?? {});
  const trends = computed(() => snapshot.value?.trends ?? {});
  const signals = computed(() => snapshot.value?.signals ?? []);
  const threshold = computed(() => snapshot.value?.threshold ?? 70);
  const strategies = computed(() => snapshot.value?.strategies ?? []);
  const builtinStrategies = computed(() => snapshot.value?.builtinStrategies ?? []);
  const models = computed(() => snapshot.value?.models ?? []);
  const jobs = computed(() => snapshot.value?.jobs ?? {});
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

  const activeTrainCount = computed(() => {
    let count = 0;
    for (const [k, j] of Object.entries(jobs.value)) {
      const lower = k.toLowerCase();
      const isSyncKey = lower.startsWith('sync');
      if (!isSyncKey && getJobState(j.status) === 'running') {
        count += 1;
      }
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
      () => ipcRequest('add', { symbol }),
      hadData ? `已添加 ${symbol}，并关联本地历史数据。` : `已添加 ${symbol}，可在设置中按需同步历史。`,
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
      `${symbol} 已移出自选，本地历史数据保留。`,
    );
    if (ok && selectedSymbol.value === symbol) {
      selectedSymbol.value = watchlist.value.find((s) => s !== symbol) ?? '';
    }
    return ok;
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

  async function fetchStrategyMeta(strategy: string): Promise<StrategyMeta> {
    return ipcRequest('strategy_meta', { strategy });
  }

  async function startTrain(
    symbol: string,
    strategy: string,
    trials: number,
    threads: number,
    options?: TrainOptions,
  ): Promise<boolean> {
    trainTrials.value = trials;
    trainThreads.value = threads;
    selectedStrategy.value = strategy;
    saveTrainPrefs();
    const ok = await runAction(
      `train:${symbol}`,
      () =>
        ipcRequest('train', {
          symbol,
          strategy,
          trials,
          threads,
          history_days: trainHistoryDays.value,
          ...(options && Object.keys(options).length > 0 ? { options } : {}),
        }),
      `已启动 ${symbol} 训练任务（${strategy}，最多 ${trials} 次试验，${threads} 线程），已启用模型继续盯盘。`,
    );
    return ok;
  }

  async function pauseTrain(symbol: string): Promise<boolean> {
    const ok = await runAction(
      `pause_train:${symbol}`,
      () => ipcRequest('pause_train', { symbol }),
      `已暂停 ${symbol} 训练任务，行情继续更新。`,
    );
    return ok;
  }

  async function resumeTrain(symbol: string, threads?: number): Promise<boolean> {
    const existing = findTrainingJob(jobs.value, symbol)?.job;
    const fromCheckpoint =
      existing != null &&
      (getJobState(existing.status) === 'interrupted' || Boolean(existing.resumable));
    if (fromCheckpoint && threads != null) {
      trainThreads.value = threads;
      saveTrainPrefs();
    }
    const ok = await runAction(
      `resume_train:${symbol}`,
      () =>
        ipcRequest('resume_train', {
          symbol,
          ...(threads != null ? { threads } : {}),
        }),
      fromCheckpoint
        ? `已恢复 ${symbol} 断点续训（${existing?.strategy ?? '原策略'}，${existing?.trials ?? ''} 次试验）。`
        : `已恢复 ${symbol} 训练任务。`,
    );
    return ok;
  }

  async function discardTrain(symbol: string): Promise<boolean> {
    const ok = await runAction(
      `discard_train:${symbol}`,
      () => ipcRequest('discard_train', { symbol }),
      `已清理 ${symbol} 未完成的训练断点。`,
    );
    return ok;
  }

  async function cancelTrain(symbol: string, discard = false): Promise<boolean> {
    const ok = await runAction(
      `cancel_train:${symbol}`,
      () =>
        ipcRequest('cancel_train', {
          symbol,
          ...(discard ? { discard: true } : {}),
        }),
      discard
        ? `已停止 ${symbol} 训练任务，并清理未完成断点。`
        : `已停止 ${symbol} 训练任务，断点已保留可续训。`,
    );
    return ok;
  }

  async function activateModel(symbol: string, version: string): Promise<boolean> {
    const ok = await runAction(
      `activate:${symbol}:${version}`,
      () => ipcRequest('activate', { symbol, version }),
      `已设置 ${symbol} 版本 ${version} 在下一根 15 分钟线收盘接管。`,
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

  async function finishModelImport(result: ModelImportResult): Promise<ModelImportResult> {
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
      return await finishModelImport(result);
    } catch (err) {
      setFeedback(formatIpcError(err), 'error');
      return null;
    } finally {
      busyActions.value.delete(actionName);
    }
  }

  async function importModelFromFile(
    file: File,
    overwrite = false,
  ): Promise<ModelImportResult | null> {
    const actionName = 'import_model';
    if (isBusy(actionName)) return null;
    busyActions.value.add(actionName);
    try {
      const result = await importModelFile(file, overwrite);
      return await finishModelImport(result);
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

  async function importStrategy(
    source: string,
    filename: string,
    overwrite = false,
  ): Promise<boolean> {
    const ok = await runAction(
      `import_strategy:${filename}`,
      () =>
        ipcRequest('import_strategy', {
          source,
          filename,
          ...(overwrite ? { overwrite: true } : {}),
        }),
      overwrite ? `已覆盖更新策略文件 ${filename}。` : `已导入策略文件 ${filename}。`,
    );
    return ok;
  }

  async function deleteStrategy(name: string): Promise<boolean> {
    const remaining = strategies.value.filter((strategy) => strategy !== name);
    const ok = await runAction(
      `delete_strategy:${name}`,
      () => ipcRequest('delete_strategy', { name }),
      `已删除自定义策略 ${name}。`,
    );
    if (ok && selectedStrategy.value === name) {
      selectedStrategy.value = remaining[0] ?? '';
    }
    return ok;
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
    trainTrials,
    trainThreads,
    trainHistoryDays,
    selectedStrategy,
    watchlist,
    capacity,
    quotes,
    markets,
    dataMap,
    trends,
    signals,
    threshold,
    strategies,
    builtinStrategies,
    models,
    jobs,
    backendError,
    tickerVisible,
    isOnline,
    latestQuoteAt,
    activeSyncCount,
    activeTrainCount,
    saveTrainPrefs,
    setFeedback,
    clearFeedback,
    generation,
    signalRevision,
    retry,
    connect,
    disconnect,
    addSymbol,
    removeSymbol,
    deleteSymbolData,
    syncSymbols,
    pauseSync,
    resumeSync,
    fetchCandles,
    fetchStrategyMeta,
    startTrain,
    pauseTrain,
    resumeTrain,
    discardTrain,
    cancelTrain,
    activateModel,
    deactivateModel,
    deleteModel,
    exportModel,
    importModel,
    importModelFromFile,
    setThreshold,
    importStrategy,
    deleteStrategy,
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
