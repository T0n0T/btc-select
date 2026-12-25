import { invoke, isTauri } from '@tauri-apps/api/core';
import { emitTo, listen, type UnlistenFn } from '@tauri-apps/api/event';
import { getCurrentWindow } from '@tauri-apps/api/window';
import type { IpcMethod, IpcRequestMap, StateEvent } from '@/types/ipc';

export type LogStreamName = 'desktop' | 'engine';

export interface LogFileInfo {
  name: LogStreamName;
  filename: string;
  path: string;
  size: number;
  modified: number | null;
}

export interface LogsInfo {
  dir: string;
  files: LogFileInfo[];
}

export interface LogTail {
  name: LogStreamName;
  filename: string;
  path: string;
  size: number;
  content: string;
}

export type WindowRole = 'main' | 'ticker';

export interface UiPrefsPayload {
  visible: boolean;
  transparent: boolean;
  theme: string;
  colorScheme: string;
}

const FOCUS_SYMBOL_EVENT = 'btc-select:focus-symbol';
const PREFS_EVENT = 'btc-select:prefs';
const OPEN_SETTINGS_EVENT = 'btc-select:open-settings';
const INDICATOR_REQUEST_EVENT = 'btc-select:indicator-request';

export type IndicatorRequestMethod =
  | 'indicator.import'
  | 'indicator.list'
  | 'indicator.activate'
  | 'indicator.deactivate'
  | 'indicator.remove'
  | 'indicator.export';

export type IndicatorRequestPayload =
  | {
      request_id: string;
      method: 'indicator.import';
      params: {
        file_name: string;
        content: string;
        activate: boolean;
      };
    }
  | {
      request_id: string;
      method: 'indicator.list' | 'indicator.deactivate';
      params: Record<string, never>;
    }
  | {
      request_id: string;
      method: 'indicator.activate' | 'indicator.remove' | 'indicator.export';
      params: { selector: string };
    };

export type IndicatorAckErrorCode =
  | 'invalid_config'
  | 'not_found'
  | 'conflict'
  | 'invalid_request';

export interface IndicatorAckPayload {
  request_id: string;
  ok: boolean;
  result?: unknown;
  code?: IndicatorAckErrorCode;
  error?: string;
}

export function formatIpcError(err: unknown): string {
  if (typeof err === 'string') return err;
  if (err instanceof Error) return err.message || '未知错误';
  try {
    return JSON.stringify(err);
  } catch {
    return String(err);
  }
}

export function isDesktopRuntime(): boolean {
  const g = globalThis as Record<string, unknown>;
  return isTauri() && Boolean(g.__TAURI_INTERNALS__);
}

export function detectWindowRole(): WindowRole {
  if (isDesktopRuntime()) {
    try {
      return getCurrentWindow().label === 'ticker' ? 'ticker' : 'main';
    } catch {
      return 'main';
    }
  }
  const param = new URLSearchParams(window.location.search).get('window');
  return param === 'ticker' ? 'ticker' : 'main';
}

export async function ipcRequest<M extends IpcMethod>(
  method: M,
  params: IpcRequestMap[M]['params'],
): Promise<IpcRequestMap[M]['result']> {
  if (!isDesktopRuntime()) {
    throw new Error('未检测到 Tauri 桌面运行时，请通过桌面客户端启动 BTC Select');
  }
  try {
    return await invoke<IpcRequestMap[M]['result']>('request', { method, params });
  } catch (err) {
    throw new Error(formatIpcError(err));
  }
}

export interface PickedIndicatorFile {
  file_name: string;
  content: string;
}

export async function pickModelPackage(): Promise<string | null> {
  if (!isDesktopRuntime()) {
    throw new Error('未检测到 Tauri 桌面运行时，请通过桌面客户端启动 BTC Select');
  }
  try {
    return await invoke<string | null>('pick_model_package');
  } catch (err) {
    throw new Error(formatIpcError(err));
  }
}

export async function pickIndicatorFile(): Promise<PickedIndicatorFile | null> {
  if (!isDesktopRuntime()) {
    throw new Error('未检测到 Tauri 桌面运行时，请通过桌面客户端启动 BTC Select');
  }
  try {
    return await invoke<PickedIndicatorFile | null>('pick_indicator_file');
  } catch (err) {
    throw new Error(formatIpcError(err));
  }
}

export async function getLogsInfo(): Promise<LogsInfo> {
  if (!isDesktopRuntime()) {
    throw new Error('未检测到 Tauri 桌面运行时');
  }
  try {
    return await invoke<LogsInfo>('get_logs_info');
  } catch (err) {
    throw new Error(formatIpcError(err));
  }
}

export async function readLogTail(name: LogStreamName, lines = 200): Promise<LogTail> {
  if (!isDesktopRuntime()) {
    throw new Error('未检测到 Tauri 桌面运行时');
  }
  try {
    return await invoke<LogTail>('read_log_tail', { name, lines });
  } catch (err) {
    throw new Error(formatIpcError(err));
  }
}

export async function clearLog(name: LogStreamName): Promise<void> {
  if (!isDesktopRuntime()) {
    throw new Error('未检测到 Tauri 桌面运行时');
  }
  try {
    await invoke('clear_log', { name });
  } catch (err) {
    throw new Error(formatIpcError(err));
  }
}

export async function openLogsDir(): Promise<void> {
  if (!isDesktopRuntime()) {
    throw new Error('未检测到 Tauri 桌面运行时');
  }
  try {
    await invoke('open_logs_dir');
  } catch (err) {
    throw new Error(formatIpcError(err));
  }
}

export async function setTickerVisible(visible: boolean): Promise<void> {
  if (!isDesktopRuntime()) {
    throw new Error('未检测到 Tauri 桌面运行时');
  }
  try {
    await invoke('set_ticker', { visible });
  } catch (err) {
    throw new Error(formatIpcError(err));
  }
}

export async function showMainWindow(symbol?: string): Promise<void> {
  if (!isDesktopRuntime()) return;
  try {
    await invoke('show_main');
    if (symbol) {
      await emitTo('main', FOCUS_SYMBOL_EVENT, { symbol }).catch(() => {});
    }
  } catch (err) {
    throw new Error(formatIpcError(err));
  }
}

export async function getCssPixelScale(): Promise<number> {
  if (!isDesktopRuntime()) return 1;
  try {
    const scaleFactor = await getCurrentWindow().scaleFactor();
    const pixelRatio = window.devicePixelRatio;
    return scaleFactor > 0 && Number.isFinite(pixelRatio) && pixelRatio > 0
      ? pixelRatio / scaleFactor
      : 1;
  } catch {
    return 1;
  }
}

export async function resizeTickerWindow(rows: number): Promise<void> {
  if (!isDesktopRuntime()) return;
  try {
    const scale = await getCssPixelScale();
    await invoke('resize_ticker', { rows, scale });
  } catch (err) {
    throw new Error(formatIpcError(err));
  }
}

export async function startWindowDragging(): Promise<void> {
  if (!isDesktopRuntime()) return;
  try {
    await getCurrentWindow().startDragging();
  } catch {
    // Ignore dragging errors if window isn't draggable
  }
}

export async function minimizeMainWindow(): Promise<void> {
  if (!isDesktopRuntime()) return;
  try {
    await getCurrentWindow().minimize();
  } catch {
    // Ignore window minimize errors
  }
}

export async function toggleMaximizeMainWindow(): Promise<boolean> {
  if (!isDesktopRuntime()) return false;
  try {
    const win = getCurrentWindow();
    await win.toggleMaximize();
    return await win.isMaximized();
  } catch {
    return false;
  }
}

export async function isMainWindowMaximized(): Promise<boolean> {
  if (!isDesktopRuntime()) return false;
  try {
    return await getCurrentWindow().isMaximized();
  } catch {
    return false;
  }
}

export async function closeMainWindow(): Promise<void> {
  if (!isDesktopRuntime()) return;
  try {
    await getCurrentWindow().close();
  } catch {
    // Ignore window close errors
  }
}

export async function listenWindowResized(handler: () => void): Promise<UnlistenFn | null> {
  if (!isDesktopRuntime()) return null;
  try {
    return await getCurrentWindow().onResized(() => {
      handler();
    });
  } catch {
    return null;
  }
}

export async function showTickerContextMenu(): Promise<void> {
  if (!isDesktopRuntime()) return;
  try {
    await invoke('show_ticker_context_menu');
  } catch {
    // Ignore context menu failures
  }
}

export async function getUiPrefs(): Promise<UiPrefsPayload | null> {
  if (!isDesktopRuntime()) return null;
  return invoke<UiPrefsPayload>('get_ui_prefs');
}

export async function setUiPref(
  key: keyof UiPrefsPayload,
  value: boolean | string,
): Promise<UiPrefsPayload | null> {
  if (!isDesktopRuntime()) return null;
  return invoke<UiPrefsPayload>('set_ui_pref', { key, value });
}

export async function listenUiPrefs(
  handler: (payload: UiPrefsPayload) => void,
): Promise<UnlistenFn | null> {
  if (!isDesktopRuntime()) return null;
  try {
    return await listen<UiPrefsPayload>(PREFS_EVENT, (event) => {
      if (event.payload) handler(event.payload);
    });
  } catch {
    return null;
  }
}

export async function listenIndicatorRequests(
  handler: (request: IndicatorRequestPayload) => void,
): Promise<UnlistenFn | null> {
  if (!isDesktopRuntime()) return null;
  try {
    return await listen<IndicatorRequestPayload>(INDICATOR_REQUEST_EVENT, (event) => {
      if (event.payload?.request_id) handler(event.payload);
    });
  } catch {
    return null;
  }
}

export async function respondIndicatorRequest(ack: IndicatorAckPayload): Promise<void> {
  if (!isDesktopRuntime()) return;
  await invoke('indicator_request_result', { ack });
}

export async function listenOpenSettings(handler: () => void): Promise<UnlistenFn | null> {
  if (!isDesktopRuntime()) return null;
  try {
    return await getCurrentWindow().listen(OPEN_SETTINGS_EVENT, () => {
      handler();
    });
  } catch {
    return null;
  }
}

export async function listenFocusSymbol(handler: (symbol: string) => void): Promise<UnlistenFn | null> {
  if (!isDesktopRuntime()) return null;
  try {
    return await getCurrentWindow().listen<{ symbol?: string }>(FOCUS_SYMBOL_EVENT, (event) => {
      if (event.payload?.symbol) {
        handler(event.payload.symbol);
      }
    });
  } catch {
    return null;
  }
}

export async function listenState(
  onState: (event: StateEvent) => void,
  onCapacity: (rows: number) => void,
): Promise<UnlistenFn> {
  if (!isDesktopRuntime()) {
    throw new Error('未检测到 Tauri 桌面运行时，请通过桌面客户端启动 BTC Select');
  }
  const offState = await getCurrentWindow().listen<StateEvent>('btc-select:state', e => onState(e.payload));
  try {
    const offCapacity = await listen<number>('btc-select:capacity', e => onCapacity(e.payload));
    return () => {
      offState();
      offCapacity();
    };
  } catch (err) {
    offState();
    throw err;
  }
}
