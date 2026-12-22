import { invoke, isTauri } from '@tauri-apps/api/core';
import { emitTo, listen, type UnlistenFn } from '@tauri-apps/api/event';
import { getCurrentWindow } from '@tauri-apps/api/window';
import type { IpcMethod, IpcRequestMap, ModelImportResult, StateEvent } from '@/types/ipc';

export const MAX_MODEL_UPLOAD_BYTES = 64 * 1024 * 1024;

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

export async function importModelFile(
  file: File,
  overwrite = false,
): Promise<ModelImportResult> {
  if (!isDesktopRuntime()) {
    throw new Error('未检测到 Tauri 桌面运行时，请通过桌面客户端启动 BTC Select');
  }
  if (file.size <= 0) {
    throw new Error('模型包文件为空');
  }
  if (file.size > MAX_MODEL_UPLOAD_BYTES) {
    throw new Error('模型包文件超过 64 MB 限制');
  }
  const bytes = new Uint8Array(await file.arrayBuffer());
  try {
    return await invoke<ModelImportResult>('import_model_file', bytes, {
      headers: { 'x-btc-overwrite': overwrite ? 'true' : 'false' },
    });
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

export async function resizeTickerWindow(rows: number): Promise<void> {
  if (!isDesktopRuntime()) return;
  try {
    await invoke('resize_ticker', { rows });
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
