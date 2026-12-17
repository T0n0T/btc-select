import { invoke, isTauri } from '@tauri-apps/api/core';
import { emitTo, listen, type UnlistenFn } from '@tauri-apps/api/event';
import { getCurrentWindow } from '@tauri-apps/api/window';
import type { IpcMethod, IpcRequestMap, StateEvent } from '@/types/ipc';

export type WindowRole = 'main' | 'ticker';

const FOCUS_SYMBOL_EVENT = 'btc-select:focus-symbol';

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
