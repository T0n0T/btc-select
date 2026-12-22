import { defineStore } from 'pinia';
import { computed, ref, watch } from 'vue';
import {
  getUiPrefs,
  isDesktopRuntime,
  listenUiPrefs,
  setUiPref,
  type UiPrefsPayload,
  type WindowRole,
} from '@/api/ipc';
import {
  clampMaPeriod,
  createDefaultMaLines,
  MA_COLOR_PALETTE,
  MAX_MA_LINES,
  parseMaType,
  pickNextMaColor,
  pickNextMaPeriod,
  type MaLineConfig,
  type MaType,
} from '@/utils/indicators';
import {
  loadStoredUiPrefs,
  parseColorScheme,
  parseSubIndicators,
  parseThemeMode,
  resolveTheme,
  saveStoredUiPrefs,
  systemPrefersDark,
  watchSystemTheme,
  type ColorScheme,
  type ResolvedTheme,
  type SubIndicator,
  type ThemeMode,
} from '@/utils/theme';

export const usePrefsStore = defineStore('prefs', () => {
  const initial = loadStoredUiPrefs();
  const themeMode = ref<ThemeMode>(initial.theme);
  const systemDark = ref<boolean>(systemPrefersDark());
  const colorScheme = ref<ColorScheme>(initial.colorScheme);
  const tickerTransparent = ref<boolean>(initial.transparent);
  const subIndicators = ref<SubIndicator[]>([...initial.subIndicators]);
  const maLines = ref<MaLineConfig[]>(initial.maLines);

  const resolvedTheme = computed<ResolvedTheme>(() =>
    resolveTheme(themeMode.value, systemDark.value),
  );

  let currentRole: WindowRole = 'main';
  let unlistenPrefs: (() => void) | null = null;
  let onVisibleCallback: ((visible: boolean) => void) | null = null;
  let initialized = false;

  function persistLocal() {
    saveStoredUiPrefs({
      theme: themeMode.value,
      colorScheme: colorScheme.value,
      transparent: tickerTransparent.value,
      subIndicators: subIndicators.value,
      maLines: maLines.value,
    });
  }

  function applyTickerClass() {
    if (typeof document === 'undefined' || currentRole !== 'ticker') return;
    document.body.classList.toggle('ticker-transparent', tickerTransparent.value);
  }

  watch(
    resolvedTheme,
    (theme) => {
      if (typeof document === 'undefined') return;
      document.documentElement.setAttribute('data-theme', theme);
      document.documentElement.style.colorScheme = theme;
    },
    { immediate: true },
  );

  watch(
    colorScheme,
    (scheme) => {
      if (typeof document === 'undefined') return;
      document.documentElement.setAttribute('data-color-scheme', scheme);
    },
    { immediate: true },
  );

  watch(tickerTransparent, () => {
    applyTickerClass();
  });

  watchSystemTheme((dark) => {
    if (themeMode.value === 'system') {
      systemDark.value = dark;
    }
  });

  function applyRemotePrefs(payload: Partial<UiPrefsPayload>) {
    if (payload.theme !== undefined) {
      themeMode.value = parseThemeMode(payload.theme);
    }
    if (payload.colorScheme !== undefined) {
      colorScheme.value = parseColorScheme(payload.colorScheme);
    }
    if (payload.transparent !== undefined) {
      tickerTransparent.value = Boolean(payload.transparent);
      applyTickerClass();
    }
    if (payload.visible !== undefined && onVisibleCallback) {
      onVisibleCallback(Boolean(payload.visible));
    }
    persistLocal();
    if (themeMode.value === 'system') {
      systemDark.value = systemPrefersDark();
    }
  }

  async function init(role: WindowRole, onVisible?: (visible: boolean) => void) {
    currentRole = role;
    if (onVisible) onVisibleCallback = onVisible;
    applyTickerClass();
    if (initialized || !isDesktopRuntime()) return;
    initialized = true;
    try {
      unlistenPrefs = await listenUiPrefs((payload) => {
        applyRemotePrefs(payload);
      });
      const remote = await getUiPrefs();
      if (remote) applyRemotePrefs(remote);
    } catch {
      // Ignore if backend is unavailable in preview mode
    }
  }

  function dispose() {
    unlistenPrefs?.();
    unlistenPrefs = null;
    initialized = false;
  }

  async function setThemeMode(mode: ThemeMode) {
    const next = parseThemeMode(mode);
    themeMode.value = next;
    persistLocal();
    if (isDesktopRuntime()) {
      const updated = await setUiPref('theme', next).catch(() => null);
      if (updated) applyRemotePrefs(updated);
    }
    if (next === 'system') {
      // Give WebView2 a tick after Rust calls window.set_theme(None)
      systemDark.value = systemPrefersDark();
      window.setTimeout(() => {
        if (themeMode.value === 'system') {
          systemDark.value = systemPrefersDark();
        }
      }, 60);
    }
  }

  async function setColorScheme(scheme: ColorScheme) {
    const next = parseColorScheme(scheme);
    colorScheme.value = next;
    persistLocal();
    if (isDesktopRuntime()) {
      const updated = await setUiPref('colorScheme', next).catch(() => null);
      if (updated) applyRemotePrefs(updated);
    }
  }

  async function setTickerTransparent(transparent: boolean) {
    const next = Boolean(transparent);
    tickerTransparent.value = next;
    persistLocal();
    applyTickerClass();
    if (isDesktopRuntime()) {
      const updated = await setUiPref('transparent', next).catch(() => null);
      if (updated) applyRemotePrefs(updated);
    }
  }

  function setSubIndicators(indicators: readonly SubIndicator[]) {
    subIndicators.value = parseSubIndicators(indicators);
    persistLocal();
  }

  function toggleSubIndicator(indicator: SubIndicator) {
    const next = subIndicators.value.includes(indicator)
      ? subIndicators.value.filter((item) => item !== indicator)
      : [...subIndicators.value, indicator];
    setSubIndicators(next);
  }

  function addMaLine(period?: number, type: MaType = 'MA'): boolean {
    if (maLines.value.length >= MAX_MA_LINES) return false;
    const nextPeriod = clampMaPeriod(period ?? pickNextMaPeriod(maLines.value), 20);
    const nextColor = pickNextMaColor(maLines.value);
    const id = `ma-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
    maLines.value = [
      ...maLines.value,
      {
        id,
        type: parseMaType(type),
        period: nextPeriod,
        color: nextColor,
        enabled: true,
      },
    ];
    persistLocal();
    return true;
  }

  function updateMaLine(
    id: string,
    patch: Partial<Pick<MaLineConfig, 'period' | 'type' | 'color' | 'enabled'>>,
  ) {
    let changed = false;
    maLines.value = maLines.value.map((line) => {
      if (line.id !== id) return line;
      changed = true;
      return {
        ...line,
        ...(patch.type !== undefined ? { type: parseMaType(patch.type) } : {}),
        ...(patch.period !== undefined ? { period: clampMaPeriod(patch.period, line.period) } : {}),
        ...(patch.color !== undefined ? { color: patch.color } : {}),
        ...(patch.enabled !== undefined ? { enabled: Boolean(patch.enabled) } : {}),
      };
    });
    if (changed) persistLocal();
  }

  function cycleMaColor(id: string) {
    const line = maLines.value.find((item) => item.id === id);
    if (!line) return;
    const idx = MA_COLOR_PALETTE.findIndex(
      (c) => c.toLowerCase() === line.color.toLowerCase(),
    );
    const nextColor = MA_COLOR_PALETTE[(idx + 1) % MA_COLOR_PALETTE.length];
    updateMaLine(id, { color: nextColor });
  }

  function removeMaLine(id: string) {
    const next = maLines.value.filter((line) => line.id !== id);
    if (next.length === maLines.value.length) return;
    maLines.value = next;
    persistLocal();
  }

  function resetMaLines() {
    maLines.value = createDefaultMaLines();
    persistLocal();
  }

  return {
    themeMode,
    resolvedTheme,
    colorScheme,
    tickerTransparent,
    subIndicators,
    maLines,
    init,
    dispose,
    applyRemotePrefs,
    setThemeMode,
    setColorScheme,
    setTickerTransparent,
    setSubIndicators,
    toggleSubIndicator,
    addMaLine,
    updateMaLine,
    cycleMaColor,
    removeMaLine,
    resetMaLines,
  };
});
