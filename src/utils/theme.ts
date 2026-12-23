import { createDefaultMaLines, parseMaLines, type MaLineConfig } from './indicators';
import {
  DEFAULT_SUB_INDICATORS,
  parseSubIndicators,
  type SubIndicator,
} from './subIndicators';

export {
  ALL_SUB_INDICATORS,
  DEFAULT_SUB_INDICATORS,
  parseSubIndicator,
  parseSubIndicators,
  type SubIndicator,
} from './subIndicators';

export type ThemeMode = 'system' | 'dark' | 'light';
export type ResolvedTheme = 'dark' | 'light';
export type ColorScheme = 'us' | 'cn';

export interface StoredUiPrefs {
  theme: ThemeMode;
  colorScheme: ColorScheme;
  transparent: boolean;
  subIndicators: SubIndicator[];
  maLines: MaLineConfig[];
}

export const UI_PREFS_STORAGE_KEY = 'btc-select:ui-prefs:v2';
export const LEGACY_UI_PREFS_STORAGE_KEY = 'btc-select:ui-prefs:v1';
export const DARK_SCHEME_QUERY = '(prefers-color-scheme: dark)';

export function parseThemeMode(raw: unknown): ThemeMode {
  if (raw === 'dark' || raw === 'light' || raw === 'system') return raw;
  return 'system';
}

export function parseColorScheme(raw: unknown): ColorScheme {
  return raw === 'cn' ? 'cn' : 'us';
}

export function systemPrefersDark(): boolean {
  if (typeof window === 'undefined') return true;
  return window.matchMedia?.(DARK_SCHEME_QUERY)?.matches ?? true;
}

export function resolveTheme(mode: ThemeMode, systemDark: boolean): ResolvedTheme {
  if (mode !== 'system') return mode;
  return systemDark ? 'dark' : 'light';
}

export function watchSystemTheme(onChange: (dark: boolean) => void): () => void {
  if (typeof window === 'undefined') return () => {};
  const mql = window.matchMedia?.(DARK_SCHEME_QUERY);
  if (!mql) return () => {};
  const handler = (event: MediaQueryListEvent) => onChange(event.matches);
  mql.addEventListener('change', handler);
  return () => mql.removeEventListener('change', handler);
}

export function loadStoredUiPrefs(): StoredUiPrefs {
  const defaults: StoredUiPrefs = {
    theme: 'system',
    colorScheme: 'us',
    transparent: false,
    subIndicators: [...DEFAULT_SUB_INDICATORS],
    maLines: createDefaultMaLines(),
  };
  if (typeof localStorage === 'undefined') return defaults;
  try {
    const raw =
      localStorage.getItem(UI_PREFS_STORAGE_KEY) ??
      localStorage.getItem(LEGACY_UI_PREFS_STORAGE_KEY);
    if (!raw) return defaults;
    const parsed = JSON.parse(raw) as Partial<StoredUiPrefs> & {
      subIndicator?: unknown;
    };
    return {
      theme: parseThemeMode(parsed.theme),
      colorScheme: parseColorScheme(parsed.colorScheme),
      transparent: Boolean(parsed.transparent),
      subIndicators: parseSubIndicators(
        parsed.subIndicators !== undefined ? parsed.subIndicators : parsed.subIndicator,
      ),
      maLines: parseMaLines(parsed.maLines),
    };
  } catch {
    return defaults;
  }
}

export function saveStoredUiPrefs(prefs: StoredUiPrefs): void {
  if (typeof localStorage === 'undefined') return;
  try {
    localStorage.setItem(UI_PREFS_STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // Ignore storage errors
  }
}

export function applyInitialDocumentAttrs(isTicker: boolean): void {
  if (typeof document === 'undefined') return;
  const stored = loadStoredUiPrefs();
  const resolved = resolveTheme(stored.theme, systemPrefersDark());
  const root = document.documentElement;
  root.setAttribute('data-theme', resolved);
  root.setAttribute('data-color-scheme', stored.colorScheme);
  root.style.colorScheme = resolved;
  if (isTicker) {
    root.classList.add('is-ticker');
    document.body.classList.add('is-ticker');
    document.body.classList.toggle('ticker-transparent', stored.transparent);
  }
}

export interface ChartPalette {
  background: string;
  text: string;
  grid: string;
  border: string;
  crosshairLabelBg: string;
  crosshairLine: string;
  paneSeparator: string;
  paneSeparatorHover: string;
  rise: string;
  fall: string;
  riseVol: string;
  fallVol: string;
  riseHist: string;
  fallHist: string;
  macdDif: string;
  macdDea: string;
  kdjK: string;
  kdjD: string;
  kdjJ: string;
}

export function getChartPalette(theme: ResolvedTheme, scheme: ColorScheme): ChartPalette {
  const isDark = theme === 'dark';
  const green = isDark ? '#2ebd85' : '#0f9d68';
  const red = isDark ? '#f6465d' : '#d1242f';
  const greenVol = isDark ? 'rgba(46, 189, 133, 0.48)' : 'rgba(15, 157, 104, 0.42)';
  const redVol = isDark ? 'rgba(246, 70, 93, 0.48)' : 'rgba(209, 36, 47, 0.42)';
  const greenHist = isDark ? 'rgba(46, 189, 133, 0.72)' : 'rgba(15, 157, 104, 0.65)';
  const redHist = isDark ? 'rgba(246, 70, 93, 0.72)' : 'rgba(209, 36, 47, 0.65)';

  const rise = scheme === 'cn' ? red : green;
  const fall = scheme === 'cn' ? green : red;
  const riseVol = scheme === 'cn' ? redVol : greenVol;
  const fallVol = scheme === 'cn' ? greenVol : redVol;
  const riseHist = scheme === 'cn' ? redHist : greenHist;
  const fallHist = scheme === 'cn' ? greenHist : redHist;

  if (isDark) {
    return {
      background: '#0a0a0c',
      text: '#8e8e93',
      grid: 'rgba(255, 255, 255, 0.045)',
      border: '#222226',
      crosshairLabelBg: '#27272c',
      crosshairLine: 'rgba(255, 255, 255, 0.25)',
      paneSeparator: '#222226',
      paneSeparatorHover: 'rgba(245, 184, 65, 0.35)',
      rise,
      fall,
      riseVol,
      fallVol,
      riseHist,
      fallHist,
      macdDif: '#f5b841',
      macdDea: '#58a6ff',
      kdjK: '#f5b841',
      kdjD: '#58a6ff',
      kdjJ: '#d946ef',
    };
  }

  return {
    background: '#ffffff',
    text: '#6b7280',
    grid: 'rgba(0, 0, 0, 0.05)',
    border: '#e5e7eb',
    crosshairLabelBg: '#1f2937',
    crosshairLine: 'rgba(17, 24, 39, 0.25)',
    paneSeparator: '#e5e7eb',
    paneSeparatorHover: 'rgba(184, 113, 5, 0.35)',
    rise,
    fall,
    riseVol,
    fallVol,
    riseHist,
    fallHist,
    macdDif: '#d97706',
    macdDea: '#0969da',
    kdjK: '#d97706',
    kdjD: '#0969da',
    kdjJ: '#a21caf',
  };
}
