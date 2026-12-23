export type SubIndicator = 'VOL' | 'MACD' | 'KDJ';
export const ALL_SUB_INDICATORS: readonly SubIndicator[] = ['VOL', 'MACD', 'KDJ'];
export const DEFAULT_SUB_INDICATORS: readonly SubIndicator[] = ['VOL', 'MACD'];

export function parseSubIndicator(raw: unknown): SubIndicator {
  return raw === 'MACD' || raw === 'KDJ' ? raw : 'VOL';
}

/**
 * Accept either the new multi-indicator list or the legacy single `VOL` / `MACD`
 * value. Missing or invalid values keep the defaults; an explicit empty list stays
 * empty so a user can hide every sub pane.
 */
export function parseSubIndicators(raw: unknown): SubIndicator[] {
  if (Array.isArray(raw)) {
    return ALL_SUB_INDICATORS.filter((indicator) => raw.includes(indicator));
  }
  if (raw === 'VOL' || raw === 'MACD' || raw === 'KDJ') {
    return [raw];
  }
  return [...DEFAULT_SUB_INDICATORS];
}
