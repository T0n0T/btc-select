import type { Bar } from 'oakscriptjs';
import {
  checkIndicatorJson,
  defineIndicatorFromJson,
  type IndicatorDefinition,
  type IndicatorJson,
} from 'oakscriptjs/script';

export const IMPORTED_INDICATORS_STORAGE_KEY = 'btc-select:imported-indicators:v1';
export const MAX_IMPORTED_INDICATOR_BYTES = 128 * 1024;
export const MAX_IMPORTED_INDICATORS = 16;

export interface ImportedIndicatorRecord {
  id: string;
  title: string;
  fileName: string;
  spec: IndicatorJson;
  importedAt: number;
}

export interface ImportedIndicatorState {
  records: ImportedIndicatorRecord[];
  activeId: string | null;
}

export interface IndicatorSemanticColors {
  up: string;
  down: string;
}

/** Fallback when no host palette is supplied (e.g. CLI validation): btc-select default `us` dark scheme. */
const DEFAULT_SEMANTIC_COLORS: IndicatorSemanticColors = {
  up: '#2ebd85',
  down: '#f6465d',
};

export interface ParsedImportedIndicator {
  id: string;
  title: string;
  spec: IndicatorJson;
  definition: IndicatorDefinition;
  usesSemanticColors: boolean;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isSemanticColorToken(value: unknown): value is 'up' | 'down' {
  if (typeof value !== 'string') return false;
  const lower = value.trim().toLowerCase();
  return lower === 'up' || lower === 'down';
}

function resolveColorValue(value: unknown, semanticColors: IndicatorSemanticColors): unknown {
  if (typeof value !== 'string') return value;
  const lower = value.trim().toLowerCase();
  if (lower === 'up') return semanticColors.up;
  if (lower === 'down') return semanticColors.down;
  return value;
}

export function specUsesSemanticColors(spec: IndicatorJson): boolean {
  if (isPlainObject(spec.inputs)) {
    for (const input of Object.values(spec.inputs)) {
      if (isPlainObject(input) && input.type === 'color' && isSemanticColorToken(input.default)) {
        return true;
      }
    }
  }
  if (Array.isArray(spec.plots)) {
    for (const plot of spec.plots) {
      if (!isPlainObject(plot)) continue;
      if (isSemanticColorToken(plot.color)) return true;
      if (
        isPlainObject(plot.colorWhen) &&
        (isSemanticColorToken(plot.colorWhen.color) || isSemanticColorToken(plot.colorWhen.else))
      ) {
        return true;
      }
    }
  }
  for (const key of ['levels', 'fills', 'signals', 'background', 'barColors'] as const) {
    const list = spec[key];
    if (!Array.isArray(list)) continue;
    for (const item of list) {
      if (isPlainObject(item) && isSemanticColorToken(item.color)) return true;
    }
  }
  return false;
}

/**
 * Returns a cloned spec with `"up"` / `"down"` tokens resolved to concrete host palette colors
 * so `oakscriptjs` validates and renders them without altering the stored/exported spec.
 */
export function resolveIndicatorSpecColors(
  spec: IndicatorJson,
  semanticColors: IndicatorSemanticColors = DEFAULT_SEMANTIC_COLORS,
): IndicatorJson {
  if (!isPlainObject(spec)) return spec;
  const next: Record<string, unknown> = { ...spec };

  if (isPlainObject(spec.inputs)) {
    const inputs: Record<string, unknown> = {};
    for (const [id, rawInput] of Object.entries(spec.inputs)) {
      if (isPlainObject(rawInput) && rawInput.type === 'color') {
        inputs[id] = { ...rawInput, default: resolveColorValue(rawInput.default, semanticColors) };
      } else {
        inputs[id] = rawInput;
      }
    }
    next.inputs = inputs;
  }

  if (Array.isArray(spec.plots)) {
    next.plots = spec.plots.map((plot) => {
      if (!isPlainObject(plot)) return plot;
      const cloned: Record<string, unknown> = { ...plot };
      if (plot.color !== undefined) cloned.color = resolveColorValue(plot.color, semanticColors);
      if (isPlainObject(plot.colorWhen)) {
        cloned.colorWhen = {
          ...plot.colorWhen,
          color: resolveColorValue(plot.colorWhen.color, semanticColors),
          ...(plot.colorWhen.else !== undefined
            ? { else: resolveColorValue(plot.colorWhen.else, semanticColors) }
            : {}),
        };
      }
      return cloned;
    });
  }

  for (const key of ['levels', 'fills', 'signals', 'background', 'barColors'] as const) {
    const list = spec[key];
    if (!Array.isArray(list)) continue;
    next[key] = list.map((item) => {
      if (!isPlainObject(item) || item.color === undefined) return item;
      return { ...item, color: resolveColorValue(item.color, semanticColors) };
    });
  }

  return next as unknown as IndicatorJson;
}

function stableStringHash(value: string): string {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(36);
}

/** The registry id is stable for a title, so importing a newer revision replaces the old one. */
export function importedIndicatorId(title: string): string {
  return `btc-imported-${stableStringHash(title.trim().toLowerCase())}`;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/**
 * The JSON language is the public contract. Keep creation in one place so validation and
 * the renderer always use the same strict interpreter and the same declaration pass.
 */
export function buildImportedIndicatorDefinition(
  spec: IndicatorJson,
  semanticColors?: IndicatorSemanticColors,
): IndicatorDefinition {
  const resolved = resolveIndicatorSpecColors(spec, semanticColors ?? DEFAULT_SEMANTIC_COLORS);
  return defineIndicatorFromJson(resolved, {
    strict: true,
    onWarning: () => {},
  });
}

function createValidationBars(): Bar[] {
  const bars: Bar[] = [];
  for (let index = 0; index < 320; index += 1) {
    const close = 100 + Math.sin(index / 7) * 3 + Math.cos(index / 17) * 1.5 + index * 0.035;
    const previousClose = bars[index - 1]?.close ?? close - 0.2;
    const open = previousClose;
    const spread = 0.6 + Math.abs(Math.sin(index / 3)) * 0.4;
    bars.push({
      time: 1_700_000_000 + index * 900,
      open,
      high: Math.max(open, close) + spread,
      low: Math.min(open, close) - spread,
      close,
      volume: 1_000 + (index % 7) * 250 + (index % 11 === 0 ? 4_000 : 0),
    });
  }
  return bars;
}

/** Reject oversized indicator files before parsing or reading large blobs into memory. */
export function assertIndicatorByteLength(bytes: number): void {
  if (bytes > MAX_IMPORTED_INDICATOR_BYTES) {
    throw new Error(`指标文件超过 ${Math.round(MAX_IMPORTED_INDICATOR_BYTES / 1024)} KB 上限`);
  }
}

/**
 * Parse and exercise one JSON indicator. Formula errors can surface only when a script is
 * evaluated, so validation runs it once against deterministic synthetic bars as well.
 * This first version accepts main-chart overlays only.
 */
export function parseImportedIndicatorText(text: string): ParsedImportedIndicator {
  assertIndicatorByteLength(new TextEncoder().encode(text).byteLength);

  let raw: unknown;
  try {
    raw = JSON.parse(text.replace(/^\uFEFF/, ''));
  } catch (error) {
    throw new Error(`JSON 格式错误：${errorMessage(error)}`);
  }
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error('指标文件顶层必须是 JSON 对象');
  }

  const rawSpec = raw as IndicatorJson;
  const issues = checkIndicatorJson(resolveIndicatorSpecColors(rawSpec, DEFAULT_SEMANTIC_COLORS));
  if (issues.length > 0) {
    throw new Error(`指标文件格式错误：\n${issues.join('\n')}`);
  }

  let definition: IndicatorDefinition;
  let overlay: boolean;
  try {
    definition = buildImportedIndicatorDefinition(rawSpec, DEFAULT_SEMANTIC_COLORS);
    overlay = definition.metadata.overlay;
  } catch (error) {
    throw new Error(`指标定义无效：${errorMessage(error)}`);
  }
  if (!overlay) {
    throw new Error('当前仅支持主图指标，请将 JSON 的 pane 设为 "price"（或输出主图价格类序列并让 overlay 为 true）');
  }

  try {
    definition.calculate(createValidationBars(), definition.defaultInputs);
  } catch (error) {
    throw new Error(`公式无法计算：${errorMessage(error)}`);
  }

  const title = String(rawSpec.title).trim();
  return {
    id: importedIndicatorId(title),
    title,
    spec: rawSpec,
    definition,
    usesSemanticColors: specUsesSemanticColors(rawSpec),
  };
}

export type ImportedIndicatorLookupErrorCode = 'invalid_request' | 'not_found' | 'conflict';

export class ImportedIndicatorLookupError extends Error {
  readonly code: ImportedIndicatorLookupErrorCode;

  constructor(code: ImportedIndicatorLookupErrorCode, message: string) {
    super(message);
    this.name = 'ImportedIndicatorLookupError';
    this.code = code;
  }
}

/**
 * Resolve a CLI selector against the user's saved indicators. IDs take priority over
 * titles, and both are matched case-insensitively to make copied values convenient.
 */
export function resolveImportedIndicatorRecord(
  records: readonly ImportedIndicatorRecord[],
  selector: string,
): ImportedIndicatorRecord {
  const trimmed = selector.trim();
  if (!trimmed) {
    throw new ImportedIndicatorLookupError('invalid_request', '缺少指标 ID 或标题');
  }
  const normalized = trimmed.toLowerCase();
  const byId = records.find((record) => record.id.toLowerCase() === normalized);
  if (byId) return byId;

  const byTitle = records.filter((record) => record.title.trim().toLowerCase() === normalized);
  if (byTitle.length === 1) return byTitle[0];
  if (byTitle.length > 1) {
    throw new ImportedIndicatorLookupError(
      'conflict',
      `存在多个同名指标：${trimmed}，请使用指标 ID`,
    );
  }
  throw new ImportedIndicatorLookupError('not_found', `未找到指标：${trimmed}`);
}

export function exportImportedIndicatorText(record: ImportedIndicatorRecord): string {
  const pretty = `${JSON.stringify(record.spec, null, 2)}\n`;
  if (new TextEncoder().encode(pretty).byteLength <= MAX_IMPORTED_INDICATOR_BYTES) {
    return pretty;
  }
  return `${JSON.stringify(record.spec)}\n`;
}

function isImportedIndicatorRecord(value: unknown): value is ImportedIndicatorRecord {
  if (!value || typeof value !== 'object') return false;
  const candidate = value as Partial<ImportedIndicatorRecord>;
  return (
    typeof candidate.id === 'string' &&
    candidate.id.length > 0 &&
    typeof candidate.title === 'string' &&
    candidate.title.trim().length > 0 &&
    typeof candidate.fileName === 'string' &&
    typeof candidate.importedAt === 'number' &&
    Number.isFinite(candidate.importedAt) &&
    Boolean(candidate.spec) &&
    typeof candidate.spec === 'object' &&
    !Array.isArray(candidate.spec)
  );
}

export function readImportedIndicatorState(raw: string | null): ImportedIndicatorState {
  const empty: ImportedIndicatorState = { records: [], activeId: null };
  if (!raw) return empty;
  try {
    const parsed = JSON.parse(raw) as { records?: unknown; activeId?: unknown };
    if (!parsed || typeof parsed !== 'object') return empty;
    const records = Array.isArray(parsed.records)
      ? parsed.records.filter(isImportedIndicatorRecord).slice(0, MAX_IMPORTED_INDICATORS)
      : [];
    const activeId =
      typeof parsed.activeId === 'string' && records.some((record) => record.id === parsed.activeId)
        ? parsed.activeId
        : null;
    return { records, activeId };
  } catch {
    return empty;
  }
}
