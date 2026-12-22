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

export interface ParsedImportedIndicator {
  id: string;
  title: string;
  spec: IndicatorJson;
  definition: IndicatorDefinition;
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
export function buildImportedIndicatorDefinition(spec: IndicatorJson): IndicatorDefinition {
  return defineIndicatorFromJson(spec, {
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

/**
 * Parse and exercise one JSON indicator. Formula errors can surface only when a script is
 * evaluated, so validation runs it once against deterministic synthetic bars as well.
 * This first version accepts main-chart overlays only.
 */
export function parseImportedIndicatorText(text: string): ParsedImportedIndicator {
  const bytes = new TextEncoder().encode(text).byteLength;
  if (bytes > MAX_IMPORTED_INDICATOR_BYTES) {
    throw new Error(`指标文件超过 ${Math.round(MAX_IMPORTED_INDICATOR_BYTES / 1024)} KB 上限`);
  }

  let raw: unknown;
  try {
    raw = JSON.parse(text.replace(/^\uFEFF/, ''));
  } catch (error) {
    throw new Error(`JSON 格式错误：${errorMessage(error)}`);
  }
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error('指标文件顶层必须是 JSON 对象');
  }

  const issues = checkIndicatorJson(raw);
  if (issues.length > 0) {
    throw new Error(`指标文件格式错误：\n${issues.join('\n')}`);
  }

  let definition: IndicatorDefinition;
  let overlay: boolean;
  try {
    definition = buildImportedIndicatorDefinition(raw as IndicatorJson);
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

  const spec = raw as IndicatorJson;
  const title = String(spec.title).trim();
  return {
    id: importedIndicatorId(title),
    title,
    spec,
    definition,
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
