import { defineStore } from 'pinia';
import { computed, ref, shallowRef } from 'vue';
import {
  IMPORTED_INDICATORS_STORAGE_KEY,
  MAX_IMPORTED_INDICATORS,
  parseImportedIndicatorText,
  readImportedIndicatorState,
  type ImportedIndicatorRecord,
} from '@/utils/importedIndicators';

export interface ImportFileResult {
  record: ImportedIndicatorRecord;
  replaced: boolean;
}

export interface ImportFileOptions {
  activate?: boolean;
}

export const useImportedIndicatorsStore = defineStore('importedIndicators', () => {
  const records = shallowRef<ImportedIndicatorRecord[]>([]);
  const activeId = ref<string | null>(null);
  let initialized = false;

  const activeRecord = computed(
    () => records.value.find((record) => record.id === activeId.value) ?? null,
  );

  function persist() {
    try {
      localStorage.setItem(
        IMPORTED_INDICATORS_STORAGE_KEY,
        JSON.stringify({ records: records.value, activeId: activeId.value }),
      );
    } catch {
      // The in-memory indicators keep working when storage is unavailable.
    }
  }

  function init() {
    if (initialized) return;
    initialized = true;
    try {
      const state = readImportedIndicatorState(
        localStorage.getItem(IMPORTED_INDICATORS_STORAGE_KEY),
      );
      records.value = state.records;
      activeId.value = state.activeId;
    } catch {
      records.value = [];
      activeId.value = null;
    }
  }

  function importFile(
    fileName: string,
    text: string,
    options: ImportFileOptions = {},
  ): ImportFileResult {
    const parsed = parseImportedIndicatorText(text);
    const existingIndex = records.value.findIndex((record) => record.id === parsed.id);
    if (existingIndex < 0 && records.value.length >= MAX_IMPORTED_INDICATORS) {
      throw new Error(`最多保存 ${MAX_IMPORTED_INDICATORS} 个导入指标，请先删除不用的指标`);
    }

    const record: ImportedIndicatorRecord = {
      id: parsed.id,
      title: parsed.title,
      fileName: fileName.slice(0, 160),
      spec: parsed.spec,
      importedAt: Date.now(),
    };
    const next = [...records.value];
    if (existingIndex >= 0) {
      next[existingIndex] = record;
    } else {
      next.unshift(record);
    }
    records.value = next;
    if (options.activate !== false) {
      activeId.value = record.id;
    }
    persist();
    return { record, replaced: existingIndex >= 0 };
  }

  function setActive(id: string | null) {
    if (id !== null && !records.value.some((record) => record.id === id)) return;
    activeId.value = id;
    persist();
  }

  function remove(id: string) {
    const next = records.value.filter((record) => record.id !== id);
    if (next.length === records.value.length) return;
    records.value = next;
    if (activeId.value === id) {
      activeId.value = null;
    }
    persist();
  }

  return {
    records,
    activeId,
    activeRecord,
    init,
    importFile,
    setActive,
    remove,
  };
});
