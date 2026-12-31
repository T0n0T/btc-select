import type { IChartApi, ISeriesApi } from 'lightweight-charts';
import { computed, ref, watch } from 'vue';
import { isDesktopRuntime, pickIndicatorFile } from '@/api/ipc';
import { ImportedIndicatorLayer } from '@/charts/importedIndicatorLayer';
import { useImportedIndicatorsStore } from '@/stores/importedIndicators';
import type { Candle } from '@/types/ipc';
import {
  MAX_IMPORTED_INDICATOR_BYTES,
  type ImportedIndicatorRecord,
  type IndicatorSemanticColors,
} from '@/utils/importedIndicators';

function importedErrorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function useKlineImportedIndicators(
  getCandles: () => readonly Candle[],
  getSemanticColors?: () => IndicatorSemanticColors,
) {
  const importedIndicators = useImportedIndicatorsStore();
  importedIndicators.init();

  const formulaPopoverOpen = ref(false);
  const formulaPicking = ref(false);
  const formulaImportError = ref('');
  const formulaRuntimeError = ref('');
  const activeImportedRecord = computed(() => importedIndicators.activeRecord);

  let importedLayer: ImportedIndicatorLayer | null = null;
  let importedLayerReady = false;

  function currentOakBars() {
    return getCandles().map((bar) => ({
      time: bar.time,
      open: bar.open,
      high: bar.high,
      low: bar.low,
      close: bar.close,
      volume: bar.volume,
    }));
  }

  function applyActiveImportedRecord(record: ImportedIndicatorRecord | null) {
    importedLayerReady = false;
    if (!importedLayer) return;
    formulaRuntimeError.value = importedLayer.setIndicator(record) ?? '';
    importedLayerReady = formulaRuntimeError.value === '';
  }

  function renderImportedIndicator() {
    if (!importedLayer || !importedLayerReady) return;
    formulaRuntimeError.value = importedLayer.render() ?? '';
  }

  function resetImportedRenderer() {
    importedLayer?.resetRenderer();
  }

  function bindLayer(chart: IChartApi, mainSeries: ISeriesApi<'Candlestick'>) {
    importedLayer = new ImportedIndicatorLayer(chart, mainSeries, currentOakBars, {
      getSemanticColors,
    });
    applyActiveImportedRecord(activeImportedRecord.value);
  }

  function disposeLayer() {
    importedLayer?.dispose();
    importedLayer = null;
    importedLayerReady = false;
  }

  function clearFormulaImportError() {
    formulaImportError.value = '';
  }

  async function pickFormulaFile() {
    formulaImportError.value = '';
    if (!isDesktopRuntime() || formulaPicking.value) return;
    formulaPicking.value = true;
    try {
      const picked = await pickIndicatorFile();
      if (!picked) return;
      importedIndicators.importFile(picked.file_name, picked.content);
      formulaPopoverOpen.value = false;
    } catch (error) {
      formulaImportError.value = importedErrorText(error);
      formulaPopoverOpen.value = true;
    } finally {
      formulaPicking.value = false;
    }
  }

  async function handleFormulaFileChange(event: Event) {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (!file) return;

    formulaImportError.value = '';
    try {
      if (file.size > MAX_IMPORTED_INDICATOR_BYTES) {
        throw new Error(
          `指标文件超过 ${Math.round(MAX_IMPORTED_INDICATOR_BYTES / 1024)} KB 上限`,
        );
      }
      importedIndicators.importFile(file.name, await file.text());
      formulaPopoverOpen.value = false;
    } catch (error) {
      formulaImportError.value = importedErrorText(error);
      formulaPopoverOpen.value = true;
    }
  }

  function activateImportedIndicator(id: string) {
    formulaImportError.value = '';
    importedIndicators.setActive(id);
    formulaPopoverOpen.value = false;
  }

  function deactivateImportedIndicator() {
    formulaImportError.value = '';
    importedIndicators.setActive(null);
    formulaPopoverOpen.value = false;
  }

  function removeImportedIndicator(id: string) {
    const wasActive = importedIndicators.activeId === id;
    importedIndicators.remove(id);
    formulaImportError.value = '';
    if (wasActive) {
      formulaRuntimeError.value = '';
    }
  }

  watch(
    activeImportedRecord,
    (record) => {
      applyActiveImportedRecord(record);
      renderImportedIndicator();
    },
    { immediate: true },
  );

  return {
    activeImportedRecord,
    formulaPopoverOpen,
    formulaPicking,
    formulaImportError,
    formulaRuntimeError,
    bindLayer,
    disposeLayer,
    renderImportedIndicator,
    resetImportedRenderer,
    clearFormulaImportError,
    pickFormulaFile,
    handleFormulaFileChange,
    activateImportedIndicator,
    deactivateImportedIndicator,
    removeImportedIndicator,
  };
}
