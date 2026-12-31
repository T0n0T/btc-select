import type { IChartApi, ISeriesApi, SeriesType, Time } from 'lightweight-charts';
import type { Bar } from 'oakscriptjs';
import type { IndicatorDefinition } from 'oakscriptjs/script';
import {
  IndicatorRenderer,
  type RenderableIndicator,
} from 'lightweight-charts-indicators/render';
import {
  buildImportedIndicatorDefinition,
  specUsesSemanticColors,
  type ImportedIndicatorRecord,
  type IndicatorSemanticColors,
} from '../utils/importedIndicators';

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function semanticKey(colors: IndicatorSemanticColors | undefined): string {
  return colors ? `${colors.up}|${colors.down}` : '';
}

export interface ImportedIndicatorLayerOptions {
  /** Read current host up/down colors so `"up"` / `"down"` tokens track theme and color scheme. */
  getSemanticColors?: () => IndicatorSemanticColors;
}

/**
 * Adapter between an imported JSON indicator and lightweight-charts.
 *
 * The JSON contract and the formula runtime know nothing about chart instances. This layer
 * owns the renderer, converts candles to old-first oakscript bars, and keeps all drawn
 * series/bar colours attached to one indicator instance.
 */
export class ImportedIndicatorLayer {
  private renderer: IndicatorRenderer | null = null;
  private activeRecord: ImportedIndicatorRecord | null = null;
  private definition: IndicatorDefinition | null = null;
  private entry: RenderableIndicator | null = null;
  private usesSemanticColors = false;
  private lastSemanticKey = '';
  private readonly getSemanticColors: () => IndicatorSemanticColors | undefined;

  constructor(
    private readonly chart: IChartApi,
    private readonly mainSeries: ISeriesApi<'Candlestick'>,
    private readonly getBars: () => Bar[],
    options: ImportedIndicatorLayerOptions = {},
  ) {
    this.getSemanticColors = options.getSemanticColors ?? (() => undefined);
  }

  /** Replace the active main-chart formula. Does not draw until render() is called. */
  setIndicator(record: ImportedIndicatorRecord | null): string | null {
    this.clearRenderer();
    this.activeRecord = record;
    this.definition = null;
    this.entry = null;
    this.usesSemanticColors = false;
    this.lastSemanticKey = '';
    if (!record) return null;

    return this.compileRecord(record, this.getSemanticColors());
  }

  private compileRecord(
    record: ImportedIndicatorRecord,
    semanticColors?: IndicatorSemanticColors,
  ): string | null {
    try {
      const definition = buildImportedIndicatorDefinition(record.spec, semanticColors);
      if (!definition.metadata.overlay) {
        return '当前仅支持主图指标：JSON 的 pane 需要设为 "price"，或输出主图价格类序列';
      }
      this.definition = definition;
      this.usesSemanticColors = specUsesSemanticColors(record.spec);
      this.lastSemanticKey = semanticKey(semanticColors);
      this.entry = {
        overlay: true,
        plotConfig: definition.plotConfig,
        hlineConfig: definition.hlineConfig,
        fillConfig: definition.fillConfig,
        arrowConfig: definition.arrowConfig,
      };
      return null;
    } catch (error) {
      return `指标定义无效：${errorMessage(error)}`;
    }
  }

  /** Recalculate on the current loaded bars and draw. Safe to call on every live tick. */
  render(): string | null {
    if (!this.definition || !this.entry) return null;
    const bars = this.getBars();
    if (bars.length === 0) return null;

    try {
      const semanticColors = this.getSemanticColors();
      const nextSemanticKey = semanticKey(semanticColors);
      // Rebuild definition/entry when theme or colorScheme changes on a semantic-color indicator,
      // because static plot/hline colors are baked into plotConfig/hlineConfig during declaration.
      if (this.usesSemanticColors && nextSemanticKey !== this.lastSemanticKey && this.activeRecord) {
        this.clearRenderer();
        const err = this.compileRecord(this.activeRecord, semanticColors);
        if (err) return err;
      }

      const inputs = this.definition.defaultInputs;
      const result = this.definition.calculate(bars, inputs);
      if (!this.renderer) {
        this.renderer = new IndicatorRenderer(this.chart, {
          paneIndex: 0,
          mainSeries: this.mainSeries as unknown as ISeriesApi<SeriesType, Time>,
        });
      }
      this.renderer.render(this.entry, result, bars, {
        inputs,
        reuseSeries: true,
      });
      return null;
    } catch (error) {
      this.clearRenderer();
      return `公式运行失败：${errorMessage(error)}`;
    }
  }

  /** Drop chart objects but keep the indicator definition; useful when replacing the bar data. */
  resetRenderer(): void {
    this.clearRenderer();
  }

  dispose(): void {
    this.clearRenderer();
    this.activeRecord = null;
    this.definition = null;
    this.entry = null;
    this.usesSemanticColors = false;
    this.lastSemanticKey = '';
  }

  private clearRenderer(): void {
    if (this.renderer) {
      this.renderer.clear();
      this.renderer = null;
    }
  }
}
