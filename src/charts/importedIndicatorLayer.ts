import type { IChartApi, ISeriesApi, SeriesType, Time } from 'lightweight-charts';
import type { Bar } from 'oakscriptjs';
import type { IndicatorDefinition } from 'oakscriptjs/script';
import {
  IndicatorRenderer,
  type RenderableIndicator,
} from 'lightweight-charts-indicators/render';
import {
  buildImportedIndicatorDefinition,
  type ImportedIndicatorRecord,
} from '../utils/importedIndicators';

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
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
  private definition: IndicatorDefinition | null = null;
  private entry: RenderableIndicator | null = null;

  constructor(
    private readonly chart: IChartApi,
    private readonly mainSeries: ISeriesApi<'Candlestick'>,
    private readonly getBars: () => Bar[],
  ) {}

  /** Replace the active main-chart formula. Does not draw until render() is called. */
  setIndicator(record: ImportedIndicatorRecord | null): string | null {
    this.clearRenderer();
    this.definition = null;
    this.entry = null;
    if (!record) return null;

    try {
      const definition = buildImportedIndicatorDefinition(record.spec);
      if (!definition.metadata.overlay) {
        return '当前仅支持主图指标：JSON 的 pane 需要设为 "price"，或输出主图价格类序列';
      }
      this.definition = definition;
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
    this.definition = null;
    this.entry = null;
  }

  private clearRenderer(): void {
    if (this.renderer) {
      this.renderer.clear();
      this.renderer = null;
    }
  }
}
