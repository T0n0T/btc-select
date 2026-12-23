import {
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  type CandlestickData,
  type HistogramData,
  type IChartApi,
  type ISeriesApi,
  type LineData,
  type UTCTimestamp,
} from 'lightweight-charts';
import type { Candle } from '@/types/ipc';
import { formatPrice, getPriceDigits } from '@/utils/format';
import type { KdjPoint, MacdPoint, MaPoint } from '@/utils/indicators';
import type { ChartPalette } from '@/utils/theme';

export function buildPriceFormat(symbol: string, samplePrice?: number) {
  const digits = getPriceDigits(symbol, samplePrice);
  const minMove = Number((1 / Math.pow(10, digits)).toFixed(digits));
  return {
    type: 'custom' as const,
    minMove,
    formatter: (value: number) => formatPrice(symbol, value),
  };
}

export function buildChartThemeOptions(palette: ChartPalette) {
  return {
    layout: {
      background: { color: palette.background },
      textColor: palette.text,
      fontSize: 11,
      panes: {
        enableResize: true,
        separatorColor: palette.paneSeparator,
        separatorHoverColor: palette.paneSeparatorHover,
      },
    },
    grid: {
      vertLines: { color: palette.grid },
      horzLines: { color: palette.grid },
    },
    timeScale: {
      borderColor: palette.border,
    },
    crosshair: {
      mode: CrosshairMode.Normal,
      vertLine: {
        color: palette.crosshairLine,
        labelBackgroundColor: palette.crosshairLabelBg,
      },
      horzLine: {
        color: palette.crosshairLine,
        labelBackgroundColor: palette.crosshairLabelBg,
      },
    },
  };
}

export function buildCandlestickData(candles: readonly Candle[]): CandlestickData<UTCTimestamp>[] {
  return candles.map((c) => ({
    time: c.time as UTCTimestamp,
    open: c.open,
    high: c.high,
    low: c.low,
    close: c.close,
  }));
}

export function buildMaLinePoint(point: MaPoint): LineData<UTCTimestamp> {
  return {
    time: point.time as UTCTimestamp,
    value: point.value,
  };
}

export function buildMaLineData(points: readonly MaPoint[]): LineData<UTCTimestamp>[] {
  return points.map(buildMaLinePoint);
}

export function buildVolumePoint(
  candle: Candle,
  value: number,
  palette: ChartPalette,
): HistogramData<UTCTimestamp> {
  return {
    time: candle.time as UTCTimestamp,
    value,
    color: candle.close >= candle.open ? palette.riseVol : palette.fallVol,
  };
}

export function buildVolumeData(
  candles: readonly Candle[],
  palette: ChartPalette,
): HistogramData<UTCTimestamp>[] {
  return candles.map((c) => buildVolumePoint(c, c.volume, palette));
}

export function buildMacdHistPoint(
  point: MacdPoint,
  palette: ChartPalette,
): HistogramData<UTCTimestamp> {
  return {
    time: point.time as UTCTimestamp,
    value: point.hist,
    color: point.hist >= 0 ? palette.riseHist : palette.fallHist,
  };
}

export function buildMacdHistData(
  points: readonly MacdPoint[],
  palette: ChartPalette,
): HistogramData<UTCTimestamp>[] {
  return points.map((pt) => buildMacdHistPoint(pt, palette));
}

export function buildMacdLinePoint(
  point: MacdPoint,
  field: 'dif' | 'dea',
): LineData<UTCTimestamp> {
  return {
    time: point.time as UTCTimestamp,
    value: point[field],
  };
}

export function buildMacdLineData(
  points: readonly MacdPoint[],
  field: 'dif' | 'dea',
): LineData<UTCTimestamp>[] {
  return points.map((pt) => buildMacdLinePoint(pt, field));
}

export type MacdPriceFormat = { type: 'price'; precision: number; minMove: number };

export const KDJ_PRICE_FORMAT: MacdPriceFormat = {
  type: 'price',
  precision: 2,
  minMove: 0.01,
};

export function buildKdjLinePoint(
  point: KdjPoint,
  field: 'k' | 'd' | 'j',
): LineData<UTCTimestamp> {
  return {
    time: point.time as UTCTimestamp,
    value: point[field],
  };
}

export function buildKdjLineData(
  points: readonly KdjPoint[],
  field: 'k' | 'd' | 'j',
): LineData<UTCTimestamp>[] {
  return points.map((pt) => buildKdjLinePoint(pt, field));
}

export function upsertMacdHistSeries(
  chart: IChartApi,
  current: ISeriesApi<'Histogram'> | null,
  priceFormat: MacdPriceFormat,
  paneIndex: number,
): ISeriesApi<'Histogram'> {
  if (current) {
    current.applyOptions({ priceFormat });
    return current;
  }
  return chart.addSeries(
    HistogramSeries,
    {
      priceFormat,
      lastValueVisible: false,
      priceLineVisible: false,
    },
    paneIndex,
  );
}

export function upsertMacdLineSeries(
  chart: IChartApi,
  current: ISeriesApi<'Line'> | null,
  color: string,
  priceFormat: MacdPriceFormat,
  paneIndex: number,
): ISeriesApi<'Line'> {
  if (current) {
    current.applyOptions({ color, priceFormat });
    return current;
  }
  return chart.addSeries(
    LineSeries,
    {
      color,
      lineWidth: 1,
      priceFormat,
      lastValueVisible: false,
      priceLineVisible: false,
      crosshairMarkerVisible: false,
    },
    paneIndex,
  );
}
