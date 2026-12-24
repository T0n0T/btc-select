import type { LabelConfig } from '../types/ipc';

export function formatLabelSummary(
  labelConfig?: LabelConfig | null,
  labelVersion?: string,
  acceptanceMode?: 'standard' | 'wave',
): string {
  const kind =
    labelConfig?.kind ??
    (acceptanceMode === 'wave' || (labelVersion ?? '').startsWith('atr-')
      ? 'atr_barrier'
      : 'six_4h');
  const feeBps = typeof labelConfig?.fee_bps === 'number' ? labelConfig.fee_bps : 10;
  const slippageBps = typeof labelConfig?.slippage_bps === 'number' ? labelConfig.slippage_bps : 0;
  const totalCostPct = (feeBps + 2 * slippageBps) / 100;
  const costText =
    Math.abs(feeBps - 10) > 1e-6 || Math.abs(slippageBps) > 1e-6
      ? ` · 成本 ${totalCostPct.toFixed(2)}%`
      : '';
  if (kind === 'atr_barrier') {
    const tp = typeof labelConfig?.tp_atr === 'number' ? labelConfig.tp_atr : 2.5;
    const sl = typeof labelConfig?.sl_atr === 'number' ? labelConfig.sl_atr : 2.0;
    const hours = typeof labelConfig?.horizon_hours === 'number' ? labelConfig.horizon_hours : 72;
    return `波段 TP ${tp}×ATR / SL ${sl}×ATR · ${hours}h${costText}`;
  }
  return `标准 24h 方向${costText}`;
}
