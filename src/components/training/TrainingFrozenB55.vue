<script setup lang="ts">
import type { FrozenB55Report } from '@/types/ipc';
import { formatRatePercent } from '@/utils/format';

defineProps<{ report: FrozenB55Report }>();
</script>

<template>
  <div class="sub">
    <p>
      仅在 UTC 4h 收盘为多头候选评分。校准概率达到 55% 时，每段连续符合资格的行情只标记首次 B 信号。
      训练目标为下一根 15 分钟开盘入场后的 72 小时 ATR 波段净收益是否为正。空头未训练。
    </p>
    <p>该版本仅供离线复核，封存未验收，无法启用盯盘。桌面不执行独立研究中的 168 小时退出规则。</p>
    <template v-if="report.reference_replay">
      <p>
        封存前历史回放共 {{ report.reference_replay.decisions.toLocaleString() }} 个决策点，
        {{ report.reference_replay.scored_candidates }} 次候选评分，{{ report.reference_replay.alerts }} 个 B55 信号。
        回放包含训练历史，仅用于复核输出一致性。
      </p>
      <div v-if="report.reference_replay.recent_alerts.length" class="flat-table-frame">
        <div class="table-scroll">
          <table class="data-table flat-table mono">
            <caption>最近的 B55 回放信号</caption>
            <thead><tr><th>决策时间（UTC）</th><th>校准概率</th><th>信号收盘价</th></tr></thead>
            <tbody>
              <tr v-for="alert in [...report.reference_replay.recent_alerts].reverse()" :key="alert.decision_utc">
                <td>{{ alert.decision_utc.slice(0, 16).replace('T', ' ') }}</td>
                <td>{{ formatRatePercent(alert.probability) }}</td>
                <td>{{ alert.price.toLocaleString() }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </template>
  </div>
</template>
