<script setup lang="ts">
import { computed } from 'vue';
import { getSymbolColor } from '@/utils/format';

const props = withDefaults(
  defineProps<{
    symbol: string;
    size?: number;
  }>(),
  {
    size: 20,
  },
);

const upper = computed(() => props.symbol.toUpperCase());
const fallbackColor = computed(() => getSymbolColor(upper.value));
</script>

<template>
  <span class="coin-badge">
    <svg
      aria-hidden="true"
      viewBox="0 0 22 22"
      :style="{ width: `${size}px`, height: `${size}px` }"
    >
      <template v-if="upper === 'BTC'">
        <circle cx="11" cy="11" r="10.6" fill="#f79822" />
        <g transform="rotate(14 11 11)" fill="none" stroke="white" stroke-width="1.65">
          <path
            d="M6 6.6H12Q17 7 14 10.3L12 11H7.8H12Q17.4 11 14.6 14.7Q13.6 15.6 11 15.6H6M8.2 6.5V16M9.6 4V6M12.3 4V6M9.6 16V18M12.3 16V18"
          />
        </g>
      </template>
      <template v-else-if="upper === 'ETH'">
        <circle cx="11" cy="11" r="10.6" fill="#6375c7" />
        <path fill="#fafbff" d="M11 2L5.8 11L11 14L16.2 11ZM5.8 12.1L11 19.7L16.2 12.1L11 15.1Z" />
        <path fill="#b1c0f5" d="M11 2V14L16.2 11ZM11 15V19.7L16.2 12.1Z" />
      </template>
      <template v-else-if="upper === 'SOL'">
        <circle cx="11" cy="11" r="10.6" fill="#242837" />
        <path d="M6 5H18L15.5 8H3.5Z" fill="#5bedca" />
        <path d="M3.5 9.5H15.5L18 12.5H6Z" fill="#76aaff" />
        <path d="M6 14H18L15.5 17H3.5Z" fill="#bc86ff" />
      </template>
      <template v-else>
        <circle cx="11" cy="11" r="10" :fill="fallbackColor" />
        <text
          x="11"
          y="15"
          font-size="12"
          font-weight="700"
          fill="#141b24"
          text-anchor="middle"
        >
          {{ upper.slice(0, 1) }}
        </text>
      </template>
    </svg>
    <span class="coin-symbol">{{ upper }}</span>
  </span>
</template>

<style scoped>
.coin-badge {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  min-width: 0;
  white-space: nowrap;
  color: var(--text-light);
}

.coin-badge svg {
  flex: none;
}

.coin-symbol {
  font-weight: 600;
  overflow: hidden;
  text-overflow: ellipsis;
}
</style>
