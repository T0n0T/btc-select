<script setup lang="ts">
import { computed } from 'vue';
import CoinBadge from '@/components/CoinBadge.vue';
import type { Metrics, ModelInfo } from '@/types/ipc';
import { formatBeijingTime } from '@/utils/format';
import type { SidebarBadge } from './types';

const props = defineProps<{
  symbols: string[];
  modelsForSymbol: ModelInfo[];
  inspectedVersion: string;
  threshold: number;
  metrics: Record<string, Metrics>;
  symbolBadge: (symbol: string) => SidebarBadge;
  versionSummary: (model: ModelInfo) => string;
}>();

const currentSymbol = defineModel<string>('currentSymbol', { required: true });
const inspected = defineModel<string>('inspectedVersion', { required: true });

const inspectedModelVersion = computed<string>(() => {
  const list = props.modelsForSymbol;
  if (list.length === 0) return '';
  return (
    list.find((m) => m.version === inspected.value)?.version ?? list[0].version
  );
});
</script>

<template>
  <aside class="split-aside train-aside" aria-label="合约与模型版本导航">
    <div class="aside-pane contracts-pane">
      <div class="aside-pane-head">
        <span>合约列表</span>
        <span class="mono">{{ symbols.length }}</span>
      </div>
      <div class="aside-pane-scroll">
        <button
          v-for="sym in symbols"
          :key="sym"
          type="button"
          class="aside-row-btn"
          :class="{ active: sym === currentSymbol }"
          @click="currentSymbol = sym"
        >
          <CoinBadge :symbol="sym" :size="16" />
          <span class="aside-row-meta mono" :class="symbolBadge(sym).tone">
            {{ symbolBadge(sym).text }}
          </span>
        </button>
        <div v-if="symbols.length === 0" class="aside-empty dim">暂无合约</div>
      </div>
    </div>

    <div class="aside-pane versions-pane">
      <div class="aside-pane-head">
        <span>模型版本</span>
        <span class="mono">{{ modelsForSymbol.length }}</span>
      </div>
      <div class="aside-pane-scroll">
        <button
          v-for="m in modelsForSymbol"
          :key="m.version"
          type="button"
          class="version-item"
          :class="{ active: inspectedModelVersion === m.version }"
          @click="inspected = m.version"
        >
          <div class="version-top">
            <b class="mono version-name" :title="m.version">{{ m.version }}</b>
            <span v-if="m.active" class="status-tag ok version-badge">已启用</span>
            <span v-else-if="m.pending" class="status-tag gold version-badge">待接管</span>
            <span v-else class="status-tag sky version-badge">待审核</span>
          </div>
          <div class="version-sub dim mono">
            <span class="version-strategy">
              {{ m.strategy }}
              <span
                v-if="m.version.startsWith('eval_')"
                class="status-tag dim"
                style="margin-left: 3px; padding: 0 4px; font-size: 9.5px"
              >
                研究
              </span>
            </span>
            <span class="version-time">{{ formatBeijingTime(m.created, 'MM/DD HH:mm') }}</span>
          </div>
          <div v-if="metrics[m.version]" class="version-metric dim mono">
            {{ threshold }}%: {{ versionSummary(m) }}
          </div>
        </button>
        <div v-if="modelsForSymbol.length === 0" class="aside-empty dim">
          {{ currentSymbol ? '暂无训练版本' : '请先选择合约' }}
        </div>
      </div>
    </div>
  </aside>
</template>

<style scoped>
.train-aside {
  width: 196px;
}

.aside-pane {
  display: flex;
  flex-direction: column;
  min-height: 0;
}

.contracts-pane {
  flex: 1 1 50%;
  border-bottom: 1px solid var(--border-edge);
}

.versions-pane {
  flex: 1 1 50%;
}

.aside-pane-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 8px 12px;
  font-size: 11px;
  font-weight: 600;
  color: var(--text-muted);
  border-bottom: 1px solid var(--border-edge);
  flex: none;
}

.aside-pane-scroll {
  flex: 1 1 auto;
  overflow-y: auto;
  padding: 4px 6px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.aside-row-btn {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  width: 100%;
  padding: 6px 8px;
  border-radius: var(--radius-ui);
  color: var(--text-light);
  font-size: 12px;
  text-align: left;
}

.aside-row-btn:hover {
  background: var(--bg-row-hover);
}

.aside-row-btn.active {
  background: var(--bg-row-chosen);
  box-shadow: inset 2px 0 0 var(--cta-bg);
}

.aside-row-meta {
  font-size: 11px;
  white-space: nowrap;
}

.version-item {
  display: flex;
  flex-direction: column;
  gap: 3px;
  width: 100%;
  padding: 7px 8px;
  border-radius: var(--radius-ui);
  text-align: left;
  color: var(--text-light);
}

.version-item:hover {
  background: var(--bg-row-hover);
}

.version-item.active {
  background: var(--bg-row-chosen);
  box-shadow: inset 2px 0 0 var(--cta-bg);
}

.version-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 12px;
  min-width: 0;
}

.version-name {
  min-width: 0;
  flex: 1 1 auto;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.version-badge {
  flex-shrink: 0;
  white-space: nowrap;
}

.version-sub {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 10.5px;
  min-width: 0;
}

.version-strategy {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.version-time {
  flex-shrink: 0;
  white-space: nowrap;
}

.version-metric {
  font-size: 10.5px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.aside-empty {
  padding: 14px 8px;
  font-size: 11.5px;
  text-align: center;
}

@media (max-width: 780px) {
  .train-aside {
    width: 100%;
    max-height: 180px;
    flex-direction: row;
    border-right: 0;
    border-bottom: 1px solid var(--border-edge);
  }
  .contracts-pane {
    border-bottom: 0;
    border-right: 1px solid var(--border-edge);
  }
}
</style>
