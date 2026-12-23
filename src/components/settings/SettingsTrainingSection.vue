<script setup lang="ts">
import { Trash2, Upload } from '@lucide/vue';
import { NInputNumber, NPopconfirm } from 'naive-ui';
import { computed, ref } from 'vue';
import TrainingHistory from '@/components/TrainingHistory.vue';
import { useAppStore } from '@/stores/app';

const store = useAppStore();
const fileInputRef = ref<HTMLInputElement | null>(null);
const pendingStrategyOverwrite = ref<{
  name: string;
  source: string;
  filename: string;
} | null>(null);

const builtinStrategySet = computed(() => new Set(store.builtinStrategies));

function isBuiltinStrategy(name: string): boolean {
  return builtinStrategySet.value.has(name);
}

async function handleStrategyFileSelected(e: Event) {
  const input = e.target as HTMLInputElement;
  const file = input.files?.[0];
  if (!file) return;
  try {
    const source = await file.text();
    const baseName = file.name.replace(/\.py$/i, '');
    if (store.strategies.includes(baseName) && !isBuiltinStrategy(baseName)) {
      pendingStrategyOverwrite.value = { name: baseName, source, filename: file.name };
      return;
    }
    await applyImportedStrategy(source, file.name);
  } finally {
    input.value = '';
  }
}

async function applyImportedStrategy(
  source: string,
  filename: string,
  overwrite = false,
): Promise<void> {
  const ok = await store.importStrategy(source, filename, overwrite);
  if (ok) {
    store.selectedStrategy = filename.replace(/\.py$/i, '');
  }
}

async function confirmStrategyOverwrite(): Promise<void> {
  const pending = pendingStrategyOverwrite.value;
  pendingStrategyOverwrite.value = null;
  if (pending) {
    await applyImportedStrategy(pending.source, pending.filename, true);
  }
}
</script>

<template>
  <div class="flat-sec-head">
    <h2 class="flat-sec-title">训练与策略</h2>
    <div>
      <input
        ref="fileInputRef"
        type="file"
        accept=".py"
        style="display: none"
        @change="handleStrategyFileSelected"
      />
      <n-popconfirm
        trigger="manual"
        :show="pendingStrategyOverwrite !== null"
        positive-text="覆盖更新"
        negative-text="取消"
        @positive-click="confirmStrategyOverwrite"
        @negative-click="pendingStrategyOverwrite = null"
        @update:show="
          (show: boolean) => {
            if (!show) pendingStrategyOverwrite = null;
          }
        "
      >
        <template #trigger>
          <button
            type="button"
            class="ui-btn"
            :disabled="store.isBusy('import_strategy', true)"
            @click="fileInputRef?.click()"
          >
            <Upload :size="12" aria-hidden="true" />
            <span>导入策略 (.py)</span>
          </button>
        </template>
        <span v-if="pendingStrategyOverwrite">
          同名自定义策略 {{ pendingStrategyOverwrite.name }}
          已存在。覆盖前会重新校验，验证失败不会修改原文件，确认覆盖更新？
        </span>
      </n-popconfirm>
    </div>
  </div>

  <div class="train-inline-bar">
    <div class="pref-row-inline">
      <span class="pref-title">默认训练历史</span>
      <TrainingHistory v-model="store.trainHistoryDays" @update:model-value="store.saveTrainPrefs" />
    </div>
    <div class="pref-row-inline">
      <span class="pref-title">默认 CPU 线程</span>
      <n-input-number
        v-model:value="store.trainThreads"
        size="small"
        :min="1"
        :max="32"
        style="width: 84px"
        @update:value="store.saveTrainPrefs"
      />
    </div>

    <div class="pref-row-inline">
      <span class="pref-title">默认试验次数</span>
      <n-input-number
        v-model:value="store.trainTrials"
        size="small"
        :min="1"
        :max="500"
        :step="5"
        style="width: 88px"
        @update:value="store.saveTrainPrefs"
      />
    </div>

    <div class="strategies-row">
      <span class="sub">已加载策略：</span>
      <span
        v-for="st in store.strategies"
        :key="st"
        class="strategy-chip"
        :class="{ custom: !isBuiltinStrategy(st) }"
      >
        <span class="mono">{{ st }}</span>
        <span class="status-tag" :class="isBuiltinStrategy(st) ? 'sky' : 'gold'">
          {{ isBuiltinStrategy(st) ? '内置' : '自定义' }}
        </span>
        <n-popconfirm
          v-if="!isBuiltinStrategy(st)"
          positive-text="确认删除"
          negative-text="取消"
          @positive-click="store.deleteStrategy(st)"
        >
          <template #trigger>
            <button
              type="button"
              class="ui-link danger strategy-del"
              :disabled="store.isBusy(`delete_strategy:${st}`)"
              aria-label="删除自定义策略"
            >
              <Trash2 :size="11" aria-hidden="true" />
              <span>删除</span>
            </button>
          </template>
          <span>
            确认删除自定义策略 {{ st }}？正在使用该策略的训练任务需先停止；已训练模型内的策略快照不受影响。
          </span>
        </n-popconfirm>
      </span>
      <span v-if="store.strategies.length === 0" class="sub">暂无</span>
    </div>
  </div>
</template>

<style scoped src="./settings-shared.css"></style>
<style scoped>
.train-inline-bar {
  display: flex;
  align-items: center;
  gap: 18px;
  flex-wrap: wrap;
}

.pref-row-inline {
  display: inline-flex;
  align-items: center;
  gap: 8px;
}

.strategies-row {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  margin-left: auto;
}

.strategy-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 5px 2px 7px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-elevated);
}

.strategy-chip.custom {
  border-color: var(--gold-border, var(--border-edge));
}

.strategy-del {
  gap: 2px;
  padding: 1px 3px;
  font-size: 11px;
}

@media (max-width: 780px) {
  .strategies-row {
    margin-left: 0;
  }
}
</style>
