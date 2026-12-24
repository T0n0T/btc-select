<script setup lang="ts">
import { AlertTriangle, ArrowRight, Download, RotateCcw, Upload } from '@lucide/vue';
import { NPopover } from 'naive-ui';
import { computed } from 'vue';
import CoinBadge from '@/components/CoinBadge.vue';
import { useAppStore } from '@/stores/app';
import type {
  DataStatus,
  ModelExportResult,
  ModelTransferInfo,
} from '@/types/ipc';
import { basenameOfPath, formatFileSize } from './trainingHelpers';

const props = defineProps<{
  currentSymbol: string;
  symbolData: DataStatus | undefined;
  hasLocalData: boolean;
  modelTransferInfo: ModelTransferInfo | null;
  pickingModel: boolean;
}>();

const emit = defineEmits<{
  (e: 'pick-model-package'): void;
  (e: 'clear-picked-model-path'): void;
  (e: 'refresh-transfer-info'): void;
  (e: 'import-model'): void;
}>();

const importPanelOpen = defineModel<boolean>('importPanelOpen', { required: true });
const pickedModelPath = defineModel<string>('pickedModelPath', { required: true });
const selectedImportPath = defineModel<string>('selectedImportPath', { required: true });
const allowModelOverwrite = defineModel<boolean>('allowModelOverwrite', { required: true });
const importWarnings = defineModel<string[]>('importWarnings', { required: true });
const lastExport = defineModel<ModelExportResult | null>('lastExport', { required: true });

const store = useAppStore();

const dataStatusText = computed(() =>
  props.hasLocalData ? `已同步 ${props.symbolData?.count ?? 0} 根` : '未同步',
);
</script>

<template>
  <section class="flat-section train-cmd-section">
    <div class="train-cmd-row">
      <div class="actions-row train-cmd-left">
        <CoinBadge v-if="currentSymbol" :symbol="currentSymbol" :size="18" />
        <span v-else class="sub">请先选择合约</span>
        <span
          v-if="currentSymbol"
          class="status-tag"
          :class="hasLocalData ? 'ok' : 'dim'"
          title="本地 15m 历史数据覆盖"
        >
          {{ dataStatusText }}
        </span>
        <button
          v-if="currentSymbol && !hasLocalData"
          type="button"
          class="ui-link"
          @click="store.jumpToManageData(currentSymbol)"
        >
          前往数据管理下载
          <ArrowRight :size="12" aria-hidden="true" />
        </button>
      </div>

      <div class="actions-row train-cmd-right">
        <n-popover
          trigger="click"
          placement="bottom-end"
          :show="importPanelOpen"
          :style="{ maxWidth: '500px' }"
          @update:show="(show: boolean) => (importPanelOpen = show)"
        >
          <template #trigger>
            <button
              type="button"
              class="ui-btn"
              :disabled="store.isBusy('import_model') || store.isBusy('export_model', true)"
            >
              <Upload :size="12" aria-hidden="true" />
              <span>导入模型包</span>
            </button>
          </template>
          <div class="model-import-panel">
            <div class="line-between">
              <b>导入模型包</b>
              <button type="button" class="ui-link dim" @click="importPanelOpen = false">
                关闭
              </button>
            </div>
            <p class="model-trust-note">
              模型包内策略快照是 Python 代码，只应导入可信来源。
            </p>
            <p class="sub">
              仅支持新版 CPU 可移植模型包（<span class="mono">.btcmodel.zip</span>）。导入前会验证特征处理和预测概率，旧模型需重新训练。
            </p>
            <div class="model-local-picker">
              <button
                type="button"
                class="ui-btn"
                :disabled="store.isBusy('import_model') || pickingModel"
                @click="emit('pick-model-package')"
              >
                <Upload :size="12" aria-hidden="true" />
                <span>
                  {{
                    pickingModel
                      ? '打开中…'
                      : pickedModelPath
                        ? '重新选择文件'
                        : '选择模型包 (.zip)'
                  }}
                </span>
              </button>
              <template v-if="pickedModelPath">
                <span class="model-local-name mono" :title="pickedModelPath">
                  {{ basenameOfPath(pickedModelPath) }}
                </span>
                <button
                  type="button"
                  class="ui-link dim"
                  @click="emit('clear-picked-model-path')"
                >
                  清除
                </button>
              </template>
            </div>
            <code v-if="pickedModelPath" class="model-path">{{ pickedModelPath }}</code>
            <details class="model-dir-fallback">
              <summary class="sub">或从默认导入目录选择</summary>
              <div class="model-dir-body">
                <code class="model-path">{{ modelTransferInfo?.importsDir || '正在读取导入目录…' }}</code>
                <div class="actions-row" style="justify-content: space-between">
                  <button
                    type="button"
                    class="ui-link"
                    @click="emit('refresh-transfer-info')"
                  >
                    <RotateCcw :size="11" aria-hidden="true" />
                    刷新文件列表
                  </button>
                  <span class="sub mono">{{ modelTransferInfo?.importFiles.length ?? 0 }} 个文件</span>
                </div>
                <select
                  v-model="selectedImportPath"
                  class="ui-select model-path-select"
                  aria-label="选择模型包文件"
                  @change="pickedModelPath = ''"
                >
                  <option v-if="!modelTransferInfo?.importFiles.length" value="">
                    导入目录中暂无 .zip 模型包
                  </option>
                  <option
                    v-for="file in modelTransferInfo?.importFiles ?? []"
                    :key="file.path"
                    :value="file.path"
                  >
                    {{ file.filename }} ({{ formatFileSize(file.size) }})
                  </option>
                </select>
              </div>
            </details>
            <label class="model-overwrite-check">
              <input v-model="allowModelOverwrite" type="checkbox" />
              <span>
                允许覆盖同版本（仅可删除的空闲版本允许覆盖；active、pending
                或存在历史激活/信号引用时请先手动处理）
              </span>
            </label>
            <p class="sub model-note">
              导入后不会自动启用模型；启用后仍需同步对应合约的 15m 历史数据才能回放和实时计算。
              <br />
              默认导出目录：
              <span class="mono">{{ modelTransferInfo?.exportsDir || '加载中…' }}</span>
            </p>
            <div class="actions-row" style="justify-content: flex-end">
              <button
                type="button"
                class="ui-btn strong"
                :disabled="
                  store.isBusy('import_model') ||
                  (!pickedModelPath && !selectedImportPath)
                "
                @click="emit('import-model')"
              >
                <Upload :size="12" aria-hidden="true" />
                <span>{{ store.isBusy('import_model') ? '导入中…' : '导入所选模型包' }}</span>
              </button>
            </div>
          </div>
        </n-popover>
      </div>
    </div>

    <div v-if="lastExport" class="warn-strip">
      <span class="mono actions-row" style="gap: 6px; align-items: flex-start">
        <Download :size="13" aria-hidden="true" />
        <span>最近导出：{{ lastExport.path }}</span>
      </span>
      <button type="button" class="ui-link dim" @click="lastExport = null">关闭</button>
    </div>
    <div v-if="importWarnings.length > 0" class="warn-strip gold">
      <span class="actions-row" style="gap: 6px; align-items: flex-start">
        <AlertTriangle :size="13" aria-hidden="true" />
        <span>
          <b>模型兼容性警告：</b>
          <span class="sub block-note">
            <span v-for="(warning, idx) in importWarnings" :key="idx">
              {{ idx > 0 ? '；' : '' }}{{ warning }}
            </span>
          </span>
        </span>
      </span>
      <button type="button" class="ui-link dim" @click="importWarnings = []">关闭</button>
    </div>
  </section>
</template>

<style scoped>
.train-cmd-section {
  padding-top: 12px;
  padding-bottom: 12px;
}

.train-cmd-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

.train-cmd-left {
  flex-wrap: wrap;
  gap: 10px;
}

.train-cmd-right {
  gap: 8px;
}

.model-import-panel {
  display: flex;
  flex-direction: column;
  gap: 10px;
  width: min(460px, 78vw);
  font-size: 12px;
}

.model-import-panel p {
  margin: 0;
}

.model-trust-note {
  padding: 7px 9px;
  border: 1px solid var(--danger-border);
  border-radius: var(--radius-ui);
  background: var(--danger-bg);
  color: var(--danger-text);
  line-height: 1.5;
}

.model-path {
  display: block;
  padding: 7px 9px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-code);
  color: var(--text-light);
  white-space: pre-wrap;
  word-break: break-all;
  font-size: 11px;
}

.model-path-select {
  width: 100%;
}

.model-local-picker {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.model-local-name {
  flex: 1 1 160px;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-size: 11px;
  color: var(--text-light);
}

.model-dir-fallback summary {
  cursor: pointer;
  user-select: none;
}

.model-dir-body {
  display: flex;
  flex-direction: column;
  gap: 7px;
  margin-top: 7px;
}

.model-overwrite-check {
  display: flex;
  align-items: flex-start;
  gap: 7px;
  color: var(--text-light);
  line-height: 1.45;
  cursor: pointer;
}

.model-overwrite-check input {
  margin: 2px 0 0;
  accent-color: var(--gold);
}

.model-note {
  line-height: 1.5;
}

.block-note {
  display: block;
  margin-top: 2px;
  line-height: 1.5;
}

.warn-strip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  margin-top: 9px;
  padding-top: 8px;
  border-top: 1px solid var(--border-edge);
  font-size: 12px;
}
</style>
