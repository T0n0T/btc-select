<script setup lang="ts">
import {
  AlertTriangle,
  ArrowRight,
  ChevronDown,
  ChevronUp,
  Download,
  FlaskConical,
  HelpCircle,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Square,
  Trash2,
  Upload,
} from '@lucide/vue';
import { NInputNumber, NPopconfirm, NPopover } from 'naive-ui';
import { computed, ref } from 'vue';
import CoinBadge from '@/components/CoinBadge.vue';
import TrainingHistory from '@/components/TrainingHistory.vue';
import TrainingOptionsPanel from '@/components/TrainingOptionsPanel.vue';
import { useAppStore } from '@/stores/app';
import { historyPreview } from '@/utils/researchConfig';
import { clampProgress, type CanonicalJobState } from '@/utils/format';
import type { TrainingOptionsForm } from '@/utils/trainingOptions';
import type {
  DataStatus,
  ModelExportResult,
  ModelInfo,
  ModelTransferInfo,
  StrategyMeta,
} from '@/types/ipc';
import { basenameOfPath, formatFileSize } from './trainingHelpers';
import type { OtherActiveJob, TrainingJobEntry } from './types';

const props = defineProps<{
  currentSymbol: string;
  symbolData: DataStatus | undefined;
  hasLocalData: boolean;
  activeModel: ModelInfo | null;
  trainingJobEntry: TrainingJobEntry | null;
  trainingJobState: CanonicalJobState;
  isResumableJob: boolean;
  otherActiveJobs: OtherActiveJob[];
  optionsSummaryText: string;
  optionsForm: TrainingOptionsForm;
  strategyMeta: StrategyMeta | null;
  strategyMetaLoading: boolean;
  strategyMetaError: string;
  modelTransferInfo: ModelTransferInfo | null;
  pickingModel: boolean;
}>();

const emit = defineEmits<{
  (e: 'start-train'): void;
  (e: 'pick-model-package'): void;
  (e: 'clear-picked-model-path'): void;
  (e: 'refresh-transfer-info'): void;
  (e: 'import-model'): void;
}>();

const optionsOpen = defineModel<boolean>('optionsOpen', { required: true });
const researchOpen = defineModel<boolean>('researchOpen', { required: true });
const importPanelOpen = defineModel<boolean>('importPanelOpen', { required: true });
const pickedModelPath = defineModel<string>('pickedModelPath', { required: true });
const selectedImportPath = defineModel<string>('selectedImportPath', { required: true });
const allowModelOverwrite = defineModel<boolean>('allowModelOverwrite', { required: true });
const importWarnings = defineModel<string[]>('importWarnings', { required: true });
const lastExport = defineModel<ModelExportResult | null>('lastExport', { required: true });

const store = useAppStore();

const fileInputRef = ref<HTMLInputElement | null>(null);
const cancelDiscardCheckpoint = ref(false);
const pendingStrategyOverwrite = ref<{
  name: string;
  source: string;
  filename: string;
} | null>(null);

const jobStatusTone = computed(() => {
  const state = props.trainingJobState;
  return state === 'running' || state === 'interrupted'
    ? 'gold'
    : state === 'paused'
      ? 'sky'
      : state === 'error'
        ? 'danger'
        : 'ok';
});

const jobStatusLabel = computed(() => {
  const state = props.trainingJobState;
  return state === 'running'
    ? '训练中'
    : state === 'paused'
      ? '已暂停'
      : state === 'interrupted'
        ? '可续训'
        : state === 'error'
          ? '训练异常'
          : '训练完成';
});

function triggerImportClick() {
  fileInputRef.value?.click();
}

async function handleStrategyFileSelected(e: Event) {
  const input = e.target as HTMLInputElement;
  const file = input.files?.[0];
  if (!file) return;
  try {
    const source = await file.text();
    const baseName = file.name.replace(/\.py$/i, '');
    if (
      store.strategies.includes(baseName) &&
      !store.builtinStrategies.includes(baseName)
    ) {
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

function onCancelTrainShow(show: boolean): void {
  if (show) cancelDiscardCheckpoint.value = false;
}

async function handleCancelTrain(): Promise<void> {
  if (!props.currentSymbol) return;
  const discard = cancelDiscardCheckpoint.value;
  cancelDiscardCheckpoint.value = false;
  await store.cancelTrain(props.currentSymbol, discard);
}
</script>

<template>
  <section class="flat-section train-cmd-section">
    <div class="train-cmd-row">
      <div class="actions-row train-cmd-left">
        <CoinBadge v-if="currentSymbol" :symbol="currentSymbol" :size="18" />

        <label class="field-inline">
          <span class="sub">策略</span>
          <select v-model="store.selectedStrategy" class="ui-select" aria-label="策略插件">
            <option v-if="store.strategies.length === 0" value="">暂无策略</option>
            <option v-for="st in store.strategies" :key="st" :value="st">{{ st }}</option>
          </select>
        </label>

        <div class="field-inline">
          <span class="sub">历史</span>
          <TrainingHistory v-model="store.trainHistoryDays" @update:model-value="store.saveTrainPrefs" />
        </div>

        <label
          class="field-inline"
          :title="
            optionsForm.searchMode === 'fixed'
              ? '已在「训练选项 → 精确复现」中关闭搜索（0 次试验）'
              : '自动化搜索最大试验上限；收敛后自动早停'
          "
        >
          <span class="sub">试验上限</span>
          <n-input-number
            v-model:value="store.trainTrials"
            size="small"
            :min="1"
            :max="500"
            :step="5"
            :disabled="optionsForm.searchMode === 'fixed'"
            style="width: 78px"
            @update:value="store.saveTrainPrefs"
          />
        </label>

        <label class="field-inline">
          <span class="sub">线程</span>
          <n-input-number
            v-model:value="store.trainThreads"
            size="small"
            :min="1"
            :max="32"
            :step="1"
            style="width: 72px"
            @update:value="store.saveTrainPrefs"
          />
        </label>

        <button
          type="button"
          class="ui-btn"
          :class="{ active: optionsOpen }"
          title="配置标签/退出条件与特征白名单或自动消融"
          @click="optionsOpen = !optionsOpen"
        >
          <SlidersHorizontal :size="12" aria-hidden="true" />
          <span>训练选项</span>
          <ChevronUp v-if="optionsOpen" :size="12" aria-hidden="true" />
          <ChevronDown v-else :size="12" aria-hidden="true" />
        </button>

        <n-popover trigger="hover" placement="bottom-start" :style="{ maxWidth: '340px' }">
          <template #trigger>
            <button type="button" class="help-icon-btn" aria-label="训练规则说明">
              <HelpCircle :size="13" aria-hidden="true" />
            </button>
          </template>
          <div class="popover-note">
            <b>FreqAI · CPU · 盯盘优先</b>
            <p>
              默认近 3 年，可自定至少 820 天。历史范围包含训练、滚动验证和封存。断点续训沿用原区间。基线策略会比较加入 CZSC 前后的表现。每折验证 90 天，最近 365 天封存验收。训练进度会独立保存到对应版本的断点库与检查点，退出或中断后支持断点续训。策略提供入场候选、特征与趋势，训练按策略声明使用 24 小时方向或 72 小时 ATR 波段标签，不执行策略文件中的出场规则。退出净收益与杠杆风险仍在独立研究回放中验证。导入的 Python 文件会以当前用户身份执行，请只导入可信策略。
            </p>
          </div>
        </n-popover>
      </div>

      <div class="actions-row train-cmd-right">
        <button
          type="button"
          class="ui-btn"
          title="创建研究、授权外部 Agent、查看实验与人工发起冻结验收"
          @click="researchOpen = true"
        >
          <FlaskConical :size="12" aria-hidden="true" />
          <span>研究工作台</span>
        </button>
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
          @update:show="(show: boolean) => { if (!show) pendingStrategyOverwrite = null; }"
        >
          <template #trigger>
            <button
              type="button"
              class="ui-btn"
              :disabled="store.isBusy('import_strategy', true)"
              @click="triggerImportClick"
            >
              <Upload :size="12" aria-hidden="true" />
              <span>导入策略</span>
            </button>
          </template>
          <span v-if="pendingStrategyOverwrite">
            同名自定义策略 {{ pendingStrategyOverwrite.name }}
            已存在。覆盖前会重新校验，验证失败不会修改原文件，确认覆盖更新？
          </span>
        </n-popconfirm>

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
              <button
                type="button"
                class="ui-link dim"
                @click="importPanelOpen = false"
              >
                关闭
              </button>
            </div>
            <p class="model-trust-note">
              模型包内策略快照是 Python 代码，只应导入可信来源。
            </p>
            <p class="sub">
              仅支持新版 CPU 可移植模型包（<span class="mono">.btcmodel.zip</span>）。导入与启用前会验证特征处理和预测概率，旧模型需重新训练。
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
              导入后不会自动激活模型，仍需自行同步对应合约的 15m 历史数据才能回放和实时计算。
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

        <template
          v-if="
            (trainingJobState === 'running' || trainingJobState === 'paused') &&
            currentSymbol
          "
        >
          <button
            v-if="trainingJobState === 'running'"
            type="button"
            class="ui-btn"
            :disabled="
              store.isBusy(`pause_train:${currentSymbol}`) ||
              store.isBusy(`cancel_train:${currentSymbol}`)
            "
            @click="store.pauseTrain(currentSymbol)"
          >
            <Pause :size="12" aria-hidden="true" />
            <span>暂停训练</span>
          </button>
          <button
            v-else
            type="button"
            class="ui-btn strong"
            :disabled="
              store.isBusy(`resume_train:${currentSymbol}`) ||
              store.isBusy(`cancel_train:${currentSymbol}`)
            "
            @click="store.resumeTrain(currentSymbol)"
          >
            <Play :size="12" aria-hidden="true" />
            <span>继续训练</span>
          </button>
          <n-popconfirm
            positive-text="确认停止"
            negative-text="取消"
            @positive-click="handleCancelTrain"
            @update:show="onCancelTrainShow"
          >
            <template #trigger>
              <button
                type="button"
                class="ui-btn subtle-danger"
                :disabled="
                  store.isBusy(`pause_train:${currentSymbol}`) ||
                  store.isBusy(`resume_train:${currentSymbol}`) ||
                  store.isBusy(`cancel_train:${currentSymbol}`)
                "
              >
                <Square :size="12" aria-hidden="true" />
                <span>停止训练</span>
              </button>
            </template>
            <div class="cancel-train-confirm">
              <p>确认停止 {{ currentSymbol }} 当前的训练任务？</p>
              <label class="check-row">
                <input v-model="cancelDiscardCheckpoint" type="checkbox" />
                <span>同时放弃未完成断点（会清理未完成版本目录，无法续训）</span>
              </label>
              <p class="sub">
                不勾选时仅停止训练并保留断点，之后可点击「断点续训」继续。
              </p>
            </div>
          </n-popconfirm>
        </template>
        <template v-else-if="isResumableJob && currentSymbol">
          <button
            type="button"
            class="ui-btn"
            :disabled="
              store.isBusy(`discard_train:${currentSymbol}`) ||
              store.isBusy(`resume_train:${currentSymbol}`)
            "
            title="删除未完成的断点目录并清空续训状态"
            @click="store.discardTrain(currentSymbol)"
          >
            <Trash2 :size="12" aria-hidden="true" />
            <span>放弃断点</span>
          </button>
          <button
            type="button"
            class="ui-btn strong"
            :disabled="
              !hasLocalData ||
              store.isBusy(`resume_train:${currentSymbol}`) ||
              store.isBusy(`discard_train:${currentSymbol}`)
            "
            @click="store.resumeTrain(currentSymbol, store.trainThreads)"
          >
            <Play :size="12" aria-hidden="true" />
            <span>断点续训</span>
          </button>
        </template>
        <button
          v-else
          type="button"
          class="ui-btn strong"
          :disabled="
            !currentSymbol ||
            !store.selectedStrategy ||
            !hasLocalData ||
            store.isBusy(`train:${currentSymbol}`)
          "
          @click="emit('start-train')"
        >
          <RotateCcw v-if="trainingJobState === 'error'" :size="12" aria-hidden="true" />
          <Play v-else :size="12" aria-hidden="true" />
          <span>{{ trainingJobState === 'error' ? '重新训练' : '启动训练' }}</span>
        </button>
      </div>
    </div>

    <div v-if="hasLocalData && !isResumableJob && symbolData?.end" class="sub" style="margin-top: 7px">
      新训练预计范围 · {{ historyPreview(symbolData, store.trainHistoryDays) }} · {{ optionsSummaryText }}
    </div>
    <TrainingOptionsPanel
      v-if="optionsOpen"
      :form="optionsForm"
      :meta="strategyMeta"
      :loading="strategyMetaLoading"
      :error="strategyMetaError"
    />
    <div v-if="currentSymbol && !hasLocalData" class="warn-strip">
      <span class="gold actions-row" style="gap: 6px">
        <AlertTriangle :size="13" aria-hidden="true" />
        <span>{{ currentSymbol }} 尚未同步本地历史 K 线，无法启动训练。</span>
      </span>
      <button type="button" class="ui-link" @click="store.jumpToManageData(currentSymbol)">
        前往数据管理下载
        <ArrowRight :size="12" aria-hidden="true" />
      </button>
    </div>
    <div v-else-if="symbolData && symbolData.gaps > 0" class="warn-strip">
      <span class="gold">
        {{ currentSymbol }} 全部历史缺少 {{ symbolData.gaps }} 根 K 线。仅当所选区间内有缺口时需补齐。
      </span>
    </div>
    <div
      v-else-if="symbolData?.end && store.nowTickMs - symbolData.end > 1800000"
      class="warn-strip gold"
    >
      最近一次收盘数据已过期，请先补齐历史再训练。
    </div>
    <div
      v-if="activeModel && store.nowTickMs - activeModel.created > 90 * 86400000"
      class="warn-strip gold"
    >
      已启用模型训练于 90 天前，可手动重新训练并比较报告。当前版本继续盯盘。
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

    <div v-if="trainingJobEntry && trainingJobState !== 'idle'" class="job-strip">
      <div class="line-between">
        <span class="mono actions-row" style="gap: 8px">
          <span class="status-tag" :class="jobStatusTone">
            {{ jobStatusLabel }}
          </span>
          <span>
            {{
              Math.round(clampProgress(trainingJobEntry.job.progress, trainingJobState === 'done'))
            }}%
          </span>
          <span
            v-if="trainingJobEntry.job.strategy && trainingJobEntry.job.trials"
            class="sub"
          >
            {{ trainingJobEntry.job.strategy }} · {{ trainingJobEntry.job.trials }} 试验
            <template v-if="trainingJobEntry.job.history_days">
              · {{ trainingJobEntry.job.history_days === 'full' ? '全部历史' : '近 ' + trainingJobEntry.job.history_days + ' 天' }}
            </template>
          </span>
          <span
            v-if="trainingJobEntry.job.message"
            class="sub"
            :class="{ danger: trainingJobState === 'error' }"
          >
            {{ trainingJobEntry.job.message }}
          </span>
        </span>
        <span class="progress-track" style="width: 140px">
          <i
            class="progress-fill"
            :style="{
              width: `${clampProgress(trainingJobEntry.job.progress, trainingJobState === 'done')}%`,
            }"
          />
        </span>
      </div>
    </div>

    <div v-if="otherActiveJobs.length > 0" class="other-jobs sub">
      其他后台训练：
      <span v-for="(item, idx) in otherActiveJobs" :key="item.key" class="mono">
        {{ idx > 0 ? ' · ' : '' }}{{ item.key }} ({{
          item.state === 'paused' ? '已暂停' : '运行中'
        }}
        {{ Math.round(clampProgress(item.job.progress, item.state === 'done')) }}%)
      </span>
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

.cancel-train-confirm {
  display: flex;
  flex-direction: column;
  gap: 8px;
  max-width: 320px;
  font-size: 12px;
}

.cancel-train-confirm p {
  margin: 0;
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

.field-inline {
  display: inline-flex;
  align-items: center;
  gap: 6px;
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

.job-strip {
  margin-top: 9px;
  padding-top: 8px;
  border-top: 1px solid var(--border-edge);
}

.other-jobs {
  margin-top: 7px;
  font-size: 11.5px;
}
</style>
