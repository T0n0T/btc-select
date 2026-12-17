<script setup lang="ts">
import { NInputNumber, NPopconfirm } from 'naive-ui';
import { computed, ref, shallowRef, watch } from 'vue';
import { useAppStore } from '@/stores/app';
import RollingReport from '@/components/RollingReport.vue';
import { formatIpcError, ipcRequest } from '@/api/ipc';
import { TIERS, type Metrics, type ModelInfo, type ModelReport, type TierMetric, type TierValue } from '@/types/ipc';
import {
  clampProgress,
  findTrainingJob,
  formatBeijingTime,
  formatCiRange,
  formatRatePercent,
  getJobState,
  nextQuarterHourMs,
} from '@/utils/format';

const store = useAppStore();

const fileInputRef = ref<HTMLInputElement | null>(null);
const inspectedVersion = ref<string>('');

const symbolOptions = computed(() => {
  return Array.from(
    new Set([
      ...store.watchlist,
      ...store.models.map((m) => m.symbol),
      ...Object.keys(store.dataMap),
    ]),
  );
});

const currentSymbol = computed({
  get: () => store.reportSymbol,
  set: (val: string) => {
    store.reportSymbol = val;
  },
});

const symbolData = computed(() =>
  currentSymbol.value ? store.dataMap[currentSymbol.value] : undefined,
);

const hasLocalData = computed(() => (symbolData.value?.count ?? 0) > 0);

const modelsForSymbol = computed<ModelInfo[]>(() => {
  if (!currentSymbol.value) return [];
  return store.models
    .filter((m) => m.symbol === currentSymbol.value)
    .slice()
    .sort((a, b) => b.created - a.created);
});

const activeModel = computed(() => modelsForSymbol.value.find((m) => m.active) ?? null);
const pendingModel = computed(() => modelsForSymbol.value.find((m) => m.pending) ?? null);

watch(
  [currentSymbol, modelsForSymbol],
  () => {
    const list = modelsForSymbol.value;
    if (list.length === 0) {
      inspectedVersion.value = '';
      return;
    }
    if (!inspectedVersion.value || !list.some((m) => m.version === inspectedVersion.value)) {
      const preferred =
        list.find((m) => !m.active) ?? pendingModel.value ?? activeModel.value ?? list[0];
      inspectedVersion.value = preferred.version;
    }
  },
  { immediate: true },
);

const inspectedModel = computed<ModelInfo | null>(() => {
  if (modelsForSymbol.value.length === 0) return null;
  return (
    modelsForSymbol.value.find((m) => m.version === inspectedVersion.value) ??
    modelsForSymbol.value[0]
  );
});

// Only the selected contract needs tier summaries. Fetch a single immutable
// report for inspection. A late reply from a previous selection is discarded.
const metrics = shallowRef<Record<string, Metrics>>({});
const report = shallowRef<ModelReport | null>(null);
const metricsError = ref('');
const reportError = ref('');
const retry = ref(0);
watch(
  [currentSymbol, () => modelsForSymbol.value.map(m => m.version).join(','), () => store.generation, retry],
  async ([symbol, versions], _, onCleanup) => {
    let stale = false;
    onCleanup(() => { stale = true; });
    metrics.value = {};
    metricsError.value = '';
    if (!versions) return;
    try {
      const data = await ipcRequest('model_metrics', { symbol });
      if (!stale) metrics.value = data;
    } catch (err) {
      if (!stale) metricsError.value = formatIpcError(err);
    }
  },
  { immediate: true },
);

watch(
  [() => inspectedModel.value?.version, () => store.generation, retry],
  async ([version], _, onCleanup) => {
    let stale = false;
    onCleanup(() => { stale = true; });
    report.value = null;
    reportError.value = '';
    if (!version) return;
    try {
      const data = await ipcRequest('model_report', { version });
      if (!stale) report.value = data;
    } catch (err) {
      if (!stale) reportError.value = formatIpcError(err);
    }
  },
  { immediate: true },
);

const trainingJobEntry = computed(() =>
  currentSymbol.value ? findTrainingJob(store.jobs, currentSymbol.value) : null,
);

const trainingJobState = computed(() =>
  trainingJobEntry.value ? getJobState(trainingJobEntry.value.job.status) : 'idle',
);

const otherActiveJobs = computed(() => {
  const currentKey = trainingJobEntry.value?.key;
  return Object.entries(store.jobs)
    .filter(([key, job]) => {
      if (key === currentKey) return false;
      if (key.toLowerCase().startsWith('sync')) return false;
      const st = getJobState(job.status);
      return st === 'running' || st === 'paused';
    })
    .map(([key, job]) => ({ key, job, state: getJobState(job.status) }));
});

function getTierMetric(model: ModelInfo | null, side: 'B' | 'S', tier: TierValue): TierMetric | null {
  if (!model) return null;
  const source = model.version === inspectedModel.value?.version ? report.value?.metrics : metrics.value[model.version];
  return source?.[side]?.[String(tier)] ?? null;
}

function getTierStatusInfo(metric: TierMetric | null, tier: TierValue): {
  label: string;
  tone: 'gain' | 'gold' | 'loss' | 'dim';
  reason: string;
} {
  if (!metric) return { label: '无数据', tone: 'dim', reason: '该档位暂无验证指标' };
  if (metric.total < 30) {
    return {
      label: '样本不足',
      tone: 'gold',
      reason: `样本数 ${metric.total} < 30 次最低要求`,
    };
  }
  if (metric.passed) {
    return { label: '通过', tone: 'gain', reason: '满足样本量、命中率与 Wilson 下限要求' };
  }
  const reasons: string[] = [];
  if (metric.rate * 100 < tier) reasons.push(`命中率低于 ${tier}%`);
  if (metric.low < 0.5) reasons.push('95% 区间下限 < 50%');
  return {
    label: '未达标',
    tone: 'loss',
    reason: reasons.join('，') || '未通过验收标准',
  };
}

function anyDirectionPassedAtThreshold(model: ModelInfo | null, tier: number): boolean {
  const t = tier as TierValue;
  const b = getTierMetric(model, 'B', t);
  const s = getTierMetric(model, 'S', t);
  return Boolean(b?.passed || s?.passed);
}

function formatVersionSummary(model: ModelInfo): string {
  const t = store.threshold;
  const b = metrics.value[model.version]?.B?.[String(t)];
  const s = metrics.value[model.version]?.S?.[String(t)];
  const fmtSide = (name: string, m?: TierMetric) => {
    if (!m) return `${name} —`;
    if (m.total < 30) return `${name} 样本不足(${m.total})`;
    return `${name} ${m.passed ? '通过' : '未达标'}(${m.hits}/${m.total})`;
  };
  return `${fmtSide('B', b)} · ${fmtSide('S', s)}`;
}

const nextEvalText = computed(() => {
  const base = Math.max(store.latestQuoteAt, store.nowTickMs);
  return formatBeijingTime(nextQuarterHourMs(base), 'HH:mm');
});

async function handleStartTrain() {
  if (!currentSymbol.value || !store.selectedStrategy) return;
  await store.startTrain(
    currentSymbol.value,
    store.selectedStrategy,
    store.trainTrials,
    store.trainThreads,
  );
}

async function handleThresholdChange(e: Event) {
  const value = Number((e.target as HTMLSelectElement).value);
  await store.setThreshold(value);
}

function triggerImportClick() {
  fileInputRef.value?.click();
}

async function handleStrategyFileSelected(e: Event) {
  const input = e.target as HTMLInputElement;
  const file = input.files?.[0];
  if (!file) return;
  try {
    const source = await file.text();
    const ok = await store.importStrategy(source, file.name);
    if (ok && store.strategies.length > 0) {
      const baseName = file.name.replace(/\.py$/i, '');
      const matched = store.strategies.find((s) => s === baseName || s.includes(baseName));
      if (matched) store.selectedStrategy = matched;
    }
  } finally {
    input.value = '';
  }
}
</script>

<template>
  <div class="page-stack">
    <div class="page-title-row">
      <div class="page-title">
        <span>训练与验证</span>
        <span class="sub">FreqAI · CPU · 盯盘优先</span>
      </div>

      <div class="actions-row">
        <select v-model="currentSymbol" class="ui-select" aria-label="训练合约">
          <option v-if="symbolOptions.length === 0" value="">暂无合约</option>
          <option v-for="sym in symbolOptions" :key="sym" :value="sym">{{ sym }}</option>
        </select>

        <input
          ref="fileInputRef"
          type="file"
          accept=".py"
          style="display: none"
          @change="handleStrategyFileSelected"
        />
        <button
          class="ui-btn"
          :disabled="store.isBusy('import_strategy', true)"
          @click="triggerImportClick"
        >
          导入策略 (.py)
        </button>
      </div>
    </div>

    <!-- Training launch & CPU concurrency controls -->
    <div class="panel-card">
      <div class="line-between">
        <div class="actions-row">
          <label class="field-inline">
            <span class="sub">策略插件</span>
            <select v-model="store.selectedStrategy" class="ui-select" aria-label="策略插件">
              <option v-if="store.strategies.length === 0" value="">暂无策略</option>
              <option v-for="st in store.strategies" :key="st" :value="st">{{ st }}</option>
            </select>
          </label>

          <label class="field-inline">
            <span class="sub">调参试验</span>
            <n-input-number
              v-model:value="store.trainTrials"
              size="small"
              :min="1"
              :max="500"
              :step="5"
              style="width: 96px"
              @update:value="store.saveTrainPrefs"
            />
          </label>

          <label class="field-inline">
            <span class="sub">CPU 线程</span>
            <n-input-number
              v-model:value="store.trainThreads"
              size="small"
              :min="1"
              :max="32"
              :step="1"
              style="width: 86px"
              @update:value="store.saveTrainPrefs"
            />
          </label>
        </div>

        <div class="actions-row">
          <button
            v-if="trainingJobState === 'running' && currentSymbol"
            class="ui-btn"
            :disabled="store.isBusy(`pause_train:${currentSymbol}`)"
            @click="store.pauseTrain(currentSymbol)"
          >
            暂停训练
          </button>
          <button
            v-else-if="trainingJobState === 'paused' && currentSymbol"
            class="ui-btn strong"
            :disabled="store.isBusy(`resume_train:${currentSymbol}`)"
            @click="store.resumeTrain(currentSymbol)"
          >
            继续训练
          </button>
          <button
            v-else
            class="ui-btn strong"
            :disabled="!currentSymbol || !store.selectedStrategy || !hasLocalData || !!symbolData?.gaps || store.isBusy(`train:${currentSymbol}`)"
            @click="handleStartTrain"
          >
            {{ trainingJobState === 'error' ? '重新训练' : '启动训练' }}
          </button>
        </div>
      </div>

      <p class="sub sub-para">
        基线策略使用本地指标并比较加入 CZSC 前后的表现。每折验证 90 天，最近 365 天封存验收。导入的 Python 文件会以当前用户身份执行，请只导入可信策略。
      </p>

      <div v-if="currentSymbol && !hasLocalData" class="warn-line">
        <span class="gold">
          {{ currentSymbol }} 尚未同步本地历史 K 线，无法启动训练。
        </span>
        <button class="ui-link" @click="store.jumpToManageData(currentSymbol)">前往数据管理下载 →</button>
      </div>
      <div v-else-if="symbolData && symbolData.gaps > 0" class="warn-line">
        <span class="gold">
          {{ currentSymbol }} 缺少 {{ symbolData.gaps }} 根 K 线，请先到数据管理补齐。
        </span>
      </div>

      <div v-else-if="symbolData?.end && store.nowTickMs - symbolData.end > 1800000" class="warn-line gold">
        最近一次收盘数据已过期，请先补齐历史再训练。
      </div>
      <div v-if="activeModel && store.nowTickMs - activeModel.created > 90 * 86400000" class="warn-line gold">
        已启用模型训练于 90 天前，可手动重新训练并比较报告。当前版本继续盯盘。
      </div>
      <!-- Current symbol training job status -->
      <div v-if="trainingJobEntry && trainingJobState !== 'idle'" class="job-box">
        <div class="line-between">
          <span class="mono">
            <span
              class="status-tag"
              :class="
                trainingJobState === 'running'
                  ? 'gold'
                  : trainingJobState === 'paused'
                    ? 'sky'
                    : trainingJobState === 'error'
                      ? 'loss'
                      : 'gain'
              "
            >
              {{
                trainingJobState === 'running'
                  ? '训练中'
                  : trainingJobState === 'paused'
                    ? '已暂停'
                    : trainingJobState === 'error'
                      ? '训练异常'
                      : '训练完成'
              }}
            </span>
            <span style="margin-left: 8px">
              {{ Math.round(clampProgress(trainingJobEntry.job.progress, trainingJobState === 'done')) }}%
            </span>
          </span>
          <span class="progress-track" style="width: 140px">
            <i
              class="progress-fill"
              :style="{ width: `${clampProgress(trainingJobEntry.job.progress, trainingJobState === 'done')}%` }"
            />
          </span>
        </div>
        <p v-if="trainingJobEntry.job.message" class="sub sub-para" :class="{ loss: trainingJobState === 'error' }">
          {{ trainingJobEntry.job.message }}
        </p>
      </div>

      <div v-if="otherActiveJobs.length > 0" class="sub sub-para">
        其他后台训练任务：
        <span v-for="(item, idx) in otherActiveJobs" :key="item.key" class="mono">
          {{ idx > 0 ? ' · ' : '' }}{{ item.key }} ({{ item.state === 'paused' ? '已暂停' : '运行中' }} {{ Math.round(clampProgress(item.job.progress, item.state === 'done')) }}%)
        </span>
      </div>
    </div>

    <!-- Model versions & activation -->
    <div v-if="modelsForSymbol.length > 0" class="group-card">
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>模型版本</th>
              <th>策略插件</th>
              <th class="extra-col">创建时间 (北京)</th>
              <th>{{ store.threshold }}% 档位概况</th>
              <th>状态</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="m in modelsForSymbol"
              :key="m.version"
              :class="{ chosen: inspectedModel?.version === m.version }"
            >
              <td>
                <button class="ui-link" @click="inspectedVersion = m.version">
                  <b>{{ m.version }}</b>
                </button>
              </td>
              <td>{{ m.strategy }}</td>
              <td class="extra-col dim">{{ formatBeijingTime(m.created, 'YYYY-MM-DD HH:mm') }}</td>
              <td class="sub">{{ formatVersionSummary(m) }}</td>
              <td>
                <span v-if="m.active" class="status-tag gain">已启用</span>
                <span v-else-if="m.pending" class="status-tag gold">将在 {{ nextEvalText }} 接管</span>
                <span v-else class="status-tag sky">待审核</span>
              </td>
              <td>
                <div class="actions-row" style="justify-content: flex-end">
                  <button class="ui-link dim" @click="inspectedVersion = m.version">
                    {{ inspectedModel?.version === m.version ? '正在查看' : '查看报告' }}
                  </button>
                  <n-popconfirm
                    v-if="!m.active && !m.pending && inspectedModel?.version === m.version"
                    positive-text="确认下次收盘启用"
                    negative-text="取消"
                    @positive-click="store.activateModel(m.symbol, m.version)"
                  >
                    <template #trigger>
                      <button
                        class="ui-link"
                        :disabled="
                          store.isBusy(`activate:${m.symbol}:${m.version}`) ||
                          !anyDirectionPassedAtThreshold(m, store.threshold)
                        "
                        :title="
                          anyDirectionPassedAtThreshold(m, store.threshold)
                            ? '确认后将在下一根 15 分钟 K 线收盘接管'
                            : `该版本在 ${store.threshold}% 档位没有通过验收的方向，无法启用`
                        "
                      >
                        启用版本
                      </button>
                    </template>
                    <span>
                      确认启用 {{ m.symbol }} {{ m.version }}？将在下一根 15 分钟 K 线收盘（{{ nextEvalText }}）接管盯盘。
                    </span>
                  </n-popconfirm>
                </div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div v-else class="panel-card">
      <b>暂无已训练模型版本</b>
      <p class="sub sub-para">
        {{
          currentSymbol
            ? `合约 ${currentSymbol} 尚无训练完成的模型与封存验证报告。完成历史数据同步后，选择策略并点击“启动训练”。`
            : '请先添加或选择一个合约。'
        }}
      </p>
    </div>

    <!-- All-tiers sealed validation report -->
    <div v-if="metricsError || reportError" class="panel-card loss">
      {{ metricsError || reportError }} <button class="ui-link" @click="retry++">重试</button>
    </div>
    <div v-if="inspectedModel && !report && !reportError" class="panel-card">正在读取验证报告…</div>
    <template v-if="inspectedModel && report">
      <div class="summary-bar">
        <div class="actions-row">
          <b>封存测试 · {{ inspectedModel.symbol }} · {{ inspectedModel.version }}</b>
          <span v-if="inspectedModel.active" class="status-tag gain">当前盯盘版本</span>
          <span v-else-if="inspectedModel.pending" class="status-tag gold">下根收盘接管</span>
          <span v-else class="status-tag sky">待审核版本</span>
        </div>

        <label class="field-inline">
          <span class="sub">全局提醒门槛</span>
          <select
            :value="store.threshold"
            class="ui-select"
            aria-label="全局提醒门槛"
            @change="handleThresholdChange"
          >
            <option v-for="tier in TIERS" :key="tier" :value="tier">{{ tier }}%</option>
          </select>
        </label>
      </div>

      <div class="group-card">
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>档位</th>
                <th>方向</th>
                <th>命中 / 提醒</th>
                <th>实际命中率</th>
                <th>95% Wilson 区间</th>
                <th>验收状态</th>
              </tr>
            </thead>
            <tbody>
              <template v-for="tier in TIERS" :key="tier">
                <tr
                  v-for="(side, idx) in (['B', 'S'] as const)"
                  :key="`${tier}-${side}`"
                  :class="{ chosen: tier === store.threshold }"
                >
                  <td v-if="idx === 0" :rowspan="2" style="vertical-align: middle">
                    <b>{{ tier }}%</b>
                    <span
                      v-if="tier === store.threshold"
                      class="status-tag gold"
                      style="margin-left: 6px"
                    >
                      当前门槛
                    </span>
                  </td>
                  <td :class="side === 'B' ? 'gain' : 'loss'" style="text-align: right">
                    <b>{{ side === 'B' ? 'B 转涨' : 'S 转跌' }}</b>
                  </td>
                  <template v-if="getTierMetric(inspectedModel, side, tier)">
                    <td>
                      {{ getTierMetric(inspectedModel, side, tier)!.hits }} /
                      {{ getTierMetric(inspectedModel, side, tier)!.total }}
                    </td>
                    <td>{{ getTierMetric(inspectedModel, side, tier)!.total ? formatRatePercent(getTierMetric(inspectedModel, side, tier)!.rate) : '—' }}</td>
                    <td v-if="!getTierMetric(inspectedModel, side, tier)!.total">—</td>
                    <td v-else>
                      {{
                        formatCiRange(
                          getTierMetric(inspectedModel, side, tier)!.low,
                          getTierMetric(inspectedModel, side, tier)!.high,
                        )
                      }}
                    </td>
                    <td
                      :title="getTierStatusInfo(getTierMetric(inspectedModel, side, tier), tier).reason"
                    >
                      <span
                        class="status-tag"
                        :class="getTierStatusInfo(getTierMetric(inspectedModel, side, tier), tier).tone"
                      >
                        {{ getTierStatusInfo(getTierMetric(inspectedModel, side, tier), tier).label }}
                      </span>
                    </td>
                  </template>
                  <template v-else>
                    <td class="dim">—</td>
                    <td class="dim">—</td>
                    <td class="dim">—</td>
                    <td><span class="status-tag dim">无数据</span></td>
                  </template>
                </tr>
              </template>
            </tbody>
          </table>
        </div>
      </div>

      <p class="sub">
        验收门槛：每个合约、方向与档位至少需要 30 次样本外提醒，实际命中率达到对应档位目标，且 95% Wilson 置信区间下限至少 50%。未达标方向仅显示行情与趋势，不触发 B/S 提醒。
      </p>

      <div v-if="report.details" class="panel-card">
        <div class="line-between">
          <b>训练与滚动验证报告详情</b>
          <span class="sub">策略：{{ inspectedModel.strategy }} · 版本：{{ inspectedModel.version }}</span>
        </div>
        <RollingReport :report="report" :tier="store.threshold" />
      </div>
    </template>
  </div>
</template>

<style scoped>
.field-inline {
  display: inline-flex;
  align-items: center;
  gap: 7px;
}

.warn-line {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px solid var(--border-edge);
  font-size: 12px;
}

.job-box {
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px solid var(--border-edge);
}
</style>
