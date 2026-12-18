<script setup lang="ts">
import {
  AlertTriangle,
  ArrowRight,
  HelpCircle,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  Upload,
} from '@lucide/vue';
import { NInputNumber, NPopconfirm, NPopover } from 'naive-ui';
import { computed, ref, shallowRef, watch } from 'vue';
import { formatIpcError, ipcRequest } from '@/api/ipc';
import CoinBadge from '@/components/CoinBadge.vue';
import RollingReport from '@/components/RollingReport.vue';
import { useAppStore } from '@/stores/app';
import {
  TIERS,
  type Metrics,
  type ModelInfo,
  type ModelReport,
  type TierMetric,
  type TierValue,
} from '@/types/ipc';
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
  [
    currentSymbol,
    () => modelsForSymbol.value.map((m) => m.version).join(','),
    () => store.generation,
    retry,
  ],
  async ([symbol, versions], _, onCleanup) => {
    let stale = false;
    onCleanup(() => {
      stale = true;
    });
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
    onCleanup(() => {
      stale = true;
    });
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

function getSymbolAsideBadge(sym: string): { text: string; tone: string } {
  const jobEntry = findTrainingJob(store.jobs, sym);
  if (jobEntry) {
    const st = getJobState(jobEntry.job.status);
    if (st === 'running') {
      return { text: `${Math.round(clampProgress(jobEntry.job.progress))}%`, tone: 'gold' };
    }
    if (st === 'paused') {
      return { text: '暂停', tone: 'sky' };
    }
  }
  const active = store.models.find((m) => m.symbol === sym && m.active);
  if (active) return { text: active.version, tone: 'ok' };
  const pending = store.models.find((m) => m.symbol === sym && m.pending);
  if (pending) return { text: pending.version, tone: 'gold' };
  if ((store.dataMap[sym]?.count ?? 0) === 0) return { text: '未同步', tone: 'dim' };
  return { text: '—', tone: 'dim' };
}

function getTierMetric(
  model: ModelInfo | null,
  side: 'B' | 'S',
  tier: TierValue,
): TierMetric | null {
  if (!model) return null;
  const source =
    model.version === inspectedModel.value?.version
      ? report.value?.metrics
      : metrics.value[model.version];
  return source?.[side]?.[String(tier)] ?? null;
}

function getTierStatusInfo(
  metric: TierMetric | null,
  tier: TierValue,
): {
  label: string;
  tone: 'ok' | 'gold' | 'danger' | 'dim';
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
    return { label: '通过', tone: 'ok', reason: '满足样本量、命中率与 Wilson 下限要求' };
  }
  const reasons: string[] = [];
  if (metric.rate * 100 < tier) reasons.push(`命中率低于 ${tier}%`);
  if (metric.low < 0.5) reasons.push('95% 区间下限 < 50%');
  return {
    label: '未达标',
    tone: 'danger',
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
    if (m.total < 30) return `${name} ${m.total}次`;
    return `${name} ${m.passed ? '通过' : '未达'}(${m.hits}/${m.total})`;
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
  <div class="split-page training-page">
    <!-- Left Sidebar: Contracts + Model Versions -->
    <aside class="split-aside train-aside" aria-label="合约与模型版本导航">
      <div class="aside-pane contracts-pane">
        <div class="aside-pane-head">
          <span>合约列表</span>
          <span class="mono">{{ symbolOptions.length }}</span>
        </div>
        <div class="aside-pane-scroll">
          <button
            v-for="sym in symbolOptions"
            :key="sym"
            type="button"
            class="aside-row-btn"
            :class="{ active: sym === currentSymbol }"
            @click="currentSymbol = sym"
          >
            <CoinBadge :symbol="sym" :size="16" />
            <span class="aside-row-meta mono" :class="getSymbolAsideBadge(sym).tone">
              {{ getSymbolAsideBadge(sym).text }}
            </span>
          </button>
          <div v-if="symbolOptions.length === 0" class="aside-empty dim">暂无合约</div>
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
            :class="{ active: inspectedModel?.version === m.version }"
            @click="inspectedVersion = m.version"
          >
            <div class="version-top">
              <b class="mono">{{ m.version }}</b>
              <span v-if="m.active" class="status-tag ok">已启用</span>
              <span v-else-if="m.pending" class="status-tag gold">待接管</span>
              <span v-else class="status-tag sky">待审核</span>
            </div>
            <div class="version-sub dim mono">
              <span>{{ m.strategy }}</span>
              <span>{{ formatBeijingTime(m.created, 'MM/DD HH:mm') }}</span>
            </div>
            <div v-if="metrics[m.version]" class="version-metric dim mono">
              {{ store.threshold }}%: {{ formatVersionSummary(m) }}
            </div>
          </button>
          <div v-if="modelsForSymbol.length === 0" class="aside-empty dim">
            {{ currentSymbol ? '暂无训练版本' : '请先选择合约' }}
          </div>
        </div>
      </div>
    </aside>

    <!-- Right Workspace: Command Bar + Sealed Acceptance + Rolling Report -->
    <div class="split-main">
      <!-- 1. Compact Single-Row Training Command Bar -->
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

            <label class="field-inline">
              <span class="sub">试验</span>
              <n-input-number
                v-model:value="store.trainTrials"
                size="small"
                :min="1"
                :max="500"
                :step="5"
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

            <n-popover trigger="hover" placement="bottom-start" :style="{ maxWidth: '340px' }">
              <template #trigger>
                <button type="button" class="help-icon-btn" aria-label="训练规则说明">
                  <HelpCircle :size="13" aria-hidden="true" />
                </button>
              </template>
              <div class="popover-note">
                <b>FreqAI · CPU · 盯盘优先</b>
                <p>
                  基线策略使用本地指标并比较加入 CZSC 前后的表现。每折验证 90 天，最近 365 天封存验收。导入的 Python 文件会以当前用户身份执行，请只导入可信策略。
                </p>
              </div>
            </n-popover>
          </div>

          <div class="actions-row train-cmd-right">
            <input
              ref="fileInputRef"
              type="file"
              accept=".py"
              style="display: none"
              @change="handleStrategyFileSelected"
            />
            <button
              type="button"
              class="ui-btn"
              :disabled="store.isBusy('import_strategy', true)"
              @click="triggerImportClick"
            >
              <Upload :size="12" aria-hidden="true" />
              <span>导入 (.py)</span>
            </button>

            <button
              v-if="trainingJobState === 'running' && currentSymbol"
              type="button"
              class="ui-btn"
              :disabled="store.isBusy(`pause_train:${currentSymbol}`)"
              @click="store.pauseTrain(currentSymbol)"
            >
              <Pause :size="12" aria-hidden="true" />
              <span>暂停训练</span>
            </button>
            <button
              v-else-if="trainingJobState === 'paused' && currentSymbol"
              type="button"
              class="ui-btn strong"
              :disabled="store.isBusy(`resume_train:${currentSymbol}`)"
              @click="store.resumeTrain(currentSymbol)"
            >
              <Play :size="12" aria-hidden="true" />
              <span>继续训练</span>
            </button>
            <button
              v-else
              type="button"
              class="ui-btn strong"
              :disabled="
                !currentSymbol ||
                !store.selectedStrategy ||
                !hasLocalData ||
                !!symbolData?.gaps ||
                store.isBusy(`train:${currentSymbol}`)
              "
              @click="handleStartTrain"
            >
              <RotateCcw v-if="trainingJobState === 'error'" :size="12" aria-hidden="true" />
              <Play v-else :size="12" aria-hidden="true" />
              <span>{{ trainingJobState === 'error' ? '重新训练' : '启动训练' }}</span>
            </button>
          </div>
        </div>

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
            {{ currentSymbol }} 缺少 {{ symbolData.gaps }} 根 K 线，请先到数据管理补齐。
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

        <div v-if="trainingJobEntry && trainingJobState !== 'idle'" class="job-strip">
          <div class="line-between">
            <span class="mono actions-row" style="gap: 8px">
              <span
                class="status-tag"
                :class="
                  trainingJobState === 'running'
                    ? 'gold'
                    : trainingJobState === 'paused'
                      ? 'sky'
                      : trainingJobState === 'error'
                        ? 'danger'
                        : 'ok'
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
              <span>
                {{
                  Math.round(clampProgress(trainingJobEntry.job.progress, trainingJobState === 'done'))
                }}%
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

      <!-- 2. Sealed Validation Table -->
      <section class="flat-section">
        <div v-if="metricsError || reportError" class="danger-line">
          <span>{{ metricsError || reportError }}</span>
          <button type="button" class="ui-link" @click="retry++">重试</button>
        </div>

        <div v-else-if="modelsForSymbol.length === 0" class="empty-inline">
          <b>暂无已训练模型版本</b>
          <p class="sub sub-para">
            {{
              currentSymbol
                ? `合约 ${currentSymbol} 尚无训练完成的模型与封存验证报告。完成历史数据同步后，选择策略并点击「启动训练」。`
                : '请先添加或选择一个合约。'
            }}
          </p>
        </div>

        <div v-else-if="inspectedModel && !report" class="sub">正在读取验证报告…</div>

        <template v-else-if="inspectedModel && report">
          <div class="flat-sec-head">
            <div class="flat-sec-title-group">
              <ShieldCheck :size="15" class="gold" aria-hidden="true" />
              <h2 class="flat-sec-title mono">
                封存测试验收 · {{ inspectedModel.symbol }} · {{ inspectedModel.version }}
              </h2>
              <span v-if="inspectedModel.active" class="status-tag ok">当前盯盘</span>
              <span v-else-if="inspectedModel.pending" class="status-tag gold mono">
                将在 {{ nextEvalText }} 接管
              </span>
              <span v-else class="status-tag sky">待审核</span>

              <n-popover trigger="hover" placement="bottom-start" :style="{ maxWidth: '340px' }">
                <template #trigger>
                  <button type="button" class="help-icon-btn" aria-label="验收标准说明">
                    <HelpCircle :size="13" aria-hidden="true" />
                  </button>
                </template>
                <div class="popover-note">
                  <b>封存测试验收标准</b>
                  <p>
                    每个合约、方向与档位至少需要 30 次样本外提醒，实际命中率达到对应档位目标，且 95% Wilson 置信区间下限至少 50%。未达标方向仅显示行情与趋势，不触发 B/S 提醒。
                  </p>
                </div>
              </n-popover>
            </div>

            <div class="actions-row">
              <label class="field-inline">
                <span class="sub">提醒门槛</span>
                <select
                  :value="store.threshold"
                  class="ui-select mono"
                  aria-label="全局提醒门槛"
                  @change="handleThresholdChange"
                >
                  <option v-for="tier in TIERS" :key="tier" :value="tier">{{ tier }}%</option>
                </select>
              </label>

              <n-popconfirm
                v-if="!inspectedModel.active && !inspectedModel.pending"
                positive-text="确认下次收盘启用"
                negative-text="取消"
                @positive-click="store.activateModel(inspectedModel.symbol, inspectedModel.version)"
              >
                <template #trigger>
                  <button
                    type="button"
                    class="ui-btn strong"
                    :disabled="
                      store.isBusy(`activate:${inspectedModel.symbol}:${inspectedModel.version}`) ||
                      !anyDirectionPassedAtThreshold(inspectedModel, store.threshold)
                    "
                    :title="
                      anyDirectionPassedAtThreshold(inspectedModel, store.threshold)
                        ? '确认后将在下一根 15 分钟 K 线收盘接管'
                        : `该版本在 ${store.threshold}% 档位没有通过验收的方向，无法启用`
                    "
                  >
                    启用版本
                  </button>
                </template>
                <span>
                  确认启用 {{ inspectedModel.symbol }} {{ inspectedModel.version }}？将在下一根 15
                  分钟 K 线收盘（{{ nextEvalText }}）接管盯盘。
                </span>
              </n-popconfirm>
            </div>
          </div>

          <div class="flat-table-frame">
            <div class="table-scroll">
              <table class="data-table flat-table">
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
                          当前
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
                        <td>
                          {{
                            getTierMetric(inspectedModel, side, tier)!.total
                              ? formatRatePercent(getTierMetric(inspectedModel, side, tier)!.rate)
                              : '—'
                          }}
                        </td>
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
                          :title="
                            getTierStatusInfo(getTierMetric(inspectedModel, side, tier), tier)
                              .reason
                          "
                        >
                          <span
                            class="status-tag"
                            :class="
                              getTierStatusInfo(getTierMetric(inspectedModel, side, tier), tier)
                                .tone
                            "
                          >
                            {{
                              getTierStatusInfo(getTierMetric(inspectedModel, side, tier), tier)
                                .label
                            }}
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
        </template>
      </section>

      <!-- 3. Rolling Validation Details -->
      <section v-if="inspectedModel && report && report.details" class="flat-section">
        <div class="flat-sec-head">
          <h2 class="flat-sec-title">滚动验证与窗口对比</h2>
          <span class="sub mono">
            策略：{{ inspectedModel.strategy }} · 版本：{{ inspectedModel.version }}
          </span>
        </div>
        <RollingReport :report="report" :tier="store.threshold" />
      </section>
    </div>
  </div>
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
}

.version-sub {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 10.5px;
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
  gap: 10px;
}

.train-cmd-right {
  gap: 8px;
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

.danger-line {
  display: flex;
  align-items: center;
  gap: 10px;
  color: var(--danger);
  font-size: 12.5px;
}

.empty-inline {
  padding: 8px 0;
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
