<script setup lang="ts">
import {
  AlertTriangle,
  CheckCircle2,
  Copy,
  Cpu,
  Database,
  Download,
  FolderOpen,
  HelpCircle,
  Loader2,
  Monitor,
  Moon,
  Palette,
  PanelTop,
  Pause,
  PauseCircle,
  Play,
  RotateCcw,
  ScrollText,
  Sun,
  Trash2,
  Upload,
} from '@lucide/vue';
import { NInputNumber, NPopconfirm, NPopover, NSwitch } from 'naive-ui';
import { type Component, computed, onBeforeUnmount, onMounted, ref } from 'vue';
import {
  clearLog,
  formatIpcError,
  getLogsInfo,
  openLogsDir,
  readLogTail,
  type LogStreamName,
  type LogsInfo,
} from '@/api/ipc';
import CoinBadge from '@/components/CoinBadge.vue';
import SegmentedControl from '@/components/SegmentedControl.vue';
import TrainingHistory from '@/components/TrainingHistory.vue';
import { useAppStore } from '@/stores/app';
import { usePrefsStore } from '@/stores/prefs';
import { TIERS } from '@/types/ipc';
import { clampProgress, formatUtcDate, getDataState } from '@/utils/format';
import type { ColorScheme, ThemeMode } from '@/utils/theme';

type SettingsSectionId = 'data' | 'appearance' | 'ticker' | 'train' | 'logs';

const store = useAppStore();
const prefs = usePrefsStore();

const NAV_ITEMS: readonly { id: SettingsSectionId; label: string; icon: Component }[] = [
  { id: 'data', label: '数据管理', icon: Database },
  { id: 'appearance', label: '外观与配色', icon: Palette },
  { id: 'ticker', label: '悬浮条与提醒', icon: PanelTop },
  { id: 'train', label: '训练与策略', icon: Cpu },
  { id: 'logs', label: '日志与诊断', icon: ScrollText },
];

const THEME_OPTIONS: readonly { value: ThemeMode; label: string; icon: typeof Monitor }[] = [
  { value: 'system', label: '跟随系统', icon: Monitor },
  { value: 'dark', label: '暗色', icon: Moon },
  { value: 'light', label: '亮色', icon: Sun },
];

const COLOR_SCHEME_OPTIONS: readonly {
  key: ColorScheme;
  label: string;
  sub: string;
  upClass: string;
  downClass: string;
}[] = [
  {
    key: 'us',
    label: '绿涨红跌',
    sub: '加密惯例',
    upClass: 'swatch-green',
    downClass: 'swatch-red',
  },
  {
    key: 'cn',
    label: '红涨绿跌',
    sub: 'A 股惯例',
    upClass: 'swatch-red',
    downClass: 'swatch-green',
  },
];

const activeSection = ref<SettingsSectionId>('data');
const mainScrollRef = ref<HTMLElement | null>(null);
const sectionEls = ref<Partial<Record<SettingsSectionId, HTMLElement>>>({});
const confirmDeleteSymbol = ref<string>('');
const fileInputRef = ref<HTMLInputElement | null>(null);
const pendingStrategyOverwrite = ref<{
  name: string;
  source: string;
  filename: string;
} | null>(null);
const logsInfo = ref<LogsInfo | null>(null);
const activeLogName = ref<LogStreamName>('desktop');
const logContent = ref('');
const logSize = ref(0);
const logLoading = ref(false);
const logError = ref('');
let confirmTimer: number | null = null;

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

async function refreshLogs(target: LogStreamName = activeLogName.value): Promise<void> {
  activeLogName.value = target;
  logLoading.value = true;
  logError.value = '';
  try {
    const [info, tail] = await Promise.all([getLogsInfo(), readLogTail(target, 250)]);
    logsInfo.value = info;
    logContent.value = tail.content;
    logSize.value = tail.size;
  } catch (err) {
    logError.value = formatIpcError(err);
  } finally {
    logLoading.value = false;
  }
}

async function handleOpenLogsDir(): Promise<void> {
  try {
    await openLogsDir();
  } catch (err) {
    store.setFeedback(formatIpcError(err), 'error');
  }
}

async function handleCopyText(text: string, label: string): Promise<void> {
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    store.setFeedback(`已复制${label}`, 'success');
  } catch (err) {
    store.setFeedback(`复制失败：${formatIpcError(err)}`, 'error');
  }
}

async function handleClearLog(): Promise<void> {
  try {
    await clearLog(activeLogName.value);
    store.setFeedback(`已清空 ${activeLogName.value}.log`, 'success');
    await refreshLogs(activeLogName.value);
  } catch (err) {
    store.setFeedback(formatIpcError(err), 'error');
  }
}

onMounted(() => {
  void refreshLogs('desktop');
});

function setSectionRef(id: SettingsSectionId, el: unknown) {
  if (el instanceof HTMLElement) {
    sectionEls.value[id] = el;
  }
}

function scrollToSection(id: SettingsSectionId) {
  activeSection.value = id;
  const target = sectionEls.value[id];
  if (target) {
    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

function handleMainScroll() {
  const container = mainScrollRef.value;
  if (!container) return;
  if (container.scrollTop + container.clientHeight >= container.scrollHeight - 6) {
    activeSection.value = NAV_ITEMS[NAV_ITEMS.length - 1].id;
    return;
  }
  const top = container.scrollTop + 28;
  let current: SettingsSectionId = 'data';
  for (const item of NAV_ITEMS) {
    const el = sectionEls.value[item.id];
    if (el && el.offsetTop <= top) {
      current = item.id;
    }
  }
  activeSection.value = current;
}

const allDataSymbols = computed(() => {
  return Array.from(new Set([...store.watchlist, ...Object.keys(store.dataMap)]));
});

const syncableCount = computed(() => store.checkedSymbols.size);
const builtinStrategySet = computed(() => new Set(store.builtinStrategies));

function isBuiltinStrategy(name: string): boolean {
  return builtinStrategySet.value.has(name);
}

function isCheckDisabled(symbol: string): boolean {
  if (!store.watchlist.includes(symbol)) return true;
  const st = getDataState(store.dataMap[symbol]);
  return st === 'syncing' || st === 'paused';
}

function requestDeleteConfirm(symbol: string) {
  confirmDeleteSymbol.value = symbol;
  if (confirmTimer !== null) window.clearTimeout(confirmTimer);
  confirmTimer = window.setTimeout(() => {
    confirmDeleteSymbol.value = '';
  }, 4500);
}

async function confirmDelete(symbol: string) {
  confirmDeleteSymbol.value = '';
  if (confirmTimer !== null) {
    window.clearTimeout(confirmTimer);
    confirmTimer = null;
  }
  await store.deleteSymbolData(symbol);
}

onBeforeUnmount(() => {
  if (confirmTimer !== null) window.clearTimeout(confirmTimer);
});

async function handleSyncSelected() {
  const list = Array.from(store.checkedSymbols);
  await store.syncSymbols(list);
}

async function handleThresholdChange(e: Event) {
  const val = Number((e.target as HTMLSelectElement).value);
  await store.setThreshold(val);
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
  <div class="split-page settings-page">
    <aside class="split-aside settings-aside" aria-label="设置分区导航">
      <div class="aside-group-title">设置</div>
      <nav class="aside-nav">
        <button
          v-for="item in NAV_ITEMS"
          :key="item.id"
          type="button"
          class="aside-nav-item"
          :class="{ active: activeSection === item.id }"
          @click="scrollToSection(item.id)"
        >
          <component :is="item.icon" :size="14" aria-hidden="true" />
          <span>{{ item.label }}</span>
          <span
            v-if="item.id === 'data' && store.activeSyncCount > 0"
            class="tab-dot"
            title="有历史数据正在同步"
          />
        </button>
      </nav>
      <div class="aside-foot mono dim">
        <span>OKX USDT · 15m</span>
      </div>
    </aside>

    <div ref="mainScrollRef" class="split-main" @scroll="handleMainScroll">
      <!-- 1. Data Management -->
      <section :ref="(el) => setSectionRef('data', el)" class="flat-section">
        <div class="flat-sec-head">
          <div class="flat-sec-title-group">
            <h2 class="flat-sec-title">数据管理</h2>
            <span class="sub">OKX 15 分钟 OHLCV · 本地聚合 4 小时与日线</span>
            <n-popover trigger="hover" placement="bottom-start" :style="{ maxWidth: '340px' }">
              <template #trigger>
                <button type="button" class="help-icon-btn" aria-label="本地历史数据说明">
                  <HelpCircle :size="13" aria-hidden="true" />
                </button>
              </template>
              <div class="popover-note">
                <b>本地历史数据说明</b>
                <p>
                  未下载历史数据的合约在联网时仍可直接在线预览各周期 K 线（不写入本地缓存）。勾选合约并同步后，将拉取 OKX 可获得的完整 15 分钟历史并本地聚合 4 小时与日线，用于离线看盘、信号回放与模型训练。移除自选只停止盯盘并从悬浮条隐藏，本地数据仍保留在此管理。
                </p>
              </div>
            </n-popover>
          </div>

          <div class="actions-row">
            <button type="button" class="ui-link dim" @click="store.selectAllSyncable">
              全选可同步
            </button>
            <button
              v-if="syncableCount > 0"
              type="button"
              class="ui-link dim"
              @click="store.clearChecked"
            >
              清空
            </button>
            <button
              type="button"
              class="ui-btn strong"
              :disabled="syncableCount === 0 || store.isBusy('sync')"
              @click="handleSyncSelected"
            >
              <Download :size="12" aria-hidden="true" />
              <span>同步所选 (<span class="mono">{{ syncableCount }}</span>)</span>
            </button>
          </div>
        </div>

        <div v-if="allDataSymbols.length > 0" class="flat-table-frame">
          <div class="table-scroll">
            <table class="data-table flat-table">
              <thead>
                <tr>
                  <th>选择合约</th>
                  <th class="extra-col">本地覆盖范围 (UTC)</th>
                  <th>缺口</th>
                  <th>同步进度 / 状态</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="sym in allDataSymbols" :key="sym">
                  <td>
                    <label class="check-row">
                      <input
                        type="checkbox"
                        :checked="store.checkedSymbols.has(sym)"
                        :disabled="isCheckDisabled(sym)"
                        @change="(e) => store.toggleChecked(sym, (e.target as HTMLInputElement).checked)"
                      />
                      <CoinBadge :symbol="sym" :size="17" />
                      <span v-if="!store.watchlist.includes(sym)" class="status-tag dim">
                        已移出自选
                      </span>
                    </label>
                  </td>
                  <td class="extra-col dim">
                    <template v-if="store.dataMap[sym]?.start && store.dataMap[sym]?.end">
                      {{ formatUtcDate(store.dataMap[sym].start) }} 至
                      {{ formatUtcDate(store.dataMap[sym].end) }}
                      <span class="minor">({{ store.dataMap[sym].count.toLocaleString() }} 根)</span>
                    </template>
                    <span v-else-if="(store.dataMap[sym]?.count ?? 0) > 0">
                      {{ store.dataMap[sym].count.toLocaleString() }} 根
                    </span>
                    <span v-else>—</span>
                  </td>
                  <td>
                    <template v-if="(store.dataMap[sym]?.count ?? 0) > 0">
                      <span :class="store.dataMap[sym].gaps > 0 ? 'gold' : 'dim'">
                        {{ store.dataMap[sym].gaps }}
                      </span>
                    </template>
                    <span v-else class="dim">—</span>
                  </td>
                  <td>
                    <template v-if="getDataState(store.dataMap[sym]) === 'syncing'">
                      <div class="progress-cell">
                        <span class="gold status-inline mono">
                          <Loader2 :size="12" class="spin" aria-hidden="true" />
                          同步中 {{ Math.round(clampProgress(store.dataMap[sym]?.progress)) }}%
                        </span>
                        <span class="progress-track">
                          <i
                            class="progress-fill"
                            :style="{ width: `${clampProgress(store.dataMap[sym]?.progress)}%` }"
                          />
                        </span>
                      </div>
                    </template>
                    <template v-else-if="getDataState(store.dataMap[sym]) === 'paused'">
                      <div class="progress-cell">
                        <span class="sky status-inline mono">
                          <PauseCircle :size="12" aria-hidden="true" />
                          已暂停 {{ Math.round(clampProgress(store.dataMap[sym]?.progress)) }}%
                        </span>
                        <span class="progress-track">
                          <i
                            class="progress-fill"
                            :style="{ width: `${clampProgress(store.dataMap[sym]?.progress)}%` }"
                          />
                        </span>
                      </div>
                    </template>
                    <template v-else-if="getDataState(store.dataMap[sym]) === 'error'">
                      <span class="danger status-inline" :title="store.dataMap[sym]?.error">
                        <AlertTriangle :size="12" aria-hidden="true" />
                        同步失败{{ store.dataMap[sym]?.error ? `：${store.dataMap[sym].error}` : '' }}
                      </span>
                    </template>
                    <template v-else-if="getDataState(store.dataMap[sym]) === 'synced'">
                      <span class="status-tag ok">
                        <CheckCircle2 :size="11" aria-hidden="true" />
                        已同步
                      </span>
                    </template>
                    <template v-else>
                      <span class="dim">待下载</span>
                    </template>
                  </td>
                  <td>
                    <div class="actions-row" style="justify-content: flex-end">
                      <button
                        v-if="getDataState(store.dataMap[sym]) === 'syncing'"
                        type="button"
                        class="ui-link"
                        :disabled="store.isBusy(`pause_sync:${sym}`)"
                        @click="store.pauseSync(sym)"
                      >
                        <Pause :size="12" aria-hidden="true" />
                        暂停
                      </button>
                      <button
                        v-else-if="getDataState(store.dataMap[sym]) === 'paused'"
                        type="button"
                        class="ui-link"
                        :disabled="store.isBusy(`resume_sync:${sym}`)"
                        @click="store.resumeSync(sym)"
                      >
                        <Play :size="12" aria-hidden="true" />
                        续传
                      </button>
                      <button
                        v-else-if="getDataState(store.dataMap[sym]) === 'error'"
                        type="button"
                        class="ui-link gold"
                        :disabled="store.isBusy('sync')"
                        @click="store.syncSymbols([sym])"
                      >
                        <RotateCcw :size="12" aria-hidden="true" />
                        重试
                      </button>

                      <template
                        v-if="
                          (store.dataMap[sym]?.count ?? 0) > 0 &&
                          getDataState(store.dataMap[sym]) !== 'syncing' &&
                          getDataState(store.dataMap[sym]) !== 'paused'
                        "
                      >
                        <button
                          v-if="confirmDeleteSymbol === sym"
                          type="button"
                          class="ui-link danger"
                          :disabled="store.isBusy(`delete_data:${sym}`)"
                          @click="confirmDelete(sym)"
                        >
                          <Trash2 :size="12" aria-hidden="true" />
                          确认删除历史（保留研究快照）
                        </button>
                        <button
                          v-else
                          type="button"
                          class="ui-link dim"
                          @click="requestDeleteConfirm(sym)"
                        >
                          <Trash2 :size="12" aria-hidden="true" />
                          删除数据
                        </button>
                      </template>
                      <span v-else-if="getDataState(store.dataMap[sym]) === 'empty'" class="dim">
                        —
                      </span>
                    </div>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <p v-else class="sub">
          暂无可管理的历史数据，请先在「自选看盘」中添加至少一个合约。
        </p>
      </section>

      <!-- 2. Appearance & Color Scheme -->
      <section :ref="(el) => setSectionRef('appearance', el)" class="flat-section">
        <div class="flat-sec-head">
          <h2 class="flat-sec-title">外观与配色</h2>
        </div>

        <div class="flat-pref-list">
          <div class="flat-pref-row">
            <div class="pref-label">
              <span class="pref-title">界面主题</span>
              <span class="pref-desc">默认跟随系统深浅模式，主窗口、标题栏与悬浮条同步切换</span>
            </div>
            <div class="pref-control">
              <SegmentedControl
                :model-value="prefs.themeMode"
                :options="THEME_OPTIONS"
                label="界面主题"
                small
                @update:model-value="prefs.setThemeMode"
              />
            </div>
          </div>

          <div class="flat-pref-row">
            <div class="pref-label">
              <span class="pref-title">涨跌配色</span>
              <span class="pref-desc">自选列表、K 线、副图柱体、趋势与 B/S 信号同步切换</span>
            </div>
            <div class="pref-control">
              <div class="scheme-inline-group" role="radiogroup" aria-label="涨跌配色">
                <button
                  v-for="opt in COLOR_SCHEME_OPTIONS"
                  :key="opt.key"
                  type="button"
                  role="radio"
                  class="scheme-chip"
                  :class="{ on: prefs.colorScheme === opt.key }"
                  :aria-checked="prefs.colorScheme === opt.key"
                  @click="prefs.setColorScheme(opt.key)"
                >
                  <span class="cc-radio" aria-hidden="true" />
                  <span class="cc-name">{{ opt.label }}</span>
                  <span class="scheme-swatches mono">
                    <span class="cc-pill" :class="opt.upClass">↑+</span>
                    <span class="cc-pill" :class="opt.downClass">↓-</span>
                  </span>
                </button>
              </div>
            </div>
          </div>
        </div>
      </section>

      <!-- 3. Ticker & Alert -->
      <section :ref="(el) => setSectionRef('ticker', el)" class="flat-section">
        <div class="flat-sec-head">
          <h2 class="flat-sec-title">悬浮条与提醒</h2>
        </div>

        <div class="flat-pref-list">
          <div class="flat-pref-row">
            <div class="pref-label">
              <span class="pref-title">显示悬浮行情条</span>
              <span class="pref-desc">与托盘菜单的「显示/隐藏悬浮条」保持同步</span>
            </div>
            <div class="pref-control">
              <n-switch
                :value="store.tickerVisible"
                size="small"
                :loading="store.isBusy('set_ticker')"
                aria-label="显示悬浮行情条"
                @update:value="(val: boolean) => store.toggleTickerWindow(val)"
              />
            </div>
          </div>

          <div class="flat-pref-row">
            <div class="pref-label">
              <span class="pref-title">悬浮条透明背景</span>
              <span class="pref-desc">开启后隐藏圆角底板与边框，仅保留文字浮于桌面</span>
            </div>
            <div class="pref-control">
              <n-switch
                :value="prefs.tickerTransparent"
                size="small"
                aria-label="悬浮条透明背景"
                @update:value="(val: boolean) => prefs.setTickerTransparent(val)"
              />
            </div>
          </div>

          <div class="ticker-preview-strip">
            <div class="ticker-preview-canvas">
              <div
                class="ticker-preview-pill mono"
                :class="{ bare: prefs.tickerTransparent }"
              >
                <div class="tp-row">
                  <CoinBadge symbol="BTC" :size="14" />
                  <b>96,420.5</b>
                  <span class="gain">+2.48%</span>
                  <span class="gain">↑ 上涨</span>
                </div>
                <div class="tp-row">
                  <CoinBadge symbol="ETH" :size="14" />
                  <b>3,412.80</b>
                  <span class="loss">-1.36%</span>
                  <span class="loss">↓ 下跌</span>
                </div>
              </div>
            </div>
          </div>

          <div class="flat-pref-row">
            <div class="pref-label">
              <span class="pref-title">全局 B/S 提醒门槛</span>
              <span class="pref-desc">仅达到所选命中率档位且通过验收的方向会触发提醒</span>
            </div>
            <div class="pref-control">
              <select
                :value="store.threshold"
                class="ui-select mono"
                aria-label="设置提醒门槛"
                @change="handleThresholdChange"
              >
                <option v-for="tier in TIERS" :key="tier" :value="tier">{{ tier }}%</option>
              </select>
            </div>
          </div>
        </div>

        <p class="flat-footnote">
          提示：右键悬浮条可快速切换透明/不透明样式或隐藏；左键托盘图标唤起或隐藏主界面，右键托盘开关悬浮条或退出。
        </p>
      </section>

      <!-- 4. Training & Strategy -->
      <section :ref="(el) => setSectionRef('train', el)" class="flat-section">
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
              @update:show="(show: boolean) => { if (!show) pendingStrategyOverwrite = null; }"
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
              <span
                class="status-tag"
                :class="isBuiltinStrategy(st) ? 'sky' : 'gold'"
              >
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
      </section>

      <!-- 5. Logs & Diagnostics -->
      <section :ref="(el) => setSectionRef('logs', el)" class="flat-section">
        <div class="flat-sec-head">
          <div class="flat-sec-title-group">
            <h2 class="flat-sec-title">日志与诊断</h2>
            <span class="sub">自动轮转（单文件 5 MB，最多保留 2 份备份），不记录令牌与高频行情</span>
          </div>
          <div class="actions-row">
            <button type="button" class="ui-btn" :disabled="logLoading" @click="refreshLogs(activeLogName)">
              <RotateCcw :size="12" aria-hidden="true" />
              <span>刷新</span>
            </button>
            <button type="button" class="ui-btn" @click="handleOpenLogsDir">
              <FolderOpen :size="12" aria-hidden="true" />
              <span>打开日志目录</span>
            </button>
          </div>
        </div>

        <div class="logs-meta-row">
          <code class="logs-dir mono">{{ logsInfo?.dir || '正在读取日志目录…' }}</code>
          <button
            type="button"
            class="ui-link"
            :disabled="!logsInfo?.dir"
            @click="handleCopyText(logsInfo?.dir || '', '日志目录路径')"
          >
            <Copy :size="11" aria-hidden="true" />
            <span>复制路径</span>
          </button>
        </div>

        <div class="logs-toolbar">
          <div class="actions-row" style="gap: 6px">
            <button
              type="button"
              class="ui-btn"
              :class="{ active: activeLogName === 'desktop' }"
              @click="refreshLogs('desktop')"
            >
              <span>desktop.log</span>
              <span class="sub mono">桌面/IPC</span>
            </button>
            <button
              type="button"
              class="ui-btn"
              :class="{ active: activeLogName === 'engine' }"
              @click="refreshLogs('engine')"
            >
              <span>engine.log</span>
              <span class="sub mono">Python 引擎</span>
            </button>
            <span class="sub mono">{{ formatBytes(logSize) }} · 最近 250 行</span>
          </div>
          <div class="actions-row" style="gap: 8px">
            <button
              type="button"
              class="ui-link"
              :disabled="!logContent"
              @click="handleCopyText(logContent, '当前日志内容')"
            >
              <Copy :size="11" aria-hidden="true" />
              <span>复制内容</span>
            </button>
            <n-popconfirm
              positive-text="确认清空"
              negative-text="取消"
              @positive-click="handleClearLog"
            >
              <template #trigger>
                <button type="button" class="ui-link danger">清空</button>
              </template>
              <span>确认清空 {{ activeLogName }}.log 及其轮转备份？此操作无法撤销。</span>
            </n-popconfirm>
          </div>
        </div>

        <div v-if="logError" class="sub danger">{{ logError }}</div>
        <pre v-else class="logs-viewer mono">{{ logContent || (logLoading ? '正在读取日志…' : '暂无日志记录') }}</pre>
      </section>
    </div>
  </div>
</template>

<style scoped>
.settings-aside {
  width: 176px;
}

.aside-group-title {
  padding: 12px 14px 6px;
  font-size: 11px;
  font-weight: 600;
  color: var(--text-muted);
  letter-spacing: 0.02em;
}

.aside-nav {
  flex: 1 1 auto;
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 4px 8px;
}

.aside-nav-item {
  position: relative;
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
  padding: 7px 10px;
  border-radius: var(--radius-ui);
  color: var(--text-dim);
  font-size: 12.5px;
  font-weight: 500;
  text-align: left;
}

.aside-nav-item:hover {
  color: var(--text-light);
  background: var(--bg-row-hover);
}

.aside-nav-item.active {
  color: var(--text-light);
  background: var(--bg-row-chosen);
  font-weight: 600;
  box-shadow: inset 2px 0 0 var(--cta-bg);
}

.aside-foot {
  padding: 8px 14px;
  border-top: 1px solid var(--border-edge);
  font-size: 11px;
}

.check-row {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  cursor: pointer;
}

.check-row input[type='checkbox'] {
  accent-color: var(--gold);
  margin: 0;
  cursor: pointer;
}

.status-inline {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.progress-cell {
  display: inline-flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 4px;
}

.flat-pref-list {
  display: flex;
  flex-direction: column;
}

.flat-pref-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 10px 0;
  border-top: 1px solid var(--border-edge);
}

.flat-pref-row:first-child {
  padding-top: 2px;
  border-top: 0;
}

.pref-label {
  display: flex;
  flex-direction: column;
  gap: 2px;
  flex: 1 1 auto;
  min-width: 0;
}

.pref-control {
  flex: 0 0 auto;
  display: inline-flex;
  align-items: center;
  justify-content: flex-end;
}

.pref-title {
  font-size: 12.5px;
  font-weight: 500;
  color: var(--text-light);
}

.pref-desc {
  font-size: 11.5px;
  color: var(--text-dim);
}

.scheme-inline-group {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.scheme-chip {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 10px;
  border-radius: var(--radius-ui);
  border: 1px solid var(--border-ctrl);
  background: var(--bg-elevated);
  color: var(--text-light);
  font-size: 12px;
}

.scheme-chip:hover {
  border-color: var(--text-muted);
}

.scheme-chip.on {
  border-color: var(--border-ctrl);
  background: var(--bg-card);
  box-shadow: none;
}

.cc-radio {
  position: relative;
  width: 12px;
  height: 12px;
  border-radius: 50%;
  border: 1.5px solid var(--border-ctrl);
  flex: none;
}

.scheme-chip.on .cc-radio {
  border-color: var(--text-light);
}

.scheme-chip.on .cc-radio::after {
  content: '';
  position: absolute;
  inset: 2px;
  border-radius: 50%;
  background: var(--text-light);
}

.cc-name {
  font-weight: 600;
}

.scheme-swatches {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.cc-pill {
  padding: 1px 5px;
  border-radius: 3px;
  font-size: 11px;
  font-weight: 600;
}

.swatch-green {
  color: var(--swatch-green);
  background: var(--swatch-green-bg);
}

.swatch-red {
  color: var(--swatch-red);
  background: var(--swatch-red-bg);
}

.ticker-preview-strip {
  padding: 0 0 10px;
}

.ticker-preview-canvas {
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 8px 12px;
  border-radius: var(--radius-ui);
  border: 1px solid var(--border-edge);
  background-color: var(--bg-elevated);
  background-image:
    linear-gradient(45deg, var(--bg-thead) 25%, transparent 25%),
    linear-gradient(-45deg, var(--bg-thead) 25%, transparent 25%),
    linear-gradient(45deg, transparent 75%, var(--bg-thead) 75%),
    linear-gradient(-45deg, transparent 75%, var(--bg-thead) 75%);
  background-size: 12px 12px;
  background-position: 0 0, 0 6px, 6px -6px, -6px 0;
}

.ticker-preview-pill {
  width: 100%;
  max-width: 310px;
  padding: 3px 11px;
  border-radius: 8px;
  background: var(--ticker-bg);
  border: 1px solid var(--ticker-border);
  font-size: 11.5px;
  color: var(--text-light);
  transition: background-color 0.14s ease, border-color 0.14s ease;
}

.ticker-preview-pill.bare {
  background: transparent;
  border-color: transparent;
  border-radius: 0;
  text-shadow: var(--ticker-shadow);
}

.tp-row {
  display: grid;
  grid-template-columns: 1fr auto auto auto;
  align-items: center;
  gap: 10px;
  height: 22px;
  text-align: right;
}

.tp-row + .tp-row {
  border-top: 1px solid var(--ticker-divider);
}

.ticker-preview-pill.bare .tp-row + .tp-row {
  border-top-color: transparent;
}

.flat-footnote {
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px solid var(--border-edge);
  font-size: 11px;
  color: var(--text-muted);
}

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

.logs-meta-row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 8px;
}

.logs-dir {
  flex: 1 1 240px;
  min-width: 0;
  padding: 5px 8px;
  border-radius: var(--radius-ui);
  border: 1px solid var(--border-edge);
  background: var(--bg-code);
  font-size: 11px;
  word-break: break-all;
}

.logs-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 8px;
}

.logs-viewer {
  margin: 0;
  padding: 10px 12px;
  max-height: 280px;
  overflow: auto;
  border-radius: var(--radius-ui);
  border: 1px solid var(--border-edge);
  background: var(--bg-code);
  color: var(--text-light);
  font-size: 11px;
  line-height: 1.5;
  white-space: pre-wrap;
  word-break: break-all;
}

@media (max-width: 780px) {
  .settings-aside {
    width: 100%;
    border-right: 0;
    border-bottom: 1px solid var(--border-edge);
  }
  .aside-group-title,
  .aside-foot {
    display: none;
  }
  .aside-nav {
    flex-direction: row;
    overflow-x: auto;
    padding: 6px 10px;
  }
  .aside-nav-item {
    width: auto;
    white-space: nowrap;
  }
  .aside-nav-item.active {
    box-shadow: inset 0 -2px 0 var(--cta-bg);
  }
  .flat-pref-row {
    flex-wrap: wrap;
    gap: 10px;
  }
  .strategies-row {
    margin-left: 0;
  }
}
</style>
