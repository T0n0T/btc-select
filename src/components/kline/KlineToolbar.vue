<script setup lang="ts">
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Eye,
  EyeOff,
  Loader2,
  Plus,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
} from '@lucide/vue';
import { NInputNumber, NPopover } from 'naive-ui';
import { computed, onBeforeUnmount, ref, watch } from 'vue';
import { isDesktopRuntime } from '@/api/ipc';
import { useImportedIndicatorsStore } from '@/stores/importedIndicators';
import { usePrefsStore } from '@/stores/prefs';
import type { Candle, Period } from '@/types/ipc';
import { formatPrice, formatUtcDateTime } from '@/utils/format';
import {
  formatIndicatorValue,
  formatKdjValue,
  MAX_MA_LINES,
  MAX_MA_PERIOD,
  MIN_MA_PERIOD,
  pickNextMaPeriod,
  type KdjPoint,
  type MacdPoint,
  type MaLineConfig,
  type MaType,
} from '@/utils/indicators';
import { type SubIndicator } from '@/utils/theme';

interface MaLegendItem {
  cfg: MaLineConfig;
  label: string;
  value: number | null;
}

const SUB_OPTIONS: readonly { value: SubIndicator; label: string; icon: typeof BarChart3 }[] = [
  { value: 'VOL', label: '成交量', icon: BarChart3 },
  { value: 'MACD', label: 'MACD', icon: Activity },
  { value: 'KDJ', label: 'KDJ', icon: Activity },
];

const props = withDefaults(
  defineProps<{
    visible: boolean;
    symbol: string;
    period: Period;
    displayBar: Candle | null;
    maLegendItems: readonly MaLegendItem[];
    displayMacd: MacdPoint | null;
    displayKdj: KdjPoint | null;
    latestBar: Candle | null;
    latestMacd: MacdPoint | null;
    formulaPopoverOpen?: boolean;
    pickingFormula?: boolean;
    formulaImportError?: string;
    formulaRuntimeError?: string;
  }>(),
  {
    formulaPopoverOpen: false,
    pickingFormula: false,
    formulaImportError: '',
    formulaRuntimeError: '',
  },
);

const emit = defineEmits<{
  'update:formulaPopoverOpen': [open: boolean];
  'pick-formula': [];
  'formula-file-change': [event: Event];
  'activate-formula': [id: string];
  'deactivate-formula': [];
  'remove-formula': [id: string];
}>();

const prefs = usePrefsStore();
const importedIndicators = useImportedIndicatorsStore();

const activeImportedRecord = computed(() => importedIndicators.activeRecord);
const formulaOpen = computed({
  get: () => props.formulaPopoverOpen,
  set: (open: boolean) => emit('update:formulaPopoverOpen', open),
});

const maPopoverOpen = ref(false);
const formulaFileInputRef = ref<HTMLInputElement | null>(null);
const newMaType = ref<MaType>('MA');
const newMaPeriod = ref<number>(pickNextMaPeriod(prefs.maLines));

const displayBarPct = computed(() => {
  const bar = props.displayBar;
  if (!bar || !Number.isFinite(bar.open) || bar.open === 0) return null;
  return ((bar.close - bar.open) / bar.open) * 100;
});

const canAddMa = computed(() => prefs.maLines.length < MAX_MA_LINES);

function handleAddMa() {
  if (!canAddMa.value) return;
  const added = prefs.addMaLine(newMaPeriod.value, newMaType.value);
  if (added) {
    newMaPeriod.value = pickNextMaPeriod(prefs.maLines);
  }
}

function handleMaPeriodUpdate(id: string, value: number | null) {
  if (value === null || !Number.isFinite(value)) return;
  prefs.updateMaLine(id, { period: value });
}

function handleResetMa() {
  prefs.resetMaLines();
  newMaPeriod.value = pickNextMaPeriod(prefs.maLines);
}

function handleMaPopoverKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape' && maPopoverOpen.value) {
    event.preventDefault();
    event.stopPropagation();
    maPopoverOpen.value = false;
  }
}

watch(maPopoverOpen, (open) => {
  if (open) {
    window.addEventListener('keydown', handleMaPopoverKeydown, true);
  } else {
    window.removeEventListener('keydown', handleMaPopoverKeydown, true);
  }
});

onBeforeUnmount(() => {
  window.removeEventListener('keydown', handleMaPopoverKeydown, true);
});

function handleOpenFormulaPicker() {
  if (props.pickingFormula) return;
  emit('pick-formula');
  if (!isDesktopRuntime()) {
    formulaFileInputRef.value?.click();
  }
}

function handleFormulaInputChange(event: Event) {
  emit('formula-file-change', event);
}

function formatVol(v: number): string {
  if (!Number.isFinite(v)) return '—';
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
  if (v >= 1_000) return `${(v / 1_000).toFixed(2)}K`;
  return v.toFixed(2);
}
</script>

<template>
  <div v-if="visible" class="ohlc-bar mono sub">
    <template v-if="displayBar">
      <span class="ohlc-time">{{ formatUtcDateTime(displayBar.time, period !== '1d') }}</span>
      <span>开 <b>{{ formatPrice(symbol, displayBar.open) }}</b></span>
      <span>高 <b class="gain">{{ formatPrice(symbol, displayBar.high) }}</b></span>
      <span>低 <b class="loss">{{ formatPrice(symbol, displayBar.low) }}</b></span>
      <span>
        收
        <b :class="displayBar.close >= displayBar.open ? 'gain' : 'loss'">
          {{ formatPrice(symbol, displayBar.close) }}
        </b>
      </span>
      <span
        v-if="displayBarPct !== null"
        class="ohlc-pct"
        :class="displayBarPct >= 0 ? 'gain' : 'loss'"
      >
        {{ displayBarPct >= 0 ? '+' : '' }}{{ displayBarPct.toFixed(2) }}%
      </span>
      <span>量 <b>{{ formatVol(displayBar.volume) }}</b></span>
    </template>
    <span v-else class="ohlc-loading">
      <Loader2 :size="12" class="spin" aria-hidden="true" />
      正在加载 {{ symbol }} {{ period }} K 线…
    </span>
  </div>

  <div v-if="visible" class="ma-bar mono">
    <div class="ma-legend-items">
      <button
        v-for="item in maLegendItems"
        :key="item.cfg.id"
        type="button"
        class="ma-chip"
        :class="{ muted: !item.cfg.enabled }"
        :title="item.cfg.enabled ? `点击隐藏 ${item.label}` : `点击显示 ${item.label}`"
        @click="prefs.updateMaLine(item.cfg.id, { enabled: !item.cfg.enabled })"
      >
        <span class="ma-dot" :style="{ background: item.cfg.color }" aria-hidden="true" />
        <span :style="{ color: item.cfg.enabled ? item.cfg.color : undefined }">
          {{ item.label }}
        </span>
        <b v-if="item.cfg.enabled" class="ma-val">
          {{ item.value !== null ? formatPrice(symbol, item.value) : '—' }}
        </b>
      </button>
      <span v-if="maLegendItems.length === 0" class="dim ma-empty-hint">无均线</span>
    </div>

    <n-popover
      v-model:show="maPopoverOpen"
      trigger="click"
      placement="bottom-end"
      :show-arrow="false"
    >
      <template #trigger>
        <button
          type="button"
          class="ma-config-btn"
          :class="{ open: maPopoverOpen }"
          title="自定义均线数量与周期"
          aria-label="均线设置"
        >
          <SlidersHorizontal :size="11" aria-hidden="true" />
          <span>均线</span>
          <span class="ma-count">{{ prefs.maLines.length }}/{{ MAX_MA_LINES }}</span>
        </button>
      </template>

      <div class="ma-popover" @keydown.escape.stop="maPopoverOpen = false">
        <div class="ma-pop-head">
          <div class="ma-pop-title">
            <b>均线指标</b>
            <span class="count-pill mono">{{ prefs.maLines.length }} / {{ MAX_MA_LINES }}</span>
          </div>
          <button
            type="button"
            class="ui-link dim ma-reset-btn"
            title="恢复默认 MA7 / MA25 / MA99"
            @click="handleResetMa"
          >
            <RotateCcw :size="11" aria-hidden="true" />
            <span>重置</span>
          </button>
        </div>

        <div v-if="prefs.maLines.length > 0" class="ma-pop-list">
          <div v-for="line in prefs.maLines" :key="line.id" class="ma-pop-row">
            <button
              type="button"
              class="ma-icon-btn"
              :class="{ off: !line.enabled }"
              :title="line.enabled ? '隐藏均线' : '显示均线'"
              :aria-label="line.enabled ? '隐藏均线' : '显示均线'"
              @click="prefs.updateMaLine(line.id, { enabled: !line.enabled })"
            >
              <Eye v-if="line.enabled" :size="13" aria-hidden="true" />
              <EyeOff v-else :size="13" aria-hidden="true" />
            </button>

            <button
              type="button"
              class="ma-color-btn"
              :style="{ background: line.color }"
              title="点击切换颜色"
              aria-label="切换均线颜色"
              @click="prefs.cycleMaColor(line.id)"
            />

            <button
              type="button"
              class="ma-type-btn mono"
              title="点击切换 MA / EMA"
              @click="prefs.updateMaLine(line.id, { type: line.type === 'MA' ? 'EMA' : 'MA' })"
            >
              {{ line.type }}
            </button>

            <n-input-number
              :value="line.period"
              size="tiny"
              :min="MIN_MA_PERIOD"
              :max="MAX_MA_PERIOD"
              :step="1"
              style="width: 82px"
              @update:value="(val: number | null) => handleMaPeriodUpdate(line.id, val)"
            />

            <button
              type="button"
              class="ma-icon-btn danger-hover"
              title="删除均线"
              aria-label="删除均线"
              @click="prefs.removeMaLine(line.id)"
            >
              <Trash2 :size="12" aria-hidden="true" />
            </button>
          </div>
        </div>
        <div v-else class="ma-pop-empty dim">暂无均线，可在下方添加</div>

        <div v-if="canAddMa" class="ma-pop-add">
          <button
            type="button"
            class="ma-type-btn mono"
            title="点击切换 MA / EMA"
            @click="newMaType = newMaType === 'MA' ? 'EMA' : 'MA'"
          >
            {{ newMaType }}
          </button>
          <n-input-number
            v-model:value="newMaPeriod"
            size="tiny"
            :min="MIN_MA_PERIOD"
            :max="MAX_MA_PERIOD"
            :step="1"
            style="width: 82px"
            @keyup.enter="handleAddMa"
          />
          <button type="button" class="ui-btn strong ma-add-submit" @click="handleAddMa">
            <Plus :size="12" aria-hidden="true" />
            <span>添加</span>
          </button>
        </div>
        <div v-else class="ma-pop-limit dim">已达上限（最多 {{ MAX_MA_LINES }} 条均线）</div>
      </div>
    </n-popover>

    <n-popover
      v-model:show="formulaOpen"
      trigger="click"
      placement="bottom-end"
      :show-arrow="false"
    >
      <template #trigger>
        <button
          type="button"
          class="ma-config-btn"
          :class="{
            open: formulaOpen,
            'has-error': Boolean(formulaRuntimeError || formulaImportError),
          }"
          :title="
            formulaRuntimeError ||
            formulaImportError ||
            '导入 Agent 生成的 JSON 指标文件，在本地计算并绘制到主图'
          "
          aria-label="主图公式"
        >
          <AlertTriangle
            v-if="formulaRuntimeError || formulaImportError"
            :size="11"
            aria-hidden="true"
          />
          <Activity v-else :size="11" aria-hidden="true" />
          <span>主图公式</span>
          <span v-if="activeImportedRecord" class="formula-active-name">
            {{ activeImportedRecord.title }}
          </span>
          <span v-else class="ma-count">未启用</span>
        </button>
      </template>

      <div class="formula-popover" @keydown.escape.stop="formulaOpen = false">
        <div class="ma-pop-head">
          <div class="ma-pop-title">
            <b>主图公式</b>
            <span class="count-pill mono">{{ importedIndicators.records.length }}</span>
          </div>
          <button
            v-if="activeImportedRecord"
            type="button"
            class="ui-link dim ma-reset-btn"
            title="停用导入公式，恢复默认 K 线"
            @click="emit('deactivate-formula')"
          >
            恢复默认
          </button>
        </div>

        <p class="formula-hint dim">
          导入 Agent 生成的 JSON 指标文件；App 本地计算并绘制到主图，不执行脚本。
        </p>

        <div v-if="importedIndicators.records.length > 0" class="formula-list">
          <div
            v-for="record in importedIndicators.records"
            :key="record.id"
            class="formula-row"
            :class="{ active: record.id === importedIndicators.activeId }"
          >
            <button
              type="button"
              class="formula-select"
              :title="record.fileName"
              @click="emit('activate-formula', record.id)"
            >
              <span class="formula-dot" aria-hidden="true" />
              <span class="formula-info">
                <b>{{ record.title }}</b>
                <small>{{ record.fileName }}</small>
              </span>
            </button>
            <button
              type="button"
              class="ma-icon-btn danger-hover"
              title="删除已导入指标"
              aria-label="删除已导入指标"
              @click="emit('remove-formula', record.id)"
            >
              <Trash2 :size="12" aria-hidden="true" />
            </button>
          </div>
        </div>
        <div v-else class="ma-pop-empty dim">尚未导入指标文件</div>

        <div class="formula-actions">
          <button
            type="button"
            class="ui-btn strong formula-import-btn"
            :disabled="pickingFormula"
            @click="handleOpenFormulaPicker"
          >
            <Loader2 v-if="pickingFormula" :size="12" class="spin" aria-hidden="true" />
            <Plus v-else :size="12" aria-hidden="true" />
            <span>{{ pickingFormula ? '正在选择…' : '导入 JSON' }}</span>
          </button>
          <span class="formula-scope dim">仅主图叠加</span>
        </div>
        <div v-if="formulaImportError" class="formula-error">{{ formulaImportError }}</div>
        <div v-if="formulaRuntimeError" class="formula-error">{{ formulaRuntimeError }}</div>
      </div>
    </n-popover>

    <input
      ref="formulaFileInputRef"
      class="formula-file-input"
      type="file"
      accept=".json,application/json"
      @change="handleFormulaInputChange"
    />
  </div>

  <slot />

  <div v-if="visible" class="sub-pane-bar">
    <div class="sub-pane-left">
      <div class="indicator-picker" role="group" aria-label="副图指标（可多选）">
        <button
          v-for="opt in SUB_OPTIONS"
          :key="opt.value"
          type="button"
          class="indicator-toggle"
          :class="{ active: prefs.subIndicators.includes(opt.value) }"
          :aria-pressed="prefs.subIndicators.includes(opt.value)"
          :title="`${prefs.subIndicators.includes(opt.value) ? '隐藏' : '显示'}${opt.label}副图`"
          @click="prefs.toggleSubIndicator(opt.value)"
        >
          <component :is="opt.icon" :size="12" aria-hidden="true" />
          <span>{{ opt.label }}</span>
        </button>
      </div>
      <div class="sub-readout mono sub">
        <span v-if="prefs.subIndicators.includes('VOL')" class="sub-readout-item">
          VOL <b>{{ displayBar ? formatVol(displayBar.volume) : '—' }}</b>
        </span>
        <span v-if="prefs.subIndicators.includes('MACD')" class="sub-readout-group">
          <span class="sub-name">MACD(12,26,9)</span>
          <template v-if="displayMacd">
            <span>
              DIF <b class="macd-dif">{{ formatIndicatorValue(displayMacd.dif, latestBar?.close) }}</b>
            </span>
            <span>
              DEA <b class="macd-dea">{{ formatIndicatorValue(displayMacd.dea, latestBar?.close) }}</b>
            </span>
            <span>
              HIST
              <b :class="displayMacd.hist >= 0 ? 'gain' : 'loss'">
                {{ formatIndicatorValue(displayMacd.hist, latestBar?.close) }}
              </b>
            </span>
          </template>
          <template v-else-if="displayBar && latestMacd">
            <span>DIF <b class="dim">—</b></span>
            <span>DEA <b class="dim">—</b></span>
            <span>HIST <b class="dim">—</b></span>
          </template>
          <span v-else class="dim">K 线不足，暂无法计算 MACD</span>
        </span>
        <span v-if="prefs.subIndicators.includes('KDJ')" class="sub-readout-group">
          <span class="sub-name">KDJ(9,3,3)</span>
          <template v-if="displayKdj">
            <span>
              K <b class="kdj-k">{{ formatKdjValue(displayKdj.k) }}</b>
            </span>
            <span>
              D <b class="kdj-d">{{ formatKdjValue(displayKdj.d) }}</b>
            </span>
            <span>
              J <b class="kdj-j">{{ formatKdjValue(displayKdj.j) }}</b>
            </span>
          </template>
          <span v-else class="dim">K 线不足，暂无法计算 KDJ</span>
        </span>
        <span v-if="prefs.subIndicators.length === 0" class="dim">未显示副图指标</span>
      </div>
    </div>

    <div class="sub-pane-status mono">
      <slot name="status" />
    </div>
  </div>
</template>

<style scoped>
.ohlc-bar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 11px;
  font-size: 11.5px;
  padding: 5px 12px;
  background: var(--bg-thead);
  border-bottom: 1px solid var(--border-edge);
  min-height: 28px;
  flex: none;
}

.ohlc-time {
  color: var(--text-dim);
  font-weight: 500;
}

.ohlc-bar b {
  font-weight: 600;
  color: var(--text-light);
}

.ohlc-bar b.gain {
  color: var(--gain);
}

.ohlc-bar b.loss {
  color: var(--loss);
}

.ohlc-pct {
  font-weight: 600;
}

.ohlc-loading {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.ma-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 3px 12px;
  min-height: 26px;
  background: var(--bg-code);
  border-bottom: 1px solid var(--border-edge);
  font-size: 11px;
  flex: none;
}

.ma-legend-items {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 4px 10px;
  min-width: 0;
  flex: 1 1 auto;
}

.ma-chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 1px 4px;
  border-radius: 3px;
  color: var(--text-dim);
  font-size: 11px;
}

.ma-chip:hover {
  background: var(--bg-row-hover);
}

.ma-chip.muted {
  opacity: 0.45;
  text-decoration: line-through;
}

.ma-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  flex: none;
}

.ma-val {
  font-weight: 600;
  color: var(--text-light);
}

.ma-empty-hint {
  font-size: 11px;
}

.ma-config-btn {
  flex: none;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 7px;
  border-radius: var(--radius-ui);
  border: 1px solid transparent;
  background: transparent;
  color: var(--text-dim);
  font-size: 11px;
}

.ma-config-btn:hover,
.ma-config-btn.open {
  background: var(--bg-row-chosen);
  color: var(--text-light);
}

.ma-config-btn.has-error {
  color: var(--danger);
}

.formula-active-name {
  max-width: 126px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--text-light);
  font-weight: 600;
}

.ma-count {
  color: var(--text-muted);
}

.ma-popover {
  width: 264px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.ma-pop-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding-bottom: 6px;
  border-bottom: 1px solid var(--border-edge);
}

.ma-pop-title {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--text-light);
}

.ma-reset-btn {
  font-size: 11px;
}

.ma-pop-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.ma-pop-row {
  display: flex;
  align-items: center;
  gap: 6px;
}

.ma-icon-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 22px;
  height: 22px;
  border-radius: var(--radius-ui);
  background: transparent;
  color: var(--text-dim);
  flex: none;
}

.ma-icon-btn:hover {
  background: var(--bg-row-chosen);
  color: var(--text-light);
}

.ma-icon-btn.off {
  opacity: 0.45;
}

.ma-icon-btn.danger-hover:hover {
  color: var(--danger);
}

.ma-color-btn {
  width: 13px;
  height: 13px;
  border-radius: 50%;
  flex: none;
  border: 1px solid rgba(255, 255, 255, 0.22);
}

.ma-color-btn:hover {
  transform: scale(1.12);
}

.ma-type-btn {
  min-width: 38px;
  padding: 2px 6px;
  border-radius: var(--radius-ui);
  border: 1px solid var(--border-ctrl);
  background: var(--bg-elevated);
  color: var(--text-light);
  font-size: 11px;
  font-weight: 600;
  text-align: center;
}

.ma-type-btn:hover {
  border-color: var(--text-muted);
}

.ma-pop-empty {
  padding: 8px 0;
  text-align: center;
  font-size: 11.5px;
}

.ma-pop-add {
  display: flex;
  align-items: center;
  gap: 6px;
  padding-top: 8px;
  border-top: 1px solid var(--border-edge);
}

.ma-add-submit {
  margin-left: auto;
  padding: 3px 9px;
  font-size: 11.5px;
}

.ma-pop-limit {
  padding-top: 6px;
  border-top: 1px solid var(--border-edge);
  text-align: center;
  font-size: 11px;
}

.formula-popover {
  width: 322px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.formula-hint {
  margin: 0;
  font-size: 11px;
  line-height: 1.5;
}

.formula-list {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.formula-row {
  display: flex;
  align-items: center;
  gap: 3px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-elevated);
  padding: 1px 3px 1px 0;
}

.formula-row.active {
  border-color: var(--gold);
  background: var(--bg-row-chosen);
}

.formula-select {
  display: flex;
  align-items: center;
  gap: 7px;
  flex: 1 1 auto;
  min-width: 0;
  padding: 5px 6px;
  border: 0;
  border-radius: var(--radius-ui);
  background: transparent;
  color: var(--text-dim);
  text-align: left;
}

.formula-select:hover {
  color: var(--text-light);
}

.formula-dot {
  width: 7px;
  height: 7px;
  flex: none;
  border-radius: 50%;
  border: 1px solid var(--text-muted);
  background: transparent;
}

.formula-row.active .formula-dot {
  border-color: var(--gold);
  background: var(--gold);
}

.formula-info {
  display: flex;
  flex-direction: column;
  gap: 1px;
  min-width: 0;
}

.formula-info b {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--text-light);
  font-size: 12px;
  font-weight: 600;
}

.formula-info small {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--text-muted);
  font-size: 10.5px;
}

.formula-actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding-top: 8px;
  border-top: 1px solid var(--border-edge);
}

.formula-import-btn {
  padding: 3px 9px;
  font-size: 11.5px;
}

.formula-scope {
  font-size: 11px;
}

.formula-file-input {
  display: none;
}

.formula-error {
  max-height: 120px;
  overflow: auto;
  padding: 6px 7px;
  border: 1px solid var(--danger);
  border-radius: var(--radius-ui);
  background: var(--bg-elevated);
  color: var(--danger);
  font-size: 11px;
  line-height: 1.5;
  white-space: pre-wrap;
  word-break: break-word;
}

.sub-pane-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  padding: 5px 12px;
  background: var(--bg-thead);
  border-top: 1px solid var(--border-edge);
  flex: none;
}

.sub-pane-left {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
}

.indicator-picker {
  display: inline-flex;
  align-items: center;
  gap: 2px;
  padding: 2px;
  border-radius: var(--radius-ui);
  background: var(--bg-elevated);
  border: 1px solid var(--border-edge);
}

.indicator-toggle {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 4px;
  padding: 1px 7px;
  border: 1px solid transparent;
  border-radius: 2px;
  background: transparent;
  color: var(--text-dim);
  font-size: 11.5px;
  font-weight: 500;
  line-height: 1.35;
  white-space: nowrap;
}

.indicator-toggle:hover:not(.active) {
  color: var(--text-light);
}

.indicator-toggle.active {
  background: var(--bg-card);
  border-color: var(--border-ctrl);
  color: var(--text-light);
  font-weight: 600;
}

.sub-pane-status {
  display: inline-flex;
  align-items: center;
  font-size: 11px;
}

.sub-readout {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
  font-size: 11.5px;
}

.sub-readout-item,
.sub-readout-group {
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
}

.sub-name {
  color: var(--text-muted);
  font-weight: 600;
}

.sub-readout b {
  font-weight: 600;
  color: var(--text-light);
}

.sub-readout b.gain {
  color: var(--gain);
}

.sub-readout b.loss {
  color: var(--loss);
}

.macd-dif {
  color: var(--macd-dif) !important;
}

.macd-dea {
  color: var(--macd-dea) !important;
}

.kdj-k {
  color: var(--kdj-k) !important;
}

.kdj-d {
  color: var(--kdj-d) !important;
}

.kdj-j {
  color: var(--kdj-j) !important;
}
</style>
