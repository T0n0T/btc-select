<script setup lang="ts">
import { RotateCcw, Search } from '@lucide/vue';
import { computed, ref } from 'vue';
import type { StrategyMeta } from '@/types/ipc';
import {
  TRAIN_WINDOWS,
  createDefaultTrainingOptionsForm,
  formatLabelSummary,
  groupFeatures,
  syncDefaultsFromStrategyMeta,
  type FeatureSelectionMode,
  type LabelModeChoice,
  type TrainingOptionsForm,
} from '@/utils/trainingOptions';

const props = defineProps<{
  form: TrainingOptionsForm;
  meta: StrategyMeta | null;
  loading: boolean;
  error: string;
}>();

const searchText = ref('');

const effectiveKind = computed(() => {
  if (props.form.labelMode !== 'strategy_default') return props.form.labelMode;
  return props.meta?.label_config?.kind ?? (props.meta?.acceptance_mode === 'wave' ? 'atr_barrier' : 'six_4h');
});

const totalCostPct = computed(() => ((props.form.feeBps + 2 * props.form.slippageBps) / 100).toFixed(2));

const featureGroups = computed(() => groupFeatures(props.meta?.features ?? []));

const filteredGroups = computed(() => {
  const q = searchText.value.trim().toLowerCase();
  if (!q) return featureGroups.value;
  return featureGroups.value
    .map((bucket) => ({
      ...bucket,
      items: bucket.items.filter((item) => item.name.toLowerCase().includes(q)),
    }))
    .filter((bucket) => bucket.items.length > 0);
});

const whitelistSet = computed(() => new Set(props.form.whitelist));

function setLabelMode(mode: LabelModeChoice): void {
  props.form.labelMode = mode;
  if (mode === 'strategy_default') {
    syncDefaultsFromStrategyMeta(props.form, props.meta);
  }
}

function setFeatureMode(mode: FeatureSelectionMode): void {
  props.form.featureMode = mode;
  if (mode === 'whitelist' && props.form.whitelist.length === 0 && props.meta) {
    const nonCzsc = props.meta.features.filter((f) => !f.is_czsc).map((f) => f.name);
    props.form.whitelist = nonCzsc.length > 0 ? nonCzsc : props.meta.features.map((f) => f.name);
  }
}

function toggleFeature(name: string, checked: boolean): void {
  const next = new Set(props.form.whitelist);
  if (checked) next.add(name);
  else next.delete(name);
  const order = props.meta?.features.map((f) => f.name) ?? [];
  props.form.whitelist = order.length > 0 ? order.filter((item) => next.has(item)) : Array.from(next);
}

function groupSelectedCount(items: { name: string }[]): number {
  let count = 0;
  for (const item of items) {
    if (whitelistSet.value.has(item.name)) count += 1;
  }
  return count;
}

function toggleGroup(items: { name: string }[]): void {
  const allSelected = items.every((item) => whitelistSet.value.has(item.name));
  const next = new Set(props.form.whitelist);
  for (const item of items) {
    if (allSelected) next.delete(item.name);
    else next.add(item.name);
  }
  const order = props.meta?.features.map((f) => f.name) ?? [];
  props.form.whitelist = order.length > 0 ? order.filter((item) => next.has(item)) : Array.from(next);
}

function selectAllFeatures(): void {
  props.form.whitelist = (props.meta?.features ?? []).map((f) => f.name);
}

function selectNonCzscFeatures(): void {
  props.form.whitelist = (props.meta?.features ?? []).filter((f) => !f.is_czsc).map((f) => f.name);
}

function clearWhitelist(): void {
  props.form.whitelist = [];
}

function resetDefaults(): void {
  Object.assign(props.form, createDefaultTrainingOptionsForm());
  syncDefaultsFromStrategyMeta(props.form, props.meta);
}

const WINDOW_LABELS: Record<string, string> = {
  '1y': '近 1 年 (1y)',
  '2y': '近 2 年 (2y)',
  '3y': '近 3 年 (3y)',
  full: '全部历史 (full)',
};

const paramEntries = computed(() => Object.entries(props.meta?.params ?? {}));

function toggleWindow(win: string): void {
  const next = new Set(props.form.windows);
  if (next.has(win)) {
    if (next.size <= 1) return;
    next.delete(win);
  } else {
    next.add(win);
  }
  props.form.windows = TRAIN_WINDOWS.filter((item) => next.has(item));
}

function readParamOverride(name: string): string {
  return props.form.strategyParamOverrides[name] ?? '';
}

function writeParamOverride(name: string, event: Event): void {
  props.form.strategyParamOverrides[name] = (event.target as HTMLInputElement).value;
}
</script>

<template>
  <div class="train-options-panel">
    <div class="options-grid">
      <!-- Column 1: Label & Exit Conditions -->
      <div class="options-card">
        <div class="options-card-head">
          <b>标签与退出条件</b>
          <button type="button" class="ui-link dim" @click="resetDefaults">
            <RotateCcw :size="11" aria-hidden="true" />
            恢复默认
          </button>
        </div>

        <div class="seg-row" role="group" aria-label="标签退出模式">
          <button
            type="button"
            class="seg-btn"
            :class="{ active: form.labelMode === 'strategy_default' }"
            @click="setLabelMode('strategy_default')"
          >
            跟随策略默认
          </button>
          <button
            type="button"
            class="seg-btn"
            :class="{ active: form.labelMode === 'six_4h' }"
            @click="setLabelMode('six_4h')"
          >
            标准 24h 方向
          </button>
          <button
            type="button"
            class="seg-btn"
            :class="{ active: form.labelMode === 'atr_barrier' }"
            @click="setLabelMode('atr_barrier')"
          >
            ATR 止盈止损波段
          </button>
        </div>

        <p v-if="form.labelMode === 'strategy_default'" class="sub options-hint">
          当前策略默认：
          <span class="mono">{{
            meta ? formatLabelSummary(meta.label_config, meta.label_version, meta.acceptance_mode) : '加载中…'
          }}</span>
        </p>

        <div v-if="form.labelMode === 'atr_barrier'" class="param-grid">
          <label class="opt-field">
            <span class="sub">止盈倍数 (×ATR)</span>
            <input
              v-model.number="form.tpAtr"
              type="number"
              class="ui-input mono"
              min="0.5"
              max="10"
              step="0.5"
            />
          </label>
          <label class="opt-field">
            <span class="sub">止损倍数 (×ATR)</span>
            <input
              v-model.number="form.slAtr"
              type="number"
              class="ui-input mono"
              min="0.5"
              max="10"
              step="0.5"
            />
          </label>
          <label class="opt-field">
            <span class="sub">最大持有 (小时)</span>
            <input
              v-model.number="form.horizonHours"
              type="number"
              class="ui-input mono"
              min="12"
              max="336"
              step="12"
            />
          </label>
        </div>

        <div v-if="form.labelMode === 'atr_barrier'" class="quick-chips">
          <span class="sub">持有期快捷：</span>
          <button
            v-for="h in [48, 72, 96, 120]"
            :key="h"
            type="button"
            class="chip-btn mono"
            :class="{ active: form.horizonHours === h }"
            @click="form.horizonHours = h"
          >
            {{ h }}h
          </button>
        </div>

        <div class="param-grid cost-grid">
          <label class="opt-field">
            <span class="sub">双边手续费 (bps)</span>
            <input
              v-model.number="form.feeBps"
              type="number"
              class="ui-input mono"
              min="0"
              max="200"
              step="1"
            />
          </label>
          <label class="opt-field">
            <span class="sub">单边滑点 (bps)</span>
            <input
              v-model.number="form.slippageBps"
              type="number"
              class="ui-input mono"
              min="0"
              max="100"
              step="1"
            />
          </label>
        </div>

        <p class="sub options-hint mono">
          结算总成本 {{ totalCostPct }}% ·
          跨界防泄漏剔除 {{ effectiveKind === 'atr_barrier' ? (form.labelMode === 'atr_barrier' ? form.horizonHours : meta?.label_config?.horizon_hours ?? 72) : 24 }}h
          （同 15m 线同时触及止盈止损按止损结算）
        </p>
      </div>

      <!-- Column 2: Feature Whitelist / Auto Ablation -->
      <div class="options-card">
        <div class="options-card-head">
          <b>特征选择（全因子白名单 / 自动消融）</b>
          <span v-if="meta" class="sub mono">共 {{ meta.features.length }} 项可用特征</span>
        </div>

        <div class="seg-row" role="group" aria-label="特征选择模式">
          <button
            type="button"
            class="seg-btn"
            :class="{ active: form.featureMode === 'auto_ablation' }"
            @click="setFeatureMode('auto_ablation')"
          >
            自动消融（推荐）
          </button>
          <button
            type="button"
            class="seg-btn"
            :class="{ active: form.featureMode === 'whitelist' }"
            @click="setFeatureMode('whitelist')"
          >
            自定义白名单
          </button>
          <button
            type="button"
            class="seg-btn"
            :class="{ active: form.featureMode === 'all' }"
            @click="setFeatureMode('all')"
          >
            全部特征
          </button>
        </div>

        <div v-if="form.featureMode === 'auto_ablation'" class="sub options-hint">
          引擎将在共同滚动验证折上自动对比「全量特征」「移除 CZSC」「按周期分组移除」及「训练前增益精简 Top-K」，
          结合轻量复杂度惩罚自动保留样本外最优的特征子集，绝不读取封存区间。
        </div>

        <div v-else-if="form.featureMode === 'all'" class="sub options-hint">
          不做特征删减，直接使用当前策略产出的全部 {{ meta?.features.length ?? '—' }} 项数值特征（含策略自有特征与 CZSC）。
        </div>

        <div v-else class="whitelist-box">
          <div v-if="loading" class="sub">正在加载策略特征清单…</div>
          <div v-else-if="error" class="danger-text">{{ error }}</div>
          <template v-else-if="meta">
            <div class="whitelist-toolbar">
              <div class="search-wrap">
                <Search :size="12" class="dim" aria-hidden="true" />
                <input
                  v-model="searchText"
                  type="text"
                  class="ui-input search-input"
                  placeholder="过滤特征名，如 macd / czsc / 4h"
                />
              </div>
              <div class="actions-row" style="gap: 6px">
                <button type="button" class="ui-link" @click="selectAllFeatures">全选</button>
                <button type="button" class="ui-link" @click="selectNonCzscFeatures">仅非 CZSC</button>
                <button type="button" class="ui-link dim" @click="clearWhitelist">清空</button>
                <span class="sub mono">已选 {{ form.whitelist.length }}/{{ meta.features.length }}</span>
              </div>
            </div>

            <div class="group-chips">
              <button
                v-for="bucket in featureGroups"
                :key="bucket.group"
                type="button"
                class="chip-btn mono"
                :class="{ active: groupSelectedCount(bucket.items) > 0 }"
                @click="toggleGroup(bucket.items)"
              >
                {{ bucket.label }} {{ groupSelectedCount(bucket.items) }}/{{ bucket.items.length }}
              </button>
            </div>

            <div class="whitelist-scroll">
              <div v-for="bucket in filteredGroups" :key="bucket.group" class="feat-group">
                <div class="feat-group-title sub">{{ bucket.label }}</div>
                <div class="feat-grid">
                  <label v-for="item in bucket.items" :key="item.name" class="feat-item mono">
                    <input
                      type="checkbox"
                      :checked="whitelistSet.has(item.name)"
                      @change="toggleFeature(item.name, ($event.target as HTMLInputElement).checked)"
                    />
                    <span :title="item.name">{{ item.name }}</span>
                  </label>
                </div>
              </div>
              <div v-if="filteredGroups.length === 0" class="sub">未匹配到特征名</div>
            </div>

            <label class="ablate-check">
              <input v-model="form.ablateWithinWhitelist" type="checkbox" />
              <span class="sub">在所选白名单内继续运行自动消融</span>
            </label>
          </template>
        </div>

        <p class="sub options-foot">
          默认自动比较所有可用窗口并使用 Optuna 早停；如需精确复现某组固定参数，请展开下方「精确复现 / 进阶控制」。
        </p>
      </div>
    </div>

    <details class="advanced-repro">
      <summary class="sub">精确复现 / 进阶控制（训练窗口、关闭搜参、固定策略参数）</summary>
      <div class="advanced-repro-body">
        <div class="adv-row">
          <div class="adv-block">
            <span class="sub">每折训练窗口（至少保留 1 个）</span>
            <div class="quick-chips">
              <button
                v-for="win in TRAIN_WINDOWS"
                :key="win"
                type="button"
                class="chip-btn mono"
                :class="{ active: form.windows.includes(win) }"
                @click="toggleWindow(win)"
              >
                {{ WINDOW_LABELS[win] ?? win }}
              </button>
            </div>
          </div>
          <div class="adv-block">
            <span class="sub">参数搜索模式</span>
            <div class="seg-row">
              <button
                type="button"
                class="seg-btn"
                :class="{ active: form.searchMode === 'auto' }"
                @click="form.searchMode = 'auto'"
              >
                自动搜参（Optuna 早停）
              </button>
              <button
                type="button"
                class="seg-btn"
                :class="{ active: form.searchMode === 'fixed' }"
                @click="form.searchMode = 'fixed'"
              >
                固定参数（关闭搜索）
              </button>
            </div>
          </div>
        </div>

        <div v-if="paramEntries.length > 0" class="adv-block">
          <span class="sub">策略参数固定值覆盖（留空则跟随策略默认 / 自动搜索范围）</span>
          <div class="adv-params-grid">
            <label v-for="[name, metaParam] in paramEntries" :key="name" class="opt-field">
              <span class="sub mono" :title="`${metaParam.low} ~ ${metaParam.high}`">
                {{ name }} <span class="dim">({{ metaParam.low }}–{{ metaParam.high }}, 默认 {{ metaParam.default }})</span>
              </span>
              <input
                type="number"
                class="ui-input mono"
                :min="metaParam.low"
                :max="metaParam.high"
                step="1"
                :placeholder="String(metaParam.default)"
                :value="readParamOverride(name)"
                @input="writeParamOverride(name, $event)"
              />
            </label>
          </div>
        </div>
      </div>
    </details>
  </div>
</template>

<style scoped>
.train-options-panel {
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px solid var(--border-edge);
}

.options-grid {
  display: grid;
  grid-template-columns: minmax(260px, 1fr) minmax(320px, 1.35fr);
  gap: 10px;
}

@media (max-width: 960px) {
  .options-grid {
    grid-template-columns: 1fr;
  }
}

.options-card {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 10px 12px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-subtle, rgba(255, 255, 255, 0.02));
}

.options-card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 12px;
}

.seg-row {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}

.seg-btn {
  padding: 4px 9px;
  font-size: 11.5px;
  border-radius: var(--radius-ui);
  border: 1px solid var(--border-edge);
  color: var(--text-muted);
  background: transparent;
}

.seg-btn:hover {
  color: var(--text-light);
  border-color: var(--text-muted);
}

.seg-btn.active {
  color: var(--text-light);
  border-color: var(--cta-bg);
  background: var(--bg-row-chosen);
}

.param-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
}

.cost-grid {
  grid-template-columns: repeat(2, minmax(0, 1fr));
}

.opt-field {
  display: flex;
  flex-direction: column;
  gap: 3px;
  font-size: 11px;
}

.opt-field .ui-input {
  width: 100%;
  padding: 4px 7px;
  font-size: 12px;
}

.quick-chips,
.group-chips {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
  font-size: 11px;
}

.chip-btn {
  padding: 2px 7px;
  font-size: 11px;
  border-radius: 999px;
  border: 1px solid var(--border-edge);
  color: var(--text-muted);
  background: transparent;
}

.chip-btn.active {
  color: var(--text-light);
  border-color: var(--cta-bg);
  background: var(--bg-row-chosen);
}

.options-hint,
.options-foot {
  margin: 0;
  font-size: 11.5px;
  line-height: 1.45;
}

.options-foot {
  margin-top: auto;
  padding-top: 4px;
  border-top: 1px dashed var(--border-edge);
}

.whitelist-box {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.whitelist-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}

.search-wrap {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  flex: 1 1 160px;
}

.search-input {
  width: 100%;
  padding: 3px 7px;
  font-size: 11.5px;
}

.whitelist-scroll {
  max-height: 165px;
  overflow-y: auto;
  padding: 6px 8px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.feat-group-title {
  font-size: 11px;
  margin-bottom: 4px;
}

.feat-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(175px, 1fr));
  gap: 4px 8px;
}

.feat-item {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 11px;
  cursor: pointer;
  min-width: 0;
}

.feat-item span {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.ablate-check {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  cursor: pointer;
  font-size: 11.5px;
}

.danger-text {
  color: var(--loss-color, #ef5350);
  font-size: 12px;
}

.advanced-repro {
  margin-top: 8px;
  padding: 7px 10px;
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  background: var(--bg-subtle, rgba(255, 255, 255, 0.02));
}

.advanced-repro summary {
  cursor: pointer;
  font-size: 11.5px;
  user-select: none;
}

.advanced-repro-body {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin-top: 8px;
}

.adv-row {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 18px;
  align-items: flex-start;
}

.adv-block {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.adv-params-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
  gap: 6px 10px;
}
</style>
