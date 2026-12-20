<script setup lang="ts">
import { ArrowLeft, FileJson, FlaskConical, Play, Plus } from '@lucide/vue';
import { computed, reactive, ref } from 'vue';
import { createStudy } from '@/api/research';
import { formatIpcError } from '@/api/ipc';
import TrainingHistory from '@/components/TrainingHistory.vue';
import { useAppStore } from '@/stores/app';
import type {
  ResearchBudget,
  ResearchConfigForm,
  ResearchStudy,
  XgbParamsConfig,
} from '@/types/research';
import {
  DEFAULT_STUDY_BUDGET,
  RESEARCH_TIERS,
  RESEARCH_WINDOWS,
  buildResearchConfig,
  createDefaultConfigForm,
  ensureAllowedStrategies,
  historyPreview,
  validateStudyBudget,
} from '@/utils/researchConfig';

const props = defineProps<{
  symbols: string[];
  strategies: string[];
  defaultSymbol?: string;
  defaultStrategy?: string;
  defaultTier?: number;
}>();

const emit = defineEmits<{
  created: [study: ResearchStudy];
  cancel: [];
}>();

const store = useAppStore();

type XgbForm = ResearchConfigForm['xgb_b'];

const XGB_FIELDS: { key: keyof XgbForm; label: string; step: number }[] = [
  { key: 'max_depth', label: '树深 max_depth', step: 1 },
  { key: 'n_estimators', label: '树数 n_estimators', step: 10 },
  { key: 'learning_rate', label: '学习率 learning_rate', step: 0.01 },
  { key: 'min_child_weight', label: '最小子节点权重', step: 1 },
  { key: 'subsample', label: '行采样 subsample', step: 0.05 },
  { key: 'colsample_bytree', label: '列采样 colsample_bytree', step: 0.05 },
  { key: 'reg_lambda', label: 'L2 正则 reg_lambda', step: 0.1 },
];

const XGB_SIDES: { side: 'B' | 'S'; model: 'xgb_b' | 'xgb_s'; label: string }[] = [
  { side: 'B', model: 'xgb_b', label: 'B 转涨' },
  { side: 'S', model: 'xgb_s', label: 'S 转跌' },
];

const WINDOW_LABELS: Record<string, string> = {
  '1y': '近 1 年',
  '2y': '近 2 年',
  '3y': '近 3 年',
  full: '所选区间内全部训练历史',
};

const symbol = ref(props.defaultSymbol || props.symbols[0] || '');
const strategy = ref(props.defaultStrategy || props.strategies[0] || '');
const allowed = ref<string[]>(strategy.value ? [strategy.value] : []);
const tier = ref<number>(
  props.defaultTier && (RESEARCH_TIERS as readonly number[]).includes(props.defaultTier)
    ? props.defaultTier
    : 70,
);
const budget = reactive<ResearchBudget>({ ...DEFAULT_STUDY_BUDGET });
const configForm = reactive<ResearchConfigForm>({
  ...createDefaultConfigForm(), history_days: store.trainHistoryDays,
});
const advancedOpen = ref(false);
const advancedJson = ref('');
const formError = ref('');
const busy = ref(false);

const symbolOptions = computed(() => {
  const out = new Set<string>(props.symbols.filter(Boolean));
  if (symbol.value) out.add(symbol.value);
  return Array.from(out);
});

const strategyOptions = computed(() => {
  const out = new Set<string>(props.strategies.filter(Boolean));
  if (strategy.value) out.add(strategy.value);
  return Array.from(out);
});

const effectiveAllowed = computed(() => ensureAllowedStrategies(allowed.value, strategy.value));

function toggleAllowed(name: string, checked: boolean): void {
  if (name === strategy.value) return;
  const next = new Set(allowed.value);
  if (checked) next.add(name);
  else next.delete(name);
  next.add(strategy.value);
  allowed.value = Array.from(next);
}

function toggleWindow(name: string, checked: boolean): void {
  const next = new Set(configForm.windows);
  if (checked) next.add(name);
  else next.delete(name);
  configForm.windows = RESEARCH_WINDOWS.filter((win) => next.has(win));
}

const numericBudget = computed<ResearchBudget>(() => ({
  max_runs: Number(budget.max_runs),
  max_trials: Number(budget.max_trials),
  max_threads: Number(budget.max_threads),
  max_runtime_seconds: Number(budget.max_runtime_seconds),
  max_disk_bytes: Number(budget.max_disk_bytes),
}));

const budgetCheck = computed(() => validateStudyBudget(numericBudget.value));

const configPreview = computed(() => buildResearchConfig(configForm, advancedJson.value));

const validationMessage = computed(() => {
  if (!symbol.value) return '请选择合约';
  if (!strategy.value) return '请选择基线策略';
  if (effectiveAllowed.value.length === 0) return '至少授权一个策略';
  if (!budgetCheck.value.ok) return budgetCheck.value.errors.join('；');
  if (!configPreview.value.ok) return configPreview.value.error;
  return '';
});

function fillAdvancedFromBase(): void {
  const base = buildResearchConfig(configForm, '');
  if (!base.ok) {
    formError.value = base.error;
    return;
  }
  formError.value = '';
  advancedJson.value = JSON.stringify(base.config, null, 2);
  advancedOpen.value = true;
}

async function handleSubmit(): Promise<void> {
  if (busy.value) return;
  const message = validationMessage.value;
  if (message) {
    formError.value = message;
    return;
  }
  const preview = configPreview.value;
  if (!preview.ok) {
    formError.value = preview.error;
    return;
  }
  formError.value = '';
  busy.value = true;
  try {
    const study = await createStudy({
      symbol: symbol.value,
      strategy: strategy.value,
      allowed_strategies: effectiveAllowed.value,
      tier: tier.value,
      budget: numericBudget.value,
      config: preview.config,
    });
    store.setFeedback(`研究 ${study.study_id} 已创建，可在桌面授权外部 Agent。`, 'success');
    emit('created', study);
  } catch (err) {
    const text = formatIpcError(err);
    formError.value = text;
    store.setFeedback(text, 'error');
  } finally {
    busy.value = false;
  }
}

function readXgbValue(side: 'B' | 'S', key: keyof XgbForm): number {
  const source: XgbParamsConfig = side === 'B' ? configForm.xgb_b : configForm.xgb_s;
  const value = source[key];
  return typeof value === 'number' ? value : 0;
}

function writeXgbValue(side: 'B' | 'S', key: keyof XgbForm, event: Event): void {
  const raw = (event.target as HTMLInputElement).value;
  const value = raw === '' ? Number.NaN : Number(raw);
  if (side === 'B') configForm.xgb_b[key] = value;
  else configForm.xgb_s[key] = value;
}
</script>

<template>
  <div class="study-create">
    <div class="create-head">
      <div class="actions-row">
        <FlaskConical :size="15" class="gold" aria-hidden="true" />
        <h3 class="create-title">创建研究</h3>
        <span class="sub">固定快照与折区间 · 研究结果不可直接启用</span>
      </div>
      <button type="button" class="ui-btn" @click="emit('cancel')">
        <ArrowLeft :size="12" aria-hidden="true" />
        <span>返回研究列表</span>
      </button>
    </div>

    <div class="create-body">
      <section class="create-card">
        <h4 class="card-section-title">基础范围</h4>
        <div class="form-grid">
          <label class="form-field">
            <span class="form-label">合约</span>
            <select v-model="symbol" class="ui-select" aria-label="研究合约">
              <option v-if="symbolOptions.length === 0" value="">暂无可选合约</option>
              <option v-for="sym in symbolOptions" :key="sym" :value="sym">{{ sym }}</option>
            </select>
          </label>
          <label class="form-field">
            <span class="form-label">基线策略</span>
            <select v-model="strategy" class="ui-select" aria-label="基线策略">
              <option v-if="strategyOptions.length === 0" value="">暂无策略</option>
              <option v-for="name in strategyOptions" :key="name" :value="name">
                {{ name }}
              </option>
            </select>
          </label>
          <label class="form-field">
            <span class="form-label">主要观察档位</span>
            <select v-model.number="tier" class="ui-select" aria-label="主要观察档位">
              <option v-for="t in RESEARCH_TIERS" :key="t" :value="t">{{ t }}%</option>
            </select>
          </label>
        </div>

        <div class="form-field">
          <span class="form-label">允许 Agent 使用的策略</span>
          <div class="check-grid">
            <label
              v-for="name in strategyOptions"
              :key="name"
              class="check-chip"
              :class="{ checked: effectiveAllowed.includes(name), locked: name === strategy }"
            >
              <input
                type="checkbox"
                :checked="effectiveAllowed.includes(name)"
                :disabled="name === strategy"
                @change="toggleAllowed(name, ($event.target as HTMLInputElement).checked)"
              />
              <span>{{ name }}</span>
              <span v-if="name === strategy" class="minor dim">基线</span>
            </label>
          </div>
          <span class="form-hint">
            Agent 只能在这些策略中选择；基线策略必须包含。授权研究与启用模型分开操作。
          </span>
        </div>
      </section>

      <section class="create-card">
        <h4 class="card-section-title">资源预算</h4>
        <div class="form-grid budget-grid">
          <label class="form-field">
            <span class="form-label">实验总数（含基线）</span>
            <input
              v-model.number="budget.max_runs"
              type="number"
              min="1"
              step="1"
              class="ui-input mono"
              aria-label="最大实验总数（含基线）"
            />
          </label>
          <label class="form-field">
            <span class="form-label">搜索试验总次数</span>
            <input
              v-model.number="budget.max_trials"
              type="number"
              min="0"
              step="1"
              class="ui-input mono"
              aria-label="最大搜索试验次数"
            />
          </label>
          <label class="form-field">
            <span class="form-label">最大线程数</span>
            <input
              v-model.number="budget.max_threads"
              type="number"
              min="1"
              step="1"
              class="ui-input mono"
              aria-label="最大线程数"
            />
          </label>
          <label class="form-field">
            <span class="form-label">最长运行时间（秒）</span>
            <input
              v-model.number="budget.max_runtime_seconds"
              type="number"
              min="1"
              step="60"
              class="ui-input mono"
              aria-label="最长运行时间秒"
            />
          </label>
          <label class="form-field">
            <span class="form-label">磁盘限额（字节）</span>
            <input
              v-model.number="budget.max_disk_bytes"
              type="number"
              min="1"
              step="1073741824"
              class="ui-input mono"
              aria-label="磁盘限额字节"
            />
          </label>
        </div>
        <span class="form-hint">基线回放、失败尝试和重试都会计入消耗；实际用量在研究中持续显示。</span>
      </section>

      <section class="create-card">
        <h4 class="card-section-title">研究配置（基础字段）</h4>

        <div class="config-block">
          <div class="config-block-head">
            <b>特征</b>
            <span class="sub">控制 CZSC 特征开关</span>
          </div>
          <div class="form-grid">
            <label class="form-field">
              <span class="form-label">CZSC</span>
              <select v-model="configForm.czsc" class="ui-select" aria-label="CZSC 特征">
                <option value="auto">自动比较（auto）</option>
                <option value="on">启用</option>
                <option value="off">关闭</option>
              </select>
            </label>
          </div>
        </div>

        <div class="config-block">
          <div class="config-block-head">
            <b>训练历史</b>
            <TrainingHistory v-model="configForm.history_days" />
          </div>
          <span v-if="configPreview.ok && store.dataMap[symbol]?.end" class="form-hint">
            {{ historyPreview(store.dataMap[symbol], configPreview.config.history_days ?? configForm.history_days) }}
          </span>
          <span class="form-hint">至少 820 天，含最后 365 天封存。Agent 可在此范围内缩短区间。近 3 年通常可比较近 1 年和区间内全部历史，其他窗口自动跳过。</span>
        </div>

        <div class="config-block">
          <div class="config-block-head">
            <b>每折训练窗口</b>
            <span class="sub">至少选择一个允许比较的窗口</span>
          </div>
          <div class="check-grid">
            <label
              v-for="win in RESEARCH_WINDOWS"
              :key="win"
              class="check-chip"
              :class="{ checked: configForm.windows.includes(win) }"
            >
              <input
                type="checkbox"
                :checked="configForm.windows.includes(win)"
                @change="toggleWindow(win, ($event.target as HTMLInputElement).checked)"
              />
              <span>{{ WINDOW_LABELS[win] ?? win }}</span>
              <span class="minor dim mono">{{ win }}</span>
            </label>
          </div>
        </div>

        <div class="config-block">
          <div class="config-block-head">
            <b>搜索</b>
            <span class="sub">各阶段试验次数与随机种子</span>
          </div>
          <div class="form-grid search-grid">
            <label class="form-field">
              <span class="form-label">策略试验次数</span>
              <input
                v-model.number="configForm.strategy_trials"
                type="number"
                min="0"
                step="1"
                class="ui-input mono"
              />
            </label>
            <label class="form-field">
              <span class="form-label">B 精调试次数</span>
              <input
                v-model.number="configForm.xgb_trials_b"
                type="number"
                min="0"
                step="1"
                class="ui-input mono"
              />
            </label>
            <label class="form-field">
              <span class="form-label">S 精调试次数</span>
              <input
                v-model.number="configForm.xgb_trials_s"
                type="number"
                min="0"
                step="1"
                class="ui-input mono"
              />
            </label>
            <label class="form-field">
              <span class="form-label">随机种子</span>
              <input
                v-model.number="configForm.seed"
                type="number"
                step="1"
                class="ui-input mono"
              />
            </label>
          </div>
        </div>

        <div class="config-block">
          <div class="config-block-head">
            <b>XGBoost 超参（固定值）</b>
            <span class="sub">B / S 分方向独立配置，搜索区间可在高级 JSON 中覆盖</span>
          </div>
          <div class="xgb-grid">
            <div
              v-for="item in XGB_SIDES"
              :key="item.side"
              class="xgb-card"
              :class="item.side === 'B' ? 'side-b' : 'side-s'"
            >
              <div class="xgb-card-head">
                <span class="status-tag" :class="item.side === 'B' ? 'gain' : 'loss'">
                  {{ item.side }}
                </span>
                <b>{{ item.label }}</b>
              </div>
              <div class="xgb-fields">
                <label v-for="field in XGB_FIELDS" :key="field.key" class="xgb-field">
                  <span class="form-label">{{ field.label }}</span>
                  <input
                    type="number"
                    :step="field.step"
                    class="ui-input mono"
                    :value="readXgbValue(item.side, field.key)"
                    @input="writeXgbValue(item.side, field.key, $event)"
                  />
                </label>
              </div>
            </div>
          </div>
        </div>

        <div class="config-block">
          <div class="config-block-head">
            <b>资源</b>
            <span class="sub">单次实验申请值，不得超出研究预算</span>
          </div>
          <div class="form-grid search-grid">
            <label class="form-field">
              <span class="form-label">线程数</span>
              <input
                v-model.number="configForm.threads"
                type="number"
                min="1"
                step="1"
                class="ui-input mono"
              />
            </label>
            <label class="form-field">
              <span class="form-label">单次最长运行（秒）</span>
              <input
                v-model.number="configForm.max_runtime_seconds"
                type="number"
                min="1"
                step="60"
                class="ui-input mono"
              />
            </label>
          </div>
        </div>

        <div class="config-block advanced-block">
          <div class="config-block-head">
            <b class="actions-row" style="gap: 6px">
              <FileJson :size="13" aria-hidden="true" />
              高级 JSON
            </b>
            <div class="actions-row">
              <button type="button" class="ui-link" @click="fillAdvancedFromBase">
                <Plus :size="11" aria-hidden="true" />
                填入当前基础配置
              </button>
              <button
                type="button"
                class="ui-link dim"
                @click="advancedOpen = !advancedOpen"
              >
                {{ advancedOpen ? '收起' : '展开' }}
              </button>
            </div>
          </div>
          <span class="form-hint">
            可选覆盖（深合并）：history_days、features、windows、search、resources、xgb、strategy_params。
            可用于添加 strategy_params 或把固定超参改为搜索区间。留空表示仅使用上方基础字段。
          </span>
          <textarea
            v-if="advancedOpen"
            v-model="advancedJson"
            class="ui-input code-area mono"
            rows="9"
            spellcheck="false"
            aria-label="高级配置 JSON"
            placeholder='例如 {"xgb":{"B":{"max_depth":{"min":2,"max":4,"step":1}}},"strategy_params":{"ema_period":55}}'
          ></textarea>
        </div>

        <details class="preview-details">
          <summary class="sky">最终提交配置预览</summary>
          <pre class="details-pre">{{ configPreview.ok ? JSON.stringify(configPreview.config, null, 2) : configPreview.error }}</pre>
        </details>
      </section>
    </div>

    <div v-if="formError || validationMessage" class="create-error danger">
      {{ formError || validationMessage }}
    </div>

    <div class="create-footer">
      <span class="sub">
        创建后引擎会固定快照、生成基线并登记实验；外部 Agent 通过桌面授权访问，封存集不在研究报告中。
      </span>
      <div class="actions-row">
        <button type="button" class="ui-btn" :disabled="busy" @click="emit('cancel')">取消</button>
        <button
          type="button"
          class="ui-btn strong"
          :disabled="busy || Boolean(validationMessage)"
          @click="handleSubmit"
        >
          <Play :size="12" aria-hidden="true" />
          <span>{{ busy ? '创建中…' : '创建研究' }}</span>
        </button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.study-create {
  display: flex;
  flex-direction: column;
  min-height: 0;
  height: 100%;
}

.create-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  padding: 10px 14px;
  border-bottom: 1px solid var(--border-edge);
  background: var(--bg-bar);
  flex: none;
}

.create-title {
  margin: 0;
  font-size: 13px;
  font-weight: 600;
}

.create-body {
  flex: 1 1 auto;
  min-height: 0;
  overflow-y: auto;
  padding: 12px 14px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.create-card {
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  padding: 10px 12px;
  background: var(--bg-card);
  display: flex;
  flex-direction: column;
  gap: 9px;
}

.card-section-title {
  margin: 0;
  font-size: 12px;
  font-weight: 600;
  color: var(--text-light);
  padding-bottom: 6px;
  border-bottom: 1px solid var(--border-edge);
}

.form-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 8px 10px;
}

.budget-grid {
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
}

.search-grid {
  grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
}

.form-field {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.form-label {
  font-size: 11px;
  color: var(--text-dim);
}

.form-hint {
  font-size: 11px;
  color: var(--text-muted);
  line-height: 1.45;
}

.check-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.check-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 8px;
  border: 1px solid var(--border-ctrl);
  border-radius: var(--radius-ui);
  background: var(--bg-elevated);
  font-size: 12px;
  cursor: pointer;
  user-select: none;
}

.check-chip.checked {
  border-color: var(--accent-border);
  background: var(--accent-soft);
  color: var(--text-light);
}

.check-chip.locked {
  cursor: default;
}

.check-chip input {
  margin: 0;
  accent-color: var(--gold);
}

.config-block {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding-top: 8px;
  border-top: 1px solid var(--border-edge);
}

.config-block:first-of-type {
  padding-top: 0;
  border-top: 0;
}

.config-block-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}

.config-block-head b {
  font-size: 12px;
  font-weight: 600;
  color: var(--text-light);
}

.xgb-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 8px;
}

.xgb-card {
  border: 1px solid var(--border-edge);
  border-radius: var(--radius-ui);
  padding: 7px 9px;
  background: var(--bg-bar);
}

.xgb-card-head {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 6px;
  font-size: 12px;
}

.xgb-fields {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(115px, 1fr));
  gap: 6px 8px;
}

.xgb-field {
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.code-area {
  width: 100%;
  min-height: 140px;
  resize: vertical;
  line-height: 1.45;
  font-size: 11.5px;
  white-space: pre;
  overflow: auto;
}

.preview-details summary {
  cursor: pointer;
  font-size: 12px;
}

.create-error {
  flex: none;
  padding: 6px 14px;
  border-top: 1px solid var(--border-edge);
  font-size: 12px;
  background: var(--danger-bg);
  color: var(--danger-text);
}

.create-footer {
  flex: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  padding: 8px 14px;
  border-top: 1px solid var(--border-edge);
  background: var(--bg-bar);
}

.create-footer .sub {
  max-width: 560px;
  line-height: 1.45;
}
</style>
