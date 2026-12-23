<script setup lang="ts">
import { Cpu, Database, Palette, PanelTop, ScrollText } from '@lucide/vue';
import { type Component, ref } from 'vue';
import SettingsAppearanceSection from '@/components/settings/SettingsAppearanceSection.vue';
import SettingsDataSection from '@/components/settings/SettingsDataSection.vue';
import SettingsLogsSection from '@/components/settings/SettingsLogsSection.vue';
import SettingsTickerSection from '@/components/settings/SettingsTickerSection.vue';
import SettingsTrainingSection from '@/components/settings/SettingsTrainingSection.vue';
import { useAppStore } from '@/stores/app';

type SettingsSectionId = 'data' | 'appearance' | 'ticker' | 'train' | 'logs';

const store = useAppStore();

const NAV_ITEMS: readonly { id: SettingsSectionId; label: string; icon: Component }[] = [
  { id: 'data', label: '数据管理', icon: Database },
  { id: 'appearance', label: '外观与配色', icon: Palette },
  { id: 'ticker', label: '悬浮条与提醒', icon: PanelTop },
  { id: 'train', label: '训练与策略', icon: Cpu },
  { id: 'logs', label: '日志与诊断', icon: ScrollText },
];

const activeSection = ref<SettingsSectionId>('data');
const mainScrollRef = ref<HTMLElement | null>(null);
const sectionEls = ref<Partial<Record<SettingsSectionId, HTMLElement>>>({});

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
        <SettingsDataSection />
      </section>

      <!-- 2. Appearance & Color Scheme -->
      <section :ref="(el) => setSectionRef('appearance', el)" class="flat-section">
        <SettingsAppearanceSection />
      </section>

      <!-- 3. Ticker & Alert -->
      <section :ref="(el) => setSectionRef('ticker', el)" class="flat-section">
        <SettingsTickerSection />
      </section>

      <!-- 4. Training & Strategy -->
      <section :ref="(el) => setSectionRef('train', el)" class="flat-section">
        <SettingsTrainingSection />
      </section>

      <!-- 5. Logs & Diagnostics -->
      <section :ref="(el) => setSectionRef('logs', el)" class="flat-section">
        <SettingsLogsSection />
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
}
</style>
