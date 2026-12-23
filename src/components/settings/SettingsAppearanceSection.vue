<script setup lang="ts">
import { Monitor, Moon, Sun } from '@lucide/vue';
import SegmentedControl from '@/components/SegmentedControl.vue';
import { usePrefsStore } from '@/stores/prefs';
import type { ColorScheme, ThemeMode } from '@/utils/theme';

const prefs = usePrefsStore();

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
</script>

<template>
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
</template>

<style scoped src="./settings-shared.css"></style>
<style scoped>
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
</style>
