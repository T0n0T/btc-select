<script setup lang="ts">
import { darkTheme, dateZhCN, type GlobalThemeOverrides, NConfigProvider, NMessageProvider, zhCN } from 'naive-ui';
import { defineAsyncComponent, onBeforeUnmount, onMounted } from 'vue';
import { detectWindowRole } from '@/api/ipc';

const MainWindow = defineAsyncComponent(() => import('@/components/MainWindow.vue'));
const TickerWindow = defineAsyncComponent(() => import('@/components/TickerWindow.vue'));

const role = detectWindowRole();

const themeOverrides: GlobalThemeOverrides = {
  common: {
    primaryColor: '#ffca6c',
    primaryColorHover: '#ffd486',
    primaryColorPressed: '#f0b955',
    primaryColorSuppl: '#ffca6c',
    infoColor: '#93baff',
    successColor: '#56d7ad',
    warningColor: '#ffca6c',
    errorColor: '#ff8291',
    bodyColor: '#11161e',
    cardColor: '#191f29',
    modalColor: '#191f29',
    popoverColor: '#1d2531',
    tableColor: '#131922',
    inputColor: '#202935',
    borderColor: '#2e3744',
    textColorBase: '#e9eff7',
    textColor1: '#e9eff7',
    textColor2: '#c5d1df',
    textColor3: '#9baabc',
    borderRadius: '6px',
    fontFamily:
      "'Inter', system-ui, -apple-system, 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif",
  },
  Switch: {
    railColorActive: '#56d7ad',
  },
  Input: {
    color: '#202935',
    colorFocus: '#202935',
    border: '1px solid #354150',
    borderHover: '1px solid #9baabc',
    borderFocus: '1px solid #ffca6c',
  },
};

onMounted(() => {
  if (role === 'ticker') {
    document.documentElement.classList.add('is-ticker');
    document.body.classList.add('is-ticker');
  }
});

onBeforeUnmount(() => {
  document.documentElement.classList.remove('is-ticker');
  document.body.classList.remove('is-ticker');
});
</script>

<template>
  <n-config-provider
    :theme="darkTheme"
    :theme-overrides="themeOverrides"
    :locale="zhCN"
    :date-locale="dateZhCN"
  >
    <n-message-provider>
      <TickerWindow v-if="role === 'ticker'" />
      <MainWindow v-else />
    </n-message-provider>
  </n-config-provider>
</template>
