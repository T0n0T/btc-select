<script setup lang="ts">
import {
  darkTheme,
  dateZhCN,
  type GlobalThemeOverrides,
  lightTheme,
  NConfigProvider,
  NMessageProvider,
  zhCN,
} from 'naive-ui';
import type { UnlistenFn } from '@tauri-apps/api/event';
import { computed, defineAsyncComponent, onBeforeUnmount, onMounted } from 'vue';
import {
  detectWindowRole,
  listenIndicatorImportRequests,
  respondIndicatorImport,
  type IndicatorImportRequestPayload,
} from '@/api/ipc';
import { useAppStore } from '@/stores/app';
import { useImportedIndicatorsStore } from '@/stores/importedIndicators';
import { usePrefsStore } from '@/stores/prefs';

const MainWindow = defineAsyncComponent(() => import('@/components/MainWindow.vue'));
const TickerWindow = defineAsyncComponent(() => import('@/components/TickerWindow.vue'));

const role = detectWindowRole();
const appStore = useAppStore();
const prefs = usePrefsStore();
const importedIndicators = useImportedIndicatorsStore();
let indicatorImportUnlisten: UnlistenFn | null = null;
let disposed = false;

const themeOverrides = computed<GlobalThemeOverrides>(() => {
  const isDark = prefs.resolvedTheme === 'dark';
  if (isDark) {
    return {
      common: {
        primaryColor: '#f5b841',
        primaryColorHover: '#ffca63',
        primaryColorPressed: '#e0a22d',
        primaryColorSuppl: '#f5b841',
        infoColor: '#58a6ff',
        successColor: '#2ebd85',
        warningColor: '#f5b841',
        errorColor: '#f6465d',
        bodyColor: '#000000',
        cardColor: '#0d0d0f',
        modalColor: '#121215',
        popoverColor: '#16161a',
        tableColor: '#0d0d0f',
        inputColor: '#16161a',
        borderColor: '#222226',
        textColorBase: '#f5f5f7',
        textColor1: '#f5f5f7',
        textColor2: '#d1d5db',
        textColor3: '#8e8e93',
        borderRadius: '4px',
        fontFamily:
          "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif",
      },
      Button: {
        colorPrimary: '#ffffff',
        colorHoverPrimary: '#e5e7eb',
        colorPressedPrimary: '#d1d5db',
        colorFocusPrimary: '#e5e7eb',
        borderPrimary: '1px solid #ffffff',
        borderHoverPrimary: '1px solid #e5e7eb',
        borderPressedPrimary: '1px solid #d1d5db',
        borderFocusPrimary: '1px solid #e5e7eb',
        textColorPrimary: '#09090b',
        textColorHoverPrimary: '#09090b',
        textColorPressedPrimary: '#09090b',
        textColorFocusPrimary: '#09090b',
      },
      Switch: {
        railColor: '#2a2a30',
        railColorActive: '#2ebd85',
      },
      Input: {
        color: '#16161a',
        colorFocus: '#16161a',
        border: '1px solid #323238',
        borderHover: '1px solid #636366',
        borderFocus: '1px solid #f5f5f7',
      },
      Popover: {
        color: '#16161a',
        borderRadius: '4px',
      },
    };
  }
  return {
    common: {
      primaryColor: '#b87105',
      primaryColorHover: '#9f6003',
      primaryColorPressed: '#855002',
      primaryColorSuppl: '#b87105',
      infoColor: '#0969da',
      successColor: '#0f9d68',
      warningColor: '#b4690e',
      errorColor: '#d1242f',
      bodyColor: '#f4f5f7',
      cardColor: '#ffffff',
      modalColor: '#ffffff',
      popoverColor: '#ffffff',
      tableColor: '#ffffff',
      inputColor: '#ffffff',
      borderColor: '#e5e7eb',
      textColorBase: '#0d0d0f',
      textColor1: '#0d0d0f',
      textColor2: '#374151',
      textColor3: '#6b7280',
      borderRadius: '4px',
      fontFamily:
        "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif",
    },
    Button: {
      colorPrimary: '#0d0d0f',
      colorHoverPrimary: '#27272a',
      colorPressedPrimary: '#3f3f46',
      colorFocusPrimary: '#27272a',
      borderPrimary: '1px solid #0d0d0f',
      borderHoverPrimary: '1px solid #27272a',
      borderPressedPrimary: '1px solid #3f3f46',
      borderFocusPrimary: '1px solid #27272a',
      textColorPrimary: '#ffffff',
      textColorHoverPrimary: '#ffffff',
      textColorPressedPrimary: '#ffffff',
      textColorFocusPrimary: '#ffffff',
    },
    Switch: {
      railColor: '#d1d5db',
      railColorActive: '#0f9d68',
    },
    Input: {
      color: '#ffffff',
      colorFocus: '#ffffff',
      border: '1px solid #d1d5db',
      borderHover: '1px solid #9ca3af',
      borderFocus: '1px solid #0d0d0f',
    },
    Popover: {
      color: '#ffffff',
      borderRadius: '4px',
    },
  };
});

async function handleIndicatorImportRequest(request: IndicatorImportRequestPayload) {
  try {
    const imported = importedIndicators.importFile(request.file_name, request.content, {
      activate: request.activate,
    });
    await respondIndicatorImport({
      request_id: request.request_id,
      ok: true,
      result: {
        id: imported.record.id,
        title: imported.record.title,
        replaced: imported.replaced,
        activated: importedIndicators.activeId === imported.record.id,
      },
    });
  } catch (error) {
    await respondIndicatorImport({
      request_id: request.request_id,
      ok: false,
      error: error instanceof Error ? error.message : String(error),
    }).catch(() => {});
  }
}

onMounted(() => {
  if (role === 'ticker') {
    document.documentElement.classList.add('is-ticker');
    document.body.classList.add('is-ticker');
  }
  void prefs.init(role, (visible) => {
    appStore.tickerVisible = visible;
  });
  if (role === 'main') {
    importedIndicators.init();
    void listenIndicatorImportRequests((request) => {
      void handleIndicatorImportRequest(request);
    }).then((unlisten) => {
      if (disposed) {
        unlisten?.();
      } else {
        indicatorImportUnlisten = unlisten;
      }
    });
  }
});

onBeforeUnmount(() => {
  disposed = true;
  indicatorImportUnlisten?.();
  indicatorImportUnlisten = null;
  prefs.dispose();
  document.documentElement.classList.remove('is-ticker');
  document.body.classList.remove('is-ticker', 'ticker-transparent');
});
</script>

<template>
  <n-config-provider
    :theme="prefs.resolvedTheme === 'dark' ? darkTheme : lightTheme"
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
