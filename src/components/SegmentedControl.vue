<script setup lang="ts" generic="T extends string | number">
import type { Component } from 'vue';

const props = defineProps<{
  modelValue: T;
  options: readonly { value: T; label: string; icon?: Component }[];
  label: string;
  small?: boolean;
}>();

const emit = defineEmits<{
  'update:modelValue': [value: T];
}>();

function select(value: T) {
  if (value !== props.modelValue) {
    emit('update:modelValue', value);
  }
}
</script>

<template>
  <div class="seg" :class="{ small }" role="radiogroup" :aria-label="label">
    <button
      v-for="opt in options"
      :key="String(opt.value)"
      type="button"
      role="radio"
      :aria-checked="modelValue === opt.value"
      :class="{ active: modelValue === opt.value }"
      @click="select(opt.value)"
    >
      <component :is="opt.icon" v-if="opt.icon" :size="small ? 12 : 14" aria-hidden="true" />
      <span>{{ opt.label }}</span>
    </button>
  </div>
</template>

<style scoped>
.seg {
  display: inline-flex;
  align-items: center;
  gap: 2px;
  padding: 2px;
  border-radius: var(--radius-ui);
  background: var(--bg-elevated);
  border: 1px solid var(--border-edge);
}

.seg button {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  padding: 3px 9px;
  border: 1px solid transparent;
  border-radius: 2px;
  background: transparent;
  color: var(--text-dim);
  font-size: 12px;
  font-weight: 500;
  line-height: 1.35;
  white-space: nowrap;
}

.seg.small button {
  padding: 1px 7px;
  font-size: 11.5px;
  gap: 4px;
}

.seg button:hover:not(.active) {
  color: var(--text-light);
}

.seg button.active {
  background: var(--bg-card);
  border-color: var(--border-ctrl);
  color: var(--text-light);
  font-weight: 600;
  box-shadow: none;
}
</style>
