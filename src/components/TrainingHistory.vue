<script setup lang="ts">
import { computed, ref } from 'vue';

const days = defineModel<number | 'full'>({ required: true });
const presets = [1095, 1460, 1825];
const editing = ref(false);
const selected = computed(() =>
  days.value === 'full' ? 'full' : editing.value || !presets.includes(days.value) ? 'custom' : String(days.value),
);

function changeRange(event: Event) {
  const value = (event.target as HTMLSelectElement).value;
  editing.value = value === 'custom';
  if (!editing.value) days.value = value === 'full' ? 'full' : Number(value);
  else if (days.value === 'full') days.value = 1095;
}

function changeDays(event: Event) {
  const input = event.target as HTMLInputElement;
  if (input.validity.valid && Number.isSafeInteger(input.valueAsNumber)) days.value = input.valueAsNumber;
  else {
    input.reportValidity();
    input.value = String(days.value);
  }
}
</script>

<template>
  <div class="history-range" title="从最后一根已收盘 K 线向前计算，含 365 天封存。历史不足时使用可用区间。">
    <select :value="selected" class="ui-select" aria-label="训练历史范围" @change="changeRange">
      <option v-for="n in presets" :key="n" :value="String(n)">近 {{ n / 365 }} 年</option>
      <option value="custom">自定天数</option>
      <option value="full">全部历史</option>
    </select>
    <template v-if="selected === 'custom'">
      <input :value="days" aria-label="训练历史天数" type="number" class="ui-input mono"
        required min="820" step="1" @change="changeDays" /> 天
    </template>
  </div>
</template>

<style scoped>
.history-range { display: inline-flex; gap: 5px; align-items: center; }
.history-range input { width: 82px; }
</style>
