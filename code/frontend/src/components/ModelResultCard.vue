<template>
  <div class="model-result-card" :style="{ borderColor: result.color }">
    <div class="card-head" :style="{ background: result.color }">
      <div class="head-title">{{ result.name_cn }}</div>
      <div class="head-en">{{ result.name }}</div>
    </div>
    <div class="card-body">
      <div class="pred-row">
        <div class="pred-label">预测类别</div>
        <div class="pred-class" :style="{ color: result.color }">{{ result.pred_class_cn }}</div>
        <div class="pred-class-en">{{ result.pred_class }}</div>
      </div>
      <div class="confidence-row">
        <div class="conf-label">置信度</div>
        <div class="conf-bar">
          <div class="conf-fill" :style="{ width: confPct + '%', background: result.color }"></div>
        </div>
        <div class="conf-value" :style="{ color: result.color }">{{ confPct.toFixed(1) }}%</div>
      </div>
      <div class="probs">
        <div v-for="(p, i) in result.probs" :key="i" class="prob-row" :class="{ top: i === topIdx }">
          <span class="prob-name">{{ result.class_names_cn[i] }}</span>
          <span class="prob-pct">{{ (p * 100).toFixed(1) }}%</span>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import type { ModelResult } from '@/api/predict'

const props = defineProps<{ result: ModelResult }>()

const confPct = computed(() => props.result.confidence * 100)
const topIdx = computed(() => props.result.probs.indexOf(Math.max(...props.result.probs)))
</script>

<style lang="scss" scoped>
.model-result-card {
  background: white;
  border: 2px solid var(--color-border);
  border-radius: var(--radius-md);
  overflow: hidden;
  box-shadow: var(--shadow-sm);
  transition: transform 0.2s ease, box-shadow 0.2s ease;
  display: flex;
  flex-direction: column;
  height: 100%;

  &:hover {
    transform: translateY(-4px);
    box-shadow: var(--shadow-lg);
  }
}

.card-head {
  padding: 12px 16px;
  color: white;

  .head-title {
    font-size: 16px;
    font-weight: 700;
  }
  .head-en {
    font-size: 11px;
    opacity: 0.85;
    letter-spacing: 0.5px;
  }
}

.card-body {
  padding: 16px;
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.pred-row {
  text-align: center;
  padding: 8px 0 12px;
  border-bottom: 1px dashed rgba(15, 23, 42, 0.08);
}

.pred-label {
  font-size: 11px;
  color: var(--color-text-muted);
  margin-bottom: 4px;
}

.pred-class {
  font-size: 24px;
  font-weight: 800;
  line-height: 1.1;
}

.pred-class-en {
  font-size: 11px;
  color: var(--color-text-muted);
  margin-top: 2px;
  letter-spacing: 0.5px;
}

.confidence-row {
  display: grid;
  grid-template-columns: auto 1fr auto;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: var(--color-text-muted);
}

.conf-bar {
  height: 6px;
  background: rgba(15, 23, 42, 0.06);
  border-radius: 3px;
  overflow: hidden;
}

.conf-fill {
  height: 100%;
  border-radius: 3px;
  transition: width 0.6s ease;
}

.conf-value {
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}

.probs {
  display: flex;
  flex-direction: column;
  gap: 4px;
  flex: 1;
}

.prob-row {
  display: flex;
  justify-content: space-between;
  font-size: 12px;
  color: var(--color-text-muted);
  padding: 3px 6px;
  border-radius: 4px;

  &.top {
    background: rgba(16, 185, 129, 0.1);
    color: var(--color-primary-dark);
    font-weight: 600;
  }
}
</style>
