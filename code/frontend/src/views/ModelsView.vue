<template>
  <div class="models-view">
    <header class="page-head fade-in-up">
      <h1 class="section-title">
        <el-icon><Cpu /></el-icon>
        模型介绍
      </h1>
      <p class="section-subtitle">
        深入了解本项目使用的四个分类模型 —— 架构、超参数、训练配置、性能指标与优缺点对比。
      </p>
    </header>

    <div v-if="loading" v-loading="true" class="state-block"></div>

    <template v-else-if="models.length">
      <section class="model-tabs fade-in-up">
        <div
          v-for="m in models"
          :key="m.name"
          class="tab-card"
          :class="{ active: activeName === m.name }"
          :style="activeName === m.name ? { borderColor: m.color, background: m.color + '10' } : {}"
          @click="activeName = m.name"
        >
          <div class="tab-dot" :style="{ background: m.color }"></div>
          <div class="tab-info">
            <div class="tab-title">{{ m.name_cn }}</div>
            <div class="tab-en">{{ m.name }} · {{ m.type }}</div>
          </div>
        </div>
      </section>

      <section v-if="current" class="glass-card detail-section fade-in-up">
        <el-tabs v-model="activeTab" class="detail-tabs">
          <el-tab-pane label="架构" name="arch">
            <h3 class="block-title">网络架构</h3>
            <pre class="code-block">{{ current.architecture }}</pre>
            <h3 class="block-title">主要超参数</h3>
            <el-descriptions :column="2" border>
              <el-descriptions-item
                v-for="(v, k) in current.params"
                :key="k"
                :label="formatKey(k)"
              >
                {{ formatValue(v) }}
              </el-descriptions-item>
            </el-descriptions>
          </el-tab-pane>

          <el-tab-pane label="训练配置" name="train">
            <h3 class="block-title">训练配置</h3>
            <el-descriptions :column="2" border>
              <el-descriptions-item
                v-for="(v, k) in current.training"
                :key="k"
                :label="formatKey(k)"
              >
                {{ formatValue(v) }}
              </el-descriptions-item>
            </el-descriptions>
          </el-tab-pane>

          <el-tab-pane label="性能指标" name="metrics">
            <h3 class="block-title">测试集性能</h3>
            <div class="metrics-grid">
              <div
                v-for="(v, k) in perfEntries"
                :key="k"
                class="metric-card"
                :style="{ borderColor: current.color }"
              >
                <div class="metric-label">{{ perfLabel(k) }}</div>
                <div class="metric-value" :style="{ color: current.color }">
                  {{ typeof v === 'number' ? (v * 100).toFixed(2) + '%' : v }}
                </div>
              </div>
            </div>
            <h3 class="block-title" style="margin-top: 24px">训练曲线</h3>
            <div v-if="current.name === 'SVM' || current.name === 'Random Forest'" class="no-train-msg">
              <el-icon><InfoFilled /></el-icon>
              <span>传统机器学习模型（{{ current.name }}）使用 GridSearchCV 交叉验证调参，无需 epoch 训练曲线。训练配置详见「训练配置」标签页。</span>
            </div>
            <div v-else class="train-row">
              <EChartCanvas :option="trainLossOption" :height="320" class="chart-half" />
              <EChartCanvas :option="trainAccOption" :height="320" class="chart-half" />
            </div>
          </el-tab-pane>

          <el-tab-pane label="优缺点" name="proscons">
            <div class="proscons-grid">
              <div class="pros-card">
                <div class="card-head">
                  <el-icon><CircleCheckFilled /></el-icon>
                  <span>优势</span>
                </div>
                <ul>
                  <li v-for="(p, i) in current.pros" :key="i">{{ p }}</li>
                </ul>
              </div>
              <div class="cons-card">
                <div class="card-head">
                  <el-icon><WarningFilled /></el-icon>
                  <span>不足</span>
                </div>
                <ul>
                  <li v-for="(c, i) in current.cons" :key="i">{{ c }}</li>
                </ul>
              </div>
            </div>
          </el-tab-pane>
        </el-tabs>
      </section>
    </template>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { Cpu, CircleCheckFilled, InfoFilled, WarningFilled } from '@element-plus/icons-vue'
import EChartCanvas from '@/components/EChartCanvas.vue'
import { getModelsInfo, type ModelStaticInfo } from '@/api/models'
import { getTrainingCurve, type TrainingCurveData } from '@/api/chartdata'

const models = ref<ModelStaticInfo[]>([])
const loading = ref(true)
const activeName = ref<string>('MobileNetV2')
const activeTab = ref<string>('arch')

const trainData = ref<TrainingCurveData | null>(null)
const trainModel = ref('')
const trainLoading = ref(false)

const fetchTraining = async (name: string) => {
  if (trainModel.value === name && trainData.value) return
  trainLoading.value = true
  trainModel.value = name
  try {
    if (name === 'SVM' || name === 'Random Forest') {
      trainData.value = null
      return
    }
    const { data } = await getTrainingCurve(name)
    trainData.value = data
  } finally {
    trainLoading.value = false
  }
}

onMounted(async () => {
  try {
    const data = await getModelsInfo()
    models.value = data.models
  } finally {
    loading.value = false
  }
  fetchTraining(activeName.value)
})

watch(activeName, (n) => fetchTraining(n))

const current = computed(() => models.value.find((m) => m.name === activeName.value))

const trainLossOption = computed(() => {
  if (!trainData.value) return {}
  const d = trainData.value
  return {
    tooltip: { trigger: 'axis' as const },
    title: { text: 'Loss 曲线', left: 'center', textStyle: { fontSize: 13 } },
    legend: { bottom: 0 },
    xAxis: { type: 'category' as const, data: d.epochs.map(String), name: 'Epoch' },
    yAxis: { type: 'value' as const, name: 'Loss' },
    series: [
      { type: 'line', name: '训练损失', data: d.loss.train, smooth: true, lineStyle: { color: '#2196F3' },
        markLine: { silent: true, symbol: 'none', data: [{ xAxis: String(d.bestEpoch), label: { formatter: '最佳' } }], lineStyle: { color: '#999', type: 'dotted' } } },
      { type: 'line', name: '验证损失', data: d.loss.val, smooth: true, lineStyle: { color: '#FF5722', type: 'dashed' } },
    ],
  }
})

const trainAccOption = computed(() => {
  if (!trainData.value) return {}
  const d = trainData.value
  return {
    tooltip: { trigger: 'axis' as const },
    title: { text: 'Accuracy 曲线', left: 'center', textStyle: { fontSize: 13 } },
    legend: { bottom: 0 },
    xAxis: { type: 'category' as const, data: d.epochs.map(String), name: 'Epoch' },
    yAxis: { type: 'value' as const, name: 'Accuracy', min: 0, max: 1.05 },
    series: [
      { type: 'line', name: '训练准确率', data: d.acc.train, smooth: true, lineStyle: { color: '#4CAF50' },
        markLine: { silent: true, symbol: 'none', data: [{ xAxis: String(d.bestEpoch), label: { formatter: '最佳' } }], lineStyle: { color: '#999', type: 'dotted' } } },
      { type: 'line', name: '验证准确率', data: d.acc.val, smooth: true, lineStyle: { color: '#FF9800', type: 'dashed' } },
    ],
  }
})

// 过滤掉 model 字段，只保留数值指标
const perfEntries = computed(() => {
  if (!current.value?.performance) return {}
  const entries: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(current.value.performance)) {
    if (k !== 'model') entries[k] = v
  }
  return entries
})

const METRIC_CN: Record<string, string> = {
  accuracy: '准确率',
  macro_precision: '宏精确率',
  macro_recall: '宏召回率',
  macro_f1: '宏 F1 分数',
  macro_auc: '宏 AUC',
}

const perfLabel = (k: string) => METRIC_CN[k] || k

const formatKey = (k: string) => k.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())

const formatValue = (v: unknown) => {
  if (typeof v === 'object' && v !== null) return JSON.stringify(v)
  return String(v)
}
</script>

<style lang="scss" scoped>
.models-view { display: flex; flex-direction: column; gap: 20px; }
.state-block { height: 360px; background: white; border-radius: var(--radius-md); }
.train-row { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.chart-half { min-height: 280px; }
.no-train-msg {
  display: flex; align-items: center; gap: 10px;
  padding: 20px 24px; border-radius: var(--radius-md);
  background: linear-gradient(135deg, rgba(16, 185, 129, 0.06) 0%, rgba(99, 102, 241, 0.06) 100%);
  border: 1px solid var(--color-border); color: var(--color-text-muted); font-size: 14px;
  .el-icon { color: var(--color-primary); font-size: 20px; flex-shrink: 0; }
}
@media (max-width: 768px) { .train-row { grid-template-columns: 1fr; } }

.model-tabs {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 12px;

  @media (max-width: 768px) {
    grid-template-columns: repeat(2, 1fr);
  }
}

.tab-card {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 16px;
  background: white;
  border: 2px solid var(--color-border);
  border-radius: var(--radius-md);
  cursor: pointer;
  transition: all 0.2s ease;

  &:hover {
    transform: translateY(-2px);
    box-shadow: var(--shadow-md);
  }

  &.active {
    box-shadow: var(--shadow-md);
  }
}

.tab-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  flex-shrink: 0;
}

.tab-title {
  font-size: 15px;
  font-weight: 700;
}

.tab-en {
  font-size: 11px;
  color: var(--color-text-muted);
}

.detail-tabs {
  :deep(.el-tabs__content) {
    padding-top: 8px;
  }
}

.block-title {
  font-size: 16px;
  font-weight: 700;
  margin: 0 0 12px;
  color: var(--color-text);
}

.code-block {
  background: #0f172a;
  color: #d1fae5;
  padding: 16px 20px;
  border-radius: var(--radius-sm);
  font-family: 'JetBrains Mono', 'Fira Code', monospace;
  font-size: 13px;
  line-height: 1.7;
  white-space: pre-wrap;
  margin: 0 0 24px;
}

.metrics-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 12px;
}

.metric-card {
  background: white;
  border: 2px solid var(--color-border);
  border-left-width: 4px;
  border-radius: var(--radius-sm);
  padding: 16px;
  text-align: center;
}

.metric-label {
  font-size: 12px;
  color: var(--color-text-muted);
  margin-bottom: 6px;
}

.metric-value {
  font-size: 22px;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
}

.proscons-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 20px;

  @media (max-width: 768px) {
    grid-template-columns: 1fr;
  }
}

.pros-card,
.cons-card {
  border-radius: var(--radius-md);
  padding: 20px;
}

.pros-card {
  background: linear-gradient(135deg, rgba(16, 185, 129, 0.08) 0%, rgba(52, 211, 153, 0.04) 100%);
  border: 1px solid rgba(16, 185, 129, 0.2);
}

.cons-card {
  background: linear-gradient(135deg, rgba(245, 158, 11, 0.08) 0%, rgba(239, 68, 68, 0.04) 100%);
  border: 1px solid rgba(245, 158, 11, 0.2);
}

.card-head {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 16px;
  font-weight: 700;
  margin-bottom: 12px;
}

.pros-card .card-head {
  color: var(--color-primary-dark);
}

.cons-card .card-head {
  color: var(--color-warning);
}

ul {
  margin: 0;
  padding-left: 20px;
  line-height: 1.8;
  color: var(--color-text);
}
</style>
