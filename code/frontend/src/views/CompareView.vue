<template>
  <div class="compare-view">
    <header class="page-head fade-in-up">
      <h1 class="section-title">
        <el-icon><DataLine /></el-icon>
        模型对比分析
      </h1>
      <p class="section-subtitle">
        四模型 × 5 指标综合对比，含雷达图、柱状图、混淆矩阵、ROC 曲线。
      </p>
    </header>

    <section class="glass-card fade-in-up">
      <h3 class="section-title">🕸 雷达图 · 5 指标</h3>
      <EChartCanvas :option="radarOption" :height="480" />
    </section>

    <section class="glass-card fade-in-up">
      <h3 class="section-title">📊 五项指标分组柱状</h3>
      <div class="metrics-grid">
        <EChartCanvas v-for="(opt, i) in metricsOptions" :key="i" :option="opt" :height="280" class="metric-cell" />
      </div>
    </section>

    <section class="glass-card fade-in-up">
      <h3 class="section-title">🎯 混淆矩阵</h3>
      <el-radio-group v-model="cmModel" class="cm-radio">
        <el-radio-button v-for="m in modelNames" :key="m" :value="m">{{ m }}</el-radio-button>
      </el-radio-group>
      <EChartCanvas :option="cmOption" :height="500" :key="cmModel" class="cm-chart" />
    </section>

    <section class="glass-card fade-in-up">
      <h3 class="section-title">📈 ROC 曲线叠加</h3>
      <EChartCanvas :option="rocOption" :height="420" />
    </section>

    <section class="glass-card fade-in-up">
      <h3 class="section-title">🎯 各类别精确率 / 召回率</h3>
      <div class="pr-row">
        <EChartCanvas :option="prPrecisionOption" :height="360" class="chart-half" />
        <EChartCanvas :option="prRecallOption" :height="360" class="chart-half" />
      </div>
    </section>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { DataLine } from '@element-plus/icons-vue'
import EChartCanvas from '@/components/EChartCanvas.vue'
import {
  getConfusion,
  getMetrics,
  getPerClass,
  getRadar,
  getROC,
  type ConfusionData,
  type MetricsData,
  type PerClassData,
  type RadarData,
  type ROCData,
} from '@/api/chartdata'

// ---- 数据 ----
const radarData = ref<RadarData | null>(null)
const metricsData = ref<MetricsData | null>(null)
const confusionData = ref<ConfusionData | null>(null)
const rocData = ref<ROCData | null>(null)
const perClassData = ref<PerClassData | null>(null)
const cmModel = ref('MobileNetV2')
const modelNames = ref<string[]>([])

onMounted(async () => {
  const [rd, md, roc, pc] = await Promise.all([
    getRadar().then(r => r.data),
    getMetrics().then(r => r.data),
    getROC().then(r => r.data),
    getPerClass().then(r => r.data),
  ])
  radarData.value = rd
  metricsData.value = md
  rocData.value = roc
  perClassData.value = pc
  modelNames.value = pc.modelNames
})

watch(cmModel, async (m) => {
  const { data } = await getConfusion(m)
  confusionData.value = data
}, { immediate: true })

// ---- ECharts 计算属性 ----
const radarOption = computed(() => {
  if (!radarData.value) return {}
  const d = radarData.value
  return {
    tooltip: {},
    legend: { bottom: 0 },
    radar: { indicator: d.indicator, radius: '65%' },
    series: [{
      type: 'radar',
      data: d.series.map(s => ({
        name: s.name,
        value: s.value,
        areaStyle: { opacity: 0.15 },
        lineStyle: { width: 2 },
        itemStyle: s.itemStyle,
      })),
    }],
  }
})

const metricsOptions = computed(() => {
  if (!metricsData.value) return []
  return metricsData.value.charts.map(c => ({
    tooltip: { trigger: 'axis' as const },
    title: { text: c.title, left: 'center', textStyle: { fontSize: 13, fontWeight: 600 } },
    xAxis: { type: 'category' as const, data: c.xAxis, axisLabel: { rotate: 12 } },
    yAxis: { type: 'value' as const, max: 1.05 },
    series: [{
      type: 'bar' as const,
      data: c.values.map((v, j) => ({
        value: v,
        itemStyle: { color: c.colors[j] },
        label: { show: true, position: 'top' as const, formatter: '{c}', fontSize: 10 },
      })),
    }],
  }))
})

const cmOption = computed(() => {
  if (!confusionData.value) return {}
  const d = confusionData.value
  return {
    tooltip: { position: 'top', formatter: (p: { value: number[] }) =>
      `真实: ${d.yAxis[p.value[1]]}<br/>预测: ${d.xAxis[p.value[0]]}<br/>数量: ${p.value[2]}` },
    xAxis: { type: 'category' as const, data: d.xAxis, name: '预测类别', axisLabel: { rotate: 15 } },
    yAxis: { type: 'category' as const, data: d.yAxis, name: '真实类别' },
    visualMap: { min: 0, max: Math.max(...d.data.map(r => r[2]), 5) || 5, calculable: true,
      orient: 'horizontal' as const, left: 'center', bottom: 0,
      inRange: { color: ['#f0fdf4', '#d1fae5', '#6ee7b7', '#34d399', '#047857'] } },
    series: [{
      type: 'heatmap',
      data: d.data,
      label: { show: true, fontSize: 12, fontWeight: 500 },
      emphasis: { itemStyle: { shadowBlur: 10, shadowColor: 'rgba(0,0,0,0.3)' } },
    }],
    title: { text: `Accuracy: ${(d.accuracy * 100).toFixed(2)}%`, left: 'center',
      textStyle: { fontSize: 13, fontWeight: 700, color: '#10b981' }, top: 2 },
  }
})

const rocOption = computed(() => {
  if (!rocData.value) return {}
  return {
    tooltip: { trigger: 'axis' as const, formatter: (ps: { seriesName: string; value: number[] }[]) => {
      const items = ps.map(p => `${p.seriesName}: ${p.value[1].toFixed(3)}`).join('<br/>')
      return `FPR: ${ps[0].value[0].toFixed(3)}<br/>${items}`
    }},
    legend: { bottom: 0 },
    xAxis: { type: 'value' as const, name: 'FPR', min: 0, max: 1 },
    yAxis: { type: 'value' as const, name: 'TPR', min: 0, max: 1.05 },
    series: [
      { type: 'line', name: 'Random', data: [[0, 0], [1, 1]], lineStyle: { type: 'dashed', color: '#999' }, showSymbol: false, symbol: 'none' },
      ...rocData.value.series.map(s => ({
        type: 'line' as const,
        name: s.name,
        data: s.data,
        lineStyle: s.lineStyle,
        itemStyle: s.itemStyle,
        showSymbol: false,
        smooth: true,
      })),
    ],
  }
})

const prPrecisionOption = computed(() => prGroupOption('precision'))
const prRecallOption = computed(() => prGroupOption('recall'))

const prGroupOption = (metric: 'precision' | 'recall') => {
  if (!perClassData.value) return {}
  const d = perClassData.value
  return {
    tooltip: { trigger: 'axis' as const },
    legend: { bottom: 0 },
    title: { text: metric === 'precision' ? '精确率 (Precision)' : '召回率 (Recall)',
      left: 'center', textStyle: { fontSize: 13, fontWeight: 600 } },
    xAxis: { type: 'category' as const, data: d.classNames, axisLabel: { rotate: 12 } },
    yAxis: { type: 'value' as const, max: 1.1 },
    series: d.modelNames.map((m, i) => ({
      name: m,
      type: 'bar' as const,
      data: d[metric][m].map(v => ({
        value: v,
        itemStyle: { color: d.modelColors[i] },
      })),
    })),
  }
}
</script>

<style lang="scss" scoped>
.compare-view { display: flex; flex-direction: column; gap: 20px; }
.cm-radio { margin-bottom: 16px; }
.cm-chart { min-height: 400px; }
.metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }
.metric-cell { min-height: 220px; }
.pr-row { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.chart-half { min-height: 300px; }
@media (max-width: 768px) { .pr-row, .metrics-grid { grid-template-columns: 1fr; } }
</style>
