<template>
  <div class="data-view">
    <header class="page-head fade-in-up">
      <h1 class="section-title">
        <el-icon><DataAnalysis /></el-icon>
        数据探索
      </h1>
      <p class="section-subtitle">
        探索 TrashNet 数据集 —— 各类别样本数量、图像尺寸与长宽比分布、颜色与亮度统计。
      </p>
    </header>

    <section v-if="summary" class="stats-grid fade-in-up">
      <div class="stat-card">
        <div class="stat-icon" style="background: linear-gradient(135deg, #10b981, #34d399)">📦</div>
        <div>
          <div class="stat-label">总样本数</div>
          <div class="stat-value">{{ summary.total_images }}</div>
        </div>
      </div>
      <div class="stat-card">
        <div class="stat-icon" style="background: linear-gradient(135deg, #6366f1, #8b5cf6)">🏷</div>
        <div>
          <div class="stat-label">类别数</div>
          <div class="stat-value">{{ summary.num_classes }}</div>
        </div>
      </div>
      <div class="stat-card">
        <div class="stat-icon" style="background: linear-gradient(135deg, #f59e0b, #f97316)">📈</div>
        <div>
          <div class="stat-label">最多类别</div>
          <div class="stat-value">{{ cnOf(summary.max_class) }}</div>
          <div class="stat-extra">{{ summary.class_counts[summary.max_class] }} 张</div>
        </div>
      </div>
      <div class="stat-card">
        <div class="stat-icon" style="background: linear-gradient(135deg, #ef4444, #f43f5e)">⚖</div>
        <div>
          <div class="stat-label">类别不平衡比</div>
          <div class="stat-value">{{ summary.imbalance_ratio }}x</div>
          <div class="stat-extra">最多 / 最少</div>
        </div>
      </div>
    </section>

    <section v-if="classDist" class="glass-card chart-block fade-in-up">
      <h3 class="section-title">📊 类别分布</h3>
      <div class="chart-row">
        <EChartCanvas :option="classBarOption" :height="420" class="chart-half" />
        <EChartCanvas :option="classPieOption" :height="420" class="chart-half" />
      </div>
    </section>

    <section v-if="intensity" class="glass-card chart-block fade-in-up">
      <h3 class="section-title">📐 像素强度分布（灰度直方图）</h3>
      <p class="section-subtitle" style="margin-bottom:12px">
        TrashNet 图像已统一缩放至 512×384。以下为各类别像素灰度（0-255）的归一化分布曲线，反映材质纹理差异。
      </p>
      <EChartCanvas :option="intensityOption" :height="420" />
      <div class="intensity-stats">
        <span v-for="(s, i) in intensity.stats" :key="i" class="intensity-badge" :style="{ borderColor: CLASS_COLORS[i] }">
          {{ intensity.classNames[i] }} 均值 {{ s.mean }} ± {{ s.std }}
        </span>
      </div>
    </section>

    <section v-if="colorStats" class="glass-card chart-block fade-in-up">
      <h3 class="section-title">🎨 颜色与亮度统计</h3>
      <div class="chart-row">
        <EChartCanvas :option="rgbOption" :height="400" class="chart-half" />
        <EChartCanvas :option="brightOption" :height="400" class="chart-half" />
      </div>
    </section>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { DataAnalysis } from '@element-plus/icons-vue'
import EChartCanvas from '@/components/EChartCanvas.vue'
import { getClassDistribution, getColorStats, getIntensity, type ClassDistData, type ColorStatsData, type IntensityData } from '@/api/chartdata'
import { getEdaSummary, type EdaSummary } from '@/api/eda'

const CLASS_COLORS = ["#a0522d", "#2ecc71", "#95a5a6", "#3498db", "#e67e22", "#e74c3c"]

const summary = ref<EdaSummary | null>(null)
const classDist = ref<ClassDistData | null>(null)
const intensity = ref<IntensityData | null>(null)
const colorStats = ref<ColorStatsData | null>(null)

onMounted(async () => {
  const [s, cd, int, cs] = await Promise.all([
    getEdaSummary(),
    getClassDistribution().then(r => r.data),
    getIntensity().then(r => r.data),
    getColorStats().then(r => r.data),
  ])
  summary.value = s
  classDist.value = cd
  intensity.value = int
  colorStats.value = cs
})

const cnOf = (en: string) =>
  summary.value?.class_names_cn[summary.value.class_names_en.indexOf(en)] ?? en

// --- ECharts options ---

const classBarOption = computed(() => {
  if (!classDist.value) return {}
  const d = classDist.value
  return {
    tooltip: { trigger: 'axis' as const },
    xAxis: { type: 'category' as const, data: d.bar.xAxis, axisLabel: { rotate: 15 } },
    yAxis: { type: 'value' as const, name: '样本数量' },
    series: d.bar.series.map(s => ({ ...s, type: 'bar' as const })),
  }
})

const classPieOption = computed(() => {
  if (!classDist.value) return {}
  return {
    tooltip: { trigger: 'item' as const, formatter: '{b}: {c} ({d}%)' },
    legend: { bottom: 0 },
    series: [{
      type: 'pie' as const,
      radius: ['40%', '70%'],
      avoidLabelOverlap: false,
      label: { show: true, formatter: '{b}\n{d}%' },
      emphasis: { label: { fontSize: 16, fontWeight: 'bold' } },
      data: classDist.value.pie.series[0].data,
    }],
  }
})

const intensityOption = computed(() => {
  if (!intensity.value) return {}
  const d = intensity.value
  return {
    tooltip: { trigger: 'axis' as const },
    legend: { bottom: 0 },
    xAxis: { type: 'category' as const, data: d.binLabels, name: '灰度值', axisLabel: { rotate: 30, interval: 3 } },
    yAxis: { type: 'value' as const, name: '归一化占比' },
    series: d.series.map(s => ({ ...s, type: 'line' as const, smooth: true })),
  }
})

const rgbOption = computed(() => {
  if (!colorStats.value) return {}
  const d = colorStats.value.rgbChart
  return {
    tooltip: { trigger: 'axis' as const },
    legend: {},
    xAxis: { type: 'category' as const, data: d.xAxis, axisLabel: { rotate: 15 } },
    yAxis: { type: 'value' as const, name: '平均像素强度' },
    series: d.series.map(s => ({ ...s, type: 'bar' as const })),
  }
})

const brightOption = computed(() => {
  if (!colorStats.value) return {}
  const d = colorStats.value.brightness
  return {
    tooltip: { trigger: 'axis' as const },
    xAxis: { type: 'category' as const, data: d.xAxis, axisLabel: { rotate: 15 } },
    yAxis: { type: 'value' as const, name: '平均亮度' },
    series: [{
      type: 'bar' as const,
      data: d.values.map((v, i) => ({
        value: v,
        itemStyle: { color: d.colors[i] },
      })),
    }],
  }
})
</script>

<style lang="scss" scoped>
.data-view { display: flex; flex-direction: column; gap: 20px; }
.stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; }
.stat-card {
  background: white; border-radius: var(--radius-md); padding: 20px;
  display: flex; align-items: center; gap: 16px;
  box-shadow: var(--shadow-sm); border: 1px solid var(--color-border);
  transition: transform 0.2s ease;
  &:hover { transform: translateY(-3px); box-shadow: var(--shadow-md); }
}
.stat-icon {
  width: 50px; height: 50px; border-radius: 14px;
  display: flex; align-items: center; justify-content: center;
  font-size: 24px; color: white; flex-shrink: 0;
}
.stat-label { font-size: 12px; color: var(--color-text-muted); }
.stat-value { font-size: 24px; font-weight: 800; color: var(--color-text); line-height: 1.2; margin-top: 2px; }
.stat-extra { font-size: 11px; color: var(--color-text-muted); margin-top: 2px; }
.chart-row { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
@media (max-width: 768px) { .chart-row { grid-template-columns: 1fr; } }
.intensity-stats { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
.intensity-badge {
  padding: 4px 12px; border-radius: 20px; border: 1.5px solid;
  font-size: 12px; color: var(--color-text-muted); background: rgba(255,255,255,.7);
}
</style>
