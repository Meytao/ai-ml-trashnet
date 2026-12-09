<template>
  <div ref="rootRef" class="echart-canvas" :style="{ height: height + 'px' }" />
</template>

<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, watch, shallowRef } from 'vue'
import * as echarts from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import {
  BarChart,
  LineChart,
  PieChart,
  RadarChart,
  ScatterChart,
  HeatmapChart,
} from 'echarts/charts'
import {
  GridComponent,
  TooltipComponent,
  LegendComponent,
  TitleComponent,
  RadarComponent,
  ToolboxComponent,
  DataZoomComponent,
  VisualMapComponent,
} from 'echarts/components'

echarts.use([
  CanvasRenderer,
  BarChart, LineChart, PieChart, RadarChart, ScatterChart, HeatmapChart,
  GridComponent, TooltipComponent, LegendComponent, TitleComponent,
  RadarComponent, ToolboxComponent, DataZoomComponent, VisualMapComponent,
])

interface Props {
  option: echarts.EChartsCoreOption
  height?: number
  theme?: string
}

const props = withDefaults(defineProps<Props>(), { height: 400, theme: undefined })
const emit = defineEmits<{ ready: [chart: echarts.ECharts] }>()

const rootRef = ref<HTMLDivElement>()
const chart = shallowRef<echarts.ECharts>()

onMounted(() => {
  if (!rootRef.value) return
  chart.value = echarts.init(rootRef.value, props.theme)
  // Only setOption if there are actual series (not empty placeholder)
  if (props.option && (props.option as any).series) {
    chart.value.setOption(props.option)
  }
  emit('ready', chart.value)

  const ro = new ResizeObserver(() => chart.value?.resize())
  ro.observe(rootRef.value)
})

onBeforeUnmount(() => {
  chart.value?.dispose()
})

watch(
  () => props.option,
  (opt) => {
    // Skip empty placeholder options
    if (opt && (opt as any).series) {
      chart.value?.setOption(opt, true)
    }
  },
  { deep: true }
)
</script>

<style lang="scss" scoped>
.echart-canvas {
  width: 100%;
  min-height: 200px;
}
</style>
