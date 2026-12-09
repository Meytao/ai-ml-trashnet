<template>
  <div class="chart-image" :class="{ loading: isLoading, error: hasError }">
    <img
      v-if="!hasError && resolvedSrc"
      :key="resolvedSrc"
      :src="resolvedSrc"
      :alt="alt"
      @load="onLoad"
      @error="onError"
    />
    <div v-if="isLoading" class="chart-overlay">
      <el-icon class="is-loading"><Loading /></el-icon>
      <span>加载中…</span>
    </div>
    <div v-if="hasError" class="chart-overlay error">
      <el-icon><Picture /></el-icon>
      <span>图片加载失败</span>
      <el-button size="small" @click="reload">重试</el-button>
    </div>
    <div v-if="!hasError && !isLoading && !resolvedSrc" class="chart-overlay">
      <el-icon><Picture /></el-icon>
      <span>请先上传图片</span>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, watch } from 'vue'
import { Loading, Picture } from '@element-plus/icons-vue'

interface Props {
  src: string
  alt?: string
  fetchMode?: boolean
  fetchPayload?: File | Record<string, unknown>
}

const props = withDefaults(defineProps<Props>(), { alt: '图表' })

const resolvedSrc = ref('')
const isLoading = ref(false)
const hasError = ref(false)
let lastBlob: string | null = null
let abortController: AbortController | null = null

const reload = () => {
  hasError.value = false
  doFetch()
}

const onLoad = () => { isLoading.value = false }
const onError = () => { isLoading.value = false; hasError.value = true }

const doFetch = async () => {
  // Cancel any in-flight request
  if (abortController) { abortController.abort() }
  abortController = new AbortController()

  // If fetchMode but no payload yet, don't try to load
  if (props.fetchMode && !props.fetchPayload) {
    return
  }

  hasError.value = false
  isLoading.value = true

  // Clean old blob after new one loads
  if (lastBlob) {
    const old = lastBlob
    lastBlob = null
    setTimeout(() => URL.revokeObjectURL(old), 2000)
  }

  try {
    let resp: Response

    if (props.fetchMode && props.fetchPayload) {
      // POST mode — real user upload
      const fd = new FormData()
      if (props.fetchPayload instanceof File) {
        fd.append('image', props.fetchPayload)
      } else {
        for (const [k, v] of Object.entries(props.fetchPayload)) {
          if (v === undefined || v === null) continue
          if (v instanceof File) { fd.append(k, v) }
          else { fd.append(k, String(v)) }
        }
      }
      resp = await fetch(props.src, { method: 'POST', body: fd, signal: abortController.signal })
    } else {
      // Plain GET mode
      resp = await fetch(props.src, { signal: abortController.signal })
    }

    if (!resp.ok) throw new Error(`HTTP ${resp.status}`)

    const blob = await resp.blob()
    const url = URL.createObjectURL(blob)
    lastBlob = url
    resolvedSrc.value = url
  } catch (e: unknown) {
    if (e instanceof DOMException && e.name === 'AbortError') return
    hasError.value = true
  } finally {
    isLoading.value = false
  }
}

// Watch for changes in src or payload
watch(
  () => [props.src, props.fetchPayload] as const,
  () => doFetch(),
  { immediate: true }
)
</script>

<style lang="scss" scoped>
.chart-image {
  position: relative;
  width: 100%;
  border-radius: var(--radius-md);
  overflow: hidden;
  background: linear-gradient(135deg, #f8fafc 0%, #f0fdf4 100%);
  min-height: 200px;
  display: flex;
  align-items: center;
  justify-content: center;

  img {
    display: block;
    width: 100%;
    height: auto;
    max-height: 70vh;
    object-fit: contain;
  }

  .chart-overlay {
    position: absolute;
    inset: 0;
    background: rgba(255, 255, 255, 0.75);
    backdrop-filter: blur(4px);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 10px;
    color: var(--color-text-muted);
    font-size: 14px;
    z-index: 2;

    .el-icon { font-size: 26px; }
    &.error { color: var(--color-danger); }
  }

  &.error { min-height: 240px; border: 1px dashed rgba(239, 68, 68, 0.3); }
}
</style>
