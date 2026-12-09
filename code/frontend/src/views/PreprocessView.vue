<template>
  <div class="preprocess-view">
    <header class="page-head fade-in-up">
      <h1 class="section-title">
        <el-icon><MagicStick /></el-icon>
        预处理演示
      </h1>
      <p class="section-subtitle">
        交互式调节 CLAHE / Canny 阈值，实时观察单张图像的完整预处理 + 对象分割流程。
      </p>
    </header>

    <div class="preprocess-grid">
      <section class="glass-card control-section">
        <h3 class="section-title">控制面板</h3>

        <ImageUploader :loading="loading" @predict="onPick" @change="onFileChange" />

        <div v-if="file" class="params-block">
          <el-divider />
          <div class="param-row">
            <div class="param-label">
              <span>CLAHE clipLimit</span>
              <span class="param-value">{{ params.clipLimit.toFixed(2) }}</span>
            </div>
            <el-slider
              v-model="params.clipLimit"
              :min="0.5"
              :max="4.0"
              :step="0.1"
              :show-tooltip="true"
              @change="scheduleRefresh"
            />
          </div>

          <div class="param-row">
            <div class="param-label">
              <span>Canny low</span>
              <span class="param-value">{{ params.cannyLow }}</span>
            </div>
            <el-slider
              v-model="params.cannyLow"
              :min="0"
              :max="100"
              :step="1"
              @change="scheduleRefresh"
            />
          </div>

          <div class="param-row">
            <div class="param-label">
              <span>Canny high</span>
              <span class="param-value">{{ params.cannyHigh }}</span>
            </div>
            <el-slider
              v-model="params.cannyHigh"
              :min="50"
              :max="200"
              :step="1"
              @change="scheduleRefresh"
            />
          </div>

          <el-button class="reset-btn" @click="resetParams">
            <el-icon><RefreshLeft /></el-icon>
            <span>重置参数</span>
          </el-button>
        </div>
      </section>

      <section class="glass-card result-section">
        <h3 class="section-title">6 步流程图</h3>
        <div v-if="file" class="result-content">
          <ChartImage
            :src="postURL"
            :fetch-mode="true"
            :fetch-payload="payloadForPost"
            :alt="'预处理流程'"
            :key="preprocessKey"
          />
        </div>
        <el-empty v-else description="上传图片后查看 6 步流程" />
      </section>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref } from 'vue'
import { MagicStick, RefreshLeft } from '@element-plus/icons-vue'
import ImageUploader from '@/components/ImageUploader.vue'
import ChartImage from '@/components/ChartImage.vue'

const file = ref<File | null>(null)
const loading = ref(false)
const tick = ref(Date.now())

const params = ref({
  clipLimit: 2.0,
  cannyLow: 30,
  cannyHigh: 90,
})

const onFileChange = (f: File | null) => {
  file.value = f
  tick.value = Date.now()
}

const onPick = (f: File) => {
  file.value = f
  tick.value = Date.now()
}

// POST 模式：直接上传用户的真实图片
const postURL = computed(() => `/api/preprocess?t=${tick.value}`)

const payloadForPost = computed(() => {
  if (!file.value) return undefined
  return {
    image: file.value,
    clip_limit: params.value.clipLimit,
    canny_low: params.value.cannyLow,
    canny_high: params.value.cannyHigh,
  }
})

const preprocessKey = computed(
  () =>
    `pre-${tick.value}`
)

let timer: number | null = null
const scheduleRefresh = () => {
  if (timer) clearTimeout(timer)
  timer = window.setTimeout(() => {
    tick.value = Date.now()
  }, 220)
}

const resetParams = () => {
  params.value = { clipLimit: 2.0, cannyLow: 30, cannyHigh: 90 }
  tick.value = Date.now()
}
</script>

<style lang="scss" scoped>
.preprocess-view {
  display: flex;
  flex-direction: column;
  gap: 20px;
}

.preprocess-grid {
  display: grid;
  grid-template-columns: 5fr 7fr;
  gap: 20px;

  @media (max-width: 1024px) {
    grid-template-columns: 1fr;
  }
}

.control-section {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.params-block {
  margin-top: 8px;
}

.param-row {
  margin-bottom: 16px;
}

.param-label {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 13px;
  color: var(--color-text);
  margin-bottom: 4px;

  .param-value {
    color: var(--color-primary-dark);
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }
}

.reset-btn {
  width: 100%;
  margin-top: 4px;
}

.result-content {
  min-height: 380px;
  display: flex;
  align-items: center;
  justify-content: center;
}
</style>
