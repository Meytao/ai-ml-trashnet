<template>
  <div class="features-view">
    <header class="page-head fade-in-up">
      <h1 class="section-title">
        <el-icon><View /></el-icon>
        特征可视化
      </h1>
      <p class="section-subtitle">
        上传图片，对比传统手工特征（HOG / GLCM / LBP / HSV 直方图）与深度学习特征（中间层 + Grad-CAM）。
      </p>
    </header>

    <section class="glass-card fade-in-up">
      <ImageUploader :loading="loading" @predict="onPick" @change="onFileChange" />
    </section>

    <section v-if="file" class="glass-card fade-in-up">
      <el-tabs v-model="activeTab" class="feature-tabs">
        <el-tab-pane label="🛠 手工特征" name="manual">
          <h3 class="section-title">手工特征 4 视图</h3>
          <ChartImage
            :src="manualURL"
            :fetch-mode="true"
            :fetch-payload="file"
            :alt="'手工特征可视化'"
            :key="manualKey"
          />
          <p class="tip-text">
            包含 HSV 颜色直方图（512 维）、HOG 梯度方向、GLCM 灰度共生矩阵热力图。
          </p>
        </el-tab-pane>

        <el-tab-pane label="🧠 深度学习特征" name="deep">
          <el-radio-group v-model="deepModel" class="model-radio">
            <el-radio-button value="MobileNetV2">MobileNetV2</el-radio-button>
            <el-radio-button value="Custom CNN">Custom CNN</el-radio-button>
          </el-radio-group>

          <ChartImage
            :src="deepURL"
            :fetch-mode="true"
            :fetch-payload="deepPayload"
            :alt="`${deepModel} 深度特征`"
            :key="deepKey"
          />
          <p class="tip-text">
            左侧为输入图，中间为前 3 个中间层通道特征图（viridis 配色），右侧为 Grad-CAM 热力图叠加。
          </p>
        </el-tab-pane>
      </el-tabs>
    </section>
  </div>
</template>

<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { View } from '@element-plus/icons-vue'
import ImageUploader from '@/components/ImageUploader.vue'
import ChartImage from '@/components/ChartImage.vue'

const file = ref<File | null>(null)
const loading = ref(false)
const activeTab = ref('manual')
const deepModel = ref<'MobileNetV2' | 'Custom CNN'>('MobileNetV2')
const tick = ref(Date.now())

const onFileChange = (f: File | null) => {
  file.value = f
  tick.value = Date.now()
}

const onPick = (f: File) => {
  file.value = f
  tick.value = Date.now()
}

const manualURL = computed(() => `/api/features/manual?t=${tick.value}`)
const deepURL = computed(() => `/api/features/deep?t=${tick.value}`)
const deepPayload = computed(() => {
  if (!file.value) return undefined
  return { image: file.value, model_name: deepModel.value }
})
const manualKey = computed(() => `manual-${tick.value}`)
const deepKey = computed(() => `deep-${deepModel.value}-${tick.value}`)

watch(deepModel, () => {
  tick.value = Date.now()
})
</script>

<style lang="scss" scoped>
.features-view {
  display: flex;
  flex-direction: column;
  gap: 20px;
}

.feature-tabs {
  margin-top: 8px;
}

.model-radio {
  margin-bottom: 16px;
}

.tip-text {
  margin: 12px 0 0;
  color: var(--color-text-muted);
  font-size: 13px;
}
</style>
