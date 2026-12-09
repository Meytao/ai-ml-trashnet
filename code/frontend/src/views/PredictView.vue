<template>
  <div class="predict-view">
    <header class="page-head fade-in-up">
      <h1 class="section-title">
        <el-icon><Camera /></el-icon>
        智能识别
      </h1>
      <p class="section-subtitle">
        上传一张垃圾图片，系统将同时调用 <strong>SVM</strong>、<strong>Random Forest</strong>、
        <strong>Custom CNN</strong>、<strong>MobileNetV2</strong> 四个模型进行预测，
        并展示预测类别、置信度及 6 类概率分布。
      </p>
    </header>

    <div class="predict-grid">
      <!-- 左侧：上传 -->
      <section class="glass-card upload-section">
        <ImageUploader :loading="loading" @predict="onPredict" @change="onFileChange" />
      </section>

      <!-- 右侧：四模型结果 -->
      <section class="results-section">
        <div v-if="!result" class="glass-card-flat empty">
          <el-empty description="上传图片后，四个模型的预测结果将出现在这里" :image-size="120">
            <template #image>
              <div class="empty-icon">📷</div>
            </template>
          </el-empty>
        </div>
        <div v-else class="result-grid">
          <ModelResultCard
            v-for="m in result.models"
            :key="m.name"
            :result="m"
            class="fade-in-up"
          />
        </div>
      </section>
    </div>

    <section v-if="result" class="glass-card-flat summary-section fade-in-up">
      <h3 class="section-title">
        <el-icon><DataAnalysis /></el-icon>
        预测概要
      </h3>
      <div class="summary-grid">
        <div class="summary-card">
          <div class="summary-label">图像尺寸</div>
          <div class="summary-value">{{ result.image_size[0] }} × {{ result.image_size[1] }}</div>
        </div>
        <div class="summary-card">
          <div class="summary-label">最高置信度</div>
          <div class="summary-value text-primary">{{ (maxConfidence * 100).toFixed(1) }}%</div>
          <div class="summary-extra">来自 {{ bestModel?.name_cn }}</div>
        </div>
        <div class="summary-card">
          <div class="summary-label">多数票预测</div>
          <div class="summary-value" :style="{ color: bestModel?.color }">
            {{ bestModel?.pred_class_cn }}
          </div>
          <div class="summary-extra">{{ agreementText }}</div>
        </div>
        <div class="summary-card">
          <div class="summary-label">回收建议</div>
          <div class="summary-value tip">{{ tipText }}</div>
        </div>
      </div>
    </section>
  </div>
</template>

<script setup lang="ts">
import { computed, ref } from 'vue'
import { Camera, DataAnalysis } from '@element-plus/icons-vue'
import ImageUploader from '@/components/ImageUploader.vue'
import ModelResultCard from '@/components/ModelResultCard.vue'
import { predictImage, type PredictResponse } from '@/api/predict'
import { useAppStore } from '@/stores/app'
import { storeToRefs } from 'pinia'

const appStore = useAppStore()
const { classes } = storeToRefs(appStore)
appStore.loadClasses()

const file = ref<File | null>(null)
const loading = ref(false)
const result = ref<PredictResponse | null>(null)

const onFileChange = (f: File | null) => {
  file.value = f
  if (!f) result.value = null
}

const onPredict = async (f: File) => {
  loading.value = true
  try {
    result.value = await predictImage(f)
  } finally {
    loading.value = false
  }
}

const bestModel = computed(() => {
  if (!result.value) return null
  return result.value.models.reduce((a, b) => (a.confidence > b.confidence ? a : b))
})

const maxConfidence = computed(() => bestModel.value?.confidence ?? 0)

const agreementText = computed(() => {
  if (!result.value) return ''
  const preds = result.value.models.map((m) => m.pred_class)
  const top = bestModel.value?.pred_class
  const sameCount = preds.filter((p) => p === top).length
  return `${sameCount} / 4 模型一致`
})

const tipText = computed(() => {
  if (!bestModel.value) return ''
  const cls = classes.value.find((c) => c.name_en === bestModel.value!.pred_class)
  return cls?.tip ?? ''
})
</script>

<style lang="scss" scoped>
.predict-view {
  display: flex;
  flex-direction: column;
  gap: 20px;
}

.predict-grid {
  display: grid;
  grid-template-columns: 5fr 7fr;
  gap: 20px;

  @media (max-width: 1024px) {
    grid-template-columns: 1fr;
  }
}

.upload-section {
  display: flex;
  flex-direction: column;
}

.empty {
  min-height: 320px;
  display: flex;
  align-items: center;
  justify-content: center;

  .empty-icon {
    font-size: 80px;
    opacity: 0.4;
  }
}

.result-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 16px;

  @media (max-width: 640px) {
    grid-template-columns: 1fr;
  }
}

.summary-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 16px;
  margin-top: 8px;
}

.summary-card {
  padding: 16px;
  background: linear-gradient(135deg, rgba(16, 185, 129, 0.06) 0%, rgba(99, 102, 241, 0.06) 100%);
  border-radius: var(--radius-md);
  border: 1px solid var(--color-border);
}

.summary-label {
  font-size: 12px;
  color: var(--color-text-muted);
  margin-bottom: 6px;
}

.summary-value {
  font-size: 20px;
  font-weight: 800;
  color: var(--color-text);
  line-height: 1.2;

  &.tip {
    font-size: 13px;
    font-weight: 500;
    color: var(--color-text-muted);
    line-height: 1.5;
  }
}

.summary-extra {
  font-size: 12px;
  color: var(--color-text-muted);
  margin-top: 4px;
}
</style>
