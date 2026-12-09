<template>
  <div class="image-uploader">
    <el-upload
      :auto-upload="false"
      :show-file-list="false"
      :accept="accept"
      :on-change="handleChange"
      drag
      class="uploader-area"
    >
      <div v-if="!preview" class="uploader-empty">
        <el-icon class="upload-icon"><UploadFilled /></el-icon>
        <div class="upload-text">
          <div class="primary">点击或拖拽图片到这里</div>
          <div class="secondary">支持 JPG / PNG / WebP，最大 5MB</div>
        </div>
      </div>
      <div v-else class="uploader-preview">
        <img :src="preview" alt="preview" />
      </div>
    </el-upload>

    <div v-if="file" class="uploader-actions">
      <el-button type="primary" :loading="loading" @click="emit('predict', file)">
        <el-icon><MagicStick /></el-icon>
        <span>开始预测</span>
      </el-button>
      <el-button @click="clear">
        <el-icon><Refresh /></el-icon>
        <span>重新选择</span>
      </el-button>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, watch } from 'vue'
import { UploadFilled, MagicStick, Refresh } from '@element-plus/icons-vue'

interface Props {
  loading?: boolean
  accept?: string
}

withDefaults(defineProps<Props>(), {
  loading: false,
  accept: 'image/jpeg,image/png,image/webp',
})

const emit = defineEmits<{
  (e: 'predict', file: File): void
  (e: 'change', file: File | null): void
}>()

const file = ref<File | null>(null)
const preview = ref<string | null>(null)

const handleChange = (uploadFile: { raw?: File }) => {
  const f = uploadFile?.raw
  if (!f) return
  if (f.size > 5 * 1024 * 1024) {
    alert('图片不能超过 5MB')
    return
  }
  file.value = f
  if (preview.value) URL.revokeObjectURL(preview.value)
  preview.value = URL.createObjectURL(f)
  emit('change', f)
}

const clear = () => {
  file.value = null
  if (preview.value) {
    URL.revokeObjectURL(preview.value)
    preview.value = null
  }
  emit('change', null)
}

watch(file, (v) => emit('change', v))
</script>

<style lang="scss" scoped>
.image-uploader {
  width: 100%;
}

.uploader-area {
  width: 100%;

  :deep(.el-upload) {
    width: 100%;
  }
  :deep(.el-upload-dragger) {
    width: 100%;
    height: 320px;
    display: flex;
    align-items: center;
    justify-content: center;
    border: 2px dashed rgba(16, 185, 129, 0.3);
    border-radius: var(--radius-md);
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.04) 0%, rgba(99, 102, 241, 0.04) 100%);
    transition: all 0.2s ease;
    padding: 16px;

    &:hover {
      border-color: var(--color-primary);
      background: linear-gradient(135deg, rgba(16, 185, 129, 0.08) 0%, rgba(99, 102, 241, 0.08) 100%);
    }
  }
}

.uploader-empty {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 14px;
  color: var(--color-text-muted);

  .upload-icon {
    font-size: 56px;
    color: var(--color-primary);
    opacity: 0.7;
  }

  .upload-text {
    text-align: center;
  }

  .primary {
    font-size: 16px;
    color: var(--color-text);
    font-weight: 600;
  }
  .secondary {
    font-size: 12px;
    color: var(--color-text-muted);
    margin-top: 4px;
  }
}

.uploader-preview {
  width: 100%;
  height: 100%;
  display: flex;
  align-items: center;
  justify-content: center;

  img {
    max-width: 100%;
    max-height: 280px;
    border-radius: var(--radius-sm);
    object-fit: contain;
  }
}

.uploader-actions {
  margin-top: 16px;
  display: flex;
  gap: 10px;
  justify-content: center;
}
</style>
