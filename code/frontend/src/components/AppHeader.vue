<template>
  <header class="app-header">
    <div class="header-inner">
      <div class="brand" @click="$router.push('/predict')">
        <div class="brand-mark">
          <svg viewBox="0 0 24 24" width="22" height="22" fill="none">
            <path
              d="M12 5C7 5 3 9 3 14c0 2 1 4 2 5l-1 3 3-1c1 0 3 1 5 1 5 0 9-4 9-9s-4-8-9-8z"
              stroke="currentColor"
              stroke-width="1.6"
              stroke-linecap="round"
              stroke-linejoin="round"
              fill="rgba(255,255,255,0.15)"
            />
            <circle cx="12" cy="14" r="2.5" fill="currentColor" />
          </svg>
        </div>
        <div class="brand-text">
          <div class="brand-title">
            <span class="brand-name">慧眼识物</span>
            <span class="brand-divider">·</span>
            <span class="brand-sub">AI 垃圾分类实验室</span>
          </div>
          <div class="brand-slogan">看见每一份垃圾的归属</div>
        </div>
      </div>

      <nav class="nav-list">
        <router-link
          v-for="item in navItems"
          :key="item.path"
          :to="item.path"
          class="nav-item"
          :class="{ active: isActive(item.path) }"
        >
          <el-icon class="nav-icon"><component :is="item.icon" /></el-icon>
          <span class="nav-text">{{ item.title }}</span>
        </router-link>
      </nav>
    </div>
  </header>
</template>

<script setup lang="ts">
import { useRoute } from 'vue-router'
import {
  Camera,
  Cpu,
  DataAnalysis,
  DataLine,
  MagicStick,
  View,
} from '@element-plus/icons-vue'

const route = useRoute()

const navItems = [
  { path: '/predict', title: '智能识别', icon: Camera },
  { path: '/models', title: '模型介绍', icon: Cpu },
  { path: '/data', title: '数据探索', icon: DataAnalysis },
  { path: '/features', title: '特征可视化', icon: View },
  { path: '/compare', title: '模型对比', icon: DataLine },
  { path: '/preprocess', title: '预处理演示', icon: MagicStick },
]

const isActive = (path: string) => route.path === path
</script>

<style lang="scss" scoped>
.app-header {
  position: sticky;
  top: 0;
  z-index: 50;
  background: rgba(255, 255, 255, 0.7);
  backdrop-filter: blur(16px) saturate(160%);
  -webkit-backdrop-filter: blur(16px) saturate(160%);
  border-bottom: 1px solid rgba(16, 185, 129, 0.12);
  box-shadow: 0 2px 12px rgba(15, 23, 42, 0.04);
}

.header-inner {
  max-width: 1440px;
  margin: 0 auto;
  padding: 14px 32px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;

  @media (max-width: 768px) {
    flex-direction: column;
    padding: 12px 16px;
  }
}

.brand {
  display: flex;
  align-items: center;
  gap: 12px;
  cursor: pointer;
  user-select: none;
  flex-shrink: 0;
}

.brand-mark {
  width: 40px;
  height: 40px;
  border-radius: 12px;
  background: var(--gradient-primary);
  display: flex;
  align-items: center;
  justify-content: center;
  color: white;
  box-shadow: 0 4px 14px rgba(16, 185, 129, 0.35);
  transition: transform 0.2s ease;

  &:hover {
    transform: rotate(-8deg) scale(1.05);
  }
}

.brand-text {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.brand-title {
  display: flex;
  align-items: baseline;
  gap: 6px;
}

.brand-name {
  font-size: 19px;
  font-weight: 800;
  background: var(--gradient-primary);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
  letter-spacing: 0.5px;
}

.brand-divider {
  color: var(--color-text-muted);
  font-weight: 300;
}

.brand-sub {
  font-size: 13px;
  color: var(--color-text);
  font-weight: 500;
}

.brand-slogan {
  font-size: 11px;
  color: var(--color-text-muted);
  letter-spacing: 0.4px;
}

.nav-list {
  display: flex;
  align-items: center;
  gap: 4px;
  flex-wrap: wrap;
  justify-content: flex-end;

  @media (max-width: 768px) {
    justify-content: center;
  }
}

.nav-item {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 8px 14px;
  border-radius: 10px;
  color: var(--color-text-muted);
  font-size: 14px;
  font-weight: 500;
  transition: all 0.2s ease;
  cursor: pointer;
  position: relative;

  &:hover {
    color: var(--color-primary);
    background: rgba(16, 185, 129, 0.08);
  }

  &.active {
    color: white;
    background: var(--gradient-primary);
    box-shadow: 0 4px 12px rgba(16, 185, 129, 0.30);
  }
}

.nav-icon {
  font-size: 16px;
}

@media (max-width: 480px) {
  .brand-sub {
    display: none;
  }
  .nav-text {
    display: none;
  }
  .nav-item {
    padding: 8px;
  }
}
</style>
