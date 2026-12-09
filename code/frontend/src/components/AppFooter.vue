<template>
  <footer class="app-footer">
    <div class="footer-inner">
      <div class="footer-text">
        <span class="footer-brand">慧眼识物 · AI 垃圾分类实验室</span>
        <span class="divider">·</span>
        <span>基于 TrashNet 数据集 + 4 个分类模型</span>
      </div>
    </div>
  </footer>
</template>

<style lang="scss" scoped>
.app-footer {
  margin-top: 48px;
  padding: 24px 32px;
  border-top: 1px solid rgba(16, 185, 129, 0.12);
  background: rgba(255, 255, 255, 0.5);
  backdrop-filter: blur(8px);
}

.footer-inner {
  max-width: 1440px;
  margin: 0 auto;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  font-size: 13px;
  color: var(--color-text-muted);
}

.footer-brand {
  font-weight: 600;
  color: var(--color-primary-dark);
}

.divider {
  margin: 0 8px;
  color: var(--color-border);
}
</style>
