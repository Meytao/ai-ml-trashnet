import { createRouter, createWebHashHistory, type RouteRecordRaw } from 'vue-router'

const routes: RouteRecordRaw[] = [
  { path: '/', redirect: '/predict' },
  {
    path: '/predict',
    name: 'predict',
    component: () => import('@/views/PredictView.vue'),
    meta: { title: '智能识别', icon: 'Camera' },
  },
  {
    path: '/models',
    name: 'models',
    component: () => import('@/views/ModelsView.vue'),
    meta: { title: '模型介绍', icon: 'Cpu' },
  },
  {
    path: '/data',
    name: 'data',
    component: () => import('@/views/DataView.vue'),
    meta: { title: '数据探索', icon: 'DataAnalysis' },
  },
  {
    path: '/features',
    name: 'features',
    component: () => import('@/views/FeaturesView.vue'),
    meta: { title: '特征可视化', icon: 'View' },
  },
  {
    path: '/compare',
    name: 'compare',
    component: () => import('@/views/CompareView.vue'),
    meta: { title: '模型对比', icon: 'DataLine' },
  },
  {
    path: '/preprocess',
    name: 'preprocess',
    component: () => import('@/views/PreprocessView.vue'),
    meta: { title: '预处理演示', icon: 'MagicStick' },
  },
]

const router = createRouter({
  history: createWebHashHistory(),
  routes,
  scrollBehavior() {
    return { top: 0 }
  },
})

router.afterEach((to) => {
  const base = '慧眼识物 · AI 垃圾分类实验室'
  document.title = to.meta?.title ? `${to.meta.title} · ${base}` : base
})

export default router
