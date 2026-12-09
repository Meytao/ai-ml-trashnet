import http from './http'

const URLS = {
  radar: '/api/compare/radar',
  metrics: '/api/compare/metrics',
  perClass: '/api/compare/per-class',
  confusion: (name: string) => `/api/compare/confusion/${encodeURIComponent(name)}`,
  roc: '/api/compare/roc',
}

export const radarURL = (t = Date.now()) => `${URLS.radar}?t=${t}`
export const metricsURL = (t = Date.now()) => `${URLS.metrics}?t=${t}`
export const perClassURL = (t = Date.now()) => `${URLS.perClass}?t=${t}`
export const confusionURL = (name: string, t = Date.now()) => `${URLS.confusion(name)}?t=${t}`
export const rocURL = (t = Date.now()) => `${URLS.roc}?t=${t}`

export const fetchAsBlobURL = async (url: string): Promise<string> => {
  const resp = await fetch(url)
  if (!resp.ok) throw new Error(`图片加载失败: ${url}`)
  const blob = await resp.blob()
  return URL.createObjectURL(blob)
}

void http
