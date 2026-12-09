import http from './http'

export interface EdaSummary {
  total_images: number
  num_classes: number
  class_names_en: string[]
  class_names_cn: string[]
  class_counts: Record<string, number>
  max_class: string
  min_class: string
  imbalance_ratio: number
}

export const getEdaSummary = async (): Promise<EdaSummary> => {
  const { data } = await http.get<EdaSummary>('/eda/summary')
  return data
}

const PNG_ENDPOINTS = {
  distribution: '/api/eda/distribution',
  dimensions: '/api/eda/dimensions',
  color: '/api/eda/color',
} as const

export type EdaChartKey = keyof typeof PNG_ENDPOINTS

/** 构造带 cache-busting 的图片 URL */
export const edaChartURL = (key: EdaChartKey, t = Date.now()): string => {
  return `${PNG_ENDPOINTS[key]}?t=${t}`
}
