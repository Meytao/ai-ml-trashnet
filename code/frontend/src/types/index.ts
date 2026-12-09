/** 全局共享类型 */

export interface ClassInfo {
  name_en: string
  name_cn: string
  color: string
  tip: string
}

export interface ModelResult {
  name: string
  name_cn: string
  type: string
  color: string
  pred_class: string
  pred_class_cn: string
  confidence: number
  probs: number[]
  class_names: string[]
  class_names_cn: string[]
}

export interface PredictResponse {
  image_size: number[]
  models: ModelResult[]
}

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
