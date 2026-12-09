import http from './http'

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

export const predictImage = async (file: File): Promise<PredictResponse> => {
  const fd = new FormData()
  fd.append('image', file)
  const { data } = await http.post<PredictResponse>('/predict', fd, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return data
}

export const predictVisualizeURL = (file: File): string => {
  // 直接 GET 受限于 FormData，这里用 fetch+blob URL
  const fd = new FormData()
  fd.append('image', file)
  return URL.createObjectURL(new Blob()) // 占位，前端组件里用 fetch 实现
}

/** 返回后端图片 URL（带随机 query 防止缓存） */
export const predictVisualizeFetch = async (file: File): Promise<string> => {
  const fd = new FormData()
  fd.append('image', file)
  const resp = await fetch('/api/predict/visualize', {
    method: 'POST',
    body: fd,
  })
  if (!resp.ok) throw new Error('预测可视化失败')
  const blob = await resp.blob()
  return URL.createObjectURL(blob)
}
