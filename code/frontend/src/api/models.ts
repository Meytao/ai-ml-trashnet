import http from './http'

export interface ModelStaticInfo {
  name: string
  name_cn: string
  type: string
  architecture: string
  params: Record<string, unknown>
  training: Record<string, unknown>
  pros: string[]
  cons: string[]
  color: string
  model_file: string
  performance: {
    accuracy?: number
    macro_precision?: number
    macro_recall?: number
    macro_f1?: number
    macro_auc?: number
  }
}

export interface ModelsInfoResponse {
  models: ModelStaticInfo[]
  model_files_exist: Record<string, boolean>
}

export const getModelsInfo = async (): Promise<ModelsInfoResponse> => {
  const { data } = await http.get<ModelsInfoResponse>('/models/info')
  return data
}

export const getResults = async () => {
  const { data } = await http.get<{ results: ModelStaticInfo['performance'][] }>('/models/results')
  return data.results
}

export const trainingCurveURL = (modelName: string, t = Date.now()): string =>
  `/api/models/training-curve/${encodeURIComponent(modelName)}?t=${t}`

export const perClassMetricsURL = (t = Date.now()): string => `/api/models/per-class-metrics?t=${t}`
