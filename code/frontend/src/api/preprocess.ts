import http from './http'

export interface PreprocessParams {
  image: File
  clipLimit?: number
  cannyLow?: number
  cannyHigh?: number
}

export const preprocessURL = (t = Date.now()): string => `/api/preprocess?t=${t}`

export const fetchAsBlobURL = async (url: string, params: PreprocessParams): Promise<string> => {
  const fd = new FormData()
  fd.append('image', params.image)
  fd.append('clip_limit', String(params.clipLimit ?? 2.0))
  fd.append('canny_low', String(params.cannyLow ?? 30))
  fd.append('canny_high', String(params.cannyHigh ?? 90))
  const resp = await fetch(url, { method: 'POST', body: fd })
  if (!resp.ok) throw new Error('预处理失败')
  const blob = await resp.blob()
  return URL.createObjectURL(blob)
}

export const fetchPreprocessSteps = async (params: PreprocessParams): Promise<Record<string, string>> => {
  const fd = new FormData()
  fd.append('image', params.image)
  fd.append('clip_limit', String(params.clipLimit ?? 2.0))
  const { data } = await http.post<{ steps: Record<string, string> }>('/preprocess/steps', fd, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return data.steps
}
