import http from './http'

export const manualFeaturesURL = (file: File, t = Date.now()): string => {
  // 通过 FormData POST 不便直接给 <img>，故改用 fetch 后转 blob URL
  void file
  return `/api/features/manual?t=${t}`
}

export const lbpURL = (t = Date.now()): string => `/api/features/lbp?t=${t}`

/** 把后端 PNG 接口转成 blob URL */
export async function fetchAsBlobURL(url: string, file?: File, params?: Record<string, string>): Promise<string> {
  const opts: RequestInit = { method: 'GET' }
  if (file) {
    const fd = new FormData()
    fd.append('image', file)
    if (params) {
      for (const [k, v] of Object.entries(params)) fd.append(k, v)
    }
    opts.method = 'POST'
    opts.body = fd
  }
  const resp = await fetch(url, opts)
  if (!resp.ok) throw new Error(`图片加载失败: ${url}`)
  const blob = await resp.blob()
  return URL.createObjectURL(blob)
}

export const deepFeaturesURL = (modelName: string, t = Date.now()): string =>
  `/api/features/deep?model=${encodeURIComponent(modelName)}&t=${t}`
