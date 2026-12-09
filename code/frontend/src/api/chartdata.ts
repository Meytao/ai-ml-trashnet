/** ECharts 数据接口 — 从 /api/charts/* 拉 JSON */

import http from './http'

const BASE = '/charts'

// ---- EDA ----
export interface ClassDistData {
  bar: { xAxis: string[]; series: { name: string; data: { value: number; itemStyle: { color: string } }[] }[] }
  pie: { series: { data: { name: string; value: number; itemStyle: { color: string } }[] }[] }
  total: number
  imbalance: number
}

export interface DimsData {
  scatter: { xAxis: string; yAxis: string; series: { name: string; data: number[][]; symbolSize: number; itemStyle: Record<string, unknown> }[] }
  histogram: { xAxis: string; series: { name: string; data: number[]; itemStyle: Record<string, unknown> }[] }
}

export interface IntensityData {
  binLabels: string[]
  series: { name: string; data: number[]; type: string; smooth: boolean; itemStyle: Record<string, unknown>; lineStyle: Record<string, unknown>; areaStyle: Record<string, unknown> }[]
  stats: { mean: number; std: number }[]
  classNames: string[]
}

export interface ColorStatsData {
  rgbChart: { xAxis: string[]; series: { name: string; data: number[]; itemStyle: Record<string, unknown> }[] }
  brightness: { xAxis: string[]; values: number[]; errors: number[]; colors: string[] }
}

export const getClassDistribution = () => http.get<ClassDistData>(`${BASE}/eda/class-distribution`)
export const getDimensions = () => http.get<DimsData>(`${BASE}/eda/dimensions`)
export const getIntensity = () => http.get<IntensityData>(`${BASE}/eda/intensity`)
export const getColorStats = () => http.get<ColorStatsData>(`${BASE}/eda/color`)

// ---- Compare ----
export interface RadarData {
  indicator: { name: string; max: number }[]
  series: { name: string; value: number[]; itemStyle: Record<string, unknown> }[]
}

export interface MetricsData {
  charts: { title: string; xAxis: string[]; values: number[]; colors: string[] }[]
}

export interface ConfusionData {
  model: string
  xAxis: string[]
  yAxis: string[]
  data: number[][]  // [col, row, count]
  total: number
  accuracy: number
}

export interface ROCData {
  xName: string
  yName: string
  series: { name: string; data: number[][]; lineStyle: Record<string, unknown>; itemStyle: Record<string, unknown> }[]
}

export interface PerClassData {
  classNames: string[]
  modelNames: string[]
  modelColors: string[]
  precision: Record<string, number[]>
  recall: Record<string, number[]>
}

export interface TrainingCurveData {
  model: string
  epochs: number[]
  bestEpoch: number
  loss: { train: number[]; val: number[] }
  acc: { train: number[]; val: number[] }
}

export const getRadar = () => http.get<RadarData>(`${BASE}/compare/radar`)
export const getMetrics = () => http.get<MetricsData>(`${BASE}/compare/metrics`)
export const getConfusion = (model: string) => http.get<ConfusionData>(`${BASE}/compare/confusion?model=${encodeURIComponent(model)}`)
export const getROC = () => http.get<ROCData>(`${BASE}/compare/roc`)
export const getPerClass = () => http.get<PerClassData>(`${BASE}/compare/per-class`)
export const getTrainingCurve = (model: string) => http.get<TrainingCurveData>(`${BASE}/training-curve/${encodeURIComponent(model)}`)
