import http from './http'

export interface ClassInfo {
  name_en: string
  name_cn: string
  color: string
  tip: string
}

export const getClasses = async (): Promise<ClassInfo[]> => {
  const { data } = await http.get<{ classes: ClassInfo[] }>('/classes')
  return data.classes
}
