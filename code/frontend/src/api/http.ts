import axios from 'axios'
import { ElMessage } from 'element-plus'

const http = axios.create({
  baseURL: '/api',
  timeout: 60_000,
})

http.interceptors.response.use(
  (resp) => resp,
  (err) => {
    const detail = err?.response?.data?.detail || err.message || '请求失败'
    ElMessage.error(detail)
    return Promise.reject(err)
  }
)

export default http
