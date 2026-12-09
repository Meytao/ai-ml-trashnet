import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import AutoImport from 'unplugin-auto-import/vite'
import Components from 'unplugin-vue-components/vite'
import { ElementPlusResolver } from 'unplugin-vue-components/resolvers'
import path from 'node:path'

export default defineConfig({
  base: './',
  plugins: [
    vue(),
    AutoImport({
      resolvers: [ElementPlusResolver()],
      imports: ['vue', 'vue-router', 'pinia'],
      dts: 'src/auto-imports.d.ts',
    }),
    Components({
      resolvers: [ElementPlusResolver()],
      dts: 'src/components.d.ts',
    }),
  ],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, 'src'),
    },
  },
  server: {
    host: '0.0.0.0',
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8001',
        changeOrigin: true,
        ws: false,
        // 关键：必须关闭 body 解析，否则 multipart 会损坏
        configure: (proxy) => {
          proxy.on('proxyReq', (proxyReq) => {
            // 移除 vite 注入的 header
            proxyReq.removeHeader('content-length')
          })
        },
      },
    },
	allowedHosts: [".ngrok-free.app"],
  },
  build: {
    target: 'es2020',
    chunkSizeWarningLimit: 1500,
  },
})
