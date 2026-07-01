import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      '/ask': {
        target: 'http://localhost:8001',
        timeout: 300000,
      },
      '/ingestion': 'http://localhost:8001',
      '/conversations': 'http://localhost:8001',
      '/health': 'http://localhost:8001',
    },
  },
})
