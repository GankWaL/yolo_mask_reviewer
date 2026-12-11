import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5174,
    proxy: { '/api': `http://127.0.0.1:${process.env.MR_WEB_PORT ?? 8785}` },
  },
  build: { chunkSizeWarningLimit: 4000 },
})
