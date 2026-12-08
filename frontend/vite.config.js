import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In sviluppo le API passano dal proxy: ALVEARE_URL dice quale server usare (predefinito: quello locale).
const target = process.env.ALVEARE_URL || 'https://127.0.0.1:8443'
const proxy = Object.fromEntries(['/api', '/v1', '/ws'].map((p) => [p, { target, secure: false, changeOrigin: true, ws: true }]))

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: { proxy },
  test: {
    environment: 'jsdom',
    globals: true,
    include: ['src/**/*.test.{ts,tsx,js,jsx}'],
  },
})
