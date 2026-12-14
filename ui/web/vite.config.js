import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// U razvoju (npm run dev) zahtjevi na /api idu na Python server na portu 8000.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
})