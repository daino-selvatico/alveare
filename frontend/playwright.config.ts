import { defineConfig } from '@playwright/test'

// Prove sulla UI compilata, con un server finto (e2e/fake.ts): niente hardware né modelli.
export default defineConfig({
  testDir: 'e2e',
  fullyParallel: true,
  forbidOnly: true,
  reporter: [['list']],
  use: { baseURL: 'http://localhost:4173', locale: 'it-IT', contextOptions: { reducedMotion: 'reduce' } },
  webServer: { command: 'npm run build && npm run preview -- --port 4173 --strictPort', url: 'http://localhost:4173', reuseExistingServer: false, timeout: 90000 },
})
