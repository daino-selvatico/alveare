import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import '@fontsource-variable/atkinson-hyperlegible-next'
import '@fontsource-variable/bricolage-grotesque'
import './index.css'
import './shell.css'
import App from './App'
import { I18nProvider } from './i18n/I18nContext.jsx'
import { applyTheme } from './state/theme'

applyTheme()
createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <I18nProvider>
      <App />
    </I18nProvider>
  </StrictMode>,
)
