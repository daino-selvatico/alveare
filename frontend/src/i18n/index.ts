import { useTranslation } from './I18nContext.jsx'

interface I18n {
  t: (key: string, params?: Record<string, unknown>) => string
  language: 'it' | 'en'
  setLanguage: (lang: 'it' | 'en') => void
}

export const useT = useTranslation as unknown as () => I18n
