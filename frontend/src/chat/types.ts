export interface Settings {
  systemPrompt: string
  temperature: number
  topP: number
  topK: number
  maxTokens: number
  maxContextLength: number
  enableThinking: boolean
}

export interface PdfPages { numPages: number; pages: { pageNum: number; text: string }[]; error?: string }

export interface Attachment {
  id: string
  name: string
  category: 'image' | 'audio' | 'document'
  url?: string | null
  textData?: string | null
  pdfData?: PdfPages
  pages?: string
}

export interface Message {
  role: 'user' | 'assistant' | 'system'
  content: string
  thinking?: string
  displayText?: string
  attachments?: Attachment[]
  timestamp?: number
  error?: string
  tps?: number
}

export interface Conversation { id: string; title: string; messages: Message[]; settings: Settings; systemPrompt?: string; createdAt: number; updatedAt: number }
